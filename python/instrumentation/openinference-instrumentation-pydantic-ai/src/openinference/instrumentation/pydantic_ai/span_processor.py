import logging
import threading
from typing import Any, Dict, Mapping, Optional

from openinference.semconv.trace import SpanAttributes
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GenAiOperationNameValues,
)
from opentelemetry.trace import Span, Status, StatusCode

from openinference.instrumentation import TraceConfig, get_current_trace_config
from openinference.instrumentation.pydantic_ai.semantic_conventions import (
    _GEN_AI_TOOL_CALL_ARGUMENTS,
    _GEN_AI_TOOL_CALL_RESULT,
    OTELConventions,
    PydanticAllMessages,
    PydanticAllMessagesEvents,
    PydanticCustomAttributes,
    PydanticFinalResult,
    PydanticTools,
    get_attributes,
)
from openinference.instrumentation.pydantic_ai.utils import SpanFilter, should_export_span

logger = logging.getLogger(__name__)

_RAW_INPUT_CONTENT = frozenset(
    {
        GEN_AI_INPUT_MESSAGES,
        GEN_AI_SYSTEM_INSTRUCTIONS,
        PydanticAllMessages.ALL_MESSAGES,
        PydanticAllMessagesEvents.ALL_MESSAGES_EVENTS,
        OTELConventions.EVENTS,
        _GEN_AI_TOOL_CALL_ARGUMENTS,
        PydanticTools.TOOL_ARGUMENTS,
    }
)
_RAW_OUTPUT_CONTENT = frozenset(
    {
        GEN_AI_OUTPUT_MESSAGES,
        _GEN_AI_TOOL_CALL_RESULT,
        PydanticTools.TOOL_RESPONSE,
        PydanticFinalResult.FINAL_RESULT,
    }
)


class OpenInferenceSpanProcessor(SpanProcessor):
    """
    A standalone span processor that enhances spans with OpenInference attributes.

    This processor processes spans by enhancing them with OpenInference attributes
    and can optionally filter which spans are processed based on a filter function.
    Unlike the Simple and Batch processors, this processor only modifies span attributes
    in-place without exporting them - it's designed to work alongside other processors.

    Args:
        span_filter: Optional filter function to determine if a span should be processed
        config: Optional TraceConfig controlling which inputs, outputs, and embeddings
            are masked on the exported spans. Defaults to a TraceConfig built from the
            ``OPENINFERENCE_HIDE_*`` environment variables.

    Example:
        ```python
        from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor
        from openinference.instrumentation.pydantic_ai.utils import is_openinference_span
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        # Add the OpenInference processor to enhance spans
        openinference_processor = OpenInferenceSpanProcessor(
            span_filter=is_openinference_span
        )
        tracer_provider.add_span_processor(openinference_processor)

        # Add a separate exporter processor
        exporter = OTLPSpanExporter()
        export_processor = SimpleSpanProcessor(exporter)
        tracer_provider.add_span_processor(export_processor)
        ```
    """

    def __init__(
        self,
        span_filter: Optional[SpanFilter] = None,
        config: Optional[TraceConfig] = None,
    ) -> None:
        super().__init__()
        self._span_filter = span_filter
        if config is not None and not isinstance(config, TraceConfig):
            raise TypeError("config must be an instance of TraceConfig")
        self._config = config if config is not None else TraceConfig()
        self._span_configs: Dict[int, TraceConfig] = {}
        self._span_configs_lock = threading.Lock()

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        """Called when a span starts; captures any active ``using_trace_config`` override."""
        resolved = get_current_trace_config(self._config)
        if resolved is not self._config:
            with self._span_configs_lock:
                self._span_configs[span.get_span_context().span_id] = resolved

    def on_end(self, span: ReadableSpan) -> None:
        """Process a span when it ends by enhancing it with OpenInference attributes."""
        config = self._config
        if (span_context := span.get_span_context()) is not None:
            with self._span_configs_lock:
                config = self._span_configs.pop(span_context.span_id, config)
        try:
            if not span.attributes:
                return

            # Get the openinference attributes from the span
            openinference_attributes_iter = get_attributes(span.attributes)
            openinference_attributes = self._mask_attributes(
                config, dict(openinference_attributes_iter)
            )

            # Combine the attributes with the openinference attributes
            span._attributes = {
                **self._without_hidden_content(config, span.attributes),
                **openinference_attributes,
            }
            if not span.status.status_code == StatusCode.ERROR:
                span._status = Status(status_code=StatusCode.OK)
            # Determine if the span should be exported
            if should_export_span(span, self._span_filter):
                super().on_end(span)

        except Exception as e:
            if span.attributes:
                span._attributes = self._without_hidden_content(config, span.attributes)
            span._status = Status(status_code=StatusCode.ERROR, description=str(e))
            logger.exception(e)
            logger.warning(f"Error processing span in OpenInferenceSpanProcessor: {e}")

    @staticmethod
    def _mask_attributes(config: TraceConfig, attrs: Mapping[str, Any]) -> Dict[str, Any]:
        """Apply the TraceConfig to OpenInference attributes; hidden ones are dropped."""
        masked: Dict[str, Any] = {}
        for key, value in attrs.items():
            if key == SpanAttributes.TOOL_PARAMETERS and config.hide_inputs:
                continue
            masked_value = config.mask(key, value)
            if masked_value is not None:
                masked[key] = masked_value
        return masked

    @staticmethod
    def _without_hidden_content(config: TraceConfig, attrs: Mapping[str, Any]) -> Dict[str, Any]:
        """Drop raw pydantic-ai/GenAI content attributes that the TraceConfig hides."""
        hidden: set[str] = set()
        if config.hide_inputs or config.hide_input_messages or config.hide_input_text:
            hidden.update(_RAW_INPUT_CONTENT)
        if config.hide_outputs or config.hide_output_messages or config.hide_output_text:
            hidden.update(_RAW_OUTPUT_CONTENT)
        if config.hide_inputs or config.hide_llm_tools:
            hidden.add(PydanticCustomAttributes.MODEL_REQUEST_PARAMETERS)
        if attrs.get(GEN_AI_OPERATION_NAME) == GenAiOperationNameValues.EMBEDDINGS.value:
            if config.hide_embeddings_text or config.hide_inputs:
                hidden.add("inputs")
            if (
                config.hide_embeddings_vectors
                or config.hide_embedding_vectors
                or config.hide_outputs
            ):
                hidden.add("embeddings")
        if not hidden:
            return dict(attrs)
        return {key: value for key, value in attrs.items() if key not in hidden}

    def shutdown(self) -> None:
        """Shutdown the processor. No cleanup needed."""
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Force flush any pending operations. Always returns True as there's nothing to flush."""
        return True
