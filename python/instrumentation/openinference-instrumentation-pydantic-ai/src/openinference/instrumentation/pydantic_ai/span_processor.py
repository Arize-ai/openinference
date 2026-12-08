import logging
from typing import Any, Dict, Mapping, Optional, Set

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.trace import Span, Status, StatusCode

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.pydantic_ai.semantic_conventions import get_attributes
from openinference.instrumentation.pydantic_ai.utils import SpanFilter, should_export_span
from openinference.semconv.trace import SpanAttributes

logger = logging.getLogger(__name__)

# pydantic-ai's own attributes that carry the same content the OpenInference attributes are
# built from. They are copied onto the exported span untouched, so a hide flag has to drop
# them as well as mask the OpenInference copies.
_RAW_INPUT_KEYS = (
    "gen_ai.input.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.call.arguments",
)
_RAW_OUTPUT_KEYS = (
    "gen_ai.output.messages",
    "gen_ai.tool.call.result",
    "final_result",
)
# Holds the whole conversation, prompt and reply together.
_RAW_CONVERSATION_KEY = "pydantic_ai.all_messages"
_RAW_EMBEDDING_TEXT_KEY = "inputs"
_RAW_EMBEDDING_VECTOR_KEY = "embeddings"


class OpenInferenceSpanProcessor(SpanProcessor):
    """
    A standalone span processor that enhances spans with OpenInference attributes.

    This processor processes spans by enhancing them with OpenInference attributes
    and can optionally filter which spans are processed based on a filter function.
    Unlike the Simple and Batch processors, this processor only modifies span attributes
    in-place without exporting them - it's designed to work alongside other processors.

    Args:
        span_filter: Optional filter function to determine if a span should be processed
        config: Controls which inputs and outputs are kept on the OpenInference attributes.
            Defaults to a TraceConfig built from the OPENINFERENCE_HIDE_* environment variables.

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
    ):
        self._span_filter = span_filter
        self._config = config or TraceConfig()

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        """Called when a span starts. No processing needed at start."""
        pass

    def on_end(self, span: ReadableSpan) -> None:
        """Process a span when it ends by enhancing it with OpenInference attributes."""
        try:
            if not span.attributes:
                return

            # Get the openinference attributes from the span
            openinference_attributes_iter = get_attributes(span.attributes)
            openinference_attributes = self._mask_attributes(dict(openinference_attributes_iter))

            # Combine the attributes with the openinference attributes
            span._attributes = {
                **self._without_hidden_content(span.attributes),
                **openinference_attributes,
            }
            if not span.status.status_code == StatusCode.ERROR:
                span._status = Status(status_code=StatusCode.OK)
            # Determine if the span should be exported
            if should_export_span(span, self._span_filter):
                super().on_end(span)

        except Exception as e:
            span._status = Status(status_code=StatusCode.ERROR, description=str(e))
            logger.exception(e)
            logger.warning(f"Error processing span in OpenInferenceSpanProcessor: {e}")

    def _mask_attributes(self, attributes: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the TraceConfig to OpenInference attributes; hidden ones are dropped."""
        masked: Dict[str, Any] = {}
        for key, value in attributes.items():
            if key == SpanAttributes.TOOL_PARAMETERS and self._config.hide_inputs:
                # This processor puts the call's argument values in tool.parameters.
                continue
            masked_value = self._config.mask(key, value)
            if masked_value is not None:
                masked[key] = masked_value
        return masked

    def _without_hidden_content(self, attributes: Mapping[str, Any]) -> Dict[str, Any]:
        """Drop pydantic-ai's raw content attributes for every side a hide flag covers."""
        config = self._config
        hidden: Set[str] = set()
        if config.hide_inputs:
            hidden.update(_RAW_INPUT_KEYS)
            hidden.add(_RAW_EMBEDDING_TEXT_KEY)
        if config.hide_outputs:
            hidden.update(_RAW_OUTPUT_KEYS)
            hidden.add(_RAW_EMBEDDING_VECTOR_KEY)
        if config.hide_inputs or config.hide_outputs:
            hidden.add(_RAW_CONVERSATION_KEY)
        if config.hide_embeddings_text:
            hidden.add(_RAW_EMBEDDING_TEXT_KEY)
        if config.hide_embeddings_vectors:
            hidden.add(_RAW_EMBEDDING_VECTOR_KEY)
        return {key: value for key, value in attributes.items() if key not in hidden}

    def shutdown(self) -> None:
        """Shutdown the processor. No cleanup needed."""
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Force flush any pending operations. Always returns True as there's nothing to flush."""
        return True
