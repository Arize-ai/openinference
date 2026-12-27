import logging
import threading
import weakref
from typing import Any, Dict, Mapping, Optional, Tuple

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.trace import Span, SpanContext, Status, StatusCode

from openinference.instrumentation.pydantic_ai.semantic_conventions import (
    GenAIConversationID,
    get_attributes,
    is_agent_span_attributes,
)
from openinference.instrumentation.pydantic_ai.utils import SpanFilter, should_export_span
from openinference.semconv.trace import SpanAttributes

logger = logging.getLogger(__name__)

_SpanKey = Tuple[int, int]


def _span_key(span_context: Optional[SpanContext]) -> Optional[_SpanKey]:
    if span_context is None or not span_context.is_valid:
        return None
    return (span_context.trace_id, span_context.span_id)


class OpenInferenceSpanProcessor(SpanProcessor):
    """
    A standalone span processor that enhances spans with OpenInference attributes.

    This processor processes spans by enhancing them with OpenInference attributes
    and can optionally filter which spans are processed based on a filter function.
    Unlike the Simple and Batch processors, this processor only modifies span attributes
    in-place without exporting them - it's designed to work alongside other processors.

    Args:
        span_filter: Optional filter function to determine if a span should be processed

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

    def __init__(self, span_filter: Optional[SpanFilter] = None):
        self._span_filter = span_filter
        self._lock = threading.RLock()
        # Active in-process spans inside an agent run: (trace_id, span_id) ->
        # (enclosing_agent_conversation_id, optional GC finalizer).
        self._active_agent_conversations: Dict[
            _SpanKey, Tuple[str, Optional[weakref.finalize]]
        ] = {}

    def _discard_span_conversation(self, key: _SpanKey) -> None:
        with self._lock:
            self._active_agent_conversations.pop(key, None)

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        """Track trusted conversation IDs from enclosing in-process agent spans."""
        key = _span_key(span.get_span_context())
        if key is None:
            return

        raw_attrs: Any = getattr(span, "attributes", None)
        attrs: Mapping[str, Any] = raw_attrs if isinstance(raw_attrs, Mapping) else {}

        trusted_conversation_id: Optional[str] = None
        if is_agent_span_attributes(attrs):
            conv_id = attrs.get(GenAIConversationID.CONVERSATION_ID)
            if isinstance(conv_id, str) and conv_id:
                trusted_conversation_id = conv_id
        else:
            parent: Any = getattr(span, "parent", None)
            if isinstance(parent, SpanContext) and parent.is_valid and not parent.is_remote:
                parent_key = (parent.trace_id, parent.span_id)
                with self._lock:
                    parent_entry = self._active_agent_conversations.get(parent_key)
                if parent_entry is not None:
                    trusted_conversation_id = parent_entry[0]

        if trusted_conversation_id is None:
            return

        finalizer: Optional[weakref.finalize]
        try:
            finalizer = weakref.finalize(span, self._discard_span_conversation, key)
        except TypeError:
            finalizer = None

        with self._lock:
            self._active_agent_conversations[key] = (trusted_conversation_id, finalizer)

    def on_end(self, span: ReadableSpan) -> None:
        """Process a span when it ends by enhancing it with OpenInference attributes."""
        trusted_conversation_id: Optional[str] = None
        key = _span_key(span.get_span_context())
        if key is not None:
            with self._lock:
                entry = self._active_agent_conversations.pop(key, None)
            if entry is not None:
                trusted_conversation_id, finalizer = entry
                if finalizer is not None:
                    finalizer.detach()

        try:
            if not span.attributes:
                return

            # Get the openinference attributes from the span
            openinference_attributes_iter = get_attributes(span.attributes)
            openinference_attributes = dict(openinference_attributes_iter)

            if SpanAttributes.SESSION_ID in openinference_attributes:
                if span.attributes.get(SpanAttributes.SESSION_ID) is not None:
                    # Preserve an explicit session.id (e.g. from OITracer / using_session()).
                    openinference_attributes.pop(SpanAttributes.SESSION_ID, None)
                else:
                    candidate_session_id = openinference_attributes[SpanAttributes.SESSION_ID]
                    is_trusted_conversation_id = (
                        isinstance(candidate_session_id, str)
                        and bool(candidate_session_id)
                        and (
                            is_agent_span_attributes(span.attributes)
                            or (
                                trusted_conversation_id is not None
                                and candidate_session_id == trusted_conversation_id
                            )
                        )
                    )
                    if not is_trusted_conversation_id:
                        openinference_attributes.pop(SpanAttributes.SESSION_ID, None)

            # Combine the attributes with the openinference attributes
            span._attributes = {**span.attributes, **openinference_attributes}
            if not span.status.status_code == StatusCode.ERROR:
                span._status = Status(status_code=StatusCode.OK)
            # Determine if the span should be exported
            if should_export_span(span, self._span_filter):
                super().on_end(span)

        except Exception as e:
            span._status = Status(status_code=StatusCode.ERROR, description=str(e))
            logger.exception(e)
            logger.warning(f"Error processing span in OpenInferenceSpanProcessor: {e}")

    def shutdown(self) -> None:
        """Shutdown the processor and clear any tracked active agent conversations."""
        with self._lock:
            entries = list(self._active_agent_conversations.values())
            self._active_agent_conversations.clear()
        for _, finalizer in entries:
            if finalizer is not None:
                finalizer.detach()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Force flush any pending operations. Always returns True as there's nothing to flush."""
        return True
