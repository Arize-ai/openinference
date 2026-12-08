import logging
from typing import Any, Mapping, Optional

from opentelemetry import trace as trace_api
from opentelemetry.util.types import Attributes

logger = logging.getLogger(__name__)

# Room left for attributes written after finish_tracing, such as the gen_ai.* keys
# the GenAI semconv bridge adds in OpenInferenceSpan.end(). On SDKs that evict the
# oldest key, those writes would otherwise push out the core attributes set first.
_RESERVED_ATTRIBUTE_SLOTS = 16
logger.addHandler(logging.NullHandler())


class _WithSpan:
    __slots__ = (
        "_span",
        "_context_attributes",
        "_extra_attributes",
        "_is_finished",
    )

    def __init__(
        self,
        span: trace_api.Span,
        context_attributes: Attributes = None,
        extra_attributes: Attributes = None,
    ) -> None:
        self._span = span
        self._context_attributes = context_attributes
        self._extra_attributes = extra_attributes
        try:
            self._is_finished = not self._span.is_recording()
        except Exception:
            logger.exception("Failed to check if span is recording")
            self._is_finished = True

    @property
    def is_finished(self) -> bool:
        return self._is_finished

    def record_exception(self, exception: BaseException) -> None:
        if self._is_finished:
            return
        try:
            self._span.record_exception(exception)
        except Exception:
            logger.exception("Failed to record exception on span")

    def finish_tracing(
        self,
        status: Optional[trace_api.Status] = None,
        attributes: Attributes = None,
        extra_attributes: Attributes = None,
    ) -> None:
        """End the span, setting ``attributes`` and the context attributes first.

        Extra attributes are the ones whose count grows with the request or the
        response (messages, documents). They are set last, the response's before the
        request's, and only while the span has room under its attribute count limit
        (OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT, 128 by default). Once a span is full, older
        OTel SDKs evict its oldest attribute while newer ones (1.46+) drop the new one,
        so leaving the excess out here keeps the fixed-size attributes under both.
        """
        if self._is_finished:
            return
        for mapping in (attributes, self._context_attributes):
            self._set_attributes(mapping, within_limit=False)
        for mapping in (extra_attributes, self._extra_attributes):
            self._set_attributes(mapping, within_limit=True)
        if status is not None:
            try:
                self._span.set_status(status=status)
            except Exception:
                logger.exception("Failed to set status code on span")
        try:
            self._span.end()
        except Exception:
            logger.exception("Failed to end span")
        self._is_finished = True

    def _set_attributes(self, mapping: Attributes, within_limit: bool) -> None:
        if not mapping:
            return
        limit = _get_attribute_count_limit(self._span) if within_limit else None
        for key, value in mapping.items():
            if value is None:
                continue
            if limit is not None and not _has_room(self._span, key, limit):
                continue
            try:
                self._span.set_attribute(key, value)
            except Exception:
                logger.exception("Failed to set attribute on span")


def _get_attribute_count_limit(span: Any) -> Optional[int]:
    """Read the SDK span's attribute count limit; None when unknown or unlimited."""
    try:
        limit = getattr(getattr(span, "_limits", None), "max_span_attributes", None)
    except Exception:
        logger.debug("Failed to read the span attribute count limit", exc_info=True)
        return None
    return max(0, limit - _RESERVED_ATTRIBUTE_SLOTS) if isinstance(limit, int) else None


def _has_room(span: Any, key: str, limit: int) -> bool:
    try:
        current = getattr(span, "attributes", None)
        if not isinstance(current, Mapping):
            return True
        # A key already on the span is overwritten in place and takes no extra room.
        return key in current or len(current) < limit
    except Exception:
        logger.debug("Failed to count the span's attributes", exc_info=True)
        return True
