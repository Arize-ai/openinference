import logging
from itertools import chain
from typing import Any, Iterable, Iterator, Mapping, Optional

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
        extra_attribute_groups: Optional[Iterable[Attributes]] = None,
    ) -> None:
        """End the span, setting ``attributes`` and the context attributes first.

        Extra attributes are the ones whose count grows with the request or the
        response (messages, documents). They are set last, the response's before the
        request's, and only while the span has room under its attribute count limit
        (OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT, 128 by default). Once a span is full, older
        OTel SDKs evict its oldest attribute while newer ones (1.46+) drop the new one,
        so leaving the excess out here keeps the fixed-size attributes under both.

        Each of ``extra_attribute_groups`` (e.g. an embedding's text and vector) is
        set whole or not at all, after the response's extra attributes. Once anything
        has been left out for lack of room, no later extra attribute is added, so what
        is kept is always a prefix of the extras in the order given.
        """
        if self._is_finished:
            return
        for mapping in (attributes, self._context_attributes):
            self._set_attributes(mapping)
        self._set_extra_attributes(
            chain(
                _single_attribute_groups(extra_attributes),
                extra_attribute_groups or (),
                _single_attribute_groups(self._extra_attributes),
            )
        )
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

    def _set_attributes(self, mapping: Attributes) -> None:
        if not mapping:
            return
        for key, value in mapping.items():
            if value is None:
                continue
            try:
                self._span.set_attribute(key, value)
            except Exception:
                logger.exception("Failed to set attribute on span")

    def _set_extra_attributes(self, groups: Iterable[Attributes]) -> None:
        limit = _get_attribute_count_limit(self._span)
        is_full = False
        for group in groups:
            if not group:
                continue
            if limit is not None:
                new_keys = _count_new_keys(self._span, group)
                # A key already on the span is overwritten in place and takes no room.
                if new_keys and (is_full or not _has_room(self._span, new_keys, limit)):
                    is_full = True
                    continue
            self._set_attributes(group)


def _single_attribute_groups(mapping: Attributes) -> Iterator[Attributes]:
    if mapping:
        for key, value in mapping.items():
            yield {key: value}


def _get_attribute_count_limit(span: Any) -> Optional[int]:
    """Read the SDK span's attribute count limit; None when unknown or unlimited."""
    try:
        limit = getattr(getattr(span, "_limits", None), "max_span_attributes", None)
    except Exception:
        logger.debug("Failed to read the span attribute count limit", exc_info=True)
        return None
    return max(0, limit - _RESERVED_ATTRIBUTE_SLOTS) if isinstance(limit, int) else None


def _count_new_keys(span: Any, group: Mapping[str, Any]) -> int:
    """Count the keys in ``group`` that would add an attribute to the span."""
    keys = [key for key, value in group.items() if value is not None]
    try:
        current = getattr(span, "attributes", None)
        if not isinstance(current, Mapping):
            return len(keys)
        return sum(1 for key in keys if key not in current)
    except Exception:
        logger.debug("Failed to read the span's attributes", exc_info=True)
        return len(keys)


def _has_room(span: Any, new_keys: int, limit: int) -> bool:
    try:
        current = getattr(span, "attributes", None)
        if not isinstance(current, Mapping):
            return True
        return len(current) + new_keys <= limit
    except Exception:
        logger.debug("Failed to count the span's attributes", exc_info=True)
        return True
