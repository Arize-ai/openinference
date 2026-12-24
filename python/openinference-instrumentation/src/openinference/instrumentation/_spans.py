import traceback
from types import TracebackType
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Type, Union, cast

import wrapt
from opentelemetry.semconv.trace import SpanAttributes as OTELSpanAttributes
from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.util.types import Attributes, AttributeValue

from openinference.semconv.trace import (
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

from ._attributes import (
    get_input_attributes,
    get_output_attributes,
    get_tool_attributes,
)
from ._genai_conversion import get_genai_attributes, is_openinference_attribute
from ._types import OpenInferenceMimeType
from .config import (
    REDACTED_VALUE,
    TraceConfig,
    mask_without_externalization,
)
from .context_attributes import CONTEXT_ATTRIBUTES

_IMPORTANT_ATTRIBUTES = [
    SpanAttributes.OPENINFERENCE_SPAN_KIND,
]

# Context attributes (applied at span start) and the LLM identity attributes
# (usually set from the request) are among the first attributes on a span, so
# they are the first the SDK evicts once the span exceeds its attribute count
# limit. They are set immediately and replayed on end so they survive; on end,
# room is made for any of them the span no longer holds (see _make_room).
_REPLAYED_ATTRIBUTES = frozenset(
    (
        *CONTEXT_ATTRIBUTES,
        SpanAttributes.LLM_SYSTEM,
        SpanAttributes.LLM_PROVIDER,
        SpanAttributes.LLM_MODEL_NAME,
    )
)


_EXCEPTION_EVENT_NAME = "exception"
_EXCEPTION_TYPE = OTELSpanAttributes.EXCEPTION_TYPE
_EXCEPTION_MESSAGE = OTELSpanAttributes.EXCEPTION_MESSAGE
_EXCEPTION_STACKTRACE = OTELSpanAttributes.EXCEPTION_STACKTRACE
_EXCEPTION_ESCAPED = OTELSpanAttributes.EXCEPTION_ESCAPED


def _redact_exception_text(attributes: Attributes) -> Attributes:
    """Redact the exception message and stacktrace, which often quote inputs or outputs."""
    if not attributes:
        return attributes
    return {
        k: REDACTED_VALUE if k in (_EXCEPTION_MESSAGE, _EXCEPTION_STACKTRACE) else v
        for k, v in attributes.items()
    }


def _stacktrace_without_message(exception: BaseException, exception_type: str) -> str:
    frames = "".join(traceback.format_tb(exception.__traceback__))
    return f"Traceback (most recent call last):\n{frames}{exception_type}: {REDACTED_VALUE}\n"


def _make_room(span: Span, keys: Iterable[str]) -> None:
    """Drop the oldest attributes not in `keys` so that writing every key in
    `keys` fits within the span's attribute count limit.

    When a span is full, opentelemetry-sdk<1.46 evicts the oldest attribute to
    make room for a new key, while opentelemetry-sdk>=1.46 drops the new key.
    Freeing the slots here keeps the protected keys on both.
    """
    if not span.is_recording():
        # An ended SDK span's attributes are immutable; deleting would raise.
        return
    attributes = getattr(span, "_attributes", None)
    maxlen = getattr(attributes, "maxlen", None)
    if attributes is None or maxlen is None:
        return
    protected = set(keys)
    overflow = len(attributes) + sum(k not in attributes for k in protected) - maxlen
    if overflow <= 0:
        return
    for k in [k for k in attributes if k not in protected][:overflow]:
        del attributes[k]
        attributes.dropped += 1


class OpenInferenceSpan(wrapt.ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    def __init__(self, wrapped: Span, config: TraceConfig) -> None:
        super().__init__(wrapped)
        self._self_config = config
        self._self_important_attributes: Dict[str, AttributeValue] = {}
        self._self_replayed_attributes: Dict[str, AttributeValue] = {}
        self._self_ended = False

    def set_attributes(self, attributes: "Mapping[str, AttributeValue]") -> None:
        for k, v in attributes.items():
            self.set_attribute(k, v)

    def set_attribute(
        self,
        key: str,
        value: Union[AttributeValue, Callable[[], AttributeValue]],
    ) -> None:
        if key in _IMPORTANT_ATTRIBUTES:
            # Always bookkeep important attributes (e.g. the OpenInference
            # span kind) so helpers like set_input keep working even on
            # non-recording spans.
            masked_value = self._self_config.mask(key, value)
            if masked_value is not None:
                self._self_important_attributes[key] = masked_value
            return
        if not self.is_recording():
            # Setting attributes on a non-recording span is a no-op anyway;
            # returning early keeps masking side effects (notably blob
            # uploads) from running for spans nobody will see. For spans
            # that already ended, forward the (side-effect-free) masked
            # value so the SDK still surfaces its "Setting attribute on
            # ended span" warning — the value is dropped either way.
            if self._self_ended:
                masked_value = mask_without_externalization(self._self_config, key, value)
                if masked_value is not None:
                    cast(Span, self.__wrapped__).set_attribute(key, masked_value)
            return
        masked_value = self._self_config.mask(key, value)
        if masked_value is not None:
            span = cast(Span, self.__wrapped__)
            span.set_attribute(key, masked_value)
            if key in _REPLAYED_ATTRIBUTES:
                # Snapshot sequences as the SDK does, so a later mutation by the
                # caller doesn't change the replayed value.
                self._self_replayed_attributes[key] = (
                    tuple(masked_value) if isinstance(masked_value, list) else masked_value
                )

    def _hides_error_text(self) -> bool:
        # Error messages routinely quote the input or output they failed on.
        return bool(self._self_config.hide_inputs or self._self_config.hide_outputs)

    def set_status(
        self,
        status: Union[Status, StatusCode],
        description: Optional[str] = None,
    ) -> None:
        if self._hides_error_text():
            if isinstance(status, Status):
                if status.description:
                    status = Status(status.status_code, REDACTED_VALUE)
            elif description:
                description = REDACTED_VALUE
        span = cast(Span, self.__wrapped__)
        if description is None:
            span.set_status(status)
        else:
            span.set_status(status, description)

    def add_event(
        self,
        name: str,
        attributes: Attributes = None,
        timestamp: Optional[int] = None,
    ) -> None:
        if name == _EXCEPTION_EVENT_NAME and self._hides_error_text():
            attributes = _redact_exception_text(attributes)
        cast(Span, self.__wrapped__).add_event(name, attributes, timestamp)

    def record_exception(
        self,
        exception: BaseException,
        attributes: Attributes = None,
        timestamp: Optional[int] = None,
        escaped: bool = False,
    ) -> None:
        span = cast(Span, self.__wrapped__)
        if not self._hides_error_text():
            span.record_exception(exception, attributes, timestamp, escaped)
            return
        # Same event as the SDK's record_exception, without the message.
        module = type(exception).__module__
        qualname = type(exception).__qualname__
        exception_type = f"{module}.{qualname}" if module and module != "builtins" else qualname
        event_attributes: Dict[str, AttributeValue] = {
            _EXCEPTION_TYPE: exception_type,
            _EXCEPTION_MESSAGE: REDACTED_VALUE,
            _EXCEPTION_STACKTRACE: _stacktrace_without_message(exception, exception_type),
            _EXCEPTION_ESCAPED: str(escaped),
        }
        if attributes:
            event_attributes.update(_redact_exception_text(attributes) or {})
        span.add_event(_EXCEPTION_EVENT_NAME, event_attributes, timestamp)

    def __enter__(self) -> "OpenInferenceSpan":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        # Mirrors the SDK span's __exit__, but through this proxy so that masking and
        # end() apply. Delegating to the wrapped span would bypass both.
        if exc_val is not None and self.is_recording():
            if getattr(self.__wrapped__, "_record_exception", True):
                self.record_exception(exc_val, escaped=True)
            if getattr(self.__wrapped__, "_set_status_on_exception", True):
                self.set_status(
                    Status(StatusCode.ERROR, description=f"{type(exc_val).__name__}: {exc_val}")
                )
        self.end()

    def end(self, end_time: Optional[int] = None) -> None:
        already_ended = self._self_ended
        self._self_ended = True
        span = cast(Span, self.__wrapped__)
        if not already_ended:
            _make_room(span, (*self._self_replayed_attributes, *self._self_important_attributes))
            for k, v in self._self_replayed_attributes.items():
                span.set_attribute(k, v)
        for k, v in reversed(self._self_important_attributes.items()):
            span.set_attribute(k, v)
        if self._self_config.enable_genai_semconv:
            # A span that is not being recorded - suppressed instrumentation or a
            # sampled-out span - is a NonRecordingSpan and keeps no attributes to
            # bridge from.
            source_attributes = getattr(span, "_attributes", None)
            if source_attributes:
                for key, value in get_genai_attributes(source_attributes).items():
                    if key not in source_attributes:
                        span.set_attribute(key, value)
                # The SDK freezes attributes when the wrapped span is ended directly.
                if self._self_config.genai_semconv_only and span.is_recording():
                    for key in [
                        key for key in source_attributes if is_openinference_attribute(key)
                    ]:
                        del source_attributes[key]
        span.end(end_time)

    def set_input(
        self,
        value: Any,
        *,
        mime_type: Optional[OpenInferenceMimeType] = None,
    ) -> None:
        if OPENINFERENCE_SPAN_KIND not in self._self_important_attributes:
            raise ValueError("Cannot set input attributes on a non-OpenInference span")
        self.set_attributes(get_input_attributes(value, mime_type=mime_type))

    def set_output(
        self,
        value: Any,
        *,
        mime_type: Optional[OpenInferenceMimeType] = None,
    ) -> None:
        if OPENINFERENCE_SPAN_KIND not in self._self_important_attributes:
            raise ValueError("Cannot set output attributes on a non-OpenInference span")
        self.set_attributes(get_output_attributes(value, mime_type=mime_type))

    def set_tool(
        self,
        *,
        name: str,
        description: Optional[str] = None,
        parameters: Union[str, Dict[str, Any]],
    ) -> None:
        if self._self_important_attributes.get(OPENINFERENCE_SPAN_KIND) != TOOL:
            raise ValueError("Cannot set tool attributes on a non-tool span")
        self.set_attributes(
            get_tool_attributes(
                name=name,
                description=description,
                parameters=parameters,
            )
        )


# span kinds
TOOL = OpenInferenceSpanKindValues.TOOL.value


# span attributes
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
