from types import TracebackType
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Type, Union, cast

import wrapt
from opentelemetry.trace import Span
from opentelemetry.util.types import AttributeValue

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
    TraceConfig,
    _is_message_content_part,
    _LazyAttributeValue,
    _redact_reasoning_content_parts,
    mask_without_externalization,
)
from .context_attributes import CONTEXT_ATTRIBUTES
from .logging import logger

_IMPORTANT_ATTRIBUTES = [
    SpanAttributes.OPENINFERENCE_SPAN_KIND,
]

# Attributes that appear at most once per span, unlike the per-message ones that
# fill it up. Whether they are set before the messages or after, the SDK can drop
# them once the span exceeds its attribute count limit. They are set immediately
# and replayed on end so they survive; on end, room is made for any of them the
# span no longer holds (see _make_room).
_REPLAYED_ATTRIBUTES = frozenset(
    (
        *CONTEXT_ATTRIBUTES,
        SpanAttributes.LLM_SYSTEM,
        SpanAttributes.LLM_PROVIDER,
        SpanAttributes.LLM_MODEL_NAME,
        SpanAttributes.LLM_REQUEST_MODEL_NAME,
        SpanAttributes.LLM_RESPONSE_MODEL_NAME,
        SpanAttributes.LLM_INVOCATION_PARAMETERS,
        SpanAttributes.LLM_FINISH_REASON,
        SpanAttributes.INPUT_VALUE,
        SpanAttributes.INPUT_MIME_TYPE,
        SpanAttributes.OUTPUT_VALUE,
        SpanAttributes.OUTPUT_MIME_TYPE,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_INPUT,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_AUDIO,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL,
        SpanAttributes.LLM_COST_PROMPT,
        SpanAttributes.LLM_COST_PROMPT_DETAILS_AUDIO,
        SpanAttributes.LLM_COST_PROMPT_DETAILS_CACHE_INPUT,
        SpanAttributes.LLM_COST_PROMPT_DETAILS_CACHE_READ,
        SpanAttributes.LLM_COST_PROMPT_DETAILS_CACHE_WRITE,
        SpanAttributes.LLM_COST_PROMPT_DETAILS_INPUT,
        SpanAttributes.LLM_COST_COMPLETION,
        SpanAttributes.LLM_COST_COMPLETION_DETAILS_AUDIO,
        SpanAttributes.LLM_COST_COMPLETION_DETAILS_OUTPUT,
        SpanAttributes.LLM_COST_COMPLETION_DETAILS_REASONING,
        SpanAttributes.LLM_COST_TOTAL,
    )
)


def _make_room(span: Span, keys: Iterable[str]) -> None:
    """Drop attributes not in `keys`, tool schemas first and then the oldest, so
    that writing every key in `keys` fits within the span's attribute count limit.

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
    # Tool schemas go first: one request can carry enough of them to push every message off.
    candidates = sorted(
        (k for k in attributes if k not in protected),
        key=lambda k: not k.startswith(f"{SpanAttributes.LLM_TOOLS}."),
    )
    for k in candidates[:overflow]:
        del attributes[k]
        attributes.dropped += 1


class OpenInferenceSpan(wrapt.ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    def __init__(self, wrapped: Span, config: TraceConfig) -> None:
        super().__init__(wrapped)
        self._self_config = config
        self._self_important_attributes: Dict[str, AttributeValue] = {}
        self._self_replayed_attributes: Dict[str, AttributeValue] = {}
        # With hide_reasoning, content parts are held until the span ends, since a
        # part's type may be set after its text.
        self._self_message_content_parts: Dict[str, _LazyAttributeValue] = {}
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
        if self._self_config.hide_reasoning and _is_message_content_part(key):
            # Copied as the SDK does, so the caller's later mutations aren't exported.
            self._self_message_content_parts[key] = (
                tuple(value) if isinstance(value, list) else value
            )
            return
        self._set_masked_attribute(key, value)

    def _set_masked_attribute(
        self,
        key: str,
        value: Union[AttributeValue, Callable[[], AttributeValue]],
    ) -> None:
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

    def __enter__(self) -> "OpenInferenceSpan":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        # The wrapped span's __exit__ ends it directly, bypassing this proxy's end().
        self._try_finish()
        cast(Span, self.__wrapped__).__exit__(exc_type, exc_val, exc_tb)

    def end(self, end_time: Optional[int] = None) -> None:
        self._try_finish()
        cast(Span, self.__wrapped__).end(end_time)

    def _try_finish(self) -> None:
        try:
            self._finish()
        except Exception:
            logger.exception("Failed to finish the span's attributes before ending it")

    def _finish(self) -> None:
        """Writes what the proxy holds onto the wrapped span before it ends."""
        already_ended = self._self_ended
        self._self_ended = True
        span = cast(Span, self.__wrapped__)
        if not already_ended:
            # Held content parts go first, so the replayed and important
            # attributes below are written last and _make_room keeps them.
            held = self._self_message_content_parts
            self._self_message_content_parts = {}
            try:
                parts = _redact_reasoning_content_parts(held)
            except Exception:
                logger.exception("Failed to redact reasoning content parts; dropping them")
                parts = {}
            for k, v in parts.items():
                try:
                    self._set_masked_attribute(k, v)
                except Exception:
                    logger.exception("Failed to set span attribute %s", k)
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
