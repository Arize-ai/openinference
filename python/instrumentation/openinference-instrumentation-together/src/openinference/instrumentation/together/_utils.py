import logging
import warnings
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeGuard,
)

from openinference.semconv.trace import OpenInferenceMimeTypeValues, SpanAttributes
from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.together._with_span import _WithSpan

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _ValueAndType(NamedTuple):
    value: str
    type: OpenInferenceMimeTypeValues


def _io_value_and_type(obj: Any) -> _ValueAndType:
    if hasattr(obj, "model_dump_json") and callable(obj.model_dump_json):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # `warnings=False` in `model_dump_json()` is only supported in Pydantic v2
                value = obj.model_dump_json(exclude_unset=True)
            assert isinstance(value, str)
        except Exception:
            logger.exception("Failed to get model dump json")
        else:
            return _ValueAndType(value, OpenInferenceMimeTypeValues.JSON)
    if not isinstance(obj, str) and isinstance(obj, (Sequence, Mapping)):
        try:
            value = safe_json_dumps(obj)
        except Exception:
            logger.exception("Failed to dump json")
        else:
            return _ValueAndType(value, OpenInferenceMimeTypeValues.JSON)
    return _ValueAndType(str(obj), OpenInferenceMimeTypeValues.TEXT)


def _as_input_attributes(
    value_and_type: Optional[_ValueAndType],
) -> Iterator[Tuple[str, AttributeValue]]:
    if not value_and_type:
        return
    yield SpanAttributes.INPUT_VALUE, value_and_type.value
    # It's assumed to be TEXT by default, so we can skip to save one attribute.
    if value_and_type.type is not OpenInferenceMimeTypeValues.TEXT:
        yield SpanAttributes.INPUT_MIME_TYPE, value_and_type.type.value


def _as_output_attributes(
    value_and_type: Optional[_ValueAndType],
) -> Iterator[Tuple[str, AttributeValue]]:
    if not value_and_type:
        return
    yield SpanAttributes.OUTPUT_VALUE, value_and_type.value
    # It's assumed to be TEXT by default, so we can skip to save one attribute.
    if value_and_type.type is not OpenInferenceMimeTypeValues.TEXT:
        yield SpanAttributes.OUTPUT_MIME_TYPE, value_and_type.type.value


def _finish_tracing(
    with_span: _WithSpan,
    attributes: Iterable[Tuple[str, AttributeValue]],
    extra_attributes: Iterable[Tuple[str, AttributeValue]],
    status: Optional[trace_api.Status] = None,
) -> None:
    attributes_dict: Optional[Dict[str, AttributeValue]] = None
    extra_attributes_dict: Optional[Dict[str, AttributeValue]] = None
    try:
        attributes_dict = dict(attributes)
    except Exception:
        logger.exception("Failed to get attributes")
    try:
        extra_attributes_dict = dict(extra_attributes)
    except Exception:
        logger.exception("Failed to get extra attributes")
    try:
        with_span.finish_tracing(
            status=status,
            attributes=attributes_dict,
            extra_attributes=extra_attributes_dict,
        )
    except Exception:
        logger.exception("Failed to finish tracing")


def _is_one_shot_iterable(value: Any) -> TypeGuard[Iterable[Any]]:
    """Whether a value can only be read once, so reading it for attributes would
    leave nothing for the SDK call."""
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes, Sequence, Mapping))


def _materialize_content_iterables(kwargs: Mapping[str, Any]) -> Mapping[str, Any]:
    """
    Turns one-shot iterables (e.g. generators) in the request arguments into lists,
    so they can be recorded on the span and still be sent by the SDK.
    """
    changed = False
    materialized_kwargs = dict(kwargs)

    tools = kwargs.get("tools")
    if _is_one_shot_iterable(tools):
        materialized_kwargs["tools"] = list(tools)
        changed = True

    messages = kwargs.get("messages")
    if isinstance(messages, Iterable) and not isinstance(messages, (str, bytes, Mapping)):
        messages_changed = not isinstance(messages, Sequence)
        materialized = []
        for message in messages:
            if isinstance(message, Mapping):
                content = message.get("content")
                if _is_one_shot_iterable(content):
                    message = {**message, "content": list(content)}
                    messages_changed = True
                tool_calls = message.get("tool_calls")
                if _is_one_shot_iterable(tool_calls):
                    message = {**message, "tool_calls": list(tool_calls)}
                    messages_changed = True
            materialized.append(message)
        if messages_changed:
            materialized_kwargs["messages"] = materialized
            changed = True

    if not changed:
        return kwargs
    return materialized_kwargs
