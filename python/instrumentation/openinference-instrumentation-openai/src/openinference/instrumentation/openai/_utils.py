import logging
import re
import warnings
from functools import lru_cache
from importlib.metadata import version
from types import ModuleType
from typing import (
    Any,
    Dict,
    Iterator,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    cast,
)

from opentelemetry import trace as trace_api
from opentelemetry.util.types import Attributes, AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.openai._with_span import _WithSpan
from openinference.semconv.trace import OpenInferenceMimeTypeValues, SpanAttributes

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@lru_cache
def _get_openai_version() -> Tuple[int, int, int]:
    return cast(Tuple[int, int, int], tuple(map(int, version("openai").split(".")[:3])))


def _get_decision_type(openai: ModuleType) -> Optional[type]:
    """
    Return `openai.types.Decision`, the response type of the Decisions API, or `None` when the
    installed SDK predates it (the Decisions API was added in openai 3.26.0).
    """
    decision_type = getattr(getattr(openai, "types", None), "Decision", None)
    return decision_type if isinstance(decision_type, type) else None


class _ValueAndType(NamedTuple):
    value: str
    type: OpenInferenceMimeTypeValues


def _is_image_generation_call(item: Any) -> bool:
    if isinstance(item, Mapping):
        return item.get("type") == "image_generation_call"
    return getattr(item, "type", None) == "image_generation_call"


def _generated_image_results(obj: Any) -> Optional[Dict[str, Dict[int, Set[str]]]]:
    """
    Returns a `model_dump_json` exclude for the base64 `result` of the image_generation_call
    items in a Responses response, or `None` when it has none. Those images are recorded on
    `output.images.*`, where `base64_image_max_length` applies to them.
    """
    output = getattr(obj, "output", None)
    if not isinstance(output, list):
        return None
    indices = {i: {"result"} for i, item in enumerate(output) if _is_image_generation_call(item)}
    return {"output": indices} if indices else None


def _without_generated_image_results(request_parameters: Mapping[str, Any]) -> Mapping[str, Any]:
    """
    Returns the request parameters of a Responses request without the base64 `result` of the
    image_generation_call items that a later turn replays from an earlier turn's output, for
    `input.value`. The image was already recorded on the `output.images.*` of the span that
    generated it. The request parameters themselves are left as they are.
    """
    items = request_parameters.get("input")
    if not isinstance(items, list) or not any(map(_is_image_generation_call, items)):
        return request_parameters
    return {
        **request_parameters,
        "input": [
            {key: value for key, value in item.items() if key != "result"}
            if isinstance(item, Mapping) and _is_image_generation_call(item)
            else item
            for item in items
        ],
    }


# Fields of a Responses API response that repeat the request: the system prompt, the tool
# definitions and the prompt template with its variables. They are input, so `hide_inputs` must
# keep them out of `output.value` too.
_ECHOED_REQUEST_FIELDS = ("instructions", "tools", "prompt")

# Credentials that the API issues in a response, e.g. a Realtime or ChatKit client secret, an
# admin or service account API key, or a webhook signing secret. They are never recorded.
_CREDENTIAL_FIELDS = frozenset(("client_secret", "signing_secret"))
# The types whose `value` is an issued credential, e.g. `ClientSecretCreateResponse`,
# `AdminAPIKeyCreateResponse` and the `APIKey` of a `ServiceAccountCreateResponse`.
_CREDENTIAL_TYPE_NAME = re.compile(r"ClientSecret|APIKey|ApiKey")
# How deep into nested models issued credentials are looked for.
_MAX_CREDENTIAL_DEPTH = 2


def _issued_credentials(obj: Any, depth: int = 0) -> Dict[str, Any]:
    """
    Returns a `model_dump_json` exclude for the credentials that a response issues, which the
    application never meant to store, or an empty dict when it has none.
    """
    exclude: Dict[str, Any] = {}
    values = getattr(obj, "__dict__", None)
    if not isinstance(values, dict):
        return exclude
    is_credential_type = _CREDENTIAL_TYPE_NAME.search(type(obj).__name__) is not None
    for name, value in values.items():
        if value is None:
            continue
        if name in _CREDENTIAL_FIELDS or (
            name == "value" and is_credential_type and isinstance(value, str)
        ):
            exclude[name] = True
        elif depth < _MAX_CREDENTIAL_DEPTH and hasattr(value, "model_dump_json"):
            if nested := _issued_credentials(value, depth + 1):
                exclude[name] = nested
    return exclude


def _dump_exclude(obj: Any, hide_inputs: bool) -> Optional[Dict[str, Any]]:
    """The `model_dump_json` exclude for a response recorded as `output.value`."""
    exclude: Dict[str, Any] = dict(_generated_image_results(obj) or {})
    if hide_inputs and getattr(obj, "object", None) == "response":
        exclude.update(dict.fromkeys(_ECHOED_REQUEST_FIELDS, True))
    exclude.update(_issued_credentials(obj))
    return exclude or None


def _io_value_and_type(obj: Any, hide_inputs: bool = False) -> _ValueAndType:
    if hasattr(obj, "model_dump_json") and callable(obj.model_dump_json):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # `warnings=False` in `model_dump_json()` is only supported in Pydantic v2
                value = obj.model_dump_json(
                    exclude_unset=True,
                    exclude=_dump_exclude(obj, hide_inputs),
                )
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


def _get_error_status(error: Any) -> trace_api.Status:
    # The error's message is the description, as in the JavaScript instrumentation.
    message = getattr(error, "message", None)
    return trace_api.Status(
        status_code=trace_api.StatusCode.ERROR,
        description=str(message) if message else None,
    )


def _get_failed_response_status(response: Any) -> Optional[trace_api.Status]:
    """
    Returns an error status for a Responses API response that failed. The request itself
    succeeds, so the failure, e.g. a server error during generation, is only in the response.
    """
    if getattr(response, "object", None) != "response":
        return None
    if getattr(response, "status", None) != "failed":
        return None
    return _get_error_status(getattr(response, "error", None))


class _HasAttributes(Protocol):
    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]: ...

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]: ...


def _finish_tracing(
    with_span: _WithSpan,
    has_attributes: _HasAttributes,
    status: Optional[trace_api.Status] = None,
) -> None:
    if with_span.is_finished:
        return
    try:
        attributes: Attributes = dict(has_attributes.get_attributes())
    except Exception:
        logger.exception("Failed to get attributes")
        attributes = None
    try:
        extra_attributes: Attributes = dict(has_attributes.get_extra_attributes())
    except Exception:
        logger.exception("Failed to get extra attributes")
        extra_attributes = None
    try:
        with_span.finish_tracing(
            status=status,
            attributes=attributes,
            extra_attributes=extra_attributes,
        )
    except Exception:
        logger.exception("Failed to finish tracing")
