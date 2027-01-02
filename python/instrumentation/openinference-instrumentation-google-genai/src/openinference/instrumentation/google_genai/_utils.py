import base64
import logging
import warnings
from functools import wraps
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, safe_json_dumps
from openinference.instrumentation.google_genai._image_utils import _redact_images_with_change
from openinference.instrumentation.google_genai._with_span import _WithSpan
from openinference.semconv.trace import (
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceMimeTypeValues,
    SpanAttributes,
)

if TYPE_CHECKING:
    from google.genai import types

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _get_token_count_attributes_from_usage_metadata(
    usage_metadata: "types.GenerateContentResponseUsageMetadata",
) -> Iterator[tuple[str, AttributeValue]]:
    """Extract token count attributes from usage metadata."""
    from google.genai import types

    # Extract prompt details audio tokens
    if usage_metadata.prompt_tokens_details:
        prompt_details_audio = 0
        for modality_token_count in usage_metadata.prompt_tokens_details:
            if (
                modality_token_count.modality is types.MediaModality.AUDIO
                and modality_token_count.token_count
            ):
                prompt_details_audio += modality_token_count.token_count
        if prompt_details_audio:
            yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO, prompt_details_audio

    # Calculate total prompt tokens (base + tool use; cached is already in `prompt_token_count`)
    prompt_token_count = 0
    if usage_metadata.prompt_token_count:
        prompt_token_count += usage_metadata.prompt_token_count
    if usage_metadata.tool_use_prompt_token_count:
        prompt_token_count += usage_metadata.tool_use_prompt_token_count
    if usage_metadata.cached_content_token_count:
        yield (
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
            usage_metadata.cached_content_token_count,
        )
    if prompt_token_count:
        yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT, prompt_token_count

    # Extract completion details audio tokens
    if usage_metadata.candidates_tokens_details:
        completion_details_audio = 0
        for modality_token_count in usage_metadata.candidates_tokens_details:
            if (
                modality_token_count.modality is types.MediaModality.AUDIO
                and modality_token_count.token_count
            ):
                completion_details_audio += modality_token_count.token_count
        if completion_details_audio:
            yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_AUDIO, completion_details_audio

    # Calculate total completion tokens (candidates + thoughts/reasoning)
    completion_token_count = 0
    if usage_metadata.candidates_token_count:
        completion_token_count += usage_metadata.candidates_token_count
    if usage_metadata.thoughts_token_count:
        yield (
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING,
            usage_metadata.thoughts_token_count,
        )
        completion_token_count += usage_metadata.thoughts_token_count
    if completion_token_count:
        yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, completion_token_count

    if total_token_count := max(
        prompt_token_count + completion_token_count,
        usage_metadata.total_token_count or 0,
    ):
        yield SpanAttributes.LLM_TOKEN_COUNT_TOTAL, total_token_count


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
            logger.warning("Failed to get model dump json")
        else:
            return _ValueAndType(value, OpenInferenceMimeTypeValues.JSON)
    if not isinstance(obj, str) and isinstance(obj, (Sequence, Mapping)):
        try:
            value = safe_json_dumps(obj)
        except Exception:
            logger.warning("Failed to dump json")
        else:
            return _ValueAndType(value, OpenInferenceMimeTypeValues.JSON)

    return _ValueAndType(str(obj), OpenInferenceMimeTypeValues.TEXT)


def _mask_automatic_function_calling_history(
    response_tree: dict[str, Any],
    config: TraceConfig,
) -> bool:
    """Mask the response's AFC history as input in place and return whether it changed.

    The SDK seeds the history with the request contents, followed by the tool calls
    and tool results of its automatic function calling loop.
    """
    if not (history := response_tree.get("automatic_function_calling_history")):
        return False
    if config.hide_inputs:
        response_tree["automatic_function_calling_history"] = REDACTED_VALUE
        return True
    if config.hide_input_images:
        redacted, changed = _redact_images_with_change(
            history,
            hide_input_images=True,
            base64_image_max_length=int(config.base64_image_max_length or 0),
        )
        response_tree["automatic_function_calling_history"] = redacted
        return changed
    return False


def _as_input_attributes(
    value_and_type: Optional[_ValueAndType],
) -> Iterator[tuple[str, AttributeValue]]:
    if not value_and_type:
        return
    yield SpanAttributes.INPUT_VALUE, value_and_type.value
    # It's assumed to be TEXT by default, so we can skip to save one attribute.
    if value_and_type.type is not OpenInferenceMimeTypeValues.TEXT:
        yield SpanAttributes.INPUT_MIME_TYPE, value_and_type.type.value


def _as_output_attributes(
    value_and_type: Optional[_ValueAndType],
) -> Iterator[tuple[str, AttributeValue]]:
    if not value_and_type:
        return
    yield SpanAttributes.OUTPUT_VALUE, value_and_type.value
    # It's assumed to be TEXT by default, so we can skip to save one attribute.
    if value_and_type.type is not OpenInferenceMimeTypeValues.TEXT:
        yield SpanAttributes.OUTPUT_MIME_TYPE, value_and_type.type.value


def _finish_tracing(
    with_span: _WithSpan,
    attributes: Iterable[tuple[str, AttributeValue]],
    status: Optional[trace_api.Status] = None,
) -> None:
    try:
        attributes_dict = dict(attributes)
    except Exception:
        logger.warning("Failed to get attributes")
    try:
        with_span.finish_tracing(
            status=status,
            attributes=attributes_dict,
        )
    except Exception:
        logger.exception("Failed to finish tracing")


def get_attribute(obj: Any, attr_name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(attr_name, default)
    return getattr(obj, attr_name, default)


def _get_attributes_from_content_text(
    text: str, index: int, only_text: bool
) -> Iterator[Tuple[str, AttributeValue]]:
    if only_text:
        yield MessageAttributes.MESSAGE_CONTENT, text
    else:
        yield (
            f"{MessageAttributes.MESSAGE_CONTENTS}.{index}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}",
            text,
        )
        yield (
            f"{MessageAttributes.MESSAGE_CONTENTS}.{index}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}",
            "text",
        )


def _get_attributes_from_file_data(
    file_data: Any, content_index: int
) -> Iterator[Tuple[str, AttributeValue]]:
    mime_type = get_attribute(file_data, "mime_type")
    if mime_type and "image" in mime_type:
        if file_uri := get_attribute(file_data, "file_uri"):
            prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.{content_index}."
            yield (
                f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}",
                file_uri,
            )
            yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", "image"


def _get_attributes_from_inline_data(
    inline_data: Any, content_index: int
) -> Iterator[Tuple[str, AttributeValue]]:
    mime_type = get_attribute(inline_data, "mime_type")
    if (
        isinstance(mime_type, str)
        and "image" in (mime_type := mime_type.lower())
        and (data := get_attribute(inline_data, "data")) is not None
    ):
        prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.{content_index}."
        image_url = f"data:{mime_type};base64,{base64.b64encode(data).decode()}"
        yield (
            f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}",
            image_url,
        )
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", "image"


def _stop_on_exception_for_dict(
    wrapped: Callable[..., Any],
) -> Callable[..., Any]:
    @wraps(wrapped)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return wrapped(*args, **kwargs)
        except Exception as e:
            logger.debug(str(e))
            return {}

    return wrapper


def _stop_on_exception_for_iter(
    wrapped: Callable[..., Any],
) -> Callable[..., Any]:
    @wraps(wrapped)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        generator = wrapped(*args, **kwargs)

        def guarded() -> Any:
            try:
                yield from generator
            except Exception as e:
                logger.debug(str(e))
                return

        return guarded()

    return wrapper
