import base64
import logging
from typing import Any, Iterable, Iterator, Tuple

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import get_output_attributes
from openinference.instrumentation.ollama._utils import (
    _as_arguments_json,
    _get_attributes_from_message_text,
)
from openinference.semconv.trace import MessageAttributes, SpanAttributes, ToolCallAttributes

__all__ = ("_ResponseAttributesExtractor",)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _ResponseAttributesExtractor:
    def get_attributes(self, response: Any) -> Iterator[Tuple[str, AttributeValue]]:
        # ``ChatResponse`` is a pydantic model; serialize the whole thing as the
        # output value, matching the JSON output of the other instrumentors.
        value = _output_value(response)
        if value is _UNSERIALIZABLE:
            return
        yield from get_output_attributes(value).items()

    def get_extra_attributes(
        self,
        response: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        yield from self._get_attributes_from_chat_response(response=response)

    def _get_attributes_from_chat_response(
        self,
        response: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if model := getattr(response, "model", None):
            yield SpanAttributes.LLM_MODEL_NAME, model
        yield from self._get_attributes_from_token_counts(response)
        # Ollama returns a single message rather than a list of choices.
        if message := getattr(response, "message", None):
            for key, value in self._get_attributes_from_response_message(message):
                yield f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{key}", value
        if (done_reason := getattr(response, "done_reason", None)) is not None:
            yield SpanAttributes.LLM_FINISH_REASON, done_reason

    def _get_attributes_from_response_message(
        self,
        message: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if role := getattr(message, "role", None):
            yield MessageAttributes.MESSAGE_ROLE, role
        yield from _get_attributes_from_message_text(
            getattr(message, "content", None), getattr(message, "thinking", None)
        )
        if (tool_calls := getattr(message, "tool_calls", None)) and isinstance(
            tool_calls, Iterable
        ):
            for index, tool_call in enumerate(tool_calls):
                if function := getattr(tool_call, "function", None):
                    if name := getattr(function, "name", None):
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}",
                            name,
                        )
                    if (arguments := getattr(function, "arguments", None)) is not None:
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                            _as_arguments_json(arguments),
                        )

    def _get_attributes_from_token_counts(
        self,
        response: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        prompt_tokens = getattr(response, "prompt_eval_count", None)
        completion_tokens = getattr(response, "eval_count", None)
        if prompt_tokens is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT, prompt_tokens
        if completion_tokens is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, completion_tokens
        if prompt_tokens is not None and completion_tokens is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_TOTAL, prompt_tokens + completion_tokens


# Returned by _output_value when the response cannot be dumped, so no output.value
# is recorded instead of the string "None".
_UNSERIALIZABLE = object()


def _output_value(response: Any) -> Any:
    """Return what to record as ``output.value`` for ``response``.

    ``ollama.Image`` serializes a string that names an existing file by reading
    that file and base64-encoding it. Dumping a ``ChatResponse`` whose message
    carries ``images`` from the server would therefore copy local files into the
    span. Dump the response without the images and add them back as raw values,
    so the file system is never touched.
    """
    message = getattr(response, "message", None)
    images = getattr(message, "images", None)
    if not images or not hasattr(response, "model_dump"):
        return response
    try:
        value = response.model_dump(mode="json", exclude={"message": {"images"}})
    except Exception:
        logger.exception("Failed to serialize response of type %s", type(response))
        return _UNSERIALIZABLE
    if isinstance(value.get("message"), dict):
        value["message"]["images"] = [_raw_image_value(image) for image in images]
    return value


def _raw_image_value(image: Any) -> Any:
    raw = getattr(image, "value", image)
    if isinstance(raw, bytes):
        return base64.b64encode(raw).decode()
    if isinstance(raw, str):
        return raw
    # A ``Path`` (or anything else) would be read from disk; record only its name.
    return str(raw)
