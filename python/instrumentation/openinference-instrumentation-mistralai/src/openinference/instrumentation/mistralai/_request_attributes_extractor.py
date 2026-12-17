import logging
from enum import Enum
from types import ModuleType
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
)

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import REDACTED_VALUE, safe_json_dumps
from openinference.instrumentation.config import is_base64_url
from openinference.instrumentation.mistralai._utils import _is_tool_call_id
from openinference.semconv.trace import (
    DocumentAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

__all__ = ("_RequestAttributesExtractor",)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_IMAGE_URL = f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"


class _RequestAttributesExtractor:
    __slots__ = (
        "_mistralai",
        "_chat_completion_type",
        "_completion_type",
        "_create_embedding_response_type",
    )

    def __init__(self, mistralai: ModuleType) -> None:
        self._mistralai = mistralai

    def get_attributes_from_request(
        self,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if not isinstance(request_parameters, Mapping):
            return
        yield from _get_attributes_from_chat_completion_create_param(request_parameters)


def _get_attributes_from_chat_completion_create_param(
    params: Mapping[str, Any],
) -> Iterator[Tuple[str, AttributeValue]]:
    if not isinstance(params, Mapping):
        return
    invocation_params = dict(params)
    invocation_params.pop("messages", None)
    invocation_params.pop("functions", None)
    tools = invocation_params.pop("tools", None)
    yield SpanAttributes.LLM_INVOCATION_PARAMETERS, safe_json_dumps(invocation_params)
    if isinstance(tools, list):
        for index, tool in enumerate(tools):
            yield (
                f"{SpanAttributes.LLM_TOOLS}.{index}.{ToolAttributes.TOOL_JSON_SCHEMA}",
                safe_json_dumps(tool),
            )
    if (input_messages := params.get("messages")) and isinstance(input_messages, Iterable):
        # Use reversed() to get the last message first. This is because OTEL has a default limit of
        # 128 attributes per span, and flattening increases the number of attributes very quickly.
        for index, input_message in reversed(list(enumerate(input_messages))):
            for key, value in _get_attributes_from_message_param(input_message):
                yield f"{SpanAttributes.LLM_INPUT_MESSAGES}.{index}.{key}", value


def _get_attributes_from_message_param(
    message: Mapping[str, Any],
) -> Iterator[Tuple[str, AttributeValue]]:
    if not hasattr(message, "get"):
        return
    if role := message.get("role"):
        yield (
            MessageAttributes.MESSAGE_ROLE,
            role.value if isinstance(role, Enum) else role,
        )
    if content := message.get("content"):
        if isinstance(content, str):
            yield MessageAttributes.MESSAGE_CONTENT, content
        elif isinstance(content, List):
            # Record each part under message.contents so that TraceConfig can mask images.
            for index, item in enumerate(_flatten_content_parts(content)):
                for key, value in item:
                    yield f"{MessageAttributes.MESSAGE_CONTENTS}.{index}.{key}", value
    if name := message.get("name"):
        yield MessageAttributes.MESSAGE_NAME, name
    if (tool_call_id := message.get("tool_call_id")) and isinstance(tool_call_id, str):
        yield MessageAttributes.MESSAGE_TOOL_CALL_ID, tool_call_id
    if (function_call := message.get("function_call")) and hasattr(function_call, "get"):
        if function_name := function_call.get("name"):
            yield MessageAttributes.MESSAGE_FUNCTION_CALL_NAME, function_name
        if function_arguments := function_call.get("arguments"):
            yield (
                MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON,
                function_arguments,
            )
    if (tool_calls := message.get("tool_calls"),) and isinstance(tool_calls, Iterable):
        for index, tool_call in enumerate(tool_calls):
            if not hasattr(tool_call, "get"):
                continue
            if _is_tool_call_id(tool_call_id := tool_call.get("id")):
                yield (
                    f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                    f"{ToolCallAttributes.TOOL_CALL_ID}",
                    tool_call_id,
                )
            if (function := tool_call.get("function")) and hasattr(function, "get"):
                if name := function.get("name"):
                    yield (
                        f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                        f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}",
                        name,
                    )
                if arguments := function.get("arguments"):
                    yield (
                        f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                        f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                        arguments,
                    )


def _flatten_content_parts(
    parts: Iterable[Any],
) -> Iterator[List[Tuple[str, AttributeValue]]]:
    # Chunk types with no content item in the spec (file, reference, input_audio without a
    # format, ...) are left out here; input.value still records them.
    for part in parts:
        if not hasattr(part, "get"):
            continue
        type_ = part.get("type")
        if type_ == "text":
            if (text := part.get("text")) and isinstance(text, str):
                yield [
                    (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "text"),
                    (MessageContentAttributes.MESSAGE_CONTENT_TEXT, text),
                ]
        elif type_ == "image_url":
            if url := _get_image_url(part.get("image_url")):
                yield [
                    (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "image"),
                    (_IMAGE_URL, url),
                ]
        elif type_ == "document_url":
            if (url := part.get("document_url")) and isinstance(url, str):
                prefix = MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT
                item: List[Tuple[str, AttributeValue]] = [
                    (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "document"),
                    (f"{prefix}.{DocumentAttributes.DOCUMENT_URL}", url),
                ]
                if (name := part.get("document_name")) and isinstance(name, str):
                    item.append((f"{prefix}.{DocumentAttributes.DOCUMENT_NAME}", name))
                yield item
        elif type_ == "thinking":
            thoughts = part.get("thinking")
            for thought in thoughts if isinstance(thoughts, list) else ():
                if (
                    hasattr(thought, "get")
                    and thought.get("type") == "text"
                    and (text := thought.get("text"))
                    and isinstance(text, str)
                ):
                    yield [
                        (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "reasoning"),
                        (MessageContentAttributes.MESSAGE_CONTENT_TEXT, text),
                    ]


def _get_image_url(image_url: Any) -> Optional[str]:
    # The SDK accepts image_url as a string or as an object with a url field.
    if isinstance(image_url, str):
        return image_url or None
    if hasattr(image_url, "get") and isinstance(url := image_url.get("url"), str):
        return url or None
    return None


def _redact_images_from_request_parameters(
    request_parameters: Dict[str, Any],
    hide_input_images: bool,
    base64_image_max_length: int,
) -> Dict[str, Any]:
    """
    Returns a copy of the request parameters with image URLs in message content replaced by
    REDACTED_VALUE, when hide_input_images is set or a base64 image exceeds the maximum length.
    """
    messages = request_parameters.get("messages")
    if not isinstance(messages, list) or (not hide_input_images and base64_image_max_length <= 0):
        return request_parameters
    redacted_messages = []
    for message in messages:
        if isinstance(message, dict) and isinstance(content := message.get("content"), list):
            message = {
                **message,
                "content": [
                    _redact_image_part(part, hide_input_images, base64_image_max_length)
                    for part in content
                ],
            }
        redacted_messages.append(message)
    return {**request_parameters, "messages": redacted_messages}


def _redact_image_part(
    part: Any,
    hide_input_images: bool,
    base64_image_max_length: int,
) -> Any:
    if not isinstance(part, dict) or "image_url" not in part:
        return part
    url = _get_image_url(image_url := part.get("image_url"))
    if url is None:
        return part
    if not hide_input_images and not (is_base64_url(url) and len(url) > base64_image_max_length):
        return part
    if isinstance(image_url, dict):
        return {**part, "image_url": {**image_url, "url": REDACTED_VALUE}}
    return {**part, "image_url": REDACTED_VALUE}
