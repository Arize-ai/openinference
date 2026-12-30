"""Attribute extractor module for extracting attributes from Bedrock trace data."""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence, Union

from openinference.instrumentation import (
    Image,
    ImageMessageContent,
    Message,
    MessageContent,
    PromptDetails,
    ReasoningMessageContent,
    TextMessageContent,
    TokenCount,
    Tool,
    ToolCall,
    ToolCallFunction,
    get_input_attributes,
    get_llm_attributes,
    get_llm_token_count_attributes,
    get_output_attributes,
    get_span_kind_attributes,
    safe_json_dumps,
)
from openinference.semconv.trace import (
    OpenInferenceLLMProviderValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime.type_defs import (
        ContentBlockOutputTypeDef,
        ConverseRequestTypeDef,
        ConverseResponseTypeDef,
        ConverseStreamRequestTypeDef,
        ImageBlockOutputTypeDef,
        MessageOutputTypeDef,
        MessageUnionTypeDef,
        ReasoningContentBlockOutputTypeDef,
        ToolResultBlockOutputTypeDef,
        ToolResultContentBlockOutputTypeDef,
        ToolUseBlockOutputTypeDef,
    )

logger = logging.getLogger(__name__)


def get_message_objects(message_list: Sequence[MessageUnionTypeDef]) -> List[Message]:
    """
    Convert a list of message dictionaries into a list of Message objects with extracted content,
    tool calls, and tool results.

    Args:
        message_list: List of message dicts (request or response) conforming to
            ``MessageUnionTypeDef``.

    Returns:
        List[Message]: List of processed Message objects with structured content and tool call
        information.
    """
    messages: List[Message] = []
    for message in message_list or []:
        role = message["role"]
        contents: list[Any] = []  # Accept both TextMessageContent and ImageMessageContent
        tool_calls: list[ToolCall] = []
        tool_result_messages: list[Message] = []
        saw_tool_result = False
        message_obj = Message(role=role)
        for message_content in message["content"]:
            _content: ContentBlockOutputTypeDef = message_content  # type: ignore[assignment]
            if "text" in _content:
                contents.append(TextMessageContent(text=_content["text"], type="text"))
            if "citationsContent" in _content:
                # With citations enabled, the generated text is nested in this block.
                for generated_content in _content["citationsContent"].get("content") or ():
                    if "text" in generated_content:
                        contents.append(
                            TextMessageContent(text=generated_content["text"], type="text")
                        )
            if "image" in _content:
                _image: ImageBlockOutputTypeDef = _content["image"]
                image_source = _image["source"]
                if "bytes" in image_source:
                    base64_img = base64.b64encode(image_source["bytes"]).decode("utf-8")
                    image_url = f"data:image/{_image['format']};base64,{base64_img}"
                    contents.append(ImageMessageContent(type="image", image=Image(url=image_url)))
            if "reasoningContent" in _content:
                _reasoning: ReasoningContentBlockOutputTypeDef = _content["reasoningContent"]
                if "reasoningText" in _reasoning:
                    _reasoning_text = _reasoning["reasoningText"]
                    reasoning_content = ReasoningMessageContent(
                        type="reasoning", text=_reasoning_text["text"]
                    )
                    if "signature" in _reasoning_text:
                        reasoning_content["signature"] = _reasoning_text["signature"]
                    contents.append(reasoning_content)
                elif "redactedContent" in _reasoning:
                    redacted_data = base64.b64encode(_reasoning["redactedContent"]).decode("utf-8")
                    contents.append(ReasoningMessageContent(type="reasoning", data=redacted_data))
            if "toolUse" in _content:
                _tool_use: ToolUseBlockOutputTypeDef = _content["toolUse"]
                tool_calls.append(
                    ToolCall(
                        id=_tool_use["toolUseId"],
                        function=ToolCallFunction(
                            name=_tool_use["name"], arguments=_tool_use["input"]
                        ),
                    )
                )
            if "toolResult" in _content:
                _tool_result: ToolResultBlockOutputTypeDef = _content["toolResult"]
                # A single API message can carry several toolResult blocks (parallel tool
                # calls) and each block can carry several content blocks, while `Message`
                # has one `tool_call_id` and one `content`. Writing them into `message_obj`
                # kept only the last id and the last output, so the other tool results
                # could no longer be linked or read.
                tool_result_blocks: list[str] = []
                for tool_result_content in _tool_result["content"]:
                    _tr_content: ToolResultContentBlockOutputTypeDef = tool_result_content
                    if "text" in _tr_content:
                        tool_result_blocks.append(_tr_content["text"])
                    if "json" in _tr_content:
                        tool_result_blocks.append(safe_json_dumps(_tr_content["json"]))
                    if "image" in _tr_content:
                        pass  # TODO: handle image tool result
                    if "video" in _tr_content:
                        pass  # TODO: handle video tool result
                    if "document" in _tr_content:
                        pass  # TODO: handle document tool result
                tool_result_message = Message(role="tool")
                tool_result_message["tool_call_id"] = _tool_result["toolUseId"]
                if tool_result_blocks:
                    tool_result_message["content"] = "\n\n".join(tool_result_blocks)
                tool_result_messages.append(tool_result_message)
                saw_tool_result = True
        if contents:
            message_obj["contents"] = contents
        if tool_calls:
            message_obj["tool_calls"] = tool_calls
        # A message whose only content was tool results is fully represented by those
        # messages; anything else keeps the message it always produced.
        if contents or tool_calls or not saw_tool_result:
            messages.append(message_obj)
        messages.extend(tool_result_messages)
    return messages


def get_input_messages(
    request_data: Union[ConverseRequestTypeDef, ConverseStreamRequestTypeDef],
) -> List[Message]:
    """
    Extracts and constructs input message objects from the request data, including system prompts
     and user messages.

    Args:
        request_data: The typed Bedrock converse (or converse_stream) request dict.

    Returns:
        List[Message]: List of Message objects representing the input messages.
    """
    messages: List[Message] = []
    if "system" in request_data:
        contents: list[MessageContent] = []
        for system_prompt in request_data["system"]:
            if "text" in system_prompt:
                contents.append(TextMessageContent(text=system_prompt["text"], type="text"))
        if contents:
            messages.append(Message(role="system", contents=contents))
    if "messages" in request_data:
        messages.extend(get_message_objects(list(request_data["messages"])))
    return messages


def get_attributes_from_request_data(
    request_data: Union[ConverseRequestTypeDef, ConverseStreamRequestTypeDef],
) -> dict[str, Any]:
    """
    Extract attributes from model invocation input.

    This method processes the model invocation input to extract relevant attributes
    such as the model name, invocation parameters, and input messages. It combines
    these attributes with LLM-specific attributes and span kind attributes.

    Args:
        request_data: The typed Bedrock converse (or converse_stream) request dict.

    Returns:
        dict[str, Any]: A dictionary of extracted attributes.
    """
    llm_attributes: dict[str, Any] = {"model_name": request_data["modelId"]}

    invocation_parameters: dict[str, Any] = {}
    if "inferenceConfig" in request_data:
        inference_config = request_data["inferenceConfig"]
        if isinstance(inference_config, Mapping):
            invocation_parameters.update(inference_config)
    # This field is a free-form JSON document, so it is not always an object.
    # botocore leaves None out of the request, so there is nothing to record for it.
    additional_fields: Any = request_data.get("additionalModelRequestFields")
    if isinstance(additional_fields, Mapping):
        invocation_parameters.update(additional_fields)
    elif additional_fields is not None:
        invocation_parameters["additionalModelRequestFields"] = additional_fields
    if "inferenceConfig" in request_data or additional_fields is not None:
        llm_attributes["invocation_parameters"] = invocation_parameters

    if "toolConfig" in request_data:
        tool_config = request_data["toolConfig"]
        # Record each tool element verbatim, matching how the OpenAI and Anthropic
        # instrumentors store the whole provider-native tool definition. Keeping the
        # Converse tagged-union envelope (toolSpec/systemTool/cachePoint) preserves
        # non-toolSpec members and keeps the schema replayable against the API.
        llm_attributes["tools"] = [Tool(json_schema=dict(tool)) for tool in tool_config["tools"]]

    llm_attributes["input_messages"] = get_input_messages(request_data)

    return {
        **get_llm_attributes(**llm_attributes, provider=OpenInferenceLLMProviderValues.AWS),
        **get_span_kind_attributes(OpenInferenceSpanKindValues.LLM),
        **get_input_attributes(
            list(request_data["messages"]) if "messages" in request_data else []
        ),
    }


def get_token_counts(output_params: ConverseResponseTypeDef) -> TokenCount | None:
    """
    Get token counts from output parameters.

    Args:
        output_params: The typed Bedrock converse response dict.

    Returns:
        TokenCount | None: A TokenCount object if token counts are found, None otherwise.
    """
    # usage is required in ConverseResponseTypeDef but may be absent from
    # stream-constructed responses when no metadata event was received.
    if "usage" not in output_params:
        return None
    usage = output_params["usage"]
    cache_read = usage.get("cacheReadInputTokens")
    cache_write = usage.get("cacheWriteInputTokens")
    # inputTokens excludes cache reads and writes, while totalTokens includes them. Fold the
    # cache tokens into the prompt count so that prompt + completion matches the total.
    token_count = TokenCount(
        prompt=usage["inputTokens"] + (cache_read or 0) + (cache_write or 0),
        completion=usage["outputTokens"],
        total=usage["totalTokens"],
    )
    prompt_details: PromptDetails = {}
    if cache_read is not None:
        prompt_details["cache_read"] = cache_read
    if cache_write is not None:
        prompt_details["cache_write"] = cache_write
    if prompt_details:
        token_count["prompt_details"] = prompt_details
    return token_count


def get_attributes_from_response_data(
    request_data: Union[ConverseRequestTypeDef, ConverseStreamRequestTypeDef],
    response_data: ConverseResponseTypeDef,
) -> dict[str, Any]:
    """
    Extracts and compiles LLM request and response attributes into a single dictionary.

    Args:
        request_data: The typed Bedrock converse (or converse_stream) request dict.
        response_data: The typed Bedrock converse response dict.

    Returns:
        dict[str, Any]: A dictionary containing merged LLM attributes, token counts, and output
        message attributes.
    """
    llm_attributes: Dict[str, Any] = {}
    finish_reason_attributes: Dict[str, Any] = {}
    # stopReason is required in ConverseResponseTypeDef but may be absent from
    # stream-constructed responses when no messageStop event was received.
    if "stopReason" in response_data:
        finish_reason_attributes[SpanAttributes.LLM_FINISH_REASON] = response_data["stopReason"]

    # output is required in ConverseResponseTypeDef and always set by _construct_final_message.
    output = response_data["output"]
    message: MessageOutputTypeDef | None = output["message"] if "message" in output else None
    if message:
        llm_attributes["output_messages"] = get_message_objects([message])

    return {
        **get_llm_attributes(**llm_attributes),
        **get_llm_token_count_attributes(get_token_counts(response_data)),
        **get_output_attributes(message),
        **finish_reason_attributes,
    }
