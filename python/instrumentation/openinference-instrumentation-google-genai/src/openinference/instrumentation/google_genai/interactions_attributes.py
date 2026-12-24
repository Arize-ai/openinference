import logging
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Optional, Sequence, cast

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import (
    REDACTED_VALUE,
    Image,
    ImageMessageContent,
    Message,
    MessageContent,
    PromptDetails,
    TextMessageContent,
    TokenCount,
    Tool,
    ToolCall,
    ToolCallFunction,
    TraceConfig,
    get_input_attributes,
    get_llm_attributes,
    get_llm_model_name_attributes,
    get_llm_output_message_attributes,
    get_llm_token_count_attributes,
    get_metadata_attributes,
    get_output_attributes,
    get_span_kind_attributes,
    safe_json_dumps,
)
from openinference.instrumentation.google_genai._image_utils import (
    _is_image_mime_type,
    _redact_images_with_change,
    redact_images_from_output_value,
    redact_images_from_request_parameters,
)
from openinference.instrumentation.google_genai._utils import (
    _stop_on_exception_for_dict,
    _stop_on_exception_for_iter,
    get_attribute,
)
from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    SpanAttributes,
    ToolCallAttributes,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _get_message_from_contents(role: str, contents: Any) -> Optional[Message]:
    message_contents: list[MessageContent] = []
    tool_calls: list[ToolCall] = []
    for content in contents or []:
        _append_content(content, message_contents, tool_calls)
    if not message_contents and not tool_calls:
        return None
    message = Message(role=role)
    if message_contents:
        message["contents"] = message_contents
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _append_content(
    content: Any,
    message_contents: list[MessageContent],
    tool_calls: list[ToolCall],
) -> None:
    content_type = get_attribute(content, "type")
    if content_type == "model_output":
        for item in get_attribute(content, "content") or []:
            _append_content(item, message_contents, tool_calls)
    elif content_type == "text":
        message_contents.append(
            TextMessageContent(type="text", text=get_attribute(content, "text", "") or "")
        )
    elif content_type == "function_call":
        name = get_attribute(content, "name")
        arguments = get_attribute(content, "arguments")
        tool_call = ToolCall(function=ToolCallFunction(name=name, arguments=arguments))
        if call_id := get_attribute(content, "id"):
            tool_call["id"] = call_id
        if sig := get_attribute(content, "signature"):
            tool_call["reasoning_signature"] = sig
        tool_calls.append(tool_call)
    elif content_type == "thought":
        signature = get_attribute(content, "signature")
        text: Optional[str] = None
        if summary := get_attribute(content, "summary"):
            if isinstance(summary, list):
                parts = [
                    get_attribute(item, "text")
                    for item in summary
                    if get_attribute(item, "type") == "text"
                ]
                joined = "".join(p for p in parts if p)
                if joined:
                    text = joined
        if text is None:
            text = get_attribute(content, "text")
        if text or signature:
            rc: dict[str, Any] = {"type": "reasoning"}
            if text:
                rc["text"] = text
            if signature:
                rc["signature"] = signature
            message_contents.append(cast(MessageContent, rc))
    elif content_type == "image":
        if uri := get_attribute(content, "uri"):
            message_contents.append(ImageMessageContent(type="image", image=Image(url=uri)))
        elif data := get_attribute(content, "data"):
            mime_type = get_attribute(content, "mime_type")
            mime_type = mime_type.lower() if _is_image_mime_type(mime_type) else "image/png"
            url = f"data:{mime_type};base64,{data}"
            message_contents.append(ImageMessageContent(type="image", image=Image(url=url)))


def _get_reasoning_signature_attributes(
    messages: list[Message],
) -> dict[str, AttributeValue]:
    attrs: dict[str, AttributeValue] = {}
    base = SpanAttributes.LLM_OUTPUT_MESSAGES
    for msg_idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        for content_idx, content in enumerate(message.get("contents") or []):
            if not isinstance(content, dict):
                continue
            content_any: Any = content
            if content_any.get("type") == "reasoning" and isinstance(
                sig := content_any.get("signature"), str
            ):
                attrs[
                    f"{base}.{msg_idx}.{MessageAttributes.MESSAGE_CONTENTS}"
                    f".{content_idx}.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}"
                ] = sig

        for tc_idx, tool_call in enumerate(message.get("tool_calls") or []):
            if not isinstance(tool_call, dict):
                continue
            tc_any: Any = tool_call
            if isinstance(sig := tc_any.get("reasoning_signature"), str):
                attrs[
                    f"{base}.{msg_idx}.{MessageAttributes.MESSAGE_TOOL_CALLS}"
                    f".{tc_idx}.{ToolCallAttributes.TOOL_CALL_REASONING_SIGNATURE}"
                ] = sig
    return attrs


def get_output_messages(steps: Any) -> list[Message]:
    messages: list[Message] = []
    contents: list[MessageContent] = []
    tool_calls: list[ToolCall] = []
    for step in steps or []:
        step_type = get_attribute(step, "type")
        if step_type == "function_result":
            messages.append(
                Message(
                    role="tool",
                    content=get_attribute(step, "result", "") or "",
                    tool_call_id=get_attribute(step, "call_id", "") or "",
                )
            )
        else:
            _append_content(step, contents, tool_calls)
    if contents or tool_calls or not messages:
        messages.append(Message(role="model", contents=contents, tool_calls=tool_calls))
    return messages


def get_message_objects(inputs: Any, config: TraceConfig | None = None) -> list[Message]:
    messages: list[Message] = []
    if isinstance(inputs, str):
        # if the input is a simple string, treat it as a user message
        messages.append(Message(role="user", content=inputs))
    if isinstance(inputs, list):
        contents: list[MessageContent] = []
        for message in inputs:
            if isinstance(message, dict) or hasattr(message, "type"):
                message_type = get_attribute(message, "type")
                if message_type == "function_result":
                    result = get_attribute(message, "result", "") or ""
                    if config is not None and not isinstance(result, str):
                        result = redact_images_from_request_parameters(
                            {"result": result},
                            hide_input_images=bool(config.hide_input_images),
                            base64_image_max_length=int(config.base64_image_max_length or 0),
                        )["result"]
                    messages.append(
                        Message(
                            role="tool",
                            content=result,
                            tool_call_id=get_attribute(message, "call_id") or "",
                        )
                    )
                elif message_type == "user_input":
                    if step_message := _get_message_from_contents(
                        "user", get_attribute(message, "content")
                    ):
                        messages.append(step_message)
                elif message_type == "model_output":
                    if step_message := _get_message_from_contents(
                        "model", get_attribute(message, "content")
                    ):
                        messages.append(step_message)
                elif message_type == "function_call":
                    messages.extend(get_output_messages([message]))
                elif message_type == "text":
                    contents.append(
                        TextMessageContent(text=get_attribute(message, "text") or "", type="text")
                    )
                elif message_type == "image":
                    _append_content(message, contents, [])
                elif isinstance(get_attribute(message, "content"), str):
                    messages.append(
                        Message(
                            role=get_attribute(message, "role", "user"),
                            content=get_attribute(message, "content", ""),
                        )
                    )
                elif isinstance(get_attribute(message, "content"), Sequence):
                    role = get_attribute(message, "role", "model")
                    if step_message := _get_message_from_contents(
                        role, get_attribute(message, "content")
                    ):
                        messages.append(step_message)
        if contents:
            messages.append(Message(role="user", contents=contents))
    return messages


def get_tools(request_params: Mapping[str, Any]) -> list[Tool]:
    tools = request_params.get("tools") or []
    return [Tool(json_schema=tool) for tool in tools]


def _as_int(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _sum_token_values(items: Any) -> int:
    total = 0
    for item in items or []:
        total += _as_int(get_attribute(item, "tokens") or get_attribute(item, "token_count"))
    return total


def get_token_object_from_response(response: Any) -> TokenCount:
    token_count = TokenCount()
    if usage := get_attribute(response, "usage"):
        cached_tokens = _as_int(get_attribute(usage, "total_cached_tokens"))
        # `total_input_tokens` already includes the cached tokens.
        prompt = max(
            _as_int(get_attribute(usage, "total_input_tokens")),
            _sum_token_values(get_attribute(usage, "input_tokens_by_modality")),
        )
        completion = (
            _as_int(get_attribute(usage, "total_thought_tokens"))
            + _as_int(get_attribute(usage, "total_output_tokens"))
            + _as_int(get_attribute(usage, "total_tool_use_tokens"))
        )
        total = _as_int(get_attribute(usage, "total_tokens"))
        if total > prompt + completion and (prompt or completion):
            prompt = total - completion
        else:
            total = max(total, prompt + completion)
        token_count = TokenCount(
            total=total,
            prompt=prompt,
            completion=completion,
        )
        if cached_tokens:
            token_count["prompt_details"] = PromptDetails(cache_read=cached_tokens)
    return token_count


def is_agent_call(request_parameters: Mapping[str, Any]) -> bool:
    return isinstance(request_parameters.get("agent"), str) and not isinstance(
        request_parameters.get("model"), str
    )


def is_agent_response(response: Any) -> bool:
    return isinstance(get_attribute(response, "agent"), str) and not isinstance(
        get_attribute(response, "model"), str
    )


def get_attributes_from_request_object(
    request_parameters: Mapping[str, Any],
    config: TraceConfig | None,
) -> dict[str, AttributeValue]:
    # redact input.value based on config, preferring REDACTED_VALUE in case of an error
    params = dict(request_parameters)
    redaction_failed = False
    if config is not None:
        try:
            params = redact_images_from_request_parameters(
                params,
                hide_input_images=bool(config.hide_input_images),
                base64_image_max_length=int(config.base64_image_max_length or 0),
            )
        except Exception as e:
            logger.exception("Could not redact images from request input: %s", e)
            redaction_failed = True
    input_attrs = (
        get_input_attributes(REDACTED_VALUE)
        if redaction_failed
        else get_input_attributes(params.get("input"))
    )
    if is_agent_call(request_parameters):
        return {
            **get_span_kind_attributes("agent"),
            **input_attrs,
        }
    input_messages = []
    if system_instruction := request_parameters.get("system_instruction"):
        input_messages.append(Message(role="system", content=system_instruction))
    input_messages.extend(get_message_objects(request_parameters.get("input"), config))
    invocation_parameters = dict(request_parameters.get("generation_config") or {})
    if response_format := request_parameters.get("response_format"):
        invocation_parameters["response_format"] = response_format
    metadata = {}
    if previous_interaction_id := request_parameters.get("previous_interaction_id"):
        metadata["previous_interaction_id"] = previous_interaction_id
    return {
        **get_llm_attributes(
            provider=OpenInferenceLLMProviderValues.GOOGLE.value,
            input_messages=input_messages,
            tools=get_tools(request_parameters),
            invocation_parameters=invocation_parameters,
        ),
        **get_metadata_attributes(metadata=metadata),
        **get_span_kind_attributes("llm"),
        **input_attrs,
    }


def get_attributes_from_get_request_object(
    request_parameters: Mapping[str, Any],
) -> dict[str, AttributeValue]:
    metadata = {}
    if interaction_id := request_parameters.get("id"):
        metadata["interaction_id"] = interaction_id
    return get_metadata_attributes(metadata=metadata)


@_stop_on_exception_for_iter
def get_attributes_from_request(
    request_parameters: Mapping[str, Any],
    config: TraceConfig | None,
) -> Iterable[tuple[str, AttributeValue]]:
    attributes = get_attributes_from_request_object(request_parameters, config)
    for key, value in attributes.items():
        yield key, value


@_stop_on_exception_for_iter
def get_attributes_from_get_request(
    request_parameters: Mapping[str, Any],
) -> Iterable[tuple[str, AttributeValue]]:
    attributes = get_attributes_from_get_request_object(request_parameters)
    for key, value in attributes.items():
        yield key, value


# Steps and Interaction fields that echo the request's input back in a response.
_INPUT_STEP_TYPES = ("user_input", "function_result")
_INPUT_INTERACTION_FIELDS = ("input", "system_instruction", "tools")


def _to_tree(value: Any) -> Any:
    # The stream accumulator puts SimpleNamespace objects inside the SDK's models.
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        value = model_dump(mode="python", warnings=False)
    if isinstance(value, SimpleNamespace):
        value = vars(value)
    if isinstance(value, Mapping):
        return {key: _to_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_tree(item) for item in value]
    return value


def _without_input_steps(steps: Iterable[Any]) -> list[Any]:
    return [step for step in steps if get_attribute(step, "type") not in _INPUT_STEP_TYPES]


def _redact_input_images(value: Any, config: TraceConfig) -> tuple[Any, bool]:
    return _redact_images_with_change(
        _to_tree(value),
        hide_input_images=bool(config.hide_input_images),
        base64_image_max_length=int(config.base64_image_max_length or 0),
    )


def _redact_input_step_images(steps: Iterable[Any], config: TraceConfig) -> tuple[list[Any], bool]:
    redacted_steps = []
    any_changed = False
    for step in steps:
        if get_attribute(step, "type") in _INPUT_STEP_TYPES:
            redacted, changed = _redact_input_images(step, config)
            if changed:
                step = redacted
                any_changed = True
        redacted_steps.append(step)
    return redacted_steps, any_changed


def _redact_interaction_input_images(response: Any, config: TraceConfig) -> Any:
    tree = _to_tree(response)
    if not isinstance(tree, Mapping):
        return response
    redacted, changed = _redact_input_images(
        {key: value for key, value in tree.items() if key in _INPUT_INTERACTION_FIELDS}, config
    )
    redacted = {**tree, **redacted}
    if isinstance(steps := tree.get("steps"), list):
        redacted["steps"], steps_changed = _redact_input_step_images(steps, config)
        changed = changed or steps_changed
    return redacted if changed else response


def _hide_interaction_input(response: Any) -> Any:
    tree = _to_tree(response)
    if not isinstance(tree, Mapping):
        return REDACTED_VALUE
    hidden = {
        key: REDACTED_VALUE if key in _INPUT_INTERACTION_FIELDS and value is not None else value
        for key, value in tree.items()
    }
    if isinstance(steps := hidden.get("steps"), list):
        hidden["steps"] = _without_input_steps(steps)
    return hidden


def _get_output_value(value: Any, config: TraceConfig | None) -> str:
    if config is None:
        return safe_json_dumps(value)
    try:
        redacted, changed = redact_images_from_output_value(
            _to_tree(value),
            base64_image_max_length=int(config.base64_image_max_length or 0),
        )
    except Exception:
        # Fail closed: never export an unredacted image after a redaction error.
        logger.exception("Failed to redact images from output value")
        return REDACTED_VALUE
    return safe_json_dumps(redacted if changed else value)


@_stop_on_exception_for_dict
def get_attributes_from_response(
    request_parameters: Mapping[str, Any],
    response: Any,
    config: TraceConfig | None = None,
) -> dict[str, AttributeValue]:
    if not response:
        return {}
    hide_inputs = config is not None and config.hide_inputs

    if is_agent_call(request_parameters) or is_agent_response(response):
        output = response
        if hide_inputs:
            output = _hide_interaction_input(response)
        elif config is not None and config.hide_input_images:
            output = _redact_interaction_input_images(response, config)
        return {
            **get_span_kind_attributes("agent"),
            **get_output_attributes(_get_output_value(output, config)),
        }

    steps = get_attribute(response, "steps")
    if hide_inputs and steps:
        steps = _without_input_steps(steps)
    elif config is not None and steps:
        steps, _ = _redact_input_step_images(steps, config)
    output_messages = get_output_messages(steps)
    return {
        **get_llm_attributes(provider=OpenInferenceLLMProviderValues.GOOGLE.value),
        **get_span_kind_attributes("llm"),
        **get_llm_model_name_attributes(get_attribute(response, "model")),
        **get_output_attributes(_get_output_value(steps, config)),
        **get_llm_output_message_attributes(output_messages),
        **_get_reasoning_signature_attributes(output_messages),
        **get_llm_token_count_attributes(get_token_object_from_response(response)),
    }
