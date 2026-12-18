import json
import logging
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, cast

from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_FREQUENCY_PENALTY,
    GEN_AI_REQUEST_MAX_TOKENS,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_REQUEST_PRESENCE_PENALTY,
    GEN_AI_REQUEST_SEED,
    GEN_AI_REQUEST_STOP_SEQUENCES,
    GEN_AI_REQUEST_TEMPERATURE,
    GEN_AI_REQUEST_TOP_K,
    GEN_AI_REQUEST_TOP_P,
    GEN_AI_RESPONSE_FINISH_REASONS,
    GEN_AI_SYSTEM,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_TOOL_CALL_ID,
    GEN_AI_TOOL_DESCRIPTION,
    GEN_AI_TOOL_NAME,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GenAiOperationNameValues,
)

from openinference.instrumentation import safe_json_dumps
from openinference.semconv.trace import (
    EmbeddingAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_GEN_AI_TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
_GEN_AI_TOOL_CALL_RESULT = "gen_ai.tool.call.result"

# Usage keys set by pydantic-ai's `RequestUsage.opentelemetry_attributes()`. The cache counts are
# emitted under the OTel names and again under `gen_ai.usage.details.*`; reasoning counts only
# under `gen_ai.usage.details.*`, with a provider-specific key. The first key present wins.
_TOKEN_COUNT_DETAILS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
        ("gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.details.cache_read_tokens"),
    ),
    (
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE,
        ("gen_ai.usage.cache_creation.input_tokens", "gen_ai.usage.details.cache_write_tokens"),
    ),
    (
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING,
        (
            "gen_ai.usage.details.reasoning_tokens",  # OpenAI, Groq, xAI
            "gen_ai.usage.details.thinking_tokens",  # Anthropic
            "gen_ai.usage.details.thoughts_tokens",  # Google
        ),
    ),
)


# Many event related conventions are not in the opentelemetry-python package yet
class OTELConventions:
    EVENTS = "events"
    EVENT_NAME = "event.name"


class GenAIConversationID:
    CONVERSATION_ID = "gen_ai.conversation.id"


class GenAIEventNames:
    SYSTEM_MESSAGE = "gen_ai.system.message"
    USER_MESSAGE = "gen_ai.user.message"
    ASSISTANT_MESSAGE = "gen_ai.assistant.message"
    TOOL_MESSAGE = "gen_ai.tool.message"
    CHOICE = "gen_ai.choice"


class GenAIMessageFields:
    ID = "id"
    CONTENT = "content"
    ROLE = "role"
    PARTS = "parts"
    TOOL_CALLS = "tool_calls"


class GenAIMessageRoles:
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class GenAIMessagePartFields:
    TYPE = "type"
    CONTENT = "content"
    RESULT = "result"
    NAME = "name"


class GenAIMessagePartTypes:
    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_CALL_RESPONSE = "tool_call_response"


class GenAIToolCallFields:
    FUNCTION = "function"
    ID = "id"
    TYPE = "type"


class GenAIFunctionFields:
    NAME = "name"
    ARGUMENTS = "arguments"


class GenAIChoiceBodyFields:
    INDEX = "index"
    FINISH_REASON = "finish_reason"
    MESSAGE = "message"
    TOOL_CALLS = "tool_calls"


class GenAISystemInstructionsFields:
    TYPE = "type"
    CONTENT = "content"


# Pydantic-specific constants as they're not part of OTEL
class PydanticAgentName:
    AGENT = "agent_name"


class PydanticTools:
    TOOLS = "tools"
    TOOL_ARGUMENTS = "tool_arguments"
    TOOL_RESPONSE = "tool_response"


class PydanticGenAIAttribute:
    GEN_AI = "gen_ai"


_AGENT_OPERATION_NAMES = frozenset({"invoke_agent", "create_agent"})


class PydanticGenAITool:
    TOOL = "tool"


class PydanticCustomAttributes:
    MODEL_REQUEST_PARAMETERS = "model_request_parameters"


class PydanticModelRequestParameters:
    TOOLS = "output_tools"
    FUNCTION_TOOLS = "function_tools"
    NAME = "name"
    DESCRIPTION = "description"
    PARAMETERS = "parameters"


class PydanticModelRequestParametersTool:
    NAME = "name"
    DESCRIPTION = "description"
    # pydantic-ai serializes ToolDefinition with the JSON schema under
    # ``parameters_json_schema`` (both instrumentation v2 and v5). ``properties`` is
    # kept only as a defensive fallback for older/alternate shapes.
    PARAMETERS_JSON_SCHEMA = "parameters_json_schema"
    PARAMETERS = "properties"


class PydanticMessageRoleUser:
    USER = "user"


class PydanticFinalResult:
    FINAL_RESULT = "final_result"


class PydanticAllMessagesEvents:
    ALL_MESSAGES_EVENTS = "all_messages_events"


class PydanticAllMessages:
    ALL_MESSAGES = "pydantic_ai.all_messages"


def _value_and_mime_type(payload: Any) -> Tuple[str, str]:
    """Render a pydantic-ai payload as an input/output value plus its mime type.

    pydantic-ai serializes tool arguments and results before putting them on the span, so
    ``payload`` is normally already a string. JSON objects and arrays are passed through
    untouched to preserve the original serialization; anything else is reported as text so
    that a bare scalar or an unquoted string result does not claim to be JSON.
    """
    if isinstance(payload, str):
        if payload.lstrip()[:1] in ("{", "["):
            try:
                json.loads(payload)
            except json.JSONDecodeError:
                return payload, OpenInferenceMimeTypeValues.TEXT.value
            return payload, OpenInferenceMimeTypeValues.JSON.value
        return payload, OpenInferenceMimeTypeValues.TEXT.value
    if isinstance(payload, (Mapping, list, tuple)):
        return safe_json_dumps(payload), OpenInferenceMimeTypeValues.JSON.value
    return str(payload), OpenInferenceMimeTypeValues.TEXT.value


def _normalize_tool_call(tool_call_id: Any, name: Any, arguments: Any) -> Dict[str, Any]:
    """Build the ``output.value`` representation of a single tool call."""
    normalized: Dict[str, Any] = {}
    if tool_call_id is not None:
        normalized[GenAIToolCallFields.ID] = tool_call_id
    if name is not None:
        normalized[GenAIFunctionFields.NAME] = name
    if arguments is not None:
        normalized[GenAIFunctionFields.ARGUMENTS] = arguments
    return normalized


def _find_llm_output_tool_calls(output_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect tool calls from LLM output messages extracted from v1 events."""
    tool_calls: List[Dict[str, Any]] = []
    for message in output_messages:
        for tool_call in message.get(MessageAttributes.MESSAGE_TOOL_CALLS) or ():
            if not isinstance(tool_call, dict):
                continue
            normalized = _normalize_tool_call(
                tool_call.get(ToolCallAttributes.TOOL_CALL_ID),
                tool_call.get(ToolCallAttributes.TOOL_CALL_FUNCTION_NAME),
                tool_call.get(ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON),
            )
            if normalized:
                tool_calls.append(normalized)
    return tool_calls


def _extract_output_value_attributes(
    output_value: Optional[str], output_tool_calls: List[Dict[str, Any]]
) -> Iterator[Tuple[str, Any]]:
    """Select a consistent output.value representation for text and tool calls."""
    regular_tool_calls = [
        call
        for call in output_tool_calls
        if call.get(GenAIFunctionFields.NAME) != PydanticFinalResult.FINAL_RESULT
    ]
    if regular_tool_calls:
        payload: Any = regular_tool_calls
        if output_value is not None:
            payload = {"content": output_value, "tool_calls": regular_tool_calls}
        yield SpanAttributes.OUTPUT_VALUE, safe_json_dumps(payload)
        yield SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value
    elif output_value is not None:
        yield SpanAttributes.OUTPUT_VALUE, output_value


def get_attributes(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """
    Main function to extract OpenInference attributes from GenAI attributes.

    Args:
        gen_ai_attrs: Dictionary with OTEL GenAI semantic convention attributes

    Returns:
        Iterator of (key, value) pairs for OpenInference attributes
    """
    yield from _extract_agent_attributes(gen_ai_attrs)
    yield from _extract_common_attributes(gen_ai_attrs)
    if gen_ai_attrs.get(GEN_AI_OPERATION_NAME) == GenAiOperationNameValues.EMBEDDINGS.value:
        yield from _extract_embedding_attributes(gen_ai_attrs)
    yield from _extract_llm_attributes(gen_ai_attrs)
    yield from _extract_tool_attributes(gen_ai_attrs)


def _extract_embedding_attributes(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    if isinstance(model := gen_ai_attrs.get(GEN_AI_REQUEST_MODEL), str):
        yield SpanAttributes.EMBEDDING_MODEL_NAME, model

    # Pydantic AI can record the input texts without recording the vectors.
    prefix = SpanAttributes.EMBEDDING_EMBEDDINGS
    inputs = _parse_json_value(gen_ai_attrs.get("inputs"))
    if isinstance(inputs, list):
        for index, text in enumerate(inputs):
            if isinstance(text, str):
                yield f"{prefix}.{index}.{EmbeddingAttributes.EMBEDDING_TEXT}", text

    vectors = _parse_json_value(gen_ai_attrs.get("embeddings"))
    if isinstance(vectors, list):
        for index, vector in enumerate(vectors):
            if isinstance(vector, list) and all(type(v) in (int, float) for v in vector):
                yield f"{prefix}.{index}.{EmbeddingAttributes.EMBEDDING_VECTOR}", vector


def _extract_common_attributes(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Extract attributes common to all operation types."""
    # We want to ignore token counts on non LLM spans. Pydantic adds token counts to agents
    ignore_token_counts = (
        PydanticAgentName.AGENT in gen_ai_attrs
        or gen_ai_attrs.get(GEN_AI_OPERATION_NAME) in _AGENT_OPERATION_NAMES
    )
    if GEN_AI_OPERATION_NAME in gen_ai_attrs:
        try:
            operation = gen_ai_attrs[GEN_AI_OPERATION_NAME]
            span_kind = _map_operation_to_span_kind(operation)
            yield SpanAttributes.OPENINFERENCE_SPAN_KIND, span_kind.value
        except ValueError:
            yield (
                SpanAttributes.OPENINFERENCE_SPAN_KIND,
                OpenInferenceSpanKindValues.UNKNOWN.value,
            )
    elif GEN_AI_TOOL_NAME in gen_ai_attrs:
        yield SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.TOOL.value
    elif PydanticAgentName.AGENT in gen_ai_attrs:
        yield SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.AGENT.value
    elif PydanticTools.TOOLS in gen_ai_attrs:
        yield SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.CHAIN.value

    if GEN_AI_REQUEST_MODEL in gen_ai_attrs:
        yield SpanAttributes.LLM_MODEL_NAME, gen_ai_attrs[GEN_AI_REQUEST_MODEL]

    if GEN_AI_RESPONSE_FINISH_REASONS in gen_ai_attrs:
        response_finish_reasons = gen_ai_attrs[GEN_AI_RESPONSE_FINISH_REASONS]
        finish_reason = response_finish_reasons[0] if response_finish_reasons else "stop"
        yield SpanAttributes.LLM_FINISH_REASON, finish_reason

    if GEN_AI_PROVIDER_NAME in gen_ai_attrs:
        yield SpanAttributes.LLM_PROVIDER, gen_ai_attrs[GEN_AI_PROVIDER_NAME]

    if GEN_AI_SYSTEM in gen_ai_attrs:
        yield SpanAttributes.LLM_SYSTEM, gen_ai_attrs[GEN_AI_SYSTEM]

    if GEN_AI_USAGE_INPUT_TOKENS in gen_ai_attrs and not ignore_token_counts:
        yield (
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT,
            gen_ai_attrs[GEN_AI_USAGE_INPUT_TOKENS],
        )

    if GEN_AI_USAGE_OUTPUT_TOKENS in gen_ai_attrs and not ignore_token_counts:
        yield (
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION,
            gen_ai_attrs[GEN_AI_USAGE_OUTPUT_TOKENS],
        )

    if (
        GEN_AI_USAGE_INPUT_TOKENS in gen_ai_attrs
        and GEN_AI_USAGE_OUTPUT_TOKENS in gen_ai_attrs
        and not ignore_token_counts
    ):
        total_tokens = (
            gen_ai_attrs[GEN_AI_USAGE_INPUT_TOKENS] + gen_ai_attrs[GEN_AI_USAGE_OUTPUT_TOKENS]
        )
        yield SpanAttributes.LLM_TOKEN_COUNT_TOTAL, total_tokens

    if not ignore_token_counts:
        for oi_key, gen_ai_keys in _TOKEN_COUNT_DETAILS:
            for gen_ai_key in gen_ai_keys:
                if isinstance(value := gen_ai_attrs.get(gen_ai_key), int):
                    yield oi_key, value
                    break

    if GenAIConversationID.CONVERSATION_ID in gen_ai_attrs:
        yield SpanAttributes.SESSION_ID, gen_ai_attrs[GenAIConversationID.CONVERSATION_ID]


def _extract_agent_attributes(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Extract attributes specific to agent operations."""
    if PydanticFinalResult.FINAL_RESULT in gen_ai_attrs:
        yield SpanAttributes.OUTPUT_VALUE, gen_ai_attrs[PydanticFinalResult.FINAL_RESULT]

    # Extract input value from pydantic_ai.all_messages (v2 AGENT spans)
    if PydanticAllMessages.ALL_MESSAGES in gen_ai_attrs:
        all_messages_str = gen_ai_attrs[PydanticAllMessages.ALL_MESSAGES]
        if isinstance(all_messages_str, str):
            try:
                all_messages = json.loads(all_messages_str)
                if isinstance(all_messages, list) and all_messages:
                    # Find last user message for input value
                    for msg in reversed(all_messages):
                        if (
                            msg.get(GenAIMessageFields.ROLE) == GenAIMessageRoles.USER
                            and GenAIMessageFields.PARTS in msg
                        ):
                            for part in msg[GenAIMessageFields.PARTS]:
                                if (
                                    isinstance(part, dict)
                                    and part.get(GenAIMessagePartFields.TYPE)
                                    == GenAIMessagePartTypes.TEXT
                                ):
                                    yield (
                                        SpanAttributes.INPUT_VALUE,
                                        part.get(GenAIMessagePartFields.CONTENT, ""),
                                    )
                                    return
            except json.JSONDecodeError:
                pass
    # Extract input value from all_messages_events (v1 AGENT spans)
    elif PydanticAllMessagesEvents.ALL_MESSAGES_EVENTS in gen_ai_attrs:
        events = _parse_events(gen_ai_attrs[PydanticAllMessagesEvents.ALL_MESSAGES_EVENTS])
        if events:
            input_messages = _extract_llm_input_messages(events)
            input_value = _find_llm_input_value(input_messages)
            if input_value is not None:
                yield SpanAttributes.INPUT_VALUE, input_value


def _extract_llm_attributes(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Extract attributes specific to LLM operations (chat, text completion)."""

    invocation_params = _extract_invocation_parameters(gen_ai_attrs)
    if invocation_params:
        yield SpanAttributes.LLM_INVOCATION_PARAMETERS, safe_json_dumps(invocation_params)

    yield from _extract_tools_attributes(gen_ai_attrs)

    # Extract messages from gen_ai.input.messages/output.messages (v2 LLM spans)
    # v1 with event_mode="attributes" will have both gen_ai messages AND events
    # v2 will only have gen_ai messages
    if GEN_AI_INPUT_MESSAGES in gen_ai_attrs and OTELConventions.EVENTS not in gen_ai_attrs:
        yield from _extract_from_gen_ai_messages(gen_ai_attrs)
        return

    # Extract messages from OTEL events (v1 LLM spans with event_mode="events")
    if OTELConventions.EVENTS in gen_ai_attrs:
        events = _parse_events(gen_ai_attrs[OTELConventions.EVENTS])
        if events:
            input_messages = _extract_llm_input_messages(events)
            for index, message in enumerate(input_messages):
                for key, value in message.items():
                    yield f"{SpanAttributes.LLM_INPUT_MESSAGES}.{index}.{key}", value

            input_value = _find_llm_input_value(input_messages)
            if input_value is not None:
                yield SpanAttributes.INPUT_VALUE, input_value

            output_messages = _extract_llm_output_messages(events)
            for index, message in enumerate(output_messages):
                for key, value in _flatten_message(message).items():
                    yield f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}.{key}", value

            output_value = _find_llm_output_value(output_messages)
            output_tool_calls = _find_llm_output_tool_calls(output_messages)
            yield from _extract_output_value_attributes(output_value, output_tool_calls)


def _flatten_message(message: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a message dictionary for output, handling nested structures like tool_calls."""
    flattened = {}

    for key, value in message.items():
        if key != MessageAttributes.MESSAGE_TOOL_CALLS:
            flattened[key] = value

    if MessageAttributes.MESSAGE_TOOL_CALLS in message:
        tool_calls = message[MessageAttributes.MESSAGE_TOOL_CALLS]
        for idx, tool_call in enumerate(tool_calls):
            for tc_key, tc_value in tool_call.items():
                flattened[f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{idx}.{tc_key}"] = tc_value

    return flattened


def _extract_tool_attributes(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Extract attributes specific to tool operations."""

    if GEN_AI_TOOL_NAME in gen_ai_attrs:
        yield SpanAttributes.TOOL_NAME, gen_ai_attrs[GEN_AI_TOOL_NAME]

    if gen_ai_attrs.get(GEN_AI_TOOL_DESCRIPTION) is not None:
        yield SpanAttributes.TOOL_DESCRIPTION, gen_ai_attrs[GEN_AI_TOOL_DESCRIPTION]

    if GEN_AI_TOOL_CALL_ID in gen_ai_attrs:
        yield ToolCallAttributes.TOOL_CALL_ID, gen_ai_attrs[GEN_AI_TOOL_CALL_ID]

    # Instrumentation version >=3 emits dotted keys, version 2 the legacy flat ones.
    tool_arguments = gen_ai_attrs.get(
        _GEN_AI_TOOL_CALL_ARGUMENTS, gen_ai_attrs.get(PydanticTools.TOOL_ARGUMENTS)
    )
    if tool_arguments is not None:
        yield SpanAttributes.TOOL_PARAMETERS, tool_arguments
        input_value, input_mime_type = _value_and_mime_type(tool_arguments)
        yield SpanAttributes.INPUT_VALUE, input_value
        yield SpanAttributes.INPUT_MIME_TYPE, input_mime_type

    tool_result = gen_ai_attrs.get(
        _GEN_AI_TOOL_CALL_RESULT, gen_ai_attrs.get(PydanticTools.TOOL_RESPONSE)
    )
    if tool_result is not None:
        output_value, output_mime_type = _value_and_mime_type(tool_result)
        yield SpanAttributes.OUTPUT_VALUE, output_value
        yield SpanAttributes.OUTPUT_MIME_TYPE, output_mime_type

    if OTELConventions.EVENTS in gen_ai_attrs:
        events = _parse_events(gen_ai_attrs[OTELConventions.EVENTS])

        for event in events:
            if event.get(OTELConventions.EVENT_NAME) == GenAIEventNames.TOOL_MESSAGE:
                if GenAIToolCallFields.ID in event:
                    yield ToolCallAttributes.TOOL_CALL_ID, event[GenAIToolCallFields.ID]

            if event.get(OTELConventions.EVENT_NAME) == GenAIEventNames.ASSISTANT_MESSAGE:
                if GenAIMessageFields.TOOL_CALLS in event and isinstance(
                    event[GenAIMessageFields.TOOL_CALLS], list
                ):
                    for tool_call in event[GenAIMessageFields.TOOL_CALLS]:
                        if GenAIToolCallFields.FUNCTION in tool_call and isinstance(
                            tool_call[GenAIToolCallFields.FUNCTION], dict
                        ):
                            if GenAIFunctionFields.NAME in tool_call[GenAIToolCallFields.FUNCTION]:
                                yield (
                                    ToolCallAttributes.TOOL_CALL_FUNCTION_NAME,
                                    tool_call[GenAIToolCallFields.FUNCTION][
                                        GenAIFunctionFields.NAME
                                    ],
                                )
                            if (
                                GenAIFunctionFields.ARGUMENTS
                                in tool_call[GenAIToolCallFields.FUNCTION]
                            ):
                                yield (
                                    ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON,
                                    tool_call[GenAIToolCallFields.FUNCTION][
                                        GenAIFunctionFields.ARGUMENTS
                                    ],
                                )


def _extract_tools(output_tools: List[Dict[str, Any]]) -> Any:
    tools = []
    for tool in output_tools:
        if not isinstance(tool, dict):
            continue

        tool_info: Dict[str, Any] = {}
        if PydanticModelRequestParametersTool.NAME in tool:
            tool_info[SpanAttributes.TOOL_NAME] = tool[PydanticModelRequestParametersTool.NAME]
        description = tool.get(PydanticModelRequestParametersTool.DESCRIPTION)
        if description is not None:
            tool_info[SpanAttributes.TOOL_DESCRIPTION] = description
        json_schema = tool.get(
            PydanticModelRequestParametersTool.PARAMETERS_JSON_SCHEMA
        ) or tool.get(PydanticModelRequestParametersTool.PARAMETERS)
        if isinstance(json_schema, dict):
            tool_info[ToolAttributes.TOOL_JSON_SCHEMA] = safe_json_dumps(json_schema)

        if tool_info:
            tools.append(tool_info)
    return tools


def _extract_tools_attributes(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Extract tool definitions from model request parameters."""
    if PydanticCustomAttributes.MODEL_REQUEST_PARAMETERS not in gen_ai_attrs:
        return

    try:
        params = _parse_json_value(gen_ai_attrs[PydanticCustomAttributes.MODEL_REQUEST_PARAMETERS])
        if not params or not isinstance(params, dict):
            return

        tools = []
        if PydanticModelRequestParameters.TOOLS in params and isinstance(
            params[PydanticModelRequestParameters.TOOLS], list
        ):
            tools.extend(_extract_tools(params[PydanticModelRequestParameters.TOOLS]))
        if PydanticModelRequestParameters.FUNCTION_TOOLS in params and isinstance(
            params[PydanticModelRequestParameters.FUNCTION_TOOLS], list
        ):
            tools.extend(_extract_tools(params[PydanticModelRequestParameters.FUNCTION_TOOLS]))
        for idx, tool in enumerate(tools):
            for key, value in tool.items():
                yield f"{SpanAttributes.LLM_TOOLS}.{idx}.{key}", value
    except Exception as e:
        logger.debug(f"Error parsing model request parameters: {e}")


def _extract_invocation_parameters(gen_ai_attrs: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract invocation parameters that map to OpenInference."""
    param_keys = [
        (GEN_AI_REQUEST_TEMPERATURE, "temperature"),
        (GEN_AI_REQUEST_TOP_P, "top_p"),
        (GEN_AI_REQUEST_TOP_K, "top_k"),
        (GEN_AI_REQUEST_MAX_TOKENS, "max_tokens"),
        (GEN_AI_REQUEST_FREQUENCY_PENALTY, "frequency_penalty"),
        (GEN_AI_REQUEST_PRESENCE_PENALTY, "presence_penalty"),
        (GEN_AI_REQUEST_STOP_SEQUENCES, "stop"),
        (GEN_AI_REQUEST_SEED, "seed"),
    ]

    invocation_params = {}
    for gen_ai_key, param_name in param_keys:
        if gen_ai_key in gen_ai_attrs:
            invocation_params[param_name] = gen_ai_attrs[gen_ai_key]

    return invocation_params


def _extract_llm_input_messages(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract input messages from events for LLM operations."""
    input_messages: List[Dict[str, Any]] = []

    for event in events:
        if event.get(OTELConventions.EVENT_NAME) == GenAIEventNames.USER_MESSAGE:
            message: Dict[str, Any] = {}
            if GenAIMessageFields.ROLE in event:
                message[MessageAttributes.MESSAGE_ROLE] = event[GenAIMessageFields.ROLE]

            if GenAIMessageFields.CONTENT in event:
                message[MessageAttributes.MESSAGE_CONTENT] = event[GenAIMessageFields.CONTENT]

            if message:
                input_messages.append(message)

        if event.get(OTELConventions.EVENT_NAME) == GenAIEventNames.SYSTEM_MESSAGE:
            message = {}
            if GenAIMessageFields.ROLE in event:
                message[MessageAttributes.MESSAGE_ROLE] = event[GenAIMessageFields.ROLE]

            if GenAIMessageFields.CONTENT in event:
                message[MessageAttributes.MESSAGE_CONTENT] = event[GenAIMessageFields.CONTENT]

            if message:
                input_messages.append(message)

        if event.get(OTELConventions.EVENT_NAME) == GenAIEventNames.ASSISTANT_MESSAGE:
            message = {}
            if GenAIMessageFields.ROLE in event:
                message[MessageAttributes.MESSAGE_ROLE] = event[GenAIMessageFields.ROLE]

            if GenAIMessageFields.CONTENT in event:
                message[MessageAttributes.MESSAGE_CONTENT] = event[GenAIMessageFields.CONTENT]

            if GenAIMessageFields.TOOL_CALLS in event and isinstance(
                event[GenAIMessageFields.TOOL_CALLS], list
            ):
                tool_calls = []
                for tool_call in event[GenAIMessageFields.TOOL_CALLS]:
                    tc = _process_tool_call(tool_call)
                    if tc:
                        tool_calls.append(tc)

                if tool_calls:
                    message[MessageAttributes.MESSAGE_TOOL_CALLS] = tool_calls

            if message:
                input_messages.append(message)

        if event.get(OTELConventions.EVENT_NAME) == GenAIEventNames.TOOL_MESSAGE:
            message = {}
            if GenAIMessageFields.ROLE in event:
                message[MessageAttributes.MESSAGE_ROLE] = event[GenAIMessageFields.ROLE]

            if GenAIMessageFields.CONTENT in event:
                message[MessageAttributes.MESSAGE_CONTENT] = event[GenAIMessageFields.CONTENT]

            if GenAIMessageFields.ID in event:
                message[ToolCallAttributes.TOOL_CALL_ID] = event[GenAIMessageFields.ID]

            if message:
                input_messages.append(message)

    return input_messages


def _process_tool_call(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    """Process a tool call and extract relevant information."""
    if not isinstance(tool_call, dict):
        return {}

    tc: Dict[str, Any] = {}
    if GenAIToolCallFields.ID in tool_call:
        tc[ToolCallAttributes.TOOL_CALL_ID] = tool_call[GenAIToolCallFields.ID]

    if GenAIToolCallFields.FUNCTION in tool_call and isinstance(
        tool_call[GenAIToolCallFields.FUNCTION], dict
    ):
        function = tool_call[GenAIToolCallFields.FUNCTION]
        if GenAIFunctionFields.NAME in function:
            tc[ToolCallAttributes.TOOL_CALL_FUNCTION_NAME] = function[GenAIFunctionFields.NAME]

        if GenAIFunctionFields.ARGUMENTS in function:
            tc[ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON] = function[
                GenAIFunctionFields.ARGUMENTS
            ]

    return tc


def _extract_llm_output_messages(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract output messages from events for LLM operations."""
    output_messages: List[Dict[str, Any]] = []

    for event in events:
        if event.get(OTELConventions.EVENT_NAME) == GenAIEventNames.CHOICE:
            choice: Dict[str, Any] = {}

            if GenAIChoiceBodyFields.MESSAGE in event and isinstance(
                event[GenAIChoiceBodyFields.MESSAGE], dict
            ):
                message: Dict[str, Any] = {}
                message_data = event[GenAIChoiceBodyFields.MESSAGE]

                if GenAIMessageFields.ROLE in message_data:
                    message[MessageAttributes.MESSAGE_ROLE] = message_data[GenAIMessageFields.ROLE]

                if GenAIMessageFields.CONTENT in message_data:
                    message[MessageAttributes.MESSAGE_CONTENT] = message_data[
                        GenAIMessageFields.CONTENT
                    ]

                if GenAIChoiceBodyFields.TOOL_CALLS in message_data and isinstance(
                    message_data[GenAIChoiceBodyFields.TOOL_CALLS], list
                ):
                    tool_calls = []
                    for tool_call in message_data[GenAIChoiceBodyFields.TOOL_CALLS]:
                        tc = _process_tool_call(tool_call)
                        if tc:
                            tool_calls.append(tc)

                    if tool_calls:
                        message[MessageAttributes.MESSAGE_TOOL_CALLS] = tool_calls

                message.update(choice)

                if message:
                    output_messages.append(message)

    return output_messages


def _find_llm_input_value(input_messages: List[Dict[str, Any]]) -> Optional[str]:
    """Find input value from last user message for LLM operations."""
    for message in reversed(input_messages):
        if (
            message.get(MessageAttributes.MESSAGE_ROLE) == PydanticMessageRoleUser.USER
            and MessageAttributes.MESSAGE_CONTENT in message
        ):
            content = message[MessageAttributes.MESSAGE_CONTENT]
            if isinstance(content, str):
                return content
            return None

    return None


def _find_llm_output_value(output_messages: List[Dict[str, Any]]) -> Optional[str]:
    """Find output value from message in choice events."""
    for message in output_messages:
        if MessageAttributes.MESSAGE_CONTENT in message:
            content = message[MessageAttributes.MESSAGE_CONTENT]
            if isinstance(content, str):
                return content
            return None

        if MessageAttributes.MESSAGE_TOOL_CALLS in message and isinstance(
            message[MessageAttributes.MESSAGE_TOOL_CALLS], list
        ):
            for tool_call in message[MessageAttributes.MESSAGE_TOOL_CALLS]:
                if (
                    ToolCallAttributes.TOOL_CALL_FUNCTION_NAME in tool_call
                    and tool_call[ToolCallAttributes.TOOL_CALL_FUNCTION_NAME]
                    == PydanticFinalResult.FINAL_RESULT
                ):
                    if ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON in tool_call:
                        args = tool_call[ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]
                        if isinstance(args, str):
                            return args
                        return safe_json_dumps(args)
    return None


def _map_operation_to_span_kind(operation: str) -> OpenInferenceSpanKindValues:
    """Map GenAIOperationName to OpenInferenceSpanKindValues."""
    mapping = {
        GenAiOperationNameValues.CHAT.value: OpenInferenceSpanKindValues.LLM,
        GenAiOperationNameValues.TEXT_COMPLETION.value: OpenInferenceSpanKindValues.LLM,
        GenAiOperationNameValues.CREATE_AGENT.value: OpenInferenceSpanKindValues.AGENT,
        GenAiOperationNameValues.EMBEDDINGS.value: OpenInferenceSpanKindValues.EMBEDDING,
        GenAiOperationNameValues.EXECUTE_TOOL.value: OpenInferenceSpanKindValues.TOOL,
        GenAiOperationNameValues.INVOKE_AGENT.value: OpenInferenceSpanKindValues.AGENT,
        GenAiOperationNameValues.GENERATE_CONTENT.value: OpenInferenceSpanKindValues.LLM,
    }
    return mapping.get(operation, OpenInferenceSpanKindValues.UNKNOWN)


def _parse_events(events_value: Any) -> List[Dict[str, Any]]:
    """Parse events from string or list."""
    if isinstance(events_value, str):
        try:
            parsed = json.loads(events_value)
            if isinstance(parsed, list):
                return parsed
            return []
        except json.JSONDecodeError:
            return []
    elif isinstance(events_value, list):
        return cast(List[Dict[str, Any]], events_value)
    return []


def _parse_json_value(json_value: Any) -> Any:
    """Parse JSON from string or return as is if already parsed."""
    if isinstance(json_value, str):
        try:
            return json.loads(json_value)
        except json.JSONDecodeError:
            return None
    return json_value


def _extract_from_gen_ai_messages(gen_ai_attrs: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Extract OpenInference attributes from pydantic_ai v2 gen_ai messages format."""

    # Extract input messages and input value
    input_value = None
    if GEN_AI_INPUT_MESSAGES in gen_ai_attrs:
        input_messages_str = gen_ai_attrs[GEN_AI_INPUT_MESSAGES]
        if isinstance(input_messages_str, str):
            try:
                msg_index = 0
                # First try and get any system instructions. Those will be converted to system
                # messages
                if GEN_AI_SYSTEM_INSTRUCTIONS in gen_ai_attrs:
                    system_instructions = json.loads(gen_ai_attrs[GEN_AI_SYSTEM_INSTRUCTIONS])
                    if isinstance(system_instructions, list):
                        for system_instruction in system_instructions:
                            if (
                                GenAISystemInstructionsFields.TYPE in system_instruction
                                and GenAISystemInstructionsFields.CONTENT in system_instruction
                            ):
                                yield (
                                    f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_ROLE}",
                                    GenAIMessageRoles.SYSTEM,
                                )
                                yield (
                                    f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_CONTENT}",
                                    system_instruction[GenAISystemInstructionsFields.CONTENT],
                                )
                                msg_index += 1

                input_messages = json.loads(input_messages_str)
                if isinstance(input_messages, list):
                    for msg in input_messages:
                        message_role = None
                        # Extract content from parts
                        if GenAIMessageFields.PARTS in msg and isinstance(
                            msg[GenAIMessageFields.PARTS], list
                        ):
                            for part_index, part in enumerate(msg[GenAIMessageFields.PARTS]):
                                if isinstance(part, dict):
                                    if (
                                        part.get(GenAIMessagePartFields.TYPE)
                                        == GenAIMessagePartTypes.TEXT
                                        and GenAIMessagePartFields.CONTENT in part
                                    ):
                                        yield (
                                            f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_CONTENTS}.{part_index}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}",
                                            part[GenAIMessagePartFields.CONTENT],
                                        )
                                        yield (
                                            f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_CONTENTS}.{part_index}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}",
                                            "text",
                                        )

                                        # Set INPUT_VALUE for the last user message found
                                        if (
                                            msg.get(GenAIMessageFields.ROLE)
                                            == GenAIMessageRoles.USER
                                        ):
                                            input_value = part[GenAIMessagePartFields.CONTENT]
                                    elif (
                                        part.get(GenAIMessagePartFields.TYPE)
                                        == GenAIMessagePartTypes.TOOL_CALL
                                    ):
                                        # Extract tool call information
                                        if GenAIFunctionFields.NAME in part:
                                            yield (
                                                f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{part_index}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}",
                                                part[GenAIFunctionFields.NAME],
                                            )
                                        if GenAIFunctionFields.ARGUMENTS in part:
                                            args = part[GenAIFunctionFields.ARGUMENTS]
                                            if not isinstance(args, str):
                                                args_str = safe_json_dumps(args)
                                            else:
                                                args_str = args
                                            yield (
                                                f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{part_index}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                                                args_str,
                                            )
                                        if GenAIToolCallFields.ID in part:
                                            yield (
                                                f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{part_index}.{ToolCallAttributes.TOOL_CALL_ID}",
                                                part[GenAIToolCallFields.ID],
                                            )
                                    elif (
                                        part.get(GenAIMessagePartFields.TYPE)
                                        == GenAIMessagePartTypes.TOOL_CALL_RESPONSE
                                    ):
                                        message_role = GenAIMessageRoles.TOOL
                                        if GenAIMessagePartFields.RESULT in part:
                                            result = part[GenAIMessagePartFields.RESULT]
                                            if not isinstance(result, str):
                                                result_str = safe_json_dumps(result)
                                            else:
                                                result_str = result
                                            yield (
                                                f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_CONTENTS}.{part_index}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}",
                                                result_str,
                                            )
                                        if GenAIToolCallFields.ID in part:
                                            yield (
                                                f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_TOOL_CALL_ID}",
                                                part[GenAIToolCallFields.ID],
                                            )
                        if GenAIMessageFields.ROLE in msg:
                            # Special case as tool results seem to come in as user roles when
                            # they should be tool roles
                            if message_role is not None:
                                yield (
                                    f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_ROLE}",
                                    message_role,
                                )
                            else:
                                yield (
                                    f"{SpanAttributes.LLM_INPUT_MESSAGES}.{msg_index}.{MessageAttributes.MESSAGE_ROLE}",
                                    msg[GenAIMessageFields.ROLE],
                                )
                        msg_index += 1
            except json.JSONDecodeError:
                pass
    if input_value is not None:
        yield SpanAttributes.INPUT_VALUE, input_value

    # Extract output messages
    output_value = None
    output_tool_calls: List[Dict[str, Any]] = []
    if GEN_AI_OUTPUT_MESSAGES in gen_ai_attrs:
        output_messages_str = gen_ai_attrs[GEN_AI_OUTPUT_MESSAGES]
        if isinstance(output_messages_str, str):
            try:
                output_messages = json.loads(output_messages_str)
                if isinstance(output_messages, list):
                    for index, msg in enumerate(output_messages):
                        if GenAIMessageFields.ROLE in msg:
                            yield (
                                f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}.{MessageAttributes.MESSAGE_ROLE}",
                                msg[GenAIMessageFields.ROLE],
                            )

                        # Extract content or tool calls from parts
                        if GenAIMessageFields.PARTS in msg and isinstance(
                            msg[GenAIMessageFields.PARTS], list
                        ):
                            # A response can split its text over several parts (e.g. one per
                            # Anthropic text block when citations are returned). Join them as
                            # pydantic-ai's `ModelResponse.text` does: adjacent text parts are
                            # concatenated, and text separated by other parts by a blank line.
                            text_runs: List[str] = []
                            previous_part_is_text = False
                            for parts_index, part in enumerate(msg[GenAIMessageFields.PARTS]):
                                part_is_text = False
                                if isinstance(part, dict):
                                    text = part.get(GenAIMessagePartFields.CONTENT)
                                    if part.get(
                                        GenAIMessagePartFields.TYPE
                                    ) == GenAIMessagePartTypes.TEXT and isinstance(text, str):
                                        part_is_text = True
                                        if previous_part_is_text:
                                            text_runs[-1] += text
                                        else:
                                            text_runs.append(text)
                                        output_value = "\n\n".join(text_runs)
                                    elif (
                                        part.get(GenAIMessagePartFields.TYPE)
                                        == GenAIMessagePartTypes.TOOL_CALL
                                    ):
                                        # Extract tool call information
                                        if GenAIFunctionFields.NAME in part:
                                            yield (
                                                f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{parts_index}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}",
                                                part[GenAIFunctionFields.NAME],
                                            )
                                            if (
                                                part.get(GenAIFunctionFields.NAME)
                                                == PydanticFinalResult.FINAL_RESULT
                                                and GenAIFunctionFields.ARGUMENTS in part
                                            ):
                                                output_value = safe_json_dumps(
                                                    part[GenAIFunctionFields.ARGUMENTS]
                                                )
                                        if GenAIFunctionFields.ARGUMENTS in part:
                                            args = part[GenAIFunctionFields.ARGUMENTS]
                                            if not isinstance(args, str):
                                                args_str = safe_json_dumps(args)
                                            else:
                                                args_str = args
                                            yield (
                                                f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{parts_index}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                                                args_str,
                                            )
                                        if GenAIToolCallFields.ID in part:
                                            yield (
                                                f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{parts_index}.{ToolCallAttributes.TOOL_CALL_ID}",
                                                part[GenAIToolCallFields.ID],
                                            )
                                        normalized = _normalize_tool_call(
                                            part.get(GenAIToolCallFields.ID),
                                            part.get(GenAIFunctionFields.NAME),
                                            part.get(GenAIFunctionFields.ARGUMENTS),
                                        )
                                        if normalized:
                                            output_tool_calls.append(normalized)
                                previous_part_is_text = part_is_text
                            if text_runs:
                                yield (
                                    f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}.{MessageAttributes.MESSAGE_CONTENT}",
                                    "\n\n".join(text_runs),
                                )
            except json.JSONDecodeError:
                pass
    yield from _extract_output_value_attributes(output_value, output_tool_calls)
