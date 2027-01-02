import json
import sys
from enum import Enum
from inspect import signature
from os import getenv
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    Mapping,
    Optional,
    OrderedDict,
    Tuple,
)

from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from agno.models.base import Model
from openinference.instrumentation import (
    get_attributes_from_context,
    infer_llm_system_from_model_name,
    safe_json_dumps,
)
from openinference.instrumentation.agno._context import DEFAULT_ACTIVATION, SpanActivation
from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)


def _get_gemini_vertexai_mode(model: Model) -> Optional[bool]:
    """Return whether an Agno Gemini model uses Vertex AI."""
    # Agno returns a prebuilt client without consulting its other configuration.
    client = getattr(model, "client", None)
    if client is not None:
        client_vertexai = getattr(client, "vertexai", None)
        return client_vertexai if isinstance(client_vertexai, bool) else None

    vertexai_env = getenv("GOOGLE_GENAI_USE_VERTEXAI", "false").lower()
    vertexai_mode: Optional[bool] = (
        True if bool(getattr(model, "vertexai", False)) or vertexai_env == "true" else None
    )
    client_params = getattr(model, "client_params", None)
    # Agno applies client_params last, so an explicit value overrides the flag.
    if isinstance(client_params, Mapping) and "vertexai" in client_params:
        client_param_vertexai = client_params["vertexai"]
        if client_param_vertexai is None:
            vertexai_mode = None
        elif isinstance(client_param_vertexai, bool):
            vertexai_mode = client_param_vertexai
        else:
            return None
    if vertexai_mode is not None:
        return vertexai_mode
    return vertexai_env in {"true", "1"}


def _get_llm_system(model: Model) -> Optional[str]:
    """Derive the OpenInference ``llm.system`` value from an Agno model."""
    system = infer_llm_system_from_model_name(model.id or "")
    if system is None:
        return None
    if system is OpenInferenceLLMSystemValues.VERTEXAI and (
        hasattr(model, "vertexai") or getattr(model, "provider", None) == "Google"
    ):
        if (vertexai := _get_gemini_vertexai_mode(model)) is None:
            return None
        return "vertexai" if vertexai else "google"
    return system.value


def _cache_tokens_excluded_from_input(model: Model, metrics: Any) -> int:
    """Return the cache tokens that the model's ``input_tokens`` leaves out.

    Agno's Anthropic ``Claude`` (and its Bedrock, Vertex AI and Azure subclasses) copies
    Anthropic's ``usage.input_tokens``, which excludes cache reads and writes, so they are
    folded back into the prompt and total counts as the semantic conventions require.
    Other agno models are left as reported.
    """
    # Look the class up without importing it: agno.models.anthropic needs the anthropic SDK.
    claude = getattr(sys.modules.get("agno.models.anthropic.claude"), "Claude", None)
    if not (isinstance(claude, type) and isinstance(model, claude)):
        return 0
    cache_read = getattr(metrics, "cache_read_tokens", None) or 0
    cache_write = getattr(metrics, "cache_write_tokens", None) or 0
    return int(cache_read) + int(cache_write)


def _get_attr(obj: Any, key: str, default: Any = None) -> Any:
    """Helper function to get attribute from either dict or object."""
    if obj is None:
        return default
    if isinstance(obj, dict):  # It's a dict
        return obj.get(key, default)
    else:  # It's an object with attributes
        return getattr(obj, key, default)


def _flatten(mapping: Optional[Mapping[str, Any]]) -> Iterator[Tuple[str, AttributeValue]]:
    if not mapping:
        return
    for key, value in mapping.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            for sub_key, sub_value in _flatten(value):
                yield f"{key}.{sub_key}", sub_value
        elif isinstance(value, list) and any(isinstance(item, Mapping) for item in value):
            for index, sub_mapping in enumerate(value):
                for sub_key, sub_value in _flatten(sub_mapping):
                    yield f"{key}.{index}.{sub_key}", sub_value
        else:
            if isinstance(value, Enum):
                value = value.value
            yield key, value


def _bind_arguments(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
    method_signature = signature(method)
    bound_args = method_signature.bind(*args, **kwargs)
    bound_args.apply_defaults()
    arguments = bound_args.arguments
    arguments = OrderedDict(
        {key: value for key, value in arguments.items() if value is not None and value != {}}
    )
    return arguments


def _llm_input_messages(arguments: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    def process_message(idx: int, message: Any) -> Iterator[Tuple[str, Any]]:
        yield f"{LLM_INPUT_MESSAGES}.{idx}.{MESSAGE_ROLE}", message.role
        # tool_call_id links a role=tool result message back to the original tool call request
        if message.tool_call_id:
            yield f"{LLM_INPUT_MESSAGES}.{idx}.{MESSAGE_TOOL_CALL_ID}", message.tool_call_id
        if message.content:
            yield f"{LLM_INPUT_MESSAGES}.{idx}.{MESSAGE_CONTENT}", message.get_content_string()
        if message.tool_calls:
            for tool_call_index, tool_call in enumerate(message.tool_calls):
                yield (
                    f"{LLM_INPUT_MESSAGES}.{idx}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_ID}",
                    _get_attr(tool_call, "id"),
                )
                function_obj = _get_attr(tool_call, "function", {})
                yield (
                    f"{LLM_INPUT_MESSAGES}.{idx}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_FUNCTION_NAME}",
                    _get_attr(function_obj, "name"),
                )
                arguments = _get_attr(function_obj, "arguments")
                yield (
                    f"{LLM_INPUT_MESSAGES}.{idx}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                    json.dumps(arguments) if isinstance(arguments, dict) else (arguments or "{}"),
                )

    messages = arguments.get("messages", [])
    for i, message in enumerate(messages):
        if message.role in ["system", "user", "assistant", "tool"]:
            yield from process_message(i, message)
    tools = arguments.get("tools", [])
    for tool_index, tool in enumerate(tools):
        yield f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}", safe_json_dumps(tool)


def _llm_invocation_parameters(
    model: Model, arguments: Optional[Mapping[str, Any]] = None
) -> Iterator[Tuple[str, Any]]:
    request_kwargs = {}
    # TODO (v2.0.0): with the cleanup of the agno.models.base.Model class we will
    # handle these attributes in a more consistent way.
    if getattr(model, "request_kwargs", None):
        request_kwargs = model.request_kwargs  # type: ignore[attr-defined]
    if getattr(model, "request_params", None):
        request_kwargs = model.request_params  # type: ignore[attr-defined]
    if getattr(model, "get_request_kwargs", None):
        request_kwargs = model.get_request_kwargs()  # type: ignore[attr-defined]
    if getattr(model, "get_request_params", None):
        # Special handling for OpenAIResponses model
        if model.__class__.__name__ == "OpenAIResponses" and arguments:
            messages = arguments.get("messages", [])
            request_kwargs = model.get_request_params(messages=messages)  # type: ignore[attr-defined]
        else:
            request_kwargs = model.get_request_params()  # type: ignore[attr-defined]

    if request_kwargs:
        filtered_kwargs = _filter_sensitive_params(request_kwargs)
        yield LLM_INVOCATION_PARAMETERS, safe_json_dumps(filtered_kwargs)


def _filter_sensitive_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Filter out sensitive parameters from model request parameters."""
    sensitive_keys = frozenset(
        [
            "api_key",
            "api_base",
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_access_key",
            "aws_secret_key",
            "azure_endpoint",
            "azure_deployment",
            "azure_ad_token",
            "azure_ad_token_provider",
        ]
    )

    return {
        key: "[REDACTED]"
        if any(sensitive_key in key.lower() for sensitive_key in sensitive_keys)
        else value
        for key, value in params.items()
    }


def _input_value_and_mime_type(arguments: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    yield INPUT_MIME_TYPE, JSON

    cleaned_input = []
    for message in arguments.get("messages", []):
        message_dict = message.to_dict()
        message_dict = {k: v for k, v in message_dict.items() if v is not None}
        cleaned_input.append(message_dict)
    yield INPUT_VALUE, safe_json_dumps({"messages": cleaned_input})


def _message_content_attributes(
    message_index: int, content: Optional[str], reasoning_content: Optional[str]
) -> Iterator[Tuple[str, Any]]:
    """Yield attributes for content and reasoning_conent of a single output message."""
    if reasoning_content:
        content_index = 0
        yield (
            f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_CONTENTS}.{content_index}.{MESSAGE_CONTENT_TYPE}",
            "reasoning",
        )
        yield (
            f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_CONTENTS}.{content_index}.{MESSAGE_CONTENT_TEXT}",
            reasoning_content,
        )
        content_index += 1
        if content:
            yield (
                f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_CONTENTS}.{content_index}.{MESSAGE_CONTENT_TYPE}",
                "text",
            )
            yield (
                f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_CONTENTS}.{content_index}.{MESSAGE_CONTENT_TEXT}",
                content,
            )
        if content:
            yield f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_CONTENT}", content
    elif content:
        yield f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_CONTENT}", content


def _output_value_and_mime_type(output: str) -> Iterator[Tuple[str, Any]]:
    yield OUTPUT_MIME_TYPE, JSON

    # Try to parse the output and extract LLM_OUTPUT_MESSAGES
    try:
        output_data = json.loads(output)
        if isinstance(output_data, dict):
            # Extract message information for LLM_OUTPUT_MESSAGES (only core message fields)
            messages = []
            message = {}

            if role := output_data.get("role"):
                message["role"] = role

            if content := output_data.get("content"):
                message["content"] = content

            if reasoning_content := output_data.get("reasoning_content"):
                message["reasoning_content"] = reasoning_content

            # Only include tool_calls if they exist and are not empty
            if tool_calls := output_data.get("tool_calls"):
                if tool_calls:  # Only include if not empty list
                    message["tool_calls"] = tool_calls

            messages.append(message)
            for i, message in enumerate(messages):
                if role := _get_attr(message, "role"):
                    yield f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_ROLE}", role

                yield from _message_content_attributes(
                    i,
                    _get_attr(message, "content"),
                    _get_attr(message, "reasoning_content"),
                )

                if tool_calls := _get_attr(message, "tool_calls"):
                    for tool_call_index, tool_call in enumerate(tool_calls):
                        yield (
                            f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_ID}",
                            _get_attr(tool_call, "id"),
                        )
                        function_obj = _get_attr(tool_call, "function", {})
                        yield (
                            f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_FUNCTION_NAME}",
                            _get_attr(function_obj, "name"),
                        )
                        arguments = _get_attr(function_obj, "arguments")
                        yield (
                            f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                            json.dumps(arguments)
                            if isinstance(arguments, dict)
                            else (arguments or "{}"),
                        )

            yield OUTPUT_VALUE, safe_json_dumps(messages)

    except (json.JSONDecodeError, TypeError):
        # Fall back to the original output if parsing fails
        yield OUTPUT_VALUE, output


def _parse_model_output(output: Any) -> str:
    if hasattr(output, "role") or hasattr(output, "content") or hasattr(output, "tool_calls"):
        try:
            result_dict = {
                "created_at": getattr(output, "created_at", None),
            }

            if hasattr(output, "role"):
                result_dict["role"] = output.role
            if hasattr(output, "content"):
                result_dict["content"] = output.content
            if hasattr(output, "reasoning_content") and output.reasoning_content:
                result_dict["reasoning_content"] = output.reasoning_content
            if hasattr(output, "tool_calls"):
                result_dict["tool_calls"] = output.tool_calls

            # Add response_usage if available
            if hasattr(output, "response_usage") and output.response_usage:
                result_dict["response_usage"] = {
                    "input_tokens": getattr(output.response_usage, "input_tokens", None),
                    "output_tokens": getattr(output.response_usage, "output_tokens", None),
                    "total_tokens": getattr(output.response_usage, "total_tokens", None),
                }

            return json.dumps(result_dict)
        except Exception:
            pass

    return json.dumps(output) if isinstance(output, dict) else str(output)


def _parse_model_output_stream(output: Any) -> Dict[str, Any]:
    accumulated_content = ""
    accumulated_reasoning = ""
    indexed_tool_calls: Dict[int, Dict[str, Any]] = {}
    non_indexed_tool_calls: list[Dict[str, Any]] = []

    for chunk in output:
        if chunk.content is not None and chunk.content != "":
            accumulated_content += str(chunk.content)

        reasoning_chunk = getattr(chunk, "reasoning_content", None)
        if reasoning_chunk:
            accumulated_reasoning += str(reasoning_chunk)

        if chunk.tool_calls:
            for tool_call in chunk.tool_calls:
                index = _get_attr(tool_call, "index")

                if index is not None:
                    # OpenAI sends args as fragments keyed by index
                    if index not in indexed_tool_calls:
                        indexed_tool_calls[index] = {
                            "id": None,
                            "type": None,
                            "function": {"name": None, "arguments": ""},
                        }
                    entry = indexed_tool_calls[index]
                    if _get_attr(tool_call, "id"):
                        entry["id"] = _get_attr(tool_call, "id")
                    if _get_attr(tool_call, "type"):
                        entry["type"] = _get_attr(tool_call, "type")
                    function_obj = _get_attr(tool_call, "function")
                    if function_obj:
                        if _get_attr(function_obj, "name"):
                            entry["function"]["name"] = _get_attr(function_obj, "name")
                        fragment = _get_attr(function_obj, "arguments") or ""
                        if not isinstance(fragment, str):
                            # Some OpenAI-compatible endpoints stream arguments as an object.
                            fragment = safe_json_dumps(fragment)
                        entry["function"]["arguments"] += fragment
                else:
                    # Anthropic / Gemini send complete tool call in one chunk
                    if _get_attr(tool_call, "id"):
                        tool_call_dict: Dict[str, Any] = {
                            "id": _get_attr(tool_call, "id"),
                            "type": _get_attr(tool_call, "type"),
                        }
                        function_obj = _get_attr(tool_call, "function")
                        if function_obj:
                            tool_call_dict["function"] = {
                                "name": _get_attr(function_obj, "name"),
                                "arguments": _get_attr(function_obj, "arguments"),
                            }
                        non_indexed_tool_calls.append(tool_call_dict)

    all_tool_calls: list[Dict[str, Any]] = [
        indexed_tool_calls[i] for i in sorted(indexed_tool_calls)
    ]
    all_tool_calls.extend(non_indexed_tool_calls)

    messages: list[Dict[str, Any]] = []
    if accumulated_content or accumulated_reasoning or all_tool_calls:
        result_dict: Dict[str, Any] = {"role": "assistant"}

        if accumulated_content:
            result_dict["content"] = accumulated_content

        if accumulated_reasoning:
            result_dict["reasoning_content"] = accumulated_reasoning

        if all_tool_calls:
            result_dict["tool_calls"] = all_tool_calls

        messages.append(result_dict)

    return {"messages": messages}


def _stream_output_messages(output: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    for i, message in enumerate(output.get("messages", [])):
        if role := _get_attr(message, "role"):
            yield f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_ROLE}", role

        yield from _message_content_attributes(
            i,
            _get_attr(message, "content"),
            _get_attr(message, "reasoning_content"),
        )

        if tool_calls := _get_attr(message, "tool_calls"):
            for j, tool_call in enumerate(tool_calls):
                if tc_id := _get_attr(tool_call, "id"):
                    yield (
                        f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{j}.{TOOL_CALL_ID}",
                        tc_id,
                    )
                function_obj = _get_attr(tool_call, "function", {})
                if fn_name := _get_attr(function_obj, "name"):
                    yield (
                        f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{j}.{TOOL_CALL_FUNCTION_NAME}",
                        fn_name,
                    )
                fn_args = _get_attr(function_obj, "arguments")
                if fn_args is not None:
                    yield (
                        f"{LLM_OUTPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{j}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                        fn_args,
                    )


class _ModelWrapper:
    def __init__(
        self, tracer: trace_api.Tracer, activation: SpanActivation = DEFAULT_ACTIVATION
    ) -> None:
        self._tracer = tracer
        self._activation = activation

    def run(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        arguments = _bind_arguments(wrapped, *args, **kwargs)

        model = instance
        model_name = model.name
        span_name = f"{model_name}.invoke"

        span = self._tracer.start_span(
            span_name,
            context=self._activation.get_current(),
            attributes={
                OPENINFERENCE_SPAN_KIND: LLM,
                **dict(_input_value_and_mime_type(arguments)),
                **dict(_llm_input_messages(arguments)),
                **dict(_llm_invocation_parameters(model, arguments)),
                **dict(get_attributes_from_context()),
            },
        )
        with self._activation.use_span(span, end_on_exit=True):
            span.set_attribute(LLM_MODEL_NAME, model.id)
            span.set_attribute(LLM_PROVIDER, model.provider)
            if llm_system := _get_llm_system(model):
                span.set_attribute(LLM_SYSTEM, llm_system)

            response = wrapped(*args, **kwargs)
            output_message = _parse_model_output(response)
            span.set_attributes(dict(_output_value_and_mime_type(output_message)))

            # Extract and set token usage from the response
            if hasattr(response, "response_usage") and response.response_usage:
                metrics = response.response_usage

                # Set token usage attributes
                cache_tokens = _cache_tokens_excluded_from_input(model, metrics)
                if prompt_tokens := (getattr(metrics, "input_tokens", None) or 0) + cache_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_PROMPT, prompt_tokens)

                if hasattr(metrics, "output_tokens") and metrics.output_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_COMPLETION, metrics.output_tokens)

                # Set cache-related tokens if available
                if hasattr(metrics, "cache_read_tokens") and metrics.cache_read_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, metrics.cache_read_tokens
                    )

                if hasattr(metrics, "cache_write_tokens") and metrics.cache_write_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, metrics.cache_write_tokens
                    )

                if (cost := getattr(metrics, "cost", None)) is not None:
                    span.set_attribute(LLM_COST_TOTAL, cost)

            span.set_status(trace_api.StatusCode.OK)
            return response

    def run_stream(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            yield from wrapped(*args, **kwargs)
            return

        arguments = _bind_arguments(wrapped, *args, **kwargs)
        model = instance
        model_name = model.name
        span_name = f"{model_name}.invoke_stream"

        span = self._tracer.start_span(
            span_name,
            context=self._activation.get_current(),
            attributes={
                OPENINFERENCE_SPAN_KIND: LLM,
                **dict(_input_value_and_mime_type(arguments)),
                **dict(_llm_invocation_parameters(model)),
                **dict(_llm_input_messages(arguments)),
                **dict(get_attributes_from_context()),
            },
        )
        with self._activation.use_span(span, end_on_exit=True):
            span.set_attribute(LLM_MODEL_NAME, model.id)
            span.set_attribute(LLM_PROVIDER, model.provider)
            if llm_system := _get_llm_system(model):
                span.set_attribute(LLM_SYSTEM, llm_system)
            # Token usage will be set after streaming completes based on final response

            responses = []
            for chunk in wrapped(*args, **kwargs):
                responses.append(chunk)
                yield chunk

            output_message_dict = _parse_model_output_stream(responses)
            output_message = json.dumps(output_message_dict)
            span.set_attribute(OUTPUT_MIME_TYPE, JSON)
            span.set_attribute(OUTPUT_VALUE, output_message)
            span.set_attributes(dict(_stream_output_messages(output_message_dict)))

            # Find the final response with complete metrics (last one with response_usage)
            final_response_with_metrics = None
            for response in reversed(responses):  # Check from last to first
                if hasattr(response, "response_usage") and response.response_usage:
                    final_response_with_metrics = response
                    break

            # Extract and set token usage from the final response
            if final_response_with_metrics and final_response_with_metrics.response_usage:
                metrics = final_response_with_metrics.response_usage

                # Set token usage attributes
                cache_tokens = _cache_tokens_excluded_from_input(model, metrics)
                if prompt_tokens := (getattr(metrics, "input_tokens", None) or 0) + cache_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_PROMPT, prompt_tokens)

                if hasattr(metrics, "output_tokens") and metrics.output_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_COMPLETION, metrics.output_tokens)

                # Set cache-related tokens if available
                if hasattr(metrics, "cache_read_tokens") and metrics.cache_read_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, metrics.cache_read_tokens
                    )

                if hasattr(metrics, "cache_write_tokens") and metrics.cache_write_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, metrics.cache_write_tokens
                    )

                if (cost := getattr(metrics, "cost", None)) is not None:
                    span.set_attribute(LLM_COST_TOTAL, cost)

            span.set_status(trace_api.StatusCode.OK)

    async def arun(
        self,
        wrapped: Callable[..., Awaitable[Any]],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)

        arguments = _bind_arguments(wrapped, *args, **kwargs)

        model = instance
        model_name = model.name
        span_name = f"{model_name}.ainvoke"

        span = self._tracer.start_span(
            span_name,
            context=self._activation.get_current(),
            attributes={
                OPENINFERENCE_SPAN_KIND: LLM,
                **dict(_input_value_and_mime_type(arguments)),
                **dict(_llm_invocation_parameters(model)),
                **dict(_llm_input_messages(arguments)),
                **dict(get_attributes_from_context()),
            },
        )
        with self._activation.use_span(span, end_on_exit=True):
            span.set_attribute(LLM_MODEL_NAME, model.id)
            span.set_attribute(LLM_PROVIDER, model.provider)
            if llm_system := _get_llm_system(model):
                span.set_attribute(LLM_SYSTEM, llm_system)

            response = await wrapped(*args, **kwargs)
            output_message = _parse_model_output(response)

            # Extract and set token usage from the response
            if hasattr(response, "response_usage") and response.response_usage:
                metrics = response.response_usage

                # Set token usage attributes
                cache_tokens = _cache_tokens_excluded_from_input(model, metrics)
                if prompt_tokens := (getattr(metrics, "input_tokens", None) or 0) + cache_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_PROMPT, prompt_tokens)

                if hasattr(metrics, "output_tokens") and metrics.output_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_COMPLETION, metrics.output_tokens)

                if hasattr(metrics, "total_tokens") and metrics.total_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_TOTAL, metrics.total_tokens + cache_tokens)

                # Set cache-related tokens if available
                if hasattr(metrics, "cache_read_tokens") and metrics.cache_read_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, metrics.cache_read_tokens
                    )

                if hasattr(metrics, "cache_write_tokens") and metrics.cache_write_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, metrics.cache_write_tokens
                    )

                if (cost := getattr(metrics, "cost", None)) is not None:
                    span.set_attribute(LLM_COST_TOTAL, cost)

            span.set_attributes(dict(_output_value_and_mime_type(output_message)))
            span.set_status(trace_api.StatusCode.OK)
            return response

    async def arun_stream(
        self,
        wrapped: Callable[..., Awaitable[Any]],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            async for response in wrapped(*args, **kwargs):  # type: ignore[attr-defined]
                yield response
            return

        arguments = _bind_arguments(wrapped, *args, **kwargs)

        model = instance
        model_name = model.name
        span_name = f"{model_name}.ainvoke_stream"

        span = self._tracer.start_span(
            span_name,
            context=self._activation.get_current(),
            attributes={
                OPENINFERENCE_SPAN_KIND: LLM,
                **dict(_input_value_and_mime_type(arguments)),
                **dict(_llm_invocation_parameters(model)),
                **dict(_llm_input_messages(arguments)),
                **dict(get_attributes_from_context()),
            },
        )
        with self._activation.use_span(span, end_on_exit=True):
            span.set_attribute(LLM_MODEL_NAME, model.id)
            span.set_attribute(LLM_PROVIDER, model.provider)
            if llm_system := _get_llm_system(model):
                span.set_attribute(LLM_SYSTEM, llm_system)
            # Token usage will be set after streaming completes based on final response

            responses = []
            async for chunk in wrapped(*args, **kwargs):  # type: ignore[attr-defined]
                responses.append(chunk)
                yield chunk

            output_message_dict = _parse_model_output_stream(responses)
            output_message = json.dumps(output_message_dict)
            span.set_attribute(OUTPUT_MIME_TYPE, JSON)
            span.set_attribute(OUTPUT_VALUE, output_message)
            span.set_attributes(dict(_stream_output_messages(output_message_dict)))

            # Find the final response with complete metrics (last one with response_usage)
            final_response_with_metrics = None
            for response in reversed(responses):  # Check from last to first
                if hasattr(response, "response_usage") and response.response_usage:
                    final_response_with_metrics = response
                    break

            # Extract and set token usage from the final response
            if final_response_with_metrics and final_response_with_metrics.response_usage:
                metrics = final_response_with_metrics.response_usage

                # Set token usage attributes
                cache_tokens = _cache_tokens_excluded_from_input(model, metrics)
                if prompt_tokens := (getattr(metrics, "input_tokens", None) or 0) + cache_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_PROMPT, prompt_tokens)

                if hasattr(metrics, "output_tokens") and metrics.output_tokens:
                    span.set_attribute(LLM_TOKEN_COUNT_COMPLETION, metrics.output_tokens)

                # Set cache-related tokens if available
                if hasattr(metrics, "cache_read_tokens") and metrics.cache_read_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, metrics.cache_read_tokens
                    )

                if hasattr(metrics, "cache_write_tokens") and metrics.cache_write_tokens:
                    span.set_attribute(
                        LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, metrics.cache_write_tokens
                    )

                if (cost := getattr(metrics, "cost", None)) is not None:
                    span.set_attribute(LLM_COST_TOTAL, cost)

            span.set_status(trace_api.StatusCode.OK)


# span attributes
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
SESSION_ID = SpanAttributes.SESSION_ID
LLM_TOOLS = SpanAttributes.LLM_TOOLS
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROMPTS = SpanAttributes.LLM_PROMPTS
LLM_COST_TOTAL = SpanAttributes.LLM_COST_TOTAL
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
LLM_FUNCTION_CALL = SpanAttributes.LLM_FUNCTION_CALL
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
USER_ID = SpanAttributes.USER_ID

# message attributes
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_NAME = MessageAttributes.MESSAGE_NAME
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS

# mime types
TEXT = OpenInferenceMimeTypeValues.TEXT.value
JSON = OpenInferenceMimeTypeValues.JSON.value

# tool attributes
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID

# span kinds
LLM = OpenInferenceSpanKindValues.LLM.value

LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE = (
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE
)
