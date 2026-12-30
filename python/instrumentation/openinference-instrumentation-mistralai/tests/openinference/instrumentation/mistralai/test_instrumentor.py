import asyncio
import gc
import json
from types import AsyncGeneratorType
from typing import (
    Any,
    Dict,
    Generator,
    List,
    Mapping,
    Optional,
    cast,
)

import pytest
import respx
from httpx import Response
from mistralai.client import Mistral
from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionResponse,
    CompletionEvent,
    Function,
    FunctionCall,
    FunctionName,
    ResponseFormat,
    SystemMessage,
    TextChunk,
    Tool,
    ToolCall,
    ToolChoice,
    ToolMessage,
    UserMessage,
)
from opentelemetry import trace as trace_api
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._importlib_metadata import entry_points
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import OITracer, using_attributes
from openinference.instrumentation.mistralai import MistralAIInstrumentor
from openinference.semconv.trace import (
    EmbeddingAttributes,
    MessageAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)


def remove_all_vcr_request_headers(request: Any) -> Any:
    """
    Removes all request headers.

    Example:
    ```
    @pytest.mark.vcr(
        before_record_response=remove_all_vcr_request_headers
    )
    def test_openai() -> None:
        # make request to OpenAI
    """
    request.headers.clear()
    return request


def remove_all_vcr_response_headers(response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Removes all response headers.

    Example:
    ```
    @pytest.mark.vcr(
        before_record_response=remove_all_vcr_response_headers
    )
    def test_openai() -> None:
        # make request to OpenAI
    """
    response["headers"] = {}
    return response


class TestInstrumentor:
    def test_entrypoint_for_opentelemetry_instrument(self) -> None:
        (instrumentor_entrypoint,) = entry_points(  # type: ignore[no-untyped-call,unused-ignore]
            group="opentelemetry_instrumentor", name="mistralai"
        )
        instrumentor = instrumentor_entrypoint.load()()
        assert isinstance(instrumentor, MistralAIInstrumentor)

    # Ensure we're using the common OITracer from common openinference-instrumentation pkg
    def test_oitracer(self) -> None:
        assert isinstance(MistralAIInstrumentor()._tracer, OITracer)


@pytest.mark.parametrize("use_context_attributes", [False, True])
def test_synchronous_chat_completions_emits_expected_span(
    use_context_attributes: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "a21b3c92f73642ccb6352ff9883c327b",
                "object": "chat.completion",
                "created": 1711044439,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "The 2018 FIFA World Cup was won by the French national team. They defeated Croatia 4-2 in the final, which took place on July 15, 2018, at the Luzhniki Stadium in Moscow, Russia. This was France's second World Cup title; they had previously won the tournament in 1998 when they hosted the event. Did you know that the 2018 World Cup was the first time the video assistant referee (VAR) system was used in a World Cup tournament? It played a significant role in several matches, helping referees make more accurate decisions by reviewing certain incidents.",  # noqa: E501
                            "tool_calls": None,
                        },
                        "finish_reason": "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 15, "total_tokens": 156, "completion_tokens": 141},
            },
        )
    )

    def mistral_chat() -> ChatCompletionResponse:
        return mistral_sync_client.chat.complete(
            model="mistral-large-latest",
            messages=[
                {
                    "content": "Who won the World Cup in 2018? Answer in one word, no punctuation.",
                    "role": "user",
                }
            ],
            temperature=0.1,
        )

    if use_context_attributes:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            tags=tags,
            prompt_template=prompt_template,
            prompt_template_version=prompt_template_version,
            prompt_template_variables=prompt_template_variables,
        ):
            response = mistral_chat()
    else:
        response = mistral_chat()
    choices: Optional[List[ChatCompletionChoice]] = response.choices
    assert choices is not None and len(choices) == 1
    assert choices[0].message is not None
    response_content = choices[0].message.content
    assert isinstance(response_content, str)
    assert "France" in response_content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.is_ok
    assert not span.status.description
    assert len(span.events) == 0

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-large-latest",
        "temperature": 0.1,
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2018? Answer in one word, no punctuation."
    )

    output_message_role = attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}")
    assert output_message_role == "assistant"
    assert isinstance(
        output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"),
        str,
    )
    assert "France" in output_message_content

    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 15
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 141
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 156
    assert attributes.pop(LLM_MODEL_NAME, None) == "mistral-large-latest"
    assert attributes.pop(LLM_FINISH_REASON, None) == "stop"
    assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.MISTRALAI.value
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.parametrize("use_context_attributes", [False, True])
def test_synchronous_chat_completions_with_tool_call_response_emits_expected_spans(
    use_context_attributes: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "6e8cf9abaac64c038c97e8db21e90567",
                "object": "chat.completion",
                "created": 1711062532,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_weather",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city": "San Francisco"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 96, "total_tokens": 119, "completion_tokens": 23},
            },
        )
    )

    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "finds the weather for a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city to find the weather for, e.g. 'London'",
                    }
                },
                "required": ["city"],
            },
        },
    }

    def mistral_chat() -> ChatCompletionResponse:
        return mistral_sync_client.chat.complete(
            model="mistral-large-latest",
            tool_choice="any",
            tools=[tool],
            messages=[
                {
                    "content": "What's the weather like in San Francisco?",
                    "role": "user",
                }
            ],
        )

    if use_context_attributes:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            tags=tags,
            prompt_template=prompt_template,
            prompt_template_version=prompt_template_version,
            prompt_template_variables=prompt_template_variables,
        ):
            response = mistral_chat()
    else:
        response = mistral_chat()
    choices: Optional[List[ChatCompletionChoice]] = response.choices
    assert choices is not None and len(choices) == 1
    assert choices[0].message is not None
    assert choices[0].message.content == ""

    assert (tool_calls := choices[0].message.tool_calls)
    assert len(tool_calls) == 1
    assert (tool_call := tool_calls[0])
    assert tool_call.function.name == "get_weather"
    assert tool_call.function.arguments == '{"city": "San Francisco"}'

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.is_ok
    assert not span.status.description
    assert len(span.events) == 0

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-large-latest",
        "tool_choice": "any",
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )
    assert "tools" not in invocation_parameters
    assert isinstance(tool_schema := attributes.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}"), str)
    assert json.loads(tool_schema) == tool

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "What's the weather like in San Francisco?"
    )

    output_message_role = attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}")
    assert output_message_role == "assistant"
    assert (
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}")
        == "call_weather"
    )
    assert (
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}")
        == "get_weather"
    )
    assert isinstance(
        function_arguments_json := attributes.pop(
            f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ),
        str,
    )
    assert json.loads(function_arguments_json) == {"city": "San Francisco"}

    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 96
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 23
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 119
    assert attributes.pop(LLM_MODEL_NAME, None) == "mistral-large-latest"
    assert attributes.pop(LLM_FINISH_REASON, None) == "tool_calls"
    assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.MISTRALAI.value
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.parametrize("use_context_attributes", [False, True])
def test_synchronous_chat_completions_with_tool_call_message_emits_expected_spans(
    use_context_attributes: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "55ef30fc9c13499f92c77214ff056e7f",
                "object": "chat.completion",
                "created": 1711066504,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "The weather in San Francisco is currently sunny.",
                            "tool_calls": None,
                        },
                        "finish_reason": "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 64, "total_tokens": 74, "completion_tokens": 10},
            },
        )
    )

    def mistral_chat() -> ChatCompletionResponse:
        return mistral_sync_client.chat.complete(
            model="mistral-large-latest",
            messages=[
                {
                    "content": "What's the weather like in San Francisco?",
                    "role": "user",
                },
                {
                    "content": "",
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "San Francisco"}',
                            }
                        }
                    ],
                },
                {"role": "tool", "name": "get_weather", "content": '{"weather_category": "sunny"}'},
            ],
        )

    if use_context_attributes:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            tags=tags,
            prompt_template=prompt_template,
            prompt_template_version=prompt_template_version,
            prompt_template_variables=prompt_template_variables,
        ):
            response = mistral_chat()
    else:
        response = mistral_chat()
    choices: Optional[List[ChatCompletionChoice]] = response.choices
    assert choices is not None and len(choices) == 1
    assert choices[0].message is not None
    assert choices[0].message.content == "The weather in San Francisco is currently sunny."

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.status.is_ok
    assert not span.status.description
    assert len(span.events) == 0

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-large-latest",
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "What's the weather like in San Francisco?"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}")
        == "get_weather"
    )
    assert (
        attributes.pop(
            f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        )
        == '{"city": "San Francisco"}'
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_ROLE}") == "tool"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_NAME}") == "get_weather"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_CONTENT}")
        == '{"weather_category": "sunny"}'
    )

    output_message_role = attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}")
    assert output_message_role == "assistant"
    assert isinstance(
        output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"),
        str,
    )
    assert output_message_content == "The weather in San Francisco is currently sunny."

    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 64
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 10
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 74
    assert attributes.pop(LLM_MODEL_NAME, None) == "mistral-large-latest"
    assert attributes.pop(LLM_FINISH_REASON, None) == "stop"
    assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.MISTRALAI.value
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.parametrize("use_context_attributes", [False, True])
def test_synchronous_chat_completions_emits_span_with_exception_event_on_error(
    use_context_attributes: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            401,
            json={"message": "Unauthorized", "request_id": "2387442eca7ad4280697667d25a36f14"},
        )
    )

    def mistral_chat() -> ChatCompletionResponse:
        return mistral_sync_client.chat.complete(
            model="mistral-large-latest",
            messages=[
                {
                    "content": "Who won the World Cup in 2018? Answer in one word, no punctuation.",
                    "role": "user",
                }
            ],
            temperature=0.1,
        )

    with pytest.raises(Exception):
        if use_context_attributes:
            with using_attributes(
                session_id=session_id,
                user_id=user_id,
                metadata=metadata,
                tags=tags,
                prompt_template=prompt_template,
                prompt_template_version=prompt_template_version,
                prompt_template_variables=prompt_template_variables,
            ):
                mistral_chat()
        else:
            mistral_chat()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert not span.status.is_ok
    assert isinstance(span.status.description, str)
    assert "Unauthorized" in span.status.description
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "exception"

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-large-latest",
        "temperature": 0.1,
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2018? Answer in one word, no punctuation."
    )
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("use_context_attributes", [False, True])
async def test_asynchronous_chat_completions_emits_expected_span(
    use_context_attributes: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "a21b3c92f73642ccb6352ff9883c327b",
                "object": "chat.completion",
                "created": 1711044439,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "The 2018 FIFA World Cup was won by the French national team. They defeated Croatia 4-2 in the final, which took place on July 15, 2018, at the Luzhniki Stadium in Moscow, Russia. This was France's second World Cup title; they had previously won the tournament in 1998 when they hosted the event. Did you know that the 2018 World Cup was the first time the video assistant referee (VAR) system was used in a World Cup tournament? It played a significant role in several matches, helping referees make more accurate decisions by reviewing certain incidents.",  # noqa: E501
                            "tool_calls": None,
                        },
                        "finish_reason": "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 15, "total_tokens": 156, "completion_tokens": 141},
            },
        )
    )

    async def mistral_chat() -> ChatCompletionResponse:
        return await mistral_sync_client.chat.complete_async(
            model="mistral-large-latest",
            messages=[
                {
                    "content": "Who won the World Cup in 2018? Answer in one word, no punctuation.",
                    "role": "user",
                }
            ],
            temperature=0.1,
        )

    if use_context_attributes:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            tags=tags,
            prompt_template=prompt_template,
            prompt_template_version=prompt_template_version,
            prompt_template_variables=prompt_template_variables,
        ):
            response = await mistral_chat()
    else:
        response = await mistral_chat()
    choices: Optional[List[ChatCompletionChoice]] = response.choices
    assert choices is not None and len(choices) == 1
    assert choices[0].message is not None
    response_content = choices[0].message.content
    assert isinstance(response_content, str)
    assert "France" in response_content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.is_ok
    assert not span.status.description
    assert len(span.events) == 0

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-large-latest",
        "temperature": 0.1,
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2018? Answer in one word, no punctuation."
    )

    output_message_role = attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}")
    assert output_message_role == "assistant"
    assert isinstance(
        output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"),
        str,
    )
    assert "France" in output_message_content

    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 15
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 141
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 156
    assert attributes.pop(LLM_MODEL_NAME, None) == "mistral-large-latest"
    assert attributes.pop(LLM_FINISH_REASON, None) == "stop"
    assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.MISTRALAI.value
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("use_context_attributes", [False, True])
async def test_asynchronous_chat_completions_emits_span_with_exception_event_on_error(
    use_context_attributes: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            401,
            json={"message": "Unauthorized", "request_id": "2387442eca7ad4280697667d25a36f14"},
        )
    )

    async def mistral_chat() -> ChatCompletionResponse:
        return await mistral_sync_client.chat.complete_async(
            model="mistral-large-latest",
            messages=[
                {
                    "content": "Who won the World Cup in 2018? Answer in one word, no punctuation.",
                    "role": "user",
                }
            ],
            temperature=0.1,
        )

    with pytest.raises(Exception):
        if use_context_attributes:
            with using_attributes(
                session_id=session_id,
                user_id=user_id,
                metadata=metadata,
                tags=tags,
                prompt_template=prompt_template,
                prompt_template_version=prompt_template_version,
                prompt_template_variables=prompt_template_variables,
            ):
                await mistral_chat()
        else:
            await mistral_chat()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert not span.status.is_ok
    assert isinstance(span.status.description, str)
    assert "Unauthorized" in span.status.description
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "exception"

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-large-latest",
        "temperature": 0.1,
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2018? Answer in one word, no punctuation."
    )
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=remove_all_vcr_request_headers,
)
@pytest.mark.parametrize("use_context_attributes", [False, True])
def test_synchronous_streaming_chat_completions_emits_expected_span(
    use_context_attributes: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    def mistral_stream() -> Generator[CompletionEvent, None, None]:
        mistral_client = Mistral(api_key="redacted")
        return mistral_client.chat.stream(  # type: ignore
            model="mistral-small-latest",
            messages=[
                {
                    "content": (
                        "Who won the World Cup in 2018? Answer in three word, "
                        "three words no punctuation."
                    ),
                    "role": "user",
                }
            ],
            temperature=0.1,
        )

    if use_context_attributes:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            tags=tags,
            prompt_template=prompt_template,
            prompt_template_version=prompt_template_version,
            prompt_template_variables=prompt_template_variables,
        ):
            response_stream = mistral_stream()
    else:
        response_stream = mistral_stream()
    response_content = ""
    for chunk in response_stream:
        if chunk_content := chunk.data.choices[0].delta.content:
            if isinstance(chunk_content, str):
                response_content += chunk_content

    assert (
        response_content == "France won World Cup"  # noqa: E501
    )  # noqa: E501

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.is_ok
    assert not span.status.description
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "First Token Stream Event"

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-small-latest",
        "temperature": 0.1,
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2018? Answer in three word, three words no punctuation."
    )

    output_message_role = attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}")
    assert output_message_role == "assistant"
    assert isinstance(
        output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"),
        str,
    )
    assert "France" in output_message_content

    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 26
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 4
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 30
    assert attributes.pop(LLM_MODEL_NAME, None) == "mistral-small-latest"
    assert attributes.pop(LLM_FINISH_REASON, None) == "stop"
    assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.MISTRALAI.value
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=remove_all_vcr_request_headers,
)
@pytest.mark.asyncio
@pytest.mark.parametrize("use_context_attributes", [False, True])
async def test_asynchronous_streaming_chat_completions_emits_expected_span(
    use_context_attributes: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    mistral_client = Mistral(api_key="redacted")

    async def get_response_stream():  # type: ignore
        return await mistral_client.chat.stream_async(
            model="mistral-small-latest",
            messages=[
                {
                    "content": (
                        "Who won the World Cup in 2018? Answer in three words, no punctuation."
                    ),
                    "role": "user",
                }
            ],
            temperature=0.1,
        )

    if use_context_attributes:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            tags=tags,
            prompt_template=prompt_template,
            prompt_template_version=prompt_template_version,
            prompt_template_variables=prompt_template_variables,
        ):
            response_stream = await get_response_stream()  # type: ignore
    else:
        response_stream = await get_response_stream()  # type: ignore

    assert isinstance(response_stream, AsyncGeneratorType)
    response_content = ""
    async for chunk in response_stream:
        if chunk_content := chunk.data.choices[0].delta.content:
            response_content += chunk_content

    assert (
        response_content == "France won"  # noqa: E501
    )  # noqa: E501

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.is_ok
    assert not span.status.description
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "First Token Stream Event"

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-small-latest",
        "temperature": 0.1,
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2018? Answer in three words, no punctuation."
    )

    output_message_role = attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}")
    assert output_message_role == "assistant"
    assert isinstance(
        output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"),
        str,
    )
    assert "France" in output_message_content

    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 24
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 2
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 26
    assert attributes.pop(LLM_MODEL_NAME, None) == "mistral-small-latest"
    assert attributes.pop(LLM_FINISH_REASON, None) == "stop"
    assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.MISTRALAI.value
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=remove_all_vcr_request_headers,
)
@pytest.mark.parametrize("use_context_attributes", [False, True])
def test_synchronous_streaming_chat_completions_with_tool_call_response_emits_expected_spans(
    use_context_attributes: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "finds the weather for a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city to find the weather for, e.g. 'London'",
                    }
                },
                "required": ["city"],
            },
        },
    }
    mistral = Mistral(api_key="redacted")

    def mistral_chat() -> Generator[CompletionEvent, None, None]:
        return mistral.chat.stream(  # type: ignore[return-value]
            model="mistral-small-latest",
            tool_choice="any",
            tools=[tool],
            messages=[
                {
                    "content": "What's the weather like in San Francisco?",
                    "role": "user",
                }
            ],
        )

    if use_context_attributes:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            tags=tags,
            prompt_template=prompt_template,
            prompt_template_version=prompt_template_version,
            prompt_template_variables=prompt_template_variables,
        ):
            response_stream = mistral_chat()
    else:
        response_stream = mistral_chat()

    tool_call_ids: List[Optional[str]] = []
    for chunk in response_stream:
        delta = chunk.data.choices[0].delta
        assert not delta.content
        if tool_calls := delta.tool_calls:
            tool_call = tool_calls[0]
            tool_call_ids.append(tool_call.id)
            assert tool_call.function.name == "get_weather"
            assert tool_call.function.arguments == '{"city": "San Francisco"}'

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.is_ok
    assert not span.status.description
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "First Token Stream Event"

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert isinstance(invocation_parameters_str := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    explicit_invocation_parameters = {
        "model": "mistral-small-latest",
        "tool_choice": "any",
    }
    invocation_parameters = json.loads(invocation_parameters_str)
    assert all(
        invocation_parameters[key] == explicit_invocation_parameters[key]
        for key in explicit_invocation_parameters
    )
    assert "tools" not in invocation_parameters
    assert isinstance(tool_schema := attributes.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}"), str)
    assert json.loads(tool_schema) == tool

    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "What's the weather like in San Francisco?"
    )

    output_message_role = attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}")
    assert output_message_role == "assistant"
    assert isinstance(
        tool_call_id := attributes.pop(
            f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}"
        ),
        str,
    )
    assert tool_call_id == tool_call_ids[0]
    assert (
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}")
        == "get_weather"
    )
    assert isinstance(
        function_arguments_json := attributes.pop(
            f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ),
        str,
    )
    assert json.loads(function_arguments_json) == {"city": "San Francisco"}

    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 96
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 23
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 119
    assert attributes.pop(LLM_MODEL_NAME, None) == "mistral-small-latest"
    assert attributes.pop(LLM_FINISH_REASON, None) == "tool_calls"
    assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.MISTRALAI.value
    if use_context_attributes:
        _check_context_attributes(
            attributes,
            session_id,
            user_id,
            metadata,
            tags,
            prompt_template,
            prompt_template_version,
            prompt_template_variables,
        )
    assert attributes == {}  # test should account for all span attributes


def _sse_body(contents: List[str]) -> bytes:
    events = [
        {
            "id": "stream-early-exit",
            "object": "chat.completion.chunk",
            "created": 1724786681,
            "model": "mistral-small-latest",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": "stop" if i == len(contents) - 1 else None,
                }
            ],
        }
        for i, content in enumerate(contents)
    ]
    lines = [f"data: {json.dumps(event)}\n\n" for event in events] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


def _mock_stream_response(respx_mock: Any) -> None:
    respx_mock.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_body(["France", " won", " the", " World", " Cup"]),
        )
    )


_STREAM_MESSAGES = [{"role": "user", "content": "Who won the World Cup in 2018?"}]


def test_synchronous_stream_abandoned_after_partial_iteration_ends_span(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    _mock_stream_response(respx_mock)
    stream = mistral_sync_client.chat.stream(
        model="mistral-small-latest",
        messages=_STREAM_MESSAGES,  # type: ignore[arg-type]
    )
    for i, _ in enumerate(stream):
        if i == 1:
            break
    del stream
    gc.collect()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == trace_api.StatusCode.UNSET
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes[OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attributes[f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"] == "France won"


def test_synchronous_stream_abandoned_before_iteration_ends_span(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    _mock_stream_response(respx_mock)
    stream = mistral_sync_client.chat.stream(
        model="mistral-small-latest",
        messages=_STREAM_MESSAGES,  # type: ignore[arg-type]
    )
    del stream
    gc.collect()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == trace_api.StatusCode.UNSET


def test_synchronous_stream_used_as_context_manager_is_traced(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    _mock_stream_response(respx_mock)
    with mistral_sync_client.chat.stream(
        model="mistral-small-latest",
        messages=_STREAM_MESSAGES,  # type: ignore[arg-type]
    ) as stream:
        content = "".join(chunk.data.choices[0].delta.content for chunk in stream)
    assert content == "France won the World Cup"

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.is_ok
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes[f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"] == "France won the World Cup"


def test_synchronous_stream_context_manager_exited_early_ends_span(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    _mock_stream_response(respx_mock)
    with mistral_sync_client.chat.stream(
        model="mistral-small-latest",
        messages=_STREAM_MESSAGES,  # type: ignore[arg-type]
    ) as stream:
        for i, _ in enumerate(stream):
            if i == 1:
                break

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == trace_api.StatusCode.UNSET
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes[f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"] == "France won"


@pytest.mark.asyncio
async def test_asynchronous_stream_closed_early_ends_span(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    _mock_stream_response(respx_mock)
    stream = await mistral_sync_client.chat.stream_async(
        model="mistral-small-latest",
        messages=_STREAM_MESSAGES,  # type: ignore[arg-type]
    )
    i = 0
    async for _ in stream:
        if i == 1:
            break
        i += 1
    await stream.aclose()  # type: ignore[attr-defined]

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == trace_api.StatusCode.UNSET
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes[f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"] == "France won"


@pytest.mark.parametrize(
    "finish_reason",
    ["stop", "length", "model_length", "error", "tool_calls"],
)
def test_finish_reason_values(
    finish_reason: str,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "test_id",
                "object": "chat.completion",
                "created": 1711044439,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "hi",
                            "tool_calls": None,
                        },
                        "finish_reason": finish_reason,
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 10, "completion_tokens": 5},
            },
        )
    )

    mistral_sync_client.chat.complete(
        model="mistral-large-latest",
        messages=[{"content": "hello", "role": "user"}],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, AttributeValue], spans[0].attributes))
    assert attributes.get(LLM_FINISH_REASON) == finish_reason


def test_messages_passed_as_sdk_models_are_recorded(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "test_id",
                "object": "chat.completion",
                "created": 1711044439,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "It is sunny in Paris."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 10, "completion_tokens": 5},
            },
        )
    )

    mistral_sync_client.chat.complete(
        model="mistral-large-latest",
        messages=[
            SystemMessage(content="You are a weather assistant."),
            UserMessage(content="What is the weather in Paris?"),
            AssistantMessage(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        function=FunctionCall(name="get_weather", arguments='{"city": "Paris"}'),
                    )
                ],
            ),
            ToolMessage(content="sunny", tool_call_id="call_1", name="get_weather"),
        ],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, AttributeValue], spans[0].attributes))
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "You are a weather assistant."
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}")
        == "What is the weather in Paris?"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_ROLE}") == "assistant"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}") == "call_1"
    )
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}")
        == "get_weather"
    )
    assert (
        attributes.pop(
            f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        )
        == '{"city": "Paris"}'
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_ROLE}") == "tool"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_CONTENT}") == "sunny"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_NAME}") == "get_weather"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_TOOL_CALL_ID}") == "call_1"
    input_messages = json.loads(cast(str, attributes.pop(INPUT_VALUE)))["messages"]
    assert len(input_messages) == 4
    assert input_messages[0] == {"content": "You are a weather assistant.", "role": "system"}
    assert input_messages[1] == {"content": "What is the weather in Paris?", "role": "user"}
    assert input_messages[2]["role"] == "assistant"
    assert input_messages[2]["content"] == ""
    assert [
        (tool_call["id"], tool_call["function"]) for tool_call in input_messages[2]["tool_calls"]
    ] == [("call_1", {"name": "get_weather", "arguments": '{"city": "Paris"}'})]
    assert input_messages[3] == {
        "content": "sunny",
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "get_weather",
    }
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    invocation_parameters = json.loads(cast(str, attributes.pop(LLM_INVOCATION_PARAMETERS)))
    assert invocation_parameters["model"] == "mistral-large-latest"
    assert invocation_parameters["stream"] is False
    assert "messages" not in invocation_parameters
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "It is sunny in Paris."
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 5
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 5
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 10
    assert attributes.pop(LLM_MODEL_NAME) == "mistral-large-latest"
    assert attributes.pop(LLM_FINISH_REASON) == "stop"
    assert attributes.pop(LLM_PROVIDER) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM) == OpenInferenceLLMSystemValues.MISTRALAI.value
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert attributes == {}  # test should account for all span attributes


_CHAT_COMPLETION_RESPONSE = {
    "id": "test_id",
    "object": "chat.completion",
    "created": 1711044439,
    "model": "mistral-large-latest",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "It is sunny in Paris."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "total_tokens": 10, "completion_tokens": 5},
}
_TOOL_CALL = ToolCall(
    id="call_1",
    type="function",
    index=0,
    function=FunctionCall(name="get_weather", arguments='{"city": "Paris"}'),
)


@pytest.mark.parametrize(
    "messages, expected_input_message_attributes, expected_input_messages",
    [
        pytest.param(
            (SystemMessage(content="be brief"), UserMessage(content="hi")),
            {
                f"0.{MessageAttributes.MESSAGE_ROLE}": "system",
                f"0.{MessageAttributes.MESSAGE_CONTENT}": "be brief",
                f"1.{MessageAttributes.MESSAGE_ROLE}": "user",
                f"1.{MessageAttributes.MESSAGE_CONTENT}": "hi",
            },
            [{"content": "be brief", "role": "system"}, {"content": "hi", "role": "user"}],
            id="tuple_of_models",
        ),
        pytest.param(
            [{"role": "assistant", "content": "", "tool_calls": [_TOOL_CALL]}],
            {
                f"0.{MessageAttributes.MESSAGE_ROLE}": "assistant",
                (
                    f"0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_ID}"
                ): "call_1",
                (
                    f"0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
                    f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
                ): "get_weather",
                (
                    f"0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
                    f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
                ): '{"city": "Paris"}',
            },
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                            "id": "call_1",
                            "type": "function",
                            "index": 0,
                        }
                    ],
                }
            ],
            id="dict_message_with_model_tool_call",
        ),
        pytest.param(
            [{"role": "user", "content": [TextChunk(text="hi")]}],
            {
                f"0.{MessageAttributes.MESSAGE_ROLE}": "user",
                f"0.{MessageAttributes.MESSAGE_CONTENT}": '[{"text": "hi", "type": "text"}]',
            },
            [{"role": "user", "content": [{"text": "hi", "type": "text"}]}],
            id="dict_message_with_model_chunks",
        ),
    ],
)
def test_sdk_models_nested_in_messages_are_recorded(
    messages: Any,
    expected_input_message_attributes: Dict[str, AttributeValue],
    expected_input_messages: List[Dict[str, Any]],
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(200, json=_CHAT_COMPLETION_RESPONSE)
    )

    mistral_sync_client.chat.complete(model="mistral-large-latest", messages=messages)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, AttributeValue], spans[0].attributes))
    prefix = f"{LLM_INPUT_MESSAGES}."
    input_message_attributes = {
        key.removeprefix(prefix): value
        for key, value in attributes.items()
        if key.startswith(prefix)
    }
    assert input_message_attributes == expected_input_message_attributes
    assert json.loads(cast(str, attributes[INPUT_VALUE]))["messages"] == expected_input_messages


def test_sdk_model_request_parameters_are_recorded_as_json(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(200, json=_CHAT_COMPLETION_RESPONSE)
    )

    mistral_sync_client.chat.complete(
        model="mistral-large-latest",
        messages=[UserMessage(content="What is the weather in Paris?")],
        response_format=ResponseFormat(type="json_object"),
        tools=[Tool(type="function", function=Function(name="get_weather", parameters={}))],
        tool_choice=ToolChoice(type="function", function=FunctionName(name="get_weather")),
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, AttributeValue], spans[0].attributes))
    invocation_parameters = json.loads(cast(str, attributes[LLM_INVOCATION_PARAMETERS]))
    assert invocation_parameters["response_format"] == {"type": "json_object"}
    assert invocation_parameters["tool_choice"] == {
        "function": {"name": "get_weather"},
        "type": "function",
    }
    input_value = json.loads(cast(str, attributes[INPUT_VALUE]))
    assert input_value["tools"] == [
        {"function": {"name": "get_weather", "parameters": {}}, "type": "function"}
    ]


def test_unset_request_parameters_are_not_recorded(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "test_id",
                "object": "chat.completion",
                "created": 1711044439,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 10, "completion_tokens": 5},
            },
        )
    )

    mistral_sync_client.chat.complete(
        model="mistral-large-latest",
        messages=[{"content": "hello", "role": "user"}],
        temperature=0.1,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, AttributeValue], spans[0].attributes))
    invocation_parameters = json.loads(cast(str, attributes[LLM_INVOCATION_PARAMETERS]))
    assert invocation_parameters == {
        "model": "mistral-large-latest",
        "temperature": 0.1,
        "stream": False,
    }
    input_value = json.loads(cast(str, attributes[INPUT_VALUE]))
    assert input_value == {
        "model": "mistral-large-latest",
        "messages": [{"content": "hello", "role": "user"}],
        "temperature": 0.1,
        "stream": False,
    }


def test_explicit_none_request_parameters_match_the_request_body(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    route = respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "test_id",
                "object": "chat.completion",
                "created": 1711044439,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 10, "completion_tokens": 5},
            },
        )
    )

    mistral_sync_client.chat.complete(
        model="mistral-large-latest",
        messages=[{"content": "hello", "role": "user"}],
        max_tokens=None,
        safe_prompt=None,
    )

    request_body = json.loads(route.calls.last.request.content)
    assert request_body == {
        "model": "mistral-large-latest",
        "messages": [{"content": "hello", "role": "user"}],
        "max_tokens": None,
        "stream": False,
    }
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, AttributeValue], spans[0].attributes))
    assert json.loads(cast(str, attributes[INPUT_VALUE])) == request_body
    assert json.loads(cast(str, attributes[LLM_INVOCATION_PARAMETERS])) == {
        "model": "mistral-large-latest",
        "max_tokens": None,
        "stream": False,
    }


def _assert_interrupted_span(
    in_memory_span_exporter: InMemorySpanExporter,
    expected_type: str,
    expected_message: str,
    *,
    stream: bool = False,
) -> None:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert span.status.description == f"{expected_type}: {expected_message}"
    assert len(span.events) == 1
    assert span.events[0].name == "exception"

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    invocation_parameters = json.loads(cast(str, attributes.pop(LLM_INVOCATION_PARAMETERS)))
    assert invocation_parameters == {
        "model": "mistral-large-latest",
        "stream": stream,
    }
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hello"
    assert attributes == {}  # test should account for all span attributes


def test_sync_chat_completion_ends_span_on_keyboard_interrupt(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    def _raise_interrupt(_request: Any) -> Any:
        raise KeyboardInterrupt("interrupted")

    respx.post("https://api.mistral.ai/v1/chat/completions").mock(side_effect=_raise_interrupt)

    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        mistral_sync_client.chat.complete(
            model="mistral-large-latest",
            messages=[{"role": "user", "content": "hello"}],
        )

    _assert_interrupted_span(
        in_memory_span_exporter,
        expected_type="KeyboardInterrupt",
        expected_message="interrupted",
    )


@pytest.mark.asyncio
async def test_async_chat_completion_ends_span_on_cancellation(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    def _raise_cancelled(_request: Any) -> Any:
        raise asyncio.CancelledError("cancelled")

    respx.post("https://api.mistral.ai/v1/chat/completions").mock(side_effect=_raise_cancelled)

    with pytest.raises(asyncio.CancelledError, match="cancelled"):
        await mistral_sync_client.chat.complete_async(
            model="mistral-large-latest",
            messages=[{"role": "user", "content": "hello"}],
        )

    _assert_interrupted_span(
        in_memory_span_exporter,
        expected_type="CancelledError",
        expected_message="cancelled",
    )


def test_sync_stream_ends_span_on_keyboard_interrupt(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    def _interrupting_chunks() -> Generator[bytes, None, None]:
        yield (
            b'data: {"id":"1","object":"chat.completion.chunk","created":1,'
            b'"model":"mistral-large-latest","choices":[{"index":0,'
            b'"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
        )
        raise KeyboardInterrupt("stream interrupted")

    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_interrupting_chunks(),
        )
    )

    stream = mistral_sync_client.chat.stream(
        model="mistral-large-latest",
        messages=[{"role": "user", "content": "hello"}],
    )
    with pytest.raises(KeyboardInterrupt, match="stream interrupted"):
        list(stream)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert span.status.description == "KeyboardInterrupt: stream interrupted"
    assert [e.name for e in span.events] == ["First Token Stream Event", "exception"]

    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert json.loads(cast(str, attributes.pop(LLM_INVOCATION_PARAMETERS))) == {
        "model": "mistral-large-latest",
        "stream": True,
    }
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hello"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hi"
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert attributes.pop(LLM_MODEL_NAME) == "mistral-large-latest"
    assert attributes.pop(LLM_PROVIDER) == OpenInferenceLLMProviderValues.MISTRALAI.value
    assert attributes.pop(LLM_SYSTEM) == OpenInferenceLLMSystemValues.MISTRALAI.value
    assert attributes == {}  # test should account for all span attributes


@pytest.mark.asyncio
async def test_async_stream_ends_span_on_cancellation(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: Any,
) -> None:
    def _raise_cancelled(_request: Any) -> Any:
        raise asyncio.CancelledError("stream cancelled")

    respx.post("https://api.mistral.ai/v1/chat/completions").mock(side_effect=_raise_cancelled)

    stream = await mistral_sync_client.chat.stream_async(
        model="mistral-large-latest",
        messages=[{"role": "user", "content": "hello"}],
    )
    with pytest.raises(asyncio.CancelledError, match="stream cancelled"):
        async for _ in stream:
            pass

    _assert_interrupted_span(
        in_memory_span_exporter,
        expected_type="CancelledError",
        expected_message="stream cancelled",
        stream=True,
    )


def _check_context_attributes(
    attributes: Dict[str, Any],
    session_id: str,
    user_id: str,
    metadata: Dict[str, Any],
    tags: List[str],
    prompt_template: str,
    prompt_template_version: str,
    prompt_template_variables: Dict[str, Any],
) -> None:
    assert attributes.pop(SESSION_ID, None) == session_id
    assert attributes.pop(USER_ID, None) == user_id
    attr_metadata = attributes.pop(METADATA, None)
    assert attr_metadata is not None
    assert isinstance(attr_metadata, str)  # must be json string
    metadata_dict = json.loads(attr_metadata)
    assert metadata_dict == metadata
    attr_tags = attributes.pop(TAG_TAGS, None)
    assert attr_tags is not None
    assert len(attr_tags) == len(tags)
    assert list(attr_tags) == tags
    assert attributes.pop(SpanAttributes.LLM_PROMPT_TEMPLATE, None) == prompt_template
    assert (
        attributes.pop(SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION, None) == prompt_template_version
    )
    assert attributes.pop(SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES, None) == json.dumps(
        prompt_template_variables
    )


@pytest.fixture()
def session_id() -> str:
    return "my-test-session-id"


@pytest.fixture()
def user_id() -> str:
    return "my-test-user-id"


@pytest.fixture()
def metadata() -> Dict[str, Any]:
    return {
        "test-int": 1,
        "test-str": "string",
        "test-list": [1, 2, 3],
        "test-dict": {
            "key-1": "val-1",
            "key-2": "val-2",
        },
    }


@pytest.fixture()
def tags() -> List[str]:
    return ["tag-1", "tag-2"]


@pytest.fixture
def prompt_template() -> str:
    return (
        "This is a test prompt template with int {var_int}, "
        "string {var_string}, and list {var_list}"
    )


@pytest.fixture
def prompt_template_version() -> str:
    return "v1.0"


@pytest.fixture
def prompt_template_variables() -> Dict[str, Any]:
    return {
        "var_int": 1,
        "var_str": "2",
        "var_list": [1, 2, 3],
    }


@pytest.fixture(scope="module")
def mistral_sync_client() -> Mistral:
    return Mistral(api_key="123")


@pytest.fixture(scope="module")
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture(scope="module")
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> trace_api.TracerProvider:
    resource = Resource(attributes={})
    tracer_provider = trace_sdk.TracerProvider(resource=resource)
    span_processor = SimpleSpanProcessor(span_exporter=in_memory_span_exporter)
    tracer_provider.add_span_processor(span_processor=span_processor)
    return tracer_provider


@pytest.fixture(autouse=True)
def instrument(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Generator[None, None, None]:
    MistralAIInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    MistralAIInstrumentor().uninstrument()
    in_memory_span_exporter.clear()


OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
INPUT_VALUE = SpanAttributes.INPUT_VALUE
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROMPTS = SpanAttributes.LLM_PROMPTS
LLM_TOOLS = SpanAttributes.LLM_TOOLS
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
MESSAGE_NAME = MessageAttributes.MESSAGE_NAME
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
EMBEDDING_EMBEDDINGS = SpanAttributes.EMBEDDING_EMBEDDINGS
EMBEDDING_MODEL_NAME = SpanAttributes.EMBEDDING_MODEL_NAME
EMBEDDING_VECTOR = EmbeddingAttributes.EMBEDDING_VECTOR
EMBEDDING_TEXT = EmbeddingAttributes.EMBEDDING_TEXT
SESSION_ID = SpanAttributes.SESSION_ID
USER_ID = SpanAttributes.USER_ID
METADATA = SpanAttributes.METADATA
TAG_TAGS = SpanAttributes.TAG_TAGS
