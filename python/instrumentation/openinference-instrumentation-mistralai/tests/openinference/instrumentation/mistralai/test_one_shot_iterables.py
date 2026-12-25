import json
from typing import Any, Dict, Iterator, List

import pytest
from httpx import Response
from mistralai.client import Mistral
from mistralai.client.models import UserMessage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.instrumentation.mistralai._utils import _materialize_one_shot_iterables
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

_MESSAGE = {"role": "user", "content": "weather?"}
_TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{}"},
}
_TOOL = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
_RESPONSE = {
    "id": "test_id",
    "object": "chat.completion",
    "created": 1711044439,
    "model": "mistral-large-latest",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "sunny"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "total_tokens": 2, "completion_tokens": 1},
}


_INPUT = SpanAttributes.LLM_INPUT_MESSAGES
_OUTPUT = SpanAttributes.LLM_OUTPUT_MESSAGES
_ROLE = MessageAttributes.MESSAGE_ROLE
_CONTENT = MessageAttributes.MESSAGE_CONTENT
_CALL = f"{_INPUT}.1.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
_EXPECTED_ATTRIBUTES: Dict[str, Any] = {
    SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
    SpanAttributes.LLM_PROVIDER: OpenInferenceLLMProviderValues.MISTRALAI.value,
    SpanAttributes.LLM_SYSTEM: OpenInferenceLLMSystemValues.MISTRALAI.value,
    SpanAttributes.LLM_MODEL_NAME: "mistral-large-latest",
    SpanAttributes.LLM_FINISH_REASON: "stop",
    SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
    SpanAttributes.OUTPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
    f"{_INPUT}.0.{_ROLE}": "user",
    f"{_INPUT}.0.{_CONTENT}": "weather?",
    f"{_INPUT}.1.{_ROLE}": "assistant",
    f"{_CALL}.{ToolCallAttributes.TOOL_CALL_ID}": "call_1",
    f"{_CALL}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_weather",
    f"{_CALL}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}": "{}",
    f"{_INPUT}.2.{_ROLE}": "tool",
    f"{_INPUT}.2.{_CONTENT}": "sunny",
    f"{_INPUT}.2.{MessageAttributes.MESSAGE_TOOL_CALL_ID}": "call_1",
    f"{_OUTPUT}.0.{_ROLE}": "assistant",
    f"{_OUTPUT}.0.{_CONTENT}": "sunny",
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 1,
    SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 1,
    SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 2,
}


def _one_shot(*items: Any) -> Iterator[Any]:
    return (item for item in items)


def _request_arguments() -> Dict[str, Any]:
    assistant = {"role": "assistant", "content": "", "tool_calls": _one_shot(_TOOL_CALL)}
    tool = {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
    return {
        "messages": _one_shot(_MESSAGE, assistant, tool),
        "tools": _one_shot(_TOOL),
    }


def _assert_sent_and_recorded(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    body = json.loads(respx_mock.calls.last.request.content)
    assert [message["role"] for message in body["messages"]] == ["user", "assistant", "tool"]
    assert body["messages"][1]["tool_calls"][0]["id"] == "call_1"
    assert body["tools"][0]["function"]["name"] == "get_weather"
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    for key, value in _EXPECTED_ATTRIBUTES.items():
        assert attributes.pop(key) == value, key
    schema = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    assert json.loads(str(attributes.pop(schema))) == _TOOL
    # Their exact contents differ between the streaming and non-streaming calls.
    for key in (
        SpanAttributes.INPUT_VALUE,
        SpanAttributes.LLM_INVOCATION_PARAMETERS,
        SpanAttributes.OUTPUT_VALUE,
    ):
        assert attributes.pop(key), key
    assert not attributes


@pytest.mark.parametrize("resource", ["chat", "agents"])
def test_one_shot_arguments_reach_the_provider(
    resource: str,
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = Mistral(api_key="123")
    target = {"model": "mistral-large-latest"} if resource == "chat" else {"agent_id": "ag_1"}
    path = "chat" if resource == "chat" else "agents"
    respx_mock.post(f"https://api.mistral.ai/v1/{path}/completions").mock(
        return_value=Response(200, json=_RESPONSE)
    )

    getattr(client, resource).complete(**target, **_request_arguments())

    _assert_sent_and_recorded(respx_mock, in_memory_span_exporter)


async def test_one_shot_arguments_reach_the_provider_async(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(200, json=_RESPONSE)
    )

    await Mistral(api_key="123").chat.complete_async(
        model="mistral-large-latest", **_request_arguments()
    )

    _assert_sent_and_recorded(respx_mock, in_memory_span_exporter)


@pytest.mark.parametrize("method", ["stream", "stream_async"])
async def test_one_shot_arguments_reach_the_provider_when_streaming(
    method: str,
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    chunk = {
        "id": "test_id",
        "model": "mistral-large-latest",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "sunny"},
                "finish_reason": "stop",
            }
        ],
        "usage": _RESPONSE["usage"],
    }
    respx_mock.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
            headers={"content-type": "text/event-stream"},
        )
    )
    chat = Mistral(api_key="123").chat

    if method == "stream":
        list(chat.stream(model="mistral-large-latest", **_request_arguments()))
    else:
        stream = await chat.stream_async(model="mistral-large-latest", **_request_arguments())
        [event async for event in stream]

    _assert_sent_and_recorded(respx_mock, in_memory_span_exporter)


def test_reusable_arguments_are_passed_through_unchanged() -> None:
    messages: List[Any] = [dict(_MESSAGE), UserMessage(content="hi")]
    kwargs = {"model": "mistral-large-latest", "messages": messages, "stop": ("a", "b")}

    assert _materialize_one_shot_iterables(kwargs) is kwargs
