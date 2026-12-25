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
    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
    assert attributes[message] == "weather?"
    tool_call_id = (
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
        f"{ToolCallAttributes.TOOL_CALL_ID}"
    )
    assert attributes[tool_call_id] == "call_1"
    schema = attributes[f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"]
    assert json.loads(str(schema)) == _TOOL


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
        "choices": [{"index": 0, "delta": {"content": "sunny"}, "finish_reason": "stop"}],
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
