import json
from typing import Any, Dict, List

import respx
from httpx import Response
from mistralai.client import Mistral
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import MessageAttributes, SpanAttributes, ToolCallAttributes

# The SDK types a function call's arguments as `Union[Dict[str, Any], str]`, so an
# application, or the API, can give them as a JSON object. OpenTelemetry drops a dict
# attribute value, so they have to be recorded as a JSON string.
ARGUMENTS = {"city": "Paris"}
TOOL_CALL_ID = "abc123XYZ"
ARGUMENTS_KEY = (
    f"{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
    f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
)


def _tool_call() -> Dict[str, Any]:
    return {
        "id": TOOL_CALL_ID,
        "type": "function",
        "function": {"name": "get_weather", "arguments": ARGUMENTS},
    }


def _completion(message: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 1758000000,
        "model": "mistral-large-latest",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "total_tokens": 8, "completion_tokens": 3},
    }


def _sse(events: List[Dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


@respx.mock
def test_tool_call_arguments_given_as_an_object_are_recorded_on_input_and_output(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    in_memory_span_exporter.clear()
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json=_completion({"role": "assistant", "content": "", "tool_calls": [_tool_call()]}),
        )
    )
    mistral_sync_client.chat.complete(
        model="mistral-large-latest",
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call()]},
            {"role": "tool", "tool_call_id": TOOL_CALL_ID, "content": "sunny"},
        ],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    sent = attributes[f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{ARGUMENTS_KEY}"]
    received = attributes[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{ARGUMENTS_KEY}"]
    assert isinstance(sent, str) and json.loads(sent) == ARGUMENTS
    assert isinstance(received, str) and json.loads(received) == ARGUMENTS


@respx.mock
def test_streamed_tool_call_arguments_given_as_an_object_are_recorded(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    in_memory_span_exporter.clear()

    def chunk(delta: Dict[str, Any], finish_reason: Any = None) -> Dict[str, Any]:
        return {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 1758000000,
            "model": "mistral-large-latest",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    body = _sse(
        [
            chunk({"role": "assistant", "content": ""}),
            chunk({"tool_calls": [_tool_call()]}),
            chunk({"content": ""}, finish_reason="tool_calls"),
        ]
    )
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    list(
        mistral_sync_client.chat.stream(
            model="mistral-large-latest",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
        )
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    received = attributes[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{ARGUMENTS_KEY}"]
    assert isinstance(received, str) and json.loads(received) == ARGUMENTS
