"""`hide_inputs` must keep the instructions and tools that a Responses response echoes out of spans.

The Responses API returns the request's `instructions` and `tools` inside the `Response`
object, and the instrumentor serializes that object whole into `output.value`, so the system
prompt and the tool definitions show up in the span although `input.value` is redacted.
"""

import json
from typing import Any, Dict, Iterator, List

import httpx
import openai
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import TracerProvider

from openinference.instrumentation import REDACTED_VALUE, TraceConfig
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes

_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"
_SECRET_INSTRUCTIONS = "SECRET-INSTRUCTIONS-7b1d3e"
_SECRET_TOOL = "SECRET-TOOL-DESCRIPTION-c82f10"
_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "name": "get_weather",
        "description": _SECRET_TOOL,
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        "strict": False,
    }
]
# The API repeats the request's instructions and tools in the response.
_RESPONSE: Dict[str, Any] = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-4o-mini",
    "status": "completed",
    "instructions": _SECRET_INSTRUCTIONS,
    "tools": _TOOLS,
    "tool_choice": "auto",
    "parallel_tool_calls": True,
    "output": [
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Sunny.", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": 10,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 2,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 12,
    },
}


def _sse(events: List[Dict[str, Any]]) -> bytes:
    return b"".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events
    )


def _streamed_body() -> bytes:
    in_progress = {**_RESPONSE, "status": "in_progress", "output": [], "usage": None}
    return _sse(
        [
            {"type": "response.created", "sequence_number": 0, "response": in_progress},
            {"type": "response.in_progress", "sequence_number": 1, "response": in_progress},
            {"type": "response.completed", "sequence_number": 2, "response": _RESPONSE},
        ]
    )


def _client(stream: bool) -> openai.OpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        if stream:
            return httpx.Response(
                200, content=_streamed_body(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(
            200,
            content=json.dumps(_RESPONSE).encode(),
            headers={"content-type": "application/json"},
        )

    return openai.OpenAI(
        api_key="sk-",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]  # httpx2 on openai>=3
    )


@pytest.fixture
def hide_inputs(
    tracer_provider: TracerProvider, in_memory_span_exporter: InMemorySpanExporter
) -> Iterator[None]:
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    OpenAIInstrumentor().instrument(  # type: ignore[no-untyped-call]
        config=TraceConfig(hide_inputs=True), tracer_provider=tracer_provider
    )
    yield
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    in_memory_span_exporter.clear()


def _openai_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    ]
    assert len(spans) == 1
    return spans[0]


@pytest.mark.parametrize("stream", [False, True], ids=["non-streamed", "streamed"])
def test_hide_inputs_keeps_echoed_instructions_and_tools_out_of_spans(
    stream: bool,
    hide_inputs: None,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = _client(stream)
    if stream:
        for _ in client.responses.create(
            model="gpt-4o-mini",
            instructions=_SECRET_INSTRUCTIONS,
            tools=_TOOLS,  # type: ignore[arg-type]
            input="What is the weather?",
            stream=True,
        ):
            pass
    else:
        client.responses.create(
            model="gpt-4o-mini",
            instructions=_SECRET_INSTRUCTIONS,
            tools=_TOOLS,  # type: ignore[arg-type]
            input="What is the weather?",
        )
    attributes = dict(_openai_span(in_memory_span_exporter).attributes or {})
    assert attributes.get(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    # The model's answer is still recorded: only `hide_inputs` is on.
    assert "Sunny." in str(attributes.get(SpanAttributes.OUTPUT_VALUE))
    leaked = {
        secret: [key for key, value in attributes.items() if secret in str(value)]
        for secret in (_SECRET_INSTRUCTIONS, _SECRET_TOOL)
    }
    assert leaked == {_SECRET_INSTRUCTIONS: [], _SECRET_TOOL: []}
