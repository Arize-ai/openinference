# ruff: noqa: E501
"""Streaming robustness tests for the google-genai instrumentor.

Each test is named after the scanner finding it reproduces (issue #4754).
"""

import json
from typing import Any, Dict, List

import pytest
from google import genai
from google.genai import types
from httpx2 import Response
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openinference.instrumentation.google_genai import _interactions_stream
from openinference.semconv.trace import SpanAttributes

_MODEL = "gemini-2.5-flash-lite"
_STREAM_PATH = r"/v1/models/gemini-2\.5-flash-lite:streamGenerateContent.*"


def _sse(events: List[Dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def _text_chunk(text: str) -> Dict[str, Any]:
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}


def _mock_stream_sequence(mock_gemini_api: Any, bodies: List[str]) -> None:
    """Answer successive streamGenerateContent requests with successive bodies."""
    requests: List[Any] = []

    def handle(request: Any) -> Response:
        index = min(len(requests), len(bodies) - 1)
        requests.append(request)
        return Response(
            200,
            text=bodies[index],
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    mock_gemini_api.handle = handle


# ---------------------------------------------------------------------------
# ANT-2026-Q9L5F7DX: the AFC history, which the SDK repeats on every chunk of the
# follow-up response, is concatenated once per chunk into output.value.
# ---------------------------------------------------------------------------

_PROMPT_MARKER = "AFC-HISTORY-MARKER-4f1c"
_FOLLOW_UP_CHUNKS = 8


def _afc_stream_bodies() -> List[str]:
    function_call_chunk = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"functionCall": {"name": "lookup", "args": {"q": "x"}}}],
                }
            }
        ]
    }
    follow_up = [_text_chunk(f"answer-{i} ") for i in range(_FOLLOW_UP_CHUNKS)]
    return [_sse([function_call_chunk]), _sse(follow_up)]


def lookup(q: str) -> str:
    """Look something up."""
    return "found"


def _assert_afc_history_recorded_at_most_once(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    output_value = str((spans[0].attributes or {})[SpanAttributes.OUTPUT_VALUE])
    # The history is a snapshot of the conversation that every chunk of the follow-up
    # response repeats; it must be recorded once, so the prompt appears in it once.
    assert output_value.count(_PROMPT_MARKER) <= 1, (
        f"the AFC history was concatenated {output_value.count(_PROMPT_MARKER)} times "
        f"for {_FOLLOW_UP_CHUNKS} follow-up chunks"
    )


def test_afc_history_is_not_repeated_per_stream_chunk(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    _mock_stream_sequence(mock_gemini_api, _afc_stream_bodies())
    client = genai.Client(api_key="fake-key")
    chunks = list(
        client.models.generate_content_stream(
            model=_MODEL,
            contents=f"{_PROMPT_MARKER} please look it up",
            config=types.GenerateContentConfig(tools=[lookup]),
        )
    )
    assert len(chunks) == _FOLLOW_UP_CHUNKS + 1
    _assert_afc_history_recorded_at_most_once(in_memory_span_exporter)


async def test_async_afc_history_is_not_repeated_per_stream_chunk(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    _mock_stream_sequence(mock_gemini_api, _afc_stream_bodies())
    client = genai.Client(api_key="fake-key").aio
    chunks = [
        chunk
        async for chunk in await client.models.generate_content_stream(
            model=_MODEL,
            contents=f"{_PROMPT_MARKER} please look it up",
            config=types.GenerateContentConfig(tools=[lookup]),
        )
    ]
    assert len(chunks) == _FOLLOW_UP_CHUNKS + 1
    _assert_afc_history_recorded_at_most_once(in_memory_span_exporter)


# ---------------------------------------------------------------------------
# ANT-2026-C7O5UKIF: accumulating a chunk is not guarded, so response data can raise
# into the caller's `for chunk in stream` loop. With a response schema the SDK sets
# `parsed` (the decoded JSON answer) on the chunk; the accumulator rebuilds it with
# `_ValuesAccumulator(**value)`, which fails for a key named "self", and deep-copies it,
# which fails for deeply nested answers.
# ---------------------------------------------------------------------------


def _json_answer_stream(answer: str) -> str:
    return _sse([_text_chunk(answer)])


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param('{"self": 1, "other": 2}', id="self-key"),
        pytest.param('{"nested": ' + _nested(600) + "}", id="deeply-nested"),
    ],
)
def test_stream_yields_chunks_when_response_json_is_unusual(
    answer: str,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    mock_gemini_api.post(
        _STREAM_PATH,
        Response(
            200, text=_json_answer_stream(answer), headers={"content-type": "text/event-stream"}
        ),
    )
    client = genai.Client(api_key="fake-key")
    # The SDK itself delivers this answer without trouble; tracing must not change that.
    chunks = list(
        client.models.generate_content_stream(
            model=_MODEL,
            contents="give me json",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema={"type": "object"},
            ),
        )
    )
    assert len(chunks) == 1
    assert chunks[0].parsed is not None


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param('{"self": 1, "other": 2}', id="self-key"),
        pytest.param('{"nested": ' + _nested(600) + "}", id="deeply-nested"),
    ],
)
async def test_async_stream_yields_chunks_when_response_json_is_unusual(
    answer: str,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    mock_gemini_api.post(
        _STREAM_PATH,
        Response(
            200, text=_json_answer_stream(answer), headers={"content-type": "text/event-stream"}
        ),
    )
    client = genai.Client(api_key="fake-key").aio
    chunks = [
        chunk
        async for chunk in await client.models.generate_content_stream(
            model=_MODEL,
            contents="give me json",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema={"type": "object"},
            ),
        )
    ]
    assert len(chunks) == 1
    assert chunks[0].parsed is not None


# ---------------------------------------------------------------------------
# Interactions streams
# ---------------------------------------------------------------------------


def _interactions_sse(events: List[Dict[str, Any]]) -> str:
    return "".join(
        f"event: {event['event_type']}\ndata: {json.dumps(event)}\n\n" for event in events
    )


_CREATED: Dict[str, Any] = {
    "event_type": "interaction.created",
    "interaction": {
        "id": "interaction-1",
        "status": "in_progress",
        "object": "interaction",
        "model": "gemini-2.5-flash",
    },
}
_COMPLETED: Dict[str, Any] = {
    "event_type": "interaction.completed",
    "interaction": {
        "id": "interaction-1",
        "status": "completed",
        "created": "2026-10-19T00:00:00Z",
        "updated": "2026-10-19T00:00:01Z",
        "object": "interaction",
        "model": "gemini-2.5-flash",
    },
}


def _mock_interactions_events(mock_gemini_api: Any, events: List[Dict[str, Any]]) -> None:
    mock_gemini_api.post(
        r"/v1/interactions.*",
        Response(
            200,
            text=_interactions_sse(events),
            headers={"content-type": "text/event-stream"},
        ),
    )


# ANT-2026-D9D1UY8E: the accumulator writes status, steps, text and arguments into the
# SDK event objects it was handed, so events the application keeps change after delivery
# and no longer serialize.
_TEXT_STREAM: List[Dict[str, Any]] = [
    _CREATED,
    {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
    {
        "event_type": "step.delta",
        "index": 0,
        "delta": {"type": "text", "text": "hello "},
    },
    {
        "event_type": "step.delta",
        "index": 0,
        "delta": {"type": "text", "text": "world"},
    },
    _COMPLETED,
]


def _assert_events_unchanged_after_stream(
    events: List[Any], dumped_when_delivered: List[str]
) -> None:
    for event, dumped in zip(events, dumped_when_delivered):
        assert event.model_dump_json() == dumped, f"{event.event_type} event changed after delivery"


def test_interactions_stream_leaves_delivered_events_unchanged(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    _mock_interactions_events(mock_gemini_api, _TEXT_STREAM)
    client = genai.Client(api_key="fake-key")
    events: List[Any] = []
    dumped_when_delivered: List[str] = []
    for event in client.interactions.create(model="gemini-2.5-flash", input="hi", stream=True):
        events.append(event)
        dumped_when_delivered.append(event.model_dump_json())
    assert len(events) == len(_TEXT_STREAM)
    _assert_events_unchanged_after_stream(events, dumped_when_delivered)


async def test_async_interactions_stream_leaves_delivered_events_unchanged(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    _mock_interactions_events(mock_gemini_api, _TEXT_STREAM)
    client = genai.Client(api_key="fake-key").aio
    events: List[Any] = []
    dumped_when_delivered: List[str] = []
    async for event in await client.interactions.create(
        model="gemini-2.5-flash", input="hi", stream=True
    ):
        events.append(event)
        dumped_when_delivered.append(event.model_dump_json())
    assert len(events) == len(_TEXT_STREAM)
    _assert_events_unchanged_after_stream(events, dumped_when_delivered)


# ANT-2026-C7O5UKIF (interactions part): _InteractionsStream calls process_chunk
# unguarded, so a step type the SDK does not recognise (a frozen UnknownStep) that
# receives a text delta raises out of the application's loop.
def test_interactions_stream_yields_events_for_unknown_step_type(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    events = [
        _CREATED,
        {"event_type": "step.start", "index": 0, "step": {"type": "brand_new_step_type"}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "hello"}},
        _COMPLETED,
    ]
    _mock_interactions_events(mock_gemini_api, events)
    client = genai.Client(api_key="fake-key")
    delivered = list(client.interactions.create(model="gemini-2.5-flash", input="hi", stream=True))
    assert len(delivered) == len(events)
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code != StatusCode.ERROR


# ANT-2026-XPICHPMR: every interaction.completed event re-runs json.loads over a
# function-call argument string that is not valid JSON, so decoding is repeated once per
# completed event instead of once when the span finishes.
_COMPLETED_EVENTS = 40


class _CountingJson:
    """The json module as seen by _interactions_stream, counting calls to loads."""

    JSONDecodeError = json.JSONDecodeError

    def __init__(self) -> None:
        self.loads_calls = 0

    def loads(self, *args: Any, **kwargs: Any) -> Any:
        self.loads_calls += 1
        return json.loads(*args, **kwargs)


def test_interactions_stream_parses_malformed_arguments_once(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [
        _CREATED,
        {
            "event_type": "step.start",
            "index": 0,
            "step": {
                "type": "function_call",
                "id": "call-1",
                "name": "lookup",
                "arguments": '{"q": "never closed ' + "x" * 1000,
            },
        },
        *[_COMPLETED] * _COMPLETED_EVENTS,
    ]
    _mock_interactions_events(mock_gemini_api, events)
    counting_json = _CountingJson()
    monkeypatch.setattr(_interactions_stream, "json", counting_json)
    client = genai.Client(api_key="fake-key")
    delivered = list(client.interactions.create(model="gemini-2.5-flash", input="hi", stream=True))
    assert len(delivered) == len(events)
    assert len(in_memory_span_exporter.get_finished_spans()) == 1
    # Malformed arguments are parsed when the span finishes, not once per completed event.
    assert counting_json.loads_calls <= 2, (
        f"json.loads ran {counting_json.loads_calls} times for {_COMPLETED_EVENTS} completed events"
    )
