"""A stream must not make the accumulators grow without bound.

A stream accumulates at most 1024 distinct choice and tool-call indexes, so an endpoint that keeps
naming new ones cannot make the instrumentor allocate and convert an unbounded number of entries.
Merging a chunk costs time in proportion to the chunk, not to the keys accumulated so far.
"""

import json
import logging
from typing import Any, Dict, List, Mapping, cast
from urllib.parse import urljoin

import pytest
from httpx import Response
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.instrumentation.openai._response_accumulator import (
    _StringAccumulator,
    _ValuesAccumulator,
)
from openinference.semconv.trace import SpanAttributes

_OPENAI_BASE_URL = "https://api.openai.com/v1/"
_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"
_MAX_INDEXES = 1024
_NUM_INDEXES = 3000


def _chunk(choice: Dict[str, Any]) -> bytes:
    payload = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [choice],
    }
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def _consume_stream(respx_mock: MockRouter, events: List[bytes]) -> None:
    import openai

    respx_mock.post(urljoin(_OPENAI_BASE_URL, "chat/completions")).mock(
        return_value=Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=b"".join(events) + b"data: [DONE]\n\n",
        )
    )
    client = openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    for _ in stream:
        pass


def _output_choices(exporter: InMemorySpanExporter) -> List[Dict[str, Any]]:
    (span,) = _llm_spans(exporter)
    output_value = (span.attributes or {})[SpanAttributes.OUTPUT_VALUE]
    choices: List[Dict[str, Any]] = json.loads(cast(str, output_value))["choices"]
    return choices


def _llm_spans(exporter: InMemorySpanExporter) -> List[ReadableSpan]:
    return [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    ]


def test_stream_with_many_distinct_choice_indexes_is_capped(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    events = [
        _chunk({"index": i, "delta": {"role": "assistant", "content": "x"}})
        for i in range(_NUM_INDEXES)
    ]
    with caplog.at_level(logging.WARNING):
        _consume_stream(respx_mock, events)
    assert len(_output_choices(in_memory_span_exporter)) == _MAX_INDEXES
    warnings = [
        record
        for record in caplog.records
        if record.name.startswith(_OPENINFERENCE_SCOPE) and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1


def test_stream_with_many_distinct_tool_call_indexes_is_capped(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    events = [
        _chunk(
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": i,
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ]
                },
            }
        )
        for i in range(_NUM_INDEXES)
    ]
    _consume_stream(respx_mock, events)
    (choice,) = _output_choices(in_memory_span_exporter)
    assert len(choice["message"]["tool_calls"]) <= _MAX_INDEXES


class _CountingChunk(Dict[str, Any]):
    """A chunk that counts every key lookup made on it."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lookups = 0

    def get(self, key: str, default: Any = None) -> Any:
        self.lookups += 1
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        self.lookups += 1
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self.lookups += 1
        return super().__contains__(key)


def _result(accumulator: _ValuesAccumulator) -> Dict[str, Any]:
    return dict(accumulator)


def test_merging_a_small_chunk_costs_in_proportion_to_the_chunk() -> None:
    num_keys = 2000
    wide_chunk = {f"key_{i}": f"value_{i}" for i in range(num_keys)}
    small_chunk = {"key_0": "replaced", "key_1": None, "text": "b", "extra": {"nested": 1}}

    def merge(chunk: Mapping[str, Any]) -> Dict[str, Any]:
        accumulator = _ValuesAccumulator(text=_StringAccumulator())
        accumulator += {"text": "a", **wide_chunk}
        accumulator += chunk
        return _result(accumulator)

    counting_chunk = _CountingChunk(small_chunk)
    merged = merge(counting_chunk)

    # Merging is unchanged: strings concatenate, scalars are replaced, `None` is ignored and
    # unseen keys are added.
    assert merged == merge(dict(small_chunk))
    assert merged["text"] == "ab"
    assert merged["key_0"] == "replaced"
    assert merged["key_1"] == "value_1"
    assert merged["extra"] == {"nested": 1}
    assert len(merged) == num_keys + 2
    # The work done on the chunk is bounded by the chunk's own size, not by the number of keys
    # that earlier chunks accumulated.
    assert counting_chunk.lookups <= 3 * len(small_chunk)
