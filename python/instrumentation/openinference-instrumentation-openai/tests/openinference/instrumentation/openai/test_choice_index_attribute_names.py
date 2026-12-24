"""A choice or embedding `index` from the response is only used in attribute names when it is sane.

An endpoint that sends a huge index (`"9" * 5000` or an enormous integer) must not make every
attribute name of that choice thousands of characters long. Only an int in 0..2**31-1 is used;
otherwise the position in the list is.
"""

import json
from typing import Any, Dict, List, Union, cast
from urllib.parse import urljoin

import openai
import pytest
from httpx import Response
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.semconv.trace import (
    EmbeddingAttributes,
    MessageAttributes,
    SpanAttributes,
)

_OPENAI_BASE_URL = "https://api.openai.com/v1/"
_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"
_MAX_NAME_LENGTH = 200

# Longer than the 4300 digits that `int` and `json` accept from a string, so a string is the only
# way to send it; the integer is the longest one that survives JSON parsing.
_BAD_INDEXES: List[Union[str, int]] = ["9" * 5000, 10**4000, 2**31, -1]
_IDS = ["huge-string", "huge-int", "int-above-2**31-1", "negative-int"]


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    (span,) = [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    ]
    return span


def _assert_names_are_short(span: ReadableSpan) -> None:
    longest = max(len(name) for name in (span.attributes or {}))
    assert longest <= _MAX_NAME_LENGTH


def _chat_payload(index: Union[str, int]) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": index,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
    }


@pytest.mark.parametrize("index", _BAD_INDEXES, ids=_IDS)
def test_chat_completion_choice_index(
    index: Union[str, int],
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "chat/completions")).mock(
        return_value=Response(200, json=_chat_payload(index))
    )
    client = openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)
    client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
    )

    span = _only_span(in_memory_span_exporter)
    _assert_names_are_short(span)
    attributes = dict(span.attributes or {})
    message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes[f"{message}.{MessageAttributes.MESSAGE_CONTENT}"] == "hello"


@pytest.mark.parametrize("index", _BAD_INDEXES, ids=_IDS)
def test_streamed_chat_completion_choice_index(
    index: Union[str, int],
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    def chunk(delta: Dict[str, Any], finish_reason: Any = None) -> bytes:
        payload = {
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": index, "delta": delta, "finish_reason": finish_reason}],
        }
        return b"data: " + json.dumps(payload).encode() + b"\n\n"

    events = [
        chunk({"role": "assistant", "content": "hel"}),
        chunk({"content": "lo"}),
        chunk({}, "stop"),
        b"data: [DONE]\n\n",
    ]
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "chat/completions")).mock(
        return_value=Response(
            200, headers={"content-type": "text/event-stream"}, content=b"".join(events)
        )
    )
    client = openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)
    stream = client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    for _ in stream:
        pass

    span = _only_span(in_memory_span_exporter)
    _assert_names_are_short(span)
    attributes = dict(span.attributes or {})
    message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes[f"{message}.{MessageAttributes.MESSAGE_CONTENT}"] == "hello"


@pytest.mark.parametrize("index", _BAD_INDEXES, ids=_IDS)
def test_completion_choice_index(
    index: Union[str, int],
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    payload = {
        "id": "cmpl-x",
        "object": "text_completion",
        "created": 1,
        "model": "gpt-3.5-turbo-instruct",
        "choices": [{"index": index, "text": "hello", "finish_reason": "stop"}],
    }
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "completions")).mock(
        return_value=Response(200, json=payload)
    )
    client = openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)
    client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi")

    span = _only_span(in_memory_span_exporter)
    _assert_names_are_short(span)
    attributes = dict(span.attributes or {})
    assert attributes[f"{SpanAttributes.LLM_CHOICES}.0.completion.text"] == "hello"


@pytest.mark.parametrize("index", _BAD_INDEXES, ids=_IDS)
def test_embedding_index(
    index: Union[str, int],
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    payload = {
        "object": "list",
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
        "data": [{"object": "embedding", "index": index, "embedding": [1.0, 2.0]}],
    }
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "embeddings")).mock(
        return_value=Response(200, json=payload)
    )
    client = openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)
    client.embeddings.create(model="text-embedding-3-small", input=["hi"], encoding_format="float")

    span = _only_span(in_memory_span_exporter)
    _assert_names_are_short(span)
    attributes = dict(span.attributes or {})
    vector = f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
    assert list(cast(Any, attributes[vector])) == [1.0, 2.0]
