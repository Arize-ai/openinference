"""The instrumentor must not run the caller's post-parser on a raw response.

`client.chat.completions.with_raw_response.parse(response_format=Model)` hands the caller the raw
response and leaves parsing, and so the validation of the model's answer against `Model`, to the
caller's own `.parse()`. The instrumentor must not run the caller's validators on a response the
caller has not asked to parse, nor log their failures as its own errors.
"""

import json
import logging
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List

import httpx
import openai
import pydantic
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import SpanAttributes

_MODEL = "gpt-4o-mini"
_INSTRUMENTOR_LOGGER = "openinference.instrumentation.openai"


class _Counted:
    """Counts the calls of the validator below, so a test can tell who ran it."""

    calls: List[str] = []


class _Answer(pydantic.BaseModel):
    city: str

    @pydantic.field_validator("city")
    @classmethod
    def _count_and_check(cls, city: str) -> str:
        _Counted.calls.append(city)
        if city == "invalid":
            raise ValueError("not a city")
        return city


@pytest.fixture(autouse=True)
def reset_validator_calls() -> None:
    _Counted.calls = []


def _chat_completion(content: str) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1758000000,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def _responses_response(text: str) -> Dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1758000000,
        "model": _MODEL,
        "status": "completed",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 3,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 8,
        },
    }


def _client(body: Dict[str, Any]) -> openai.OpenAI:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    return openai.OpenAI(
        api_key="sk-test",
        http_client=httpx.Client(transport=transport),  # type: ignore[arg-type]  # httpx2 on openai>=3
        max_retries=0,
    )


def _chat_parse(client: openai.OpenAI) -> Any:
    return client.chat.completions.with_raw_response.parse(
        model=_MODEL,
        messages=[{"role": "user", "content": "Where is the Eiffel Tower?"}],
        response_format=_Answer,
    )


def _responses_parse(client: openai.OpenAI) -> Any:
    return client.responses.with_raw_response.parse(
        model=_MODEL,
        input="Where is the Eiffel Tower?",
        text_format=_Answer,
    )


_ENDPOINTS = pytest.mark.parametrize(
    "call, body_for",
    [
        pytest.param(_chat_parse, _chat_completion, id="chat.completions"),
        pytest.param(_responses_parse, _responses_response, id="responses"),
    ],
)


def _instrumentor_errors(caplog: pytest.LogCaptureFixture) -> List[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name.startswith(_INSTRUMENTOR_LOGGER) and record.levelno >= logging.ERROR
    ]


@_ENDPOINTS
def test_valid_answer_is_not_validated_unless_the_caller_parses(
    call: Callable[[openai.OpenAI], Any],
    body_for: Callable[[str], Dict[str, Any]],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = _client(body_for(json.dumps({"city": "Paris"})))
    raw = call(client)
    assert raw.status_code == 200
    assert _Counted.calls == [], "the instrumentor ran the caller's validator"
    assert len(in_memory_span_exporter.get_finished_spans()) == 1
    # The caller's own `.parse()` is what validates.
    raw.parse()
    assert _Counted.calls == ["Paris"]


@_ENDPOINTS
def test_invalid_answer_is_only_validated_by_the_caller_and_logs_no_error(
    call: Callable[[openai.OpenAI], Any],
    body_for: Callable[[str], Dict[str, Any]],
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client(body_for(json.dumps({"city": "invalid"})))
    with caplog.at_level(logging.DEBUG):
        raw = call(client)
    assert _instrumentor_errors(caplog) == [], "the instrumentor logged the caller's error"
    assert _Counted.calls == [], "the instrumentor ran the caller's validator"
    assert len(in_memory_span_exporter.get_finished_spans()) == 1
    with pytest.raises(pydantic.ValidationError):
        raw.parse()
    assert _Counted.calls == ["invalid"], "the caller's own parse() should validate exactly once"


class _UnreadBody(httpx.SyncByteStream, httpx.AsyncByteStream):
    """A body that is only in memory once the client reads it, as on a real connection."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def __iter__(self) -> Iterator[bytes]:
        yield self._body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._body


def _streamed_transport(body: Dict[str, Any]) -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=_UnreadBody(json.dumps(body).encode()),
        )
    )


def _assert_span_records_the_answer(exporter: InMemorySpanExporter) -> None:
    (span,) = exporter.get_finished_spans()
    assert span.status.is_ok
    assert "Paris" in str((span.attributes or {}).get(SpanAttributes.OUTPUT_VALUE))


def test_sync_streaming_response_is_not_validated_unless_the_caller_parses(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = openai.OpenAI(
        api_key="sk-test",
        http_client=httpx.Client(  # type: ignore[arg-type]  # httpx2 on openai>=3
            transport=_streamed_transport(_chat_completion(json.dumps({"city": "Paris"})))
        ),
        max_retries=0,
    )
    with client.chat.completions.with_streaming_response.parse(
        model=_MODEL,
        messages=[{"role": "user", "content": "Where is the Eiffel Tower?"}],
        response_format=_Answer,
    ) as raw:
        assert _Counted.calls == [], "the instrumentor ran the caller's validator"
        _assert_span_records_the_answer(in_memory_span_exporter)
        raw.parse()
    assert _Counted.calls == ["Paris"]


async def test_async_streaming_response_is_not_validated_unless_the_caller_parses(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = openai.AsyncOpenAI(
        api_key="sk-test",
        http_client=httpx.AsyncClient(  # type: ignore[arg-type]  # httpx2 on openai>=3
            transport=_streamed_transport(_chat_completion(json.dumps({"city": "Paris"})))
        ),
        max_retries=0,
    )
    async with client.chat.completions.with_streaming_response.parse(
        model=_MODEL,
        messages=[{"role": "user", "content": "Where is the Eiffel Tower?"}],
        response_format=_Answer,
    ) as raw:
        assert _Counted.calls == [], "the instrumentor ran the caller's validator"
        _assert_span_records_the_answer(in_memory_span_exporter)
        await raw.parse()
    assert _Counted.calls == ["Paris"]
