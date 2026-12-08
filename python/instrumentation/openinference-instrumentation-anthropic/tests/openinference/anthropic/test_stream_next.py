import asyncio
import json
from typing import Any, Dict, List

import httpx2
import pytest
from anthropic import Anthropic, APIError, AsyncAnthropic
from anthropic import types as anthropic_types
from anthropic.types import beta as beta_types
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openinference.semconv.trace import SpanAttributes

_EVENTS: List[Dict[str, Any]] = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hello"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " world"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 2},
    },
    {"type": "message_stop"},
]


def _handler(request: Any) -> Any:
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _EVENTS)
    return httpx2.Response(
        status_code=200, headers={"content-type": "text/event-stream"}, content=body.encode()
    )


def _assert_events_and_span(
    events: List[Any], is_beta: bool, exporter: InMemorySpanExporter
) -> None:
    types: Any = beta_types if is_beta else anthropic_types
    prefix = "Beta" if is_beta else ""
    event_classes = [
        "RawMessageStartEvent",
        "RawContentBlockStartEvent",
        "RawContentBlockDeltaEvent",
        "RawContentBlockDeltaEvent",
        "RawContentBlockStopEvent",
        "RawMessageDeltaEvent",
        "RawMessageStopEvent",
    ]
    assert [event.type for event in events] == [event["type"] for event in _EVENTS]
    for event, class_name in zip(events, event_classes):
        assert isinstance(event, getattr(types, f"{prefix}{class_name}"))
    (span,) = exporter.get_finished_spans()
    assert span.end_time is not None
    assert span.status.status_code == StatusCode.OK
    attributes = dict(span.attributes or {})
    output = json.loads(attributes[SpanAttributes.OUTPUT_VALUE])  # type: ignore[arg-type]
    (content,) = output["content"]
    assert content["type"] == "text"
    assert content["text"] == "Hello world"
    assert output["stop_reason"] == "end_turn"
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 3
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 2


@pytest.mark.parametrize("is_beta", [False, True])
@pytest.mark.parametrize("mixed_iteration", [False, True])
def test_stream_next(
    is_beta: bool,
    mixed_iteration: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_anthropic_instrumentation: Any,
) -> None:
    with Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=httpx2.MockTransport(_handler))
    ) as client:
        messages: Any = client.beta.messages if is_beta else client.messages
        stream = messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        events = [next(stream)]
        assert not in_memory_span_exporter.get_finished_spans()
        if mixed_iteration:
            iterator = iter(stream)
            events.append(next(iterator))
            events.append(next(stream))
            events.extend(iterator)
        else:
            for _ in range(len(_EVENTS) - 1):
                events.append(next(stream))
            assert not in_memory_span_exporter.get_finished_spans()
        with pytest.raises(StopIteration):
            next(stream)
        assert list(stream) == []
        with pytest.raises(StopIteration):
            next(stream)
        stream.close()
        _assert_events_and_span(events, is_beta, in_memory_span_exporter)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_beta", [False, True])
@pytest.mark.parametrize("mixed_iteration", [False, True])
async def test_stream_anext(
    is_beta: bool,
    mixed_iteration: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_anthropic_instrumentation: Any,
) -> None:
    async with AsyncAnthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_handler)),
    ) as client:
        messages: Any = client.beta.messages if is_beta else client.messages
        stream = await messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        events = [await stream.__anext__()]
        assert not in_memory_span_exporter.get_finished_spans()
        if mixed_iteration:
            iterator = stream.__aiter__()
            events.append(await iterator.__anext__())
            events.append(await stream.__anext__())
            events.extend([event async for event in iterator])
        else:
            for _ in range(len(_EVENTS) - 1):
                events.append(await stream.__anext__())
            assert not in_memory_span_exporter.get_finished_spans()
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        assert [event async for event in stream] == []
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        await stream.close()
        _assert_events_and_span(events, is_beta, in_memory_span_exporter)


def _assert_failure_span(exception: BaseException, exporter: InMemorySpanExporter) -> None:
    (span,) = exporter.get_finished_spans()
    assert span.end_time is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == f"{type(exception).__name__}: {exception}"
    (event,) = span.events
    assert event.name == "exception"
    assert event.attributes is not None
    exception_type = type(exception)
    expected_type = (
        exception_type.__name__
        if exception_type.__module__ == "builtins"
        else f"{exception_type.__module__}.{exception_type.__qualname__}"
    )
    assert event.attributes["exception.type"] == expected_type
    assert event.attributes["exception.message"] == str(exception)


@pytest.mark.parametrize(
    "exception",
    [RuntimeError("failed"), KeyboardInterrupt(), asyncio.CancelledError()],
)
def test_stream_next_failure(
    exception: BaseException,
    monkeypatch: pytest.MonkeyPatch,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_anthropic_instrumentation: Any,
) -> None:
    with Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=httpx2.MockTransport(_handler))
    ) as client:
        stream = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        next(stream)

        def failing_next(self: Any) -> Any:
            raise exception

        monkeypatch.setattr(
            type(stream.__wrapped__),  # type: ignore[attr-defined]
            "__next__",
            failing_next,
        )
        with pytest.raises(type(exception)) as exc_info:
            next(stream)
        assert exc_info.value is exception
        _assert_failure_span(exception, in_memory_span_exporter)
        stream.close()
        # Closing must neither add a second span nor overwrite the ERROR status
        # recorded for the failure above.
        _assert_failure_span(exception, in_memory_span_exporter)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exception",
    [RuntimeError("failed"), KeyboardInterrupt(), asyncio.CancelledError()],
)
async def test_stream_anext_failure(
    exception: BaseException,
    monkeypatch: pytest.MonkeyPatch,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_anthropic_instrumentation: Any,
) -> None:
    async with AsyncAnthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_handler)),
    ) as client:
        stream = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        await stream.__anext__()

        async def failing_anext(self: Any) -> Any:
            raise exception

        monkeypatch.setattr(
            type(stream.__wrapped__),  # type: ignore[attr-defined]
            "__anext__",
            failing_anext,
        )
        with pytest.raises(type(exception)) as exc_info:
            await stream.__anext__()
        assert exc_info.value is exception
        _assert_failure_span(exception, in_memory_span_exporter)
        await stream.close()
        # Closing must neither add a second span nor overwrite the ERROR status
        # recorded for the failure above.
        _assert_failure_span(exception, in_memory_span_exporter)


_ERROR_EVENT: Dict[str, Any] = {
    "type": "error",
    "error": {"type": "overloaded_error", "message": "Stream overloaded"},
}


def _error_handler(request: Any) -> Any:
    # Let the real SDK parse a normal event first, then raise from the SSE error branch.
    body = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
        for event in [_EVENTS[0], _ERROR_EVENT]
    )
    return httpx2.Response(
        status_code=200, headers={"content-type": "text/event-stream"}, content=body.encode()
    )


@pytest.mark.parametrize("is_beta", [False, True])
def test_stream_next_sse_error(
    is_beta: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_anthropic_instrumentation: Any,
) -> None:
    with Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=httpx2.MockTransport(_error_handler)),
    ) as client:
        messages: Any = client.beta.messages if is_beta else client.messages
        stream = messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        assert next(stream).type == "message_start"
        assert not in_memory_span_exporter.get_finished_spans()
        with pytest.raises(APIError) as exc_info:
            next(stream)
        assert exc_info.value.body == _ERROR_EVENT
        assert exc_info.value.message == str(_ERROR_EVENT)
        _assert_failure_span(exc_info.value, in_memory_span_exporter)
        (span,) = in_memory_span_exporter.get_finished_spans()
        before_close = (span.end_time, span.status, tuple(span.events), dict(span.attributes or {}))
        stream.close()
        (after_close,) = in_memory_span_exporter.get_finished_spans()
        assert after_close is span
        assert (
            after_close.end_time,
            after_close.status,
            tuple(after_close.events),
            dict(after_close.attributes or {}),
        ) == before_close


@pytest.mark.asyncio
@pytest.mark.parametrize("is_beta", [False, True])
async def test_stream_anext_sse_error(
    is_beta: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_anthropic_instrumentation: Any,
) -> None:
    async with AsyncAnthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_error_handler)),
    ) as client:
        messages: Any = client.beta.messages if is_beta else client.messages
        stream = await messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        assert (await stream.__anext__()).type == "message_start"
        assert not in_memory_span_exporter.get_finished_spans()
        with pytest.raises(APIError) as exc_info:
            await stream.__anext__()
        assert exc_info.value.body == _ERROR_EVENT
        assert exc_info.value.message == str(_ERROR_EVENT)
        _assert_failure_span(exc_info.value, in_memory_span_exporter)
        (span,) = in_memory_span_exporter.get_finished_spans()
        before_close = (span.end_time, span.status, tuple(span.events), dict(span.attributes or {}))
        await stream.close()
        (after_close,) = in_memory_span_exporter.get_finished_spans()
        assert after_close is span
        assert (
            after_close.end_time,
            after_close.status,
            tuple(after_close.events),
            dict(after_close.attributes or {}),
        ) == before_close
