"""Stream wrappers must not let telemetry errors or cancellations reach the application.

The responses are real AWS event streams: sync ones are served from a ``before-send`` hook
and async ones from ``aioresponses`` or a ``before-send`` hook that stalls.
"""

import asyncio
import base64
import gc
import inspect
import json
import re
import struct
import sys
import zlib
from types import FrameType, SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import aioboto3
import boto3
import pytest
from aiobotocore.awsrequest import AioAWSResponse  # type: ignore[import-untyped]
from aioresponses import aioresponses
from botocore.awsrequest import AWSResponse
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_CLIENT_KWARGS = {
    "region_name": "us-east-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}
_CLAUDE_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
_CLAUDE_BODY = json.dumps(
    {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }
)
_CONVERSE_EVENTS: List[Tuple[str, Dict[str, Any]]] = [
    ("messageStart", {"role": "assistant"}),
    ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "one "}}),
    ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "two"}}),
    ("contentBlockStop", {"contentBlockIndex": 0}),
    ("messageStop", {"stopReason": "end_turn"}),
    ("metadata", {"usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}}),
]


def _frame(event_type: str, payload: Dict[str, Any]) -> bytes:
    def header(name: str, value: str) -> bytes:
        n, v = name.encode(), value.encode()
        return struct.pack("B", len(n)) + n + b"\x07" + struct.pack(">H", len(v)) + v

    headers = (
        header(":event-type", event_type)
        + header(":content-type", "application/json")
        + header(":message-type", "event")
    )
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 12 + len(headers) + len(body) + 4, len(headers))
    prelude += struct.pack(">I", zlib.crc32(prelude))
    message = prelude + headers + body
    return message + struct.pack(">I", zlib.crc32(message))


def _chunk_frame(text: str) -> bytes:
    return _frame("chunk", {"bytes": base64.b64encode(text.encode()).decode()})


def _claude_event(payload: Dict[str, Any]) -> bytes:
    return _chunk_frame(json.dumps(payload))


def _claude_events() -> List[bytes]:
    return [
        _claude_event(
            {
                "type": "message_start",
                "message": {
                    "id": "m",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-3-haiku-20240307",
                    "content": [],
                    "usage": {"input_tokens": 3, "output_tokens": 0},
                },
            }
        ),
        _claude_event(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            }
        ),
        _claude_event(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "one "},
            }
        ),
        _claude_event({"type": "content_block_stop", "index": 0}),
        _claude_event(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 2},
            }
        ),
        _claude_event({"type": "message_stop"}),
    ]


class _Raw:
    def __init__(self, frames: List[bytes]) -> None:
        self._frames = frames

    def stream(self, *args: Any, **kwargs: Any) -> Iterator[bytes]:
        yield from self._frames

    def read(self, *args: Any, **kwargs: Any) -> bytes:
        return b"".join(self._frames)

    def close(self) -> None:
        pass

    release_conn = close


def _sync_converse_stream() -> Any:
    frames = [_frame(event_type, payload) for event_type, payload in _CONVERSE_EVENTS]

    def before_send(request: Any, **_: Any) -> AWSResponse:
        headers = {"content-type": "application/vnd.amazon.eventstream"}
        return AWSResponse(request.url, 200, headers, _Raw(frames))

    client = boto3.client("bedrock-runtime", **_CLIENT_KWARGS)
    client.meta.events.register("before-send.*", before_send)
    return client.converse_stream(
        modelId=_CLAUDE_MODEL_ID,
        messages=[{"role": "user", "content": [{"text": "hi"}]}],
    )["stream"]


class _InterruptWhenEnding(SpanProcessor):
    """Stands in for a signal handler that raises a deadline while the span is being ended."""

    def on_end(self, span: ReadableSpan) -> None:
        raise KeyboardInterrupt


def test_sync_stream_callback_does_not_swallow_keyboard_interrupt(
    tracer_provider: TracerProvider,
) -> None:
    tracer_provider.add_span_processor(_InterruptWhenEnding())
    stream = _sync_converse_stream()
    with pytest.raises(KeyboardInterrupt):
        for _ in stream:
            pass


def _interrupt_on_call_to(function_name: str) -> Callable[[], None]:
    """Raises KeyboardInterrupt on the next call of the named function, as a signal handler
    that fires while that function starts would. Returns the function that undoes it."""

    def profile(frame: FrameType, event: str, arg: Any) -> None:
        if event == "call" and frame.f_code.co_name == function_name:
            sys.setprofile(None)
            raise KeyboardInterrupt

    sys.setprofile(profile)
    return lambda: sys.setprofile(None)


async def test_async_anthropic_messages_callback_does_not_swallow_keyboard_interrupt() -> None:
    # Under aioboto3 the Anthropic callback is the only guard around the telemetry code.
    body = b"".join(_claude_events())
    with aioresponses() as m:
        m.post(
            re.compile(r".*/invoke-with-response-stream$"),
            status=200,
            headers={"Content-Type": "application/vnd.amazon.eventstream"},
            body=body,
        )
        session = aioboto3.session.Session()
        async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
            response = await client.invoke_model_with_response_stream(
                modelId=_CLAUDE_MODEL_ID, body=_CLAUDE_BODY
            )
            stream = response["body"]
            undo = _interrupt_on_call_to("accumulate_event")
            try:
                with pytest.raises(KeyboardInterrupt):
                    async for _ in stream:
                        pass
            finally:
                undo()


def test_sync_stream_iteration_does_not_inspect_the_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _sync_converse_stream()
    calls: List[None] = []
    original = inspect.stack

    def counting_stack(*args: Any, **kwargs: Any) -> Any:
        calls.append(None)
        # Drop this wrapper's frame so callers that read their caller's name still get it.
        return original(*args, **kwargs)[1:]

    monkeypatch.setattr(inspect, "stack", counting_stack)
    events = list(stream)
    monkeypatch.undo()
    assert len(events) == len(_CONVERSE_EVENTS)
    assert not calls


async def _stalled_converse_stream(client: Any) -> Any:
    """A converse_stream whose connection delivers two events and then goes quiet."""
    frames = b"".join(_frame(t, p) for t, p in _CONVERSE_EVENTS[:2])

    class _Content:
        async def iter_chunks(self) -> Any:
            yield frames, True
            await asyncio.Event().wait()

    def before_send(request: Any, **_: Any) -> AioAWSResponse:
        raw = SimpleNamespace(content=_Content(), close=lambda: None, release=lambda: None)
        headers = {"content-type": "application/vnd.amazon.eventstream"}
        return AioAWSResponse(request.url, 200, headers, raw)

    client.meta.events.register("before-send.*", before_send)
    response = await client.converse_stream(
        modelId=_CLAUDE_MODEL_ID,
        messages=[{"role": "user", "content": [{"text": "hi"}]}],
    )
    return response["stream"]


async def _cancel_in_this_task(awaitable: Any, delay: float) -> None:
    """Cancels the awaited read in the current task after `delay`, as asyncio.timeout()
    does on Python 3.11+ (asyncio.wait_for on 3.10 would run it in another task)."""
    task = asyncio.current_task()
    assert task is not None
    handle = asyncio.get_running_loop().call_later(delay, task.cancel)
    try:
        await awaitable
    except asyncio.CancelledError:
        if hasattr(task, "uncancel"):
            task.uncancel()
    else:
        pytest.fail("the read was not cancelled")
    finally:
        handle.cancel()


async def test_async_stream_read_cancelled_by_timeout_keeps_the_job_span_current(
    tracer_provider: TracerProvider,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    session = aioboto3.session.Session()
    async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
        with tracer.start_as_current_span("job") as job:
            events = (await _stalled_converse_stream(client)).__aiter__()
            await events.__anext__()
            await events.__anext__()
            await _cancel_in_this_task(events.__anext__(), delay=0.05)
            assert trace_api.get_current_span().get_span_context() == job.get_span_context()


async def test_async_stream_read_cancelled_by_timeout_does_not_leak_context_after_job(
    tracer_provider: TracerProvider,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    session = aioboto3.session.Session()
    async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
        with tracer.start_as_current_span("job"):
            events = (await _stalled_converse_stream(client)).__aiter__()
            await events.__anext__()
            await events.__anext__()
            await _cancel_in_this_task(events.__anext__(), delay=0.05)
        # The job is over, so no span belongs to this task any more. The abandoned read must
        # not restore the job's context at the task's next suspension.
        await asyncio.sleep(0)
        gc.collect()
        assert not trace_api.get_current_span().get_span_context().is_valid


@pytest.mark.parametrize(
    "bad_chunk",
    [pytest.param("not json", id="invalid_json"), pytest.param("[1, 2]", id="not_an_object")],
)
async def test_async_claude_stream_with_malformed_chunk_does_not_raise_into_user_code(
    bad_chunk: str,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    frames = _claude_events()
    frames.insert(2, _chunk_frame(bad_chunk))
    with aioresponses() as m:
        m.post(
            re.compile(r".*/invoke-with-response-stream$"),
            status=200,
            headers={"Content-Type": "application/vnd.amazon.eventstream"},
            body=b"".join(frames),
        )
        session = aioboto3.session.Session()
        async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
            response = await client.invoke_model_with_response_stream(
                modelId=_CLAUDE_MODEL_ID, body=_CLAUDE_BODY
            )
            received: List[Optional[Any]] = []
            async for event in response["body"]:
                received.append(event)
    assert len(received) == len(frames)
    assert len(in_memory_span_exporter.get_finished_spans()) == 1
