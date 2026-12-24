"""The converse_stream callback must not pad, mutate or mis-assemble the streamed content blocks.

The responses are real AWS event streams served from a ``before-send`` hook, so the botocore
``EventStream`` behaves exactly as it does against Bedrock.
"""

import json
import struct
import zlib
from typing import Any, Dict, Iterator, List, Tuple

import boto3
from botocore.awsrequest import AWSResponse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.bedrock._converse_stream_callback import _ConverseStreamCallback

_CLIENT_KWARGS = {
    "region_name": "us-east-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}
_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"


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


def _converse_stream(events: List[Tuple[str, Dict[str, Any]]]) -> Any:
    """Opens a `converse_stream` response made of `events` and returns its stream."""
    frames = [_frame(event_type, payload) for event_type, payload in events]

    def before_send(request: Any, **_: Any) -> AWSResponse:
        headers = {"content-type": "application/vnd.amazon.eventstream"}
        return AWSResponse(request.url, 200, headers, _Raw(frames))

    client = boto3.client("bedrock-runtime", **_CLIENT_KWARGS)
    client.meta.events.register("before-send.*", before_send)
    response = client.converse_stream(
        modelId=_MODEL_ID,
        messages=[{"role": "user", "content": [{"text": "hi"}]}],
    )
    return response["stream"]


_TOOL_USE_EVENTS: List[Tuple[str, Dict[str, Any]]] = [
    ("messageStart", {"role": "assistant"}),
    (
        "contentBlockStart",
        {
            "contentBlockIndex": 0,
            "start": {"toolUse": {"toolUseId": "tooluse_1", "name": "top_song"}},
        },
    ),
    ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"sign":'}}}),
    ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": ' "WZPZ"}'}}}),
    ("contentBlockStop", {"contentBlockIndex": 0}),
    ("messageStop", {"stopReason": "tool_use"}),
]


def test_content_block_index_does_not_pad_output_messages(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    index = 2_000
    events = list(
        _converse_stream(
            [
                ("messageStart", {"role": "assistant"}),
                ("contentBlockDelta", {"contentBlockIndex": index, "delta": {"text": "hello"}}),
                ("contentBlockStop", {"contentBlockIndex": index}),
                ("messageStop", {"stopReason": "end_turn"}),
            ]
        )
    )
    assert len(events) == 4
    (span,) = in_memory_span_exporter.get_finished_spans()
    output_message = json.loads(str((span.attributes or {})["output.value"]))
    # Only the one block that was streamed may be recorded; the instrumentor must not
    # allocate a placeholder block for every index below `contentBlockIndex`.
    assert len(output_message["content"]) < 10, len(output_message["content"])


def test_content_block_start_event_is_not_mutated() -> None:
    events = list(_converse_stream(_TOOL_USE_EVENTS))
    start = next(e for e in events if "contentBlockStart" in e)["contentBlockStart"]["start"]
    # Bedrock sent no input with the start of the block.
    assert start == {"toolUse": {"toolUseId": "tooluse_1", "name": "top_song"}}


def test_app_accumulating_tool_input_on_start_event_gets_valid_json(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tool_use: Dict[str, Any] = {}
    for event in _converse_stream(_TOOL_USE_EVENTS):
        if "contentBlockStart" in event:
            tool_use = event["contentBlockStart"]["start"]["toolUse"]
            tool_use["input"] = ""
        elif "contentBlockDelta" in event:
            tool_use["input"] += event["contentBlockDelta"]["delta"]["toolUse"]["input"]
    assert json.loads(tool_use["input"]) == {"sign": "WZPZ"}
    (span,) = in_memory_span_exporter.get_finished_spans()
    key = "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"
    assert json.loads(str((span.attributes or {})[key])) == {"sign": "WZPZ"}


class _CopyCountingText(str):
    """
    A text delta that counts the characters copied when text received earlier is
    concatenated onto it: `earlier + delta` calls this __radd__, as str subclasses
    take precedence for reflected operators.
    """

    copied = 0

    def __radd__(self, other: str) -> str:
        _CopyCountingText.copied += len(other)
        return str(other) + str(self)


def test_streamed_text_is_not_recopied_on_every_delta(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # Re-concatenating the text received so far on every delta copies it once per delta,
    # which is quadratic in the length of the answer.
    deltas = [_CopyCountingText("x" * 1_000) for _ in range(200)]
    span = tracer_provider.get_tracer(__name__).start_span("converse_stream")
    request: Dict[str, Any] = {"modelId": _MODEL_ID, "messages": []}
    callback = _ConverseStreamCallback(span, request)  # type: ignore[arg-type]
    _CopyCountingText.copied = 0
    for delta in deltas:
        callback({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": delta}}})
    callback(StopIteration())
    total = sum(len(delta) for delta in deltas)
    assert _CopyCountingText.copied <= total, (_CopyCountingText.copied, total)
    (finished,) = in_memory_span_exporter.get_finished_spans()
    output_message = json.loads(str((finished.attributes or {})["output.value"]))
    assert output_message["content"] == [{"text": "x" * total}]
