"""Deeply nested agent traces are processed in work that is linear in their depth.

The streams are real AWS event streams served from a ``before-send`` hook, so the
botocore ``EventStream`` behaves exactly as it does against Bedrock.
"""

import json
import struct
import zlib
from typing import Any, Dict, Iterator, List

import boto3
import pytest
from botocore.awsrequest import AWSResponse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import SpanAttributes

_CLIENT_KWARGS = {
    "region_name": "us-east-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}

_INNERMOST_OUTPUT = "output of the innermost routing classifier"
_RAW_RESPONSE = json.dumps(
    {"output": {"message": {"role": "assistant", "content": [{"text": _INNERMOST_OUTPUT}]}}}
)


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


def _trace_id(index: int, suffix: str) -> str:
    return f"{index:08x}-0000-0000-0000-000000000000-{suffix}"


def _trace_event(trace: Dict[str, Any]) -> bytes:
    payload = {"agentId": "AGENT", "agentAliasId": "ALIAS", "sessionId": "session", "trace": trace}
    return _frame("trace", payload)


def _nested_agent_stream(depth: int) -> List[bytes]:
    """Each collaborator is invoked by the previous one, ending in a routing classifier."""
    frames = [
        _trace_event(
            {
                "orchestrationTrace": {
                    "invocationInput": {
                        "traceId": _trace_id(i, "0"),
                        "invocationType": "AGENT_COLLABORATOR",
                        "agentCollaboratorInvocationInput": {
                            "agentCollaboratorName": f"collaborator-{i}",
                            "agentCollaboratorAliasArn": "arn:aws:bedrock:us-east-1:1:agent-alias/A/B",  # noqa: E501
                            "input": {"type": "TEXT", "text": f"question {i}"},
                        },
                    }
                }
            }
        )
        for i in range(depth)
    ]
    frames.append(
        _trace_event(
            {
                "routingClassifierTrace": {
                    "modelInvocationOutput": {
                        "traceId": _trace_id(depth, "0"),
                        "rawResponse": {"content": _RAW_RESPONSE},
                    }
                }
            }
        )
    )
    frames.append(_frame("chunk", {"bytes": "ZG9uZQ=="}))
    return frames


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


def _invoke_agent(depth: int) -> None:
    frames = _nested_agent_stream(depth)

    def before_send(request: Any, **_: Any) -> AWSResponse:
        headers = {"content-type": "application/vnd.amazon.eventstream"}
        return AWSResponse(request.url, 200, headers, _Raw(frames))

    client = boto3.client("bedrock-agent-runtime", **_CLIENT_KWARGS)
    client.meta.events.register("before-send.*", before_send)
    response = client.invoke_agent(
        agentId="AGENT", agentAliasId="ALIAS", sessionId="session", inputText="hi"
    )
    for _ in response["completion"]:
        pass


@pytest.fixture()
def raw_response_decodes(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Records each json.loads of the innermost rawResponse; the call itself is unchanged."""
    decodes: List[str] = []
    real_loads = json.loads

    def counting_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        if s == _RAW_RESPONSE:
            decodes.append(s)
        return real_loads(s, *args, **kwargs)

    monkeypatch.setattr(json, "loads", counting_loads)
    return decodes


def test_innermost_output_is_decoded_once_per_span_not_once_per_nesting_level(
    in_memory_span_exporter: InMemorySpanExporter,
    raw_response_decodes: List[str],
) -> None:
    depth = 50
    _invoke_agent(1)
    shallow_decodes = len(raw_response_decodes)
    shallow_spans = len(in_memory_span_exporter.get_finished_spans())
    raw_response_decodes.clear()
    in_memory_span_exporter.clear()

    _invoke_agent(depth)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == shallow_spans + (depth - 1)
    # every collaborator span reports the innermost output
    outputs = [(s.attributes or {}).get(SpanAttributes.OUTPUT_VALUE) for s in spans]
    assert outputs.count(_INNERMOST_OUTPUT) >= depth
    # the output is parsed from the innermost rawResponse a fixed number of times,
    # however deep the collaborators are nested
    assert len(raw_response_decodes) == shallow_decodes
