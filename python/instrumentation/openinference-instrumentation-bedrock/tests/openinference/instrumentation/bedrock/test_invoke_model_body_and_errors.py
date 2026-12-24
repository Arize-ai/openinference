import base64
import inspect
import io
import json
import logging
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List

import aioboto3
import boto3
import pytest
import urllib3
import yaml  # type: ignore[import-untyped]
from aioresponses import aioresponses
from botocore.awsrequest import AWSResponse
from botocore.config import Config
from botocore.exceptions import IncompleteReadError, ResponseStreamingError
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.bedrock import BedrockInstrumentor
from openinference.semconv.trace import SpanAttributes

_CASSETTES_DIR = Path(__file__).resolve().parent / "cassettes"
_OWN_CASSETTES = "test_invoke_model_body_and_errors"
_CLAUDE_CASSETTE = "TestClaudeInvokeModelMessageApi.test_invoke_model"
_CLAUDE_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
_CLIENT_KWARGS = {
    "region_name": "us-east-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}
_PROMPT = json.dumps(
    {
        "messages": [{"role": "user", "content": "Hello there."}],
        "max_tokens": 1000,
        "anthropic_version": "bedrock-2023-05-31",
    }
)


def _cassette_response_body(cassette_name: str) -> bytes:
    with open(_CASSETTES_DIR / f"{cassette_name}.yaml") as f:
        interactions = yaml.safe_load(f)["interactions"]
    return str(interactions[0]["response"]["body"]["string"]).encode()


_EXPECTED_BODY = _cassette_response_body(_CLAUDE_CASSETTE)


def _sync_invoke_model(vcr: Any) -> Any:
    client = boto3.client("bedrock-runtime", **_CLIENT_KWARGS)
    with vcr.use_cassette(_CLAUDE_CASSETTE):
        return client.invoke_model(modelId=_CLAUDE_MODEL_ID, body=_PROMPT)["body"]


def test_sync_invoke_model_body_context_manager_yields_unread_stream(vcr: Any) -> None:
    body = _sync_invoke_model(vcr)
    with body as stream:
        assert stream.read() == _EXPECTED_BODY


def test_sync_invoke_model_body_readlines_returns_the_body(vcr: Any) -> None:
    body = _sync_invoke_model(vcr)
    assert b"".join(body.readlines()) == _EXPECTED_BODY


def test_sync_invoke_model_body_readinto_fills_the_buffer(vcr: Any) -> None:
    body = _sync_invoke_model(vcr)
    buffer = bytearray(len(_EXPECTED_BODY))
    assert body.readinto(buffer) == len(_EXPECTED_BODY)
    assert bytes(buffer) == _EXPECTED_BODY


def test_sync_invoke_model_body_tell_is_zero_before_reading(vcr: Any) -> None:
    body = _sync_invoke_model(vcr)
    assert body.tell() == 0


async def _async_invoke_model_body(
    read_aio_cassette: Any,
    in_memory_span_exporter: InMemorySpanExporter,
    consume: Any,
) -> None:
    with aioresponses() as m:
        read_aio_cassette(str(_CASSETTES_DIR / f"{_CLAUDE_CASSETTE}.yaml"), m)
        session = aioboto3.session.Session()
        async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
            response = await client.invoke_model(modelId=_CLAUDE_MODEL_ID, body=_PROMPT)
            await consume(response["body"])


async def test_async_invoke_model_body_read_in_chunks_terminates(
    in_memory_span_exporter: InMemorySpanExporter,
    read_aio_cassette: Any,
) -> None:
    chunk_size = 100
    max_chunks = len(_EXPECTED_BODY) // chunk_size + 5

    async def consume(body: Any) -> None:
        chunks: List[bytes] = []
        while len(chunks) < max_chunks:
            chunk = await body.read(chunk_size)
            if not chunk:
                break
            chunks.append(chunk)
        # A caller's `while chunk := await body.read(n)` loop must reach the end of the body.
        assert len(chunks) < max_chunks, "read(n) never reached the end of the body"
        assert b"".join(chunks) == _EXPECTED_BODY

    await _async_invoke_model_body(read_aio_cassette, in_memory_span_exporter, consume)


async def test_async_invoke_model_body_can_be_closed_unread(
    in_memory_span_exporter: InMemorySpanExporter,
    read_aio_cassette: Any,
) -> None:
    async def consume(body: Any) -> None:
        result = body.close()
        if inspect.isawaitable(result):
            await result
        # While the body is still referenced, closing it ends the span, without response
        # attributes or a status since nothing was read.
        (span,) = in_memory_span_exporter.get_finished_spans()
        assert span.status.status_code == StatusCode.UNSET
        assert SpanAttributes.OUTPUT_VALUE not in (span.attributes or {})

    await _async_invoke_model_body(read_aio_cassette, in_memory_span_exporter, consume)


async def test_async_invoke_model_body_iter_chunks_yields_the_body(
    in_memory_span_exporter: InMemorySpanExporter,
    read_aio_cassette: Any,
) -> None:
    async def consume(body: Any) -> None:
        chunks = [chunk async for chunk in body.iter_chunks(100)]
        assert b"".join(chunks) == _EXPECTED_BODY

    await _async_invoke_model_body(read_aio_cassette, in_memory_span_exporter, consume)
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.is_ok


async def test_async_invoke_model_body_supports_async_iteration(
    in_memory_span_exporter: InMemorySpanExporter,
    read_aio_cassette: Any,
) -> None:
    async def consume(body: Any) -> None:
        chunks = [chunk async for chunk in body]
        assert b"".join(chunks) == _EXPECTED_BODY

    await _async_invoke_model_body(read_aio_cassette, in_memory_span_exporter, consume)


async def test_async_invoke_model_body_readlines_returns_the_body(
    in_memory_span_exporter: InMemorySpanExporter,
    read_aio_cassette: Any,
) -> None:
    async def consume(body: Any) -> None:
        assert b"".join(await body.readlines()) == _EXPECTED_BODY

    await _async_invoke_model_body(read_aio_cassette, in_memory_span_exporter, consume)


async def test_async_invoke_model_body_supports_async_with(
    in_memory_span_exporter: InMemorySpanExporter,
    read_aio_cassette: Any,
) -> None:
    async def consume(body: Any) -> None:
        async with body:
            pass
        # While the body is still referenced, closing it ends the span, without response
        # attributes or a status since nothing was read.
        (span,) = in_memory_span_exporter.get_finished_spans()
        assert span.status.status_code == StatusCode.UNSET
        assert SpanAttributes.OUTPUT_VALUE not in (span.attributes or {})

    await _async_invoke_model_body(read_aio_cassette, in_memory_span_exporter, consume)


def _truncated_invoke_model_client() -> Any:
    """Client whose InvokeModel response ends after 20 of 1000 declared bytes."""

    def before_send(request: Any, **kwargs: Any) -> AWSResponse:
        raw = urllib3.HTTPResponse(
            body=io.BytesIO(b'{"id": "msg_1", "type"'),
            headers={"Content-Length": "1000"},
            status=200,
            preload_content=False,
            enforce_content_length=True,
        )
        return AWSResponse(
            request.url,
            200,
            {"content-type": "application/json", "content-length": "1000"},
            raw,
        )

    client = boto3.client(
        "bedrock-runtime", **_CLIENT_KWARGS, config=Config(retries={"total_max_attempts": 1})
    )
    client.meta.events.register("before-send.bedrock-runtime.InvokeModel", before_send)
    return client


def test_sync_invoke_model_truncated_body_raises_to_the_caller() -> None:
    client = _truncated_invoke_model_client()
    with pytest.raises((ResponseStreamingError, IncompleteReadError)):
        client.invoke_model(modelId=_CLAUDE_MODEL_ID, body=_PROMPT)["body"].read()


def test_sync_invoke_model_truncated_body_does_not_mark_span_ok(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = _truncated_invoke_model_client()
    try:
        client.invoke_model(modelId=_CLAUDE_MODEL_ID, body=_PROMPT)["body"].read()
    except (ResponseStreamingError, IncompleteReadError):
        pass
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code != StatusCode.OK


_SECRET = "SECRET-MODEL-OUTPUT-7731"


def _instrument_with(tracer_provider: TracerProvider, config: TraceConfig) -> None:
    BedrockInstrumentor().uninstrument()
    BedrockInstrumentor().instrument(tracer_provider=tracer_provider, config=config)


def _event_stream_frame(event_type: str, payload: Dict[str, Any]) -> bytes:
    def header(name: str, value: str) -> bytes:
        encoded_name, encoded_value = name.encode(), value.encode()
        return (
            struct.pack("B", len(encoded_name))
            + encoded_name
            + b"\x07"
            + struct.pack(">H", len(encoded_value))
            + encoded_value
        )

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


class _RawResponse:
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        yield from self.chunks

    def read(self, amt: Any = None) -> bytes:
        return b"".join(self.chunks)

    def close(self) -> None:
        pass

    release_conn = close


def _event_stream_client(service: str, operation: str, *frames: bytes) -> Any:
    def before_send(request: Any, **kwargs: Any) -> AWSResponse:
        return AWSResponse(
            request.url,
            200,
            {"content-type": "application/vnd.amazon.eventstream"},
            _RawResponse(*frames),
        )

    client = boto3.client(
        service,
        region_name="us-east-1",
        aws_access_key_id="123",
        aws_secret_access_key="321",
        config=Config(retries={"total_max_attempts": 1}),
    )
    client.meta.events.register(f"before-send.{service}.{operation}", before_send)
    return client


def _openinference_log_text(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(
        f"{record.name} {record.getMessage()}"
        for record in caplog.records
        if record.name.startswith("openinference")
    )


def test_hidden_outputs_are_not_logged_for_text_completion_stream(
    tracer_provider: TracerProvider,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _instrument_with(tracer_provider, TraceConfig(hide_outputs=True))
    chunks = [
        {"type": "completion", "completion": _SECRET, "stop_reason": None},
        {"type": "completion", "completion": "", "stop_reason": "stop_sequence"},
    ]
    client = _event_stream_client(
        "bedrock-runtime",
        "InvokeModelWithResponseStream",
        *(
            _event_stream_frame(
                "chunk", {"bytes": base64.b64encode(json.dumps(c).encode()).decode()}
            )
            for c in chunks
        ),
    )
    caplog.set_level(logging.DEBUG)

    response = client.invoke_model_with_response_stream(
        modelId="anthropic.claude-v2",
        body=json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "prompt": "\n\nHuman: hi\n\nAssistant:",
                "max_tokens_to_sample": 10,
            }
        ),
    )
    assert len(list(response["body"])) == len(chunks)

    assert _SECRET not in _openinference_log_text(caplog)


def test_hidden_inputs_are_not_logged_when_agent_message_is_not_loose_json(
    tracer_provider: TracerProvider,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _instrument_with(tracer_provider, TraceConfig(hide_inputs=True, hide_outputs=True))
    secret = "SECRET-USER-MESSAGE-5519"
    prompt = {
        "system": "You are an agent.",
        "messages": [{"role": "user", "content": f"[{{text=I can't share {secret}, type=text}}]"}],
    }
    trace_events = [
        {
            "orchestrationTrace": {
                "modelInvocationInput": {
                    "text": json.dumps(prompt),
                    "traceId": "trace-0",
                    "type": "ORCHESTRATION",
                    "foundationModel": _CLAUDE_MODEL_ID,
                }
            }
        },
        {
            "orchestrationTrace": {
                "observation": {
                    "finalResponse": {"text": "done"},
                    "traceId": "trace-0",
                    "type": "FINISH",
                }
            }
        },
    ]
    client = _event_stream_client(
        "bedrock-agent-runtime",
        "InvokeAgent",
        *(
            _event_stream_frame(
                "trace",
                {"agentId": "A", "agentAliasId": "B", "sessionId": "session-1", "trace": trace},
            )
            for trace in trace_events
        ),
        _event_stream_frame("chunk", {"bytes": base64.b64encode(b"done").decode()}),
    )
    caplog.set_level(logging.DEBUG)

    response = client.invoke_agent(
        inputText="hi", agentId="A", agentAliasId="B", sessionId="session-1", enableTrace=True
    )
    assert len(list(response["completion"])) == len(trace_events) + 1

    assert secret not in _openinference_log_text(caplog)


_CLIENT_KWARGS_RAG = {
    "region_name": "ap-south-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}
_RAG_REQUEST = {
    "input": {"text": "What is Task Decomposition?"},
    "retrieveAndGenerateConfiguration": {
        "knowledgeBaseConfiguration": {
            "knowledgeBaseId": "SSGLURQ9A5",
            "modelArn": "anthropic.claude-3-haiku-20240307-v1:0",
        },
        "type": "KNOWLEDGE_BASE",
    },
}
_RAG_ANSWER = "I cannot answer that from the knowledge base."
_RETRIEVE_REQUEST = {
    "knowledgeBaseId": "SSGLURQ9A5",
    "retrievalQuery": {"text": "What is task Decomposition?"},
}


@pytest.mark.parametrize("cassette", ["rag_without_citations", "rag_null_citations"])
def test_retrieve_and_generate_without_citations_does_not_raise(
    vcr: Any,
    in_memory_span_exporter: InMemorySpanExporter,
    cassette: str,
) -> None:
    client = boto3.client("bedrock-agent-runtime", **_CLIENT_KWARGS_RAG)
    with vcr.use_cassette(f"{_OWN_CASSETTES}/{cassette}"):
        response = client.retrieve_and_generate(**_RAG_REQUEST)
    assert response["output"]["text"] == _RAG_ANSWER
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.attributes and span.attributes["output.value"] == _RAG_ANSWER


async def test_async_retrieve_and_generate_without_citations_does_not_raise(
    in_memory_span_exporter: InMemorySpanExporter,
    read_aio_cassette: Any,
) -> None:
    with aioresponses() as m:
        read_aio_cassette(str(_CASSETTES_DIR / _OWN_CASSETTES / "rag_without_citations.yaml"), m)
        session = aioboto3.session.Session(region_name="ap-south-1")
        async with session.client("bedrock-agent-runtime", **_CLIENT_KWARGS_RAG) as client:
            response = await client.retrieve_and_generate(**_RAG_REQUEST)
    assert response["output"]["text"] == _RAG_ANSWER
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.attributes and span.attributes["output.value"] == _RAG_ANSWER


def test_retrieve_without_results_does_not_raise(
    vcr: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = boto3.client("bedrock-agent-runtime", **_CLIENT_KWARGS_RAG)
    with vcr.use_cassette(f"{_OWN_CASSETTES}/retrieve_without_results"):
        response = client.retrieve(**_RETRIEVE_REQUEST)
    assert "retrievalResults" not in response
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.is_ok
