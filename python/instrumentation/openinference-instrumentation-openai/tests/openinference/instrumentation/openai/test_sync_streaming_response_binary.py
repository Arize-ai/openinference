"""Binary `.with_streaming_response` bodies must stay unread until the caller reads them.

Neither the sync nor the async client may read the body into memory, or serialize it into
`output.value`, before the caller's `with` block starts.
"""

from typing import AsyncIterator, Iterator, List

import httpx
import openai
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import SpanAttributes

_CHUNK = b"\x00\x01\xfe\xff" * 4096
_NUM_CHUNKS = 16
_BODY_SIZE = len(_CHUNK) * _NUM_CHUNKS


class _CountingSyncStream(httpx.SyncByteStream):
    def __init__(self) -> None:
        self.bytes_pulled = 0

    def __iter__(self) -> Iterator[bytes]:
        for _ in range(_NUM_CHUNKS):
            self.bytes_pulled += len(_CHUNK)
            yield _CHUNK


class _CountingAsyncStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.bytes_pulled = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(_NUM_CHUNKS):
            self.bytes_pulled += len(_CHUNK)
            yield _CHUNK


def _assert_output_value_not_a_serialization_of_the_body(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    output_value = (spans[0].attributes or {}).get(SpanAttributes.OUTPUT_VALUE)
    assert output_value is None or len(str(output_value)) < _BODY_SIZE // 100


class TestSyncStreamingResponseBinary:
    def test_files_content_body_is_unread_inside_with_block(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _CountingSyncStream()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                stream=stream,
            )
        )
        client = openai.OpenAI(
            api_key="sk-test",
            http_client=httpx.Client(transport=transport),  # type: ignore[arg-type]  # httpx2 on openai>=3
            max_retries=0,
        )
        received: List[bytes] = []
        with client.files.with_streaming_response.content("file-abc") as response:
            assert stream.bytes_pulled == 0, "the body was read before the caller asked for it"
            for chunk in response.iter_bytes():
                received.append(chunk)
        assert sum(len(c) for c in received) == _BODY_SIZE
        _assert_output_value_not_a_serialization_of_the_body(in_memory_span_exporter)

    def test_speech_body_is_unread_inside_with_block(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _CountingSyncStream()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "audio/mpeg"},
                stream=stream,
            )
        )
        client = openai.OpenAI(
            api_key="sk-test",
            http_client=httpx.Client(transport=transport),  # type: ignore[arg-type]  # httpx2 on openai>=3
            max_retries=0,
        )
        received: List[bytes] = []
        with client.audio.speech.with_streaming_response.create(
            model="tts-1", voice="alloy", input="hello"
        ) as response:
            assert stream.bytes_pulled == 0, "the body was read before the caller asked for it"
            for chunk in response.iter_bytes():
                received.append(chunk)
        assert sum(len(c) for c in received) == _BODY_SIZE
        _assert_output_value_not_a_serialization_of_the_body(in_memory_span_exporter)


class TestAsyncStreamingResponseBinary:
    """The async client leaves binary bodies unread too."""

    async def test_files_content_body_is_unread_inside_with_block(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _CountingAsyncStream()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                stream=stream,
            )
        )
        client = openai.AsyncOpenAI(
            api_key="sk-test",
            http_client=httpx.AsyncClient(transport=transport),  # type: ignore[arg-type]  # httpx2 on openai>=3
            max_retries=0,
        )
        received: List[bytes] = []
        async with client.files.with_streaming_response.content("file-abc") as response:
            assert stream.bytes_pulled == 0, "the body was read before the caller asked for it"
            async for chunk in response.iter_bytes():
                received.append(chunk)
        assert sum(len(c) for c in received) == _BODY_SIZE
        _assert_output_value_not_a_serialization_of_the_body(in_memory_span_exporter)
