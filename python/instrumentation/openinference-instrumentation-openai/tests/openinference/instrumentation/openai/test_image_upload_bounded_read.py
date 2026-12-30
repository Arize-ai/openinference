import base64
from io import BytesIO
from typing import Any, Callable, Iterator, Mapping, Optional, cast

import openai
import pytest
from httpx import Response
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue
from respx import MockRouter

from openinference.instrumentation import REDACTED_VALUE, Blob, TraceConfig
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import ImageAttributes, SpanAttributes

_OPENAI_BASE_URL = "https://api.openai.com/v1/"
_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"
_INPUT_IMAGE = f"{SpanAttributes.INPUT_IMAGES}.0.{ImageAttributes.IMAGE_URL}"
_PNG_HEADER = b"\x89PNG\r\n\x1a\n"

_MAX_LENGTH = 1_000
# Base64 of this is about 267 kB, far above _MAX_LENGTH. httpx reads uploads in 64 kB pieces.
_OVERSIZED = _PNG_HEADER + b"\x00" * 200_000
_SMALL = _PNG_HEADER + b"small"


class _RecordingFile(BytesIO):
    """An upload that remembers how many bytes each read() call returned."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.read_sizes: list[int] = []

    def read(self, size: Optional[int] = -1) -> bytes:
        data = super().read(size)
        self.read_sizes.append(len(data))
        return data


@pytest.fixture
def instrument_with_max_length(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Iterator[Callable[[int], None]]:
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]

    def _instrument(max_length: int) -> None:
        OpenAIInstrumentor().instrument(  # type: ignore[no-untyped-call]
            tracer_provider=tracer_provider,
            config=TraceConfig(base64_image_max_length=max_length),
        )

    yield _instrument

    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    in_memory_span_exporter.clear()


async def _edit(is_async: bool, upload: _RecordingFile) -> None:
    request: dict[str, Any] = {
        "image": ("source.png", upload, "image/png"),
        "prompt": "remove the background",
    }
    if is_async:
        await openai.AsyncOpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL).images.edit(**request)
    else:
        openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL).images.edit(**request)


def _input_image_attribute(exporter: InMemorySpanExporter) -> AttributeValue | None:
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    ]
    assert len(spans) == 1
    assert spans[0].status.is_ok
    return cast(Mapping[str, AttributeValue], spans[0].attributes).get(_INPUT_IMAGE)


@pytest.fixture(autouse=True)
def images_edits_route(respx_mock: MockRouter) -> None:
    respx_mock.post(_OPENAI_BASE_URL + "images/edits").mock(
        return_value=Response(
            status_code=200,
            json={"created": 1, "data": [{"url": "https://example.com/edited.png"}]},
        )
    )


@pytest.mark.parametrize("is_async", [False, True])
async def test_oversized_upload_is_not_read_whole_to_build_a_redacted_data_url(
    instrument_with_max_length: Callable[[int], None],
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
) -> None:
    instrument_with_max_length(_MAX_LENGTH)
    upload = _RecordingFile(_OVERSIZED)

    await _edit(is_async, upload)

    assert _input_image_attribute(in_memory_span_exporter) == REDACTED_VALUE
    # The SDK streams the upload in pieces; only the instrumentor reads it in one go.
    assert max(upload.read_sizes) < len(_OVERSIZED)


@pytest.mark.parametrize("is_async", [False, True])
async def test_small_upload_is_still_recorded_as_a_data_url(
    instrument_with_max_length: Callable[[int], None],
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
) -> None:
    instrument_with_max_length(_MAX_LENGTH)
    upload = _RecordingFile(_SMALL)

    await _edit(is_async, upload)

    expected = f"data:image/png;base64,{base64.b64encode(_SMALL).decode('ascii')}"
    assert _input_image_attribute(in_memory_span_exporter) == expected


class _RecordingUploader:
    """A blob uploader that keeps what it is given and answers with a fixed URI."""

    def __init__(self) -> None:
        self.blobs: list[Blob] = []

    def upload(self, blob: Blob) -> Optional[str]:
        self.blobs.append(blob)
        return "https://blobs.example.com/source.png"

    def shutdown(self, timeout_sec: float = 10.0) -> None:
        pass


@pytest.mark.parametrize("is_async", [False, True])
async def test_oversized_upload_is_read_for_a_blob_uploader(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
) -> None:
    # A blob uploader stores an oversized image instead of redacting it, so it needs the bytes.
    uploader = _RecordingUploader()
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    OpenAIInstrumentor().instrument(  # type: ignore[no-untyped-call]
        tracer_provider=tracer_provider,
        config=TraceConfig(base64_image_max_length=_MAX_LENGTH, blob_uploader=uploader),
    )
    try:
        await _edit(is_async, _RecordingFile(_OVERSIZED))
    finally:
        OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]

    assert _input_image_attribute(in_memory_span_exporter) == "https://blobs.example.com/source.png"
    assert len(uploader.blobs) == 1
