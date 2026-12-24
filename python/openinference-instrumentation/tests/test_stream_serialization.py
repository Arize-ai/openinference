"""
Recording a decorated function's input or output must not read the streams held by
dataclasses or pydantic models, or the caller gets them back empty.
"""

import io
from dataclasses import dataclass
from typing import Iterator, List

import pydantic
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import OITracer
from openinference.semconv.trace import SpanAttributes


@dataclass
class StreamingResponse:
    # Shaped like LlamaIndex's StreamingResponse, whose __str__ reads response_gen.
    response_gen: Iterator[str]

    def __str__(self) -> str:
        return "".join(self.response_gen)


class Upload(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)
    file: io.BytesIO


class Batch(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)
    uploads: List[Upload]


def _tokens() -> Iterator[str]:
    yield from ["Hello", " ", "world"]


def test_decorator_does_not_drain_generator_held_by_dataclass(
    tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    @tracer.chain
    def query() -> StreamingResponse:
        return StreamingResponse(response_gen=_tokens())

    response = query()

    assert list(response.response_gen) == ["Hello", " ", "world"]
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert str(span.attributes[SpanAttributes.OUTPUT_VALUE]).startswith('"StreamingResponse(')


def test_decorator_does_not_drain_stream_held_by_pydantic_model(
    tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    @tracer.chain
    def upload(batch: Batch) -> Upload:
        return Upload(file=io.BytesIO(b"line one\nline two\n"))

    batch = Batch(uploads=[Upload(file=io.BytesIO(b"nested\n"))])
    result = upload(batch)

    assert result.file.read() == b"line one\nline two\n"
    assert batch.uploads[0].file.read() == b"nested\n"
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert str(span.attributes[SpanAttributes.OUTPUT_VALUE]).startswith('"Upload(')


def test_pydantic_model_without_streams_is_still_serialized_as_json(
    tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    class Embedding(pydantic.BaseModel):
        vector: List[float]
        label: str

    @tracer.chain
    def embed() -> Embedding:
        return Embedding(vector=[0.5, 1.0], label="a")

    embed()

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[SpanAttributes.OUTPUT_VALUE] == '{"vector": [0.5, 1.0], "label": "a"}'
    assert span.attributes[SpanAttributes.OUTPUT_MIME_TYPE] == "application/json"
