from typing import Iterator, Tuple

from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation.groq._utils import _finish_tracing
from openinference.instrumentation.groq._with_span import _WithSpan
from openinference.semconv.trace import SpanAttributes


def _failing_attributes() -> Iterator[Tuple[str, AttributeValue]]:
    raise RuntimeError("attribute extraction failed")
    yield  # pragma: no cover


def test_finish_tracing_ends_span_when_attributes_fail(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("test-span")
    with_span = _WithSpan(span=span)

    _finish_tracing(
        with_span=with_span,
        attributes=_failing_attributes(),
        extra_attributes=[(SpanAttributes.LLM_MODEL_NAME, "llama-3.1-8b-instant")],
        status=trace_api.Status(trace_api.StatusCode.OK),
    )

    assert with_span.is_finished
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code is trace_api.StatusCode.OK
    attributes = dict(spans[0].attributes or {})
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "llama-3.1-8b-instant"
    assert not attributes


def test_finish_tracing_ends_span_when_extra_attributes_fail(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("test-span")
    with_span = _WithSpan(span=span)

    _finish_tracing(
        with_span=with_span,
        attributes=[(SpanAttributes.OUTPUT_VALUE, "hello")],
        extra_attributes=_failing_attributes(),
        status=trace_api.Status(trace_api.StatusCode.OK),
    )

    assert with_span.is_finished
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code is trace_api.StatusCode.OK
    attributes = dict(spans[0].attributes or {})
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "hello"
    assert not attributes


def test_finish_tracing_ends_span_when_both_attribute_iterables_fail(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("test-span")
    with_span = _WithSpan(span=span)

    _finish_tracing(
        with_span=with_span,
        attributes=_failing_attributes(),
        extra_attributes=_failing_attributes(),
        status=trace_api.Status(trace_api.StatusCode.ERROR, "boom"),
    )

    assert with_span.is_finished
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code is trace_api.StatusCode.ERROR
    assert spans[0].status.description == "boom"
    assert not (spans[0].attributes or {})
