import asyncio
import gc
import logging
from typing import Any, AsyncGenerator, Dict

import pytest
from haystack import component
from haystack.core.pipeline.pipeline import Pipeline
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import suppress_tracing

AsyncPipeline: type[Any] = Pipeline
try:
    from haystack.core.pipeline.async_pipeline import AsyncPipeline as _AsyncPipeline

    AsyncPipeline = _AsyncPipeline
except ImportError:
    pass

_GENERATOR_SPAN = f"{AsyncPipeline.__name__}.run_async_generator"


@component
class Shout:
    @component.output_types(text=str)
    def run(self, text: str) -> Dict[str, str]:
        return {"text": text.upper()}


@component
class Exclaim:
    @component.output_types(text=str)
    def run(self, text: str) -> Dict[str, str]:
        return {"text": text + "!"}


@component
class Explode:
    @component.output_types(text=str)
    def run(self, text: str) -> Dict[str, str]:
        raise ValueError("boom")


def _pipeline() -> Any:
    pipeline = AsyncPipeline()
    pipeline.add_component("shout", Shout())
    pipeline.add_component("exclaim", Exclaim())
    pipeline.connect("shout.text", "exclaim.text")
    return pipeline


def _stream(pipeline: Any) -> AsyncGenerator[Dict[str, Any], None]:
    return pipeline.run_async_generator(  # type: ignore[no-any-return]
        {"shout": {"text": "hi"}}, include_outputs_from={"shout", "exclaim"}
    )


def _spans(exporter: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.name == name]


@pytest.fixture
def caller_span(tracer_provider: TracerProvider, setup_haystack_instrumentation: None) -> Any:
    with tracer_provider.get_tracer("test").start_as_current_span("caller") as span:
        yield span


class TestRunAsyncGeneratorContext:
    async def test_tracing_suppressed_between_items_applies_to_the_next_component(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _stream(_pipeline())
        await stream.__anext__()
        with suppress_tracing():
            async for _ in stream:
                pass
        names = [span.name for span in in_memory_span_exporter.get_finished_spans()]
        assert "Shout.run" in names or "Shout.run_async" in names
        assert not [name for name in names if name.startswith("Exclaim")]

    async def test_caller_context_is_untouched_between_items(
        self, caller_span: trace_api.Span
    ) -> None:
        async for _ in _stream(_pipeline()):
            assert trace_api.get_current_span() is caller_span
        assert trace_api.get_current_span() is caller_span

    async def test_closing_early_ends_the_span_and_restores_context(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _stream(_pipeline())
        await stream.__anext__()
        await stream.aclose()
        assert trace_api.get_current_span() is caller_span
        (span,) = _spans(in_memory_span_exporter, _GENERATOR_SPAN)
        assert span.parent is not None
        assert span.parent.span_id == caller_span.get_span_context().span_id

    async def test_abandoned_stream_leaves_caller_context_alone(
        self,
        caller_span: trace_api.Span,
        caplog: pytest.LogCaptureFixture,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        with caplog.at_level(logging.ERROR, logger="opentelemetry.context"):
            async for _ in _stream(_pipeline()):
                break
            gc.collect()
            await asyncio.sleep(0.1)
        assert trace_api.get_current_span() is caller_span
        assert "Failed to detach context" not in caplog.text
        assert len(_spans(in_memory_span_exporter, _GENERATOR_SPAN)) == 1

    async def test_exception_in_consumer_loop_restores_context(
        self, caller_span: trace_api.Span
    ) -> None:
        with pytest.raises(ValueError, match="consumer"):
            async for _ in _stream(_pipeline()):
                raise ValueError("consumer")
        gc.collect()
        await asyncio.sleep(0.1)
        assert trace_api.get_current_span() is caller_span

    async def test_stream_that_is_never_started_leaves_context_alone(
        self, caller_span: trace_api.Span
    ) -> None:
        stream = _stream(_pipeline())
        assert trace_api.get_current_span() is caller_span
        await stream.aclose()
        assert trace_api.get_current_span() is caller_span

    async def test_interleaved_streams_stay_independent(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        first = _stream(_pipeline())
        second = _stream(_pipeline())
        await first.__anext__()
        await second.__anext__()
        await first.aclose()
        assert trace_api.get_current_span() is caller_span
        await second.aclose()
        assert trace_api.get_current_span() is caller_span
        spans = _spans(in_memory_span_exporter, _GENERATOR_SPAN)
        assert len(spans) == 2
        for span in spans:
            assert span.parent is not None
            assert span.parent.span_id == caller_span.get_span_context().span_id

    async def test_consumer_spans_are_not_children_of_the_pipeline_span(
        self,
        caller_span: trace_api.Span,
        tracer_provider: TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        tracer = tracer_provider.get_tracer("test")
        async for _ in _stream(_pipeline()):
            with tracer.start_as_current_span("consumer"):
                pass
        consumer_spans = _spans(in_memory_span_exporter, "consumer")
        assert consumer_spans
        for span in consumer_spans:
            assert span.parent is not None
            assert span.parent.span_id == caller_span.get_span_context().span_id

    async def test_component_spans_nest_under_the_pipeline_span(
        self, in_memory_span_exporter: InMemorySpanExporter, setup_haystack_instrumentation: None
    ) -> None:
        _ = [item async for item in _stream(_pipeline())]
        (pipeline_span,) = _spans(in_memory_span_exporter, _GENERATOR_SPAN)
        assert pipeline_span.parent is None
        assert pipeline_span.status.is_ok
        for name in ("Shout.run_async", "Exclaim.run_async", "Shout.run", "Exclaim.run"):
            for span in _spans(in_memory_span_exporter, name):
                assert span.parent is not None
                assert span.parent.span_id == pipeline_span.context.span_id

    async def test_failing_component_marks_the_span_as_error_and_restores_context(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        pipeline = AsyncPipeline()
        pipeline.add_component("explode", Explode())
        with pytest.raises(Exception, match="boom") as raised:
            async for _ in pipeline.run_async_generator({"explode": {"text": "hi"}}):
                pass
        assert trace_api.get_current_span() is caller_span
        (span,) = _spans(in_memory_span_exporter, _GENERATOR_SPAN)
        assert span.status.status_code == trace_api.StatusCode.ERROR
        assert span.status.description == str(raised.value)
        assert [event.name for event in span.events] == ["exception"]
        assert span.end_time is not None
