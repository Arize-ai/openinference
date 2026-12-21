from __future__ import annotations

from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.pydantic_ai.span_processor import OpenInferenceSpanProcessor


class TestSpanAttributeLimit:
    def test_processor_respects_max_span_attributes(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider(span_limits=SpanLimits(max_span_attributes=4))
        provider.add_span_processor(OpenInferenceSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        with tracer.start_as_current_span("chat gpt-4") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", "gpt-4")
            span.set_attribute("gen_ai.system", "openai")
            span.set_attribute("gen_ai.usage.input_tokens", 5)
            assert len(span.attributes) == 4

        (exported,) = exporter.get_finished_spans()
        assert exported.attributes is not None
        assert len(exported.attributes) <= 4
