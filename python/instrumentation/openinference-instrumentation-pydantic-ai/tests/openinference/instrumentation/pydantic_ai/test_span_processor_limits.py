from __future__ import annotations

from typing import Any, Dict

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

        (exported,) = exporter.get_finished_spans()
        attributes: Dict[str, Any] = dict(exported.attributes or {})
        # The span's own attributes survive; the OpenInference ones do not fit.
        assert attributes == {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "gpt-4",
            "gen_ai.system": "openai",
            "gen_ai.usage.input_tokens": 5,
        }

    def test_processor_adds_attributes_when_there_is_room(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider(span_limits=SpanLimits(max_span_attributes=8))
        provider.add_span_processor(OpenInferenceSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        with tracer.start_as_current_span("chat gpt-4") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", "gpt-4")

        (exported,) = exporter.get_finished_spans()
        attributes: Dict[str, Any] = dict(exported.attributes or {})
        assert attributes["gen_ai.operation.name"] == "chat"
        assert attributes["llm.model_name"] == "gpt-4"
        assert attributes["openinference.span.kind"] == "LLM"
        assert len(attributes) <= 8
