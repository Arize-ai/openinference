"""Regression tests for preserving an application session.id on processed spans."""

import json
from typing import Any, Dict, Tuple

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import TracerProvider, using_session
from openinference.instrumentation.agent_framework import AgentFrameworkToOpenInferenceProcessor
from openinference.instrumentation.agent_framework.semantic_conventions import (
    CONVERSATION_ID,
    OPERATION,
)
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


def _finished_span(exporter: InMemorySpanExporter) -> Tuple[ReadableSpan, Dict[str, Any]]:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    return span, dict(span.attributes or {})


def test_processor_preserves_session_id_set_on_span_attributes(
    exporter: InMemorySpanExporter,
) -> None:
    provider = SDKTracerProvider()
    provider.add_span_processor(AgentFrameworkToOpenInferenceProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat gpt-5.5") as span:
        span.set_attribute(SpanAttributes.SESSION_ID, "app-session")
        span.set_attribute(CONVERSATION_ID, "resp_from_endpoint")
        span.set_attribute(OPERATION, "chat")

    finished, attrs = _finished_span(exporter)
    assert attrs.pop(SpanAttributes.SESSION_ID) == "app-session"
    assert attrs.pop(CONVERSATION_ID) == "resp_from_endpoint"
    assert attrs.pop(OPERATION) == "chat"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.GRAPH_NODE_ID) == f"llm_{finished.context.span_id}"
    assert json.loads(attrs.pop(SpanAttributes.METADATA)) == {
        SpanAttributes.SESSION_ID: "app-session"
    }
    assert not attrs


def test_processor_preserves_using_session_over_conversation_id(
    exporter: InMemorySpanExporter,
) -> None:
    provider = TracerProvider()
    provider.add_span_processor(AgentFrameworkToOpenInferenceProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)

    with using_session("app-session"):
        with tracer.start_as_current_span("chat gpt-5.5") as span:
            span.set_attribute(CONVERSATION_ID, "resp_from_endpoint")
            span.set_attribute(OPERATION, "chat")

    finished, attrs = _finished_span(exporter)
    assert attrs.pop(SpanAttributes.SESSION_ID) == "app-session"
    assert attrs.pop(CONVERSATION_ID) == "resp_from_endpoint"
    assert attrs.pop(OPERATION) == "chat"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.GRAPH_NODE_ID) == f"llm_{finished.context.span_id}"
    assert json.loads(attrs.pop(SpanAttributes.METADATA)) == {
        SpanAttributes.SESSION_ID: "app-session"
    }
    assert not attrs


def test_processor_maps_conversation_id_when_session_id_is_absent(
    exporter: InMemorySpanExporter,
) -> None:
    provider = SDKTracerProvider()
    provider.add_span_processor(AgentFrameworkToOpenInferenceProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat gpt-5.5") as span:
        span.set_attribute(CONVERSATION_ID, "conv-from-endpoint")
        span.set_attribute(OPERATION, "chat")

    finished, attrs = _finished_span(exporter)
    assert attrs.pop(SpanAttributes.SESSION_ID) == "conv-from-endpoint"
    assert attrs.pop(CONVERSATION_ID) == "conv-from-endpoint"
    assert attrs.pop(OPERATION) == "chat"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.GRAPH_NODE_ID) == f"llm_{finished.context.span_id}"
    assert not attrs
