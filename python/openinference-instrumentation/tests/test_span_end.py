"""Span-ending behaviour of OpenInferenceSpan."""

from typing import Any, List

import pytest
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ParentBased

from openinference.instrumentation import (
    OITracer,
    TraceConfig,
    TracerProvider,
    suppress_tracing,
    using_attributes,
)
from openinference.semconv.trace import MessageAttributes, SpanAttributes


def test_ending_a_suppressed_span_does_not_raise(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Instrumentation suppression yields a NonRecordingSpan, which has no
    attributes for the GenAI bridge to read."""
    tracer_provider = TracerProvider(config=TraceConfig(enable_genai_semconv=True))
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = tracer_provider.get_tracer(__name__)

    with suppress_tracing(), tracer.start_as_current_span("suppressed-span"):
        pass

    assert not in_memory_span_exporter.get_finished_spans()


def test_ending_a_dropped_span_does_not_raise(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A span the sampler drops is a NonRecordingSpan too."""
    tracer_provider = TracerProvider(
        sampler=ParentBased(root=ALWAYS_OFF),
        config=TraceConfig(enable_genai_semconv=True),
    )
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = tracer_provider.get_tracer(__name__)

    with tracer.start_as_current_span("dropped-span"):
        pass

    assert not in_memory_span_exporter.get_finished_spans()


@pytest.fixture
def default_limits_tracer(in_memory_span_exporter: InMemorySpanExporter) -> OITracer:
    # openinference's TracerProvider raises the attribute limit to 10000; the
    # plain SDK provider keeps the default of 128 that the issue is about.
    provider = SDKTracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return OITracer(provider.get_tracer(__name__), config=TraceConfig())


def _message_keys() -> List[str]:
    keys = []
    for i in range(70):
        prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.{i}."
        keys.append(prefix + MessageAttributes.MESSAGE_ROLE)
        keys.append(prefix + MessageAttributes.MESSAGE_CONTENT)
    return keys


def _fill_span_past_attribute_limit(span: Any) -> None:
    # The LLM identity attributes are set first, as instrumentors do from the
    # request; then 140 message attributes overflow the default limit of 128.
    span.set_attribute(SpanAttributes.LLM_SYSTEM, "openai")
    span.set_attribute(SpanAttributes.LLM_PROVIDER, "openai")
    span.set_attribute(SpanAttributes.LLM_MODEL_NAME, "gpt-4o")
    for key in _message_keys():
        span.set_attribute(key, "x")


def test_context_attributes_survive_when_span_exceeds_attribute_limit(
    default_limits_tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """The SDK evicts the oldest attributes once a span holds 128. Context
    attributes are applied at span start, so they must be replayed on end
    like the span kind; the oldest per-message attributes go instead."""
    with using_attributes(
        session_id="s-1",
        user_id="u-1",
        metadata={"k": "v"},
        tags=["t-1"],
        prompt_template="Hello {name}",
        prompt_template_version="v1",
        prompt_template_variables={"name": "x"},
    ):
        with default_limits_tracer.start_as_current_span(
            "llm", openinference_span_kind="llm"
        ) as span:
            _fill_span_past_attribute_limit(span)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.dropped_attributes > 0
    assert attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.get(SpanAttributes.SESSION_ID) == "s-1"
    assert attributes.get(SpanAttributes.USER_ID) == "u-1"
    assert attributes.get(SpanAttributes.METADATA) == '{"k": "v"}'
    assert attributes.get(SpanAttributes.TAG_TAGS) == ("t-1",)
    assert attributes.get(SpanAttributes.LLM_PROMPT_TEMPLATE) == "Hello {name}"
    assert attributes.get(SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION) == "v1"
    assert attributes.get(SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES) == '{"name": "x"}'
    assert attributes.get(SpanAttributes.LLM_SYSTEM) == "openai"
    assert attributes.get(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.get(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o"
    # The 11 replayed attributes take 11 of the 128 slots; the rest hold the
    # newest 117 message attributes, and the oldest ones are evicted.
    message_keys = _message_keys()
    assert [k for k in attributes if k in message_keys] == message_keys[-117:]
    assert len(attributes) == 128


def test_llm_identity_attributes_survive_when_span_exceeds_attribute_limit(
    default_limits_tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with default_limits_tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        _fill_span_past_attribute_limit(span)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.dropped_attributes > 0
    assert attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.get(SpanAttributes.LLM_SYSTEM) == "openai"
    assert attributes.get(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.get(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o"
    message_keys = _message_keys()
    assert [k for k in attributes if k in message_keys] == message_keys[-124:]
    assert len(attributes) == 128


def test_replay_does_not_evict_on_span_under_attribute_limit(
    default_limits_tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with using_attributes(session_id="s-1"):
        with default_limits_tracer.start_as_current_span(
            "llm", openinference_span_kind="llm"
        ) as span:
            span.set_attribute(SpanAttributes.LLM_SYSTEM, "openai")

    (finished,) = in_memory_span_exporter.get_finished_spans()
    assert finished.dropped_attributes == 0
    assert dict(finished.attributes or {}) == {
        SpanAttributes.SESSION_ID: "s-1",
        SpanAttributes.LLM_SYSTEM: "openai",
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }


def test_replayed_sequence_is_snapshotted_when_set(
    default_limits_tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tags = ["a"]
    with default_limits_tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attribute(SpanAttributes.TAG_TAGS, tags)
        tags.append("b")

    (finished,) = in_memory_span_exporter.get_finished_spans()
    assert (finished.attributes or {}).get(SpanAttributes.TAG_TAGS) == ("a",)
