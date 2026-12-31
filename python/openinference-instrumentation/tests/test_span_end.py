"""Span-ending behaviour of OpenInferenceSpan."""

from typing import Any, Dict, List

import pytest
from opentelemetry.sdk.trace import SpanLimits
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ParentBased
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import (
    REDACTED_VALUE,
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


def test_ending_a_genai_semconv_only_span_whose_wrapped_span_already_ended_does_not_raise(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """The SDK freezes a span's attributes when it ends, so the OpenInference
    attributes can no longer be removed once the wrapped span ended directly."""
    tracer_provider = TracerProvider(config=TraceConfig(genai_semconv_only=True))
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = tracer_provider.get_tracer(__name__)

    span = tracer.start_span(
        "llm-span", openinference_span_kind="llm", attributes={"llm.model_name": "m"}
    )
    span.__wrapped__.end()  # type: ignore[attr-defined]
    span.end()

    assert len(in_memory_span_exporter.get_finished_spans()) == 1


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
    """Once a span holds 128 attributes the SDK drops attributes. Context
    attributes are applied at span start, so they must be replayed on end
    like the span kind; per-message attributes go instead."""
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
    # The 11 replayed attributes take 11 of the 128 slots and message attributes
    # hold the other 117. Which message attributes are dropped is SDK policy.
    message_keys = set(_message_keys())
    assert sum(k in message_keys for k in attributes) == 117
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
    message_keys = set(_message_keys())
    assert sum(k in message_keys for k in attributes) == 124
    assert len(attributes) == 128


def test_io_and_token_counts_survive_when_span_exceeds_attribute_limit(
    default_limits_tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Request attributes set before the messages and response attributes set
    after them both survive, whichever end the SDK drops attributes from."""
    request_attributes = {
        SpanAttributes.INPUT_VALUE: "{}",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_INVOCATION_PARAMETERS: '{"temperature": 0}',
        SpanAttributes.LLM_REQUEST_MODEL_NAME: "gpt-4o-mini",
    }
    response_attributes: Dict[str, AttributeValue] = {
        SpanAttributes.OUTPUT_VALUE: "hello",
        SpanAttributes.OUTPUT_MIME_TYPE: "text/plain",
        SpanAttributes.LLM_FINISH_REASON: "stop",
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 1,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 2,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 3,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 1,
        SpanAttributes.LLM_COST_PROMPT: 0.1,
        SpanAttributes.LLM_COST_COMPLETION: 0.2,
        SpanAttributes.LLM_COST_TOTAL: 0.3,
        SpanAttributes.LLM_COST_PROMPT_DETAILS_CACHE_READ: 0.1,
        SpanAttributes.LLM_RESPONSE_MODEL_NAME: "gpt-4o-mini-2024-07-18",
    }
    with default_limits_tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attributes(request_attributes)
        _fill_span_past_attribute_limit(span)
        span.set_attributes(response_attributes)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.dropped_attributes > 0
    expected = {**request_attributes, **response_attributes}
    assert {k: attributes.get(k) for k in expected} == expected
    assert len(attributes) == 128


def test_replayed_attributes_stay_masked_when_span_exceeds_attribute_limit(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    provider = SDKTracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    config = TraceConfig(hide_inputs=True, hide_outputs=True, hide_llm_invocation_parameters=True)
    tracer = OITracer(provider.get_tracer(__name__), config=config)
    hidden_attributes = {
        SpanAttributes.INPUT_VALUE: "secret",
        SpanAttributes.INPUT_MIME_TYPE: "text/plain",
        SpanAttributes.OUTPUT_VALUE: "secret",
        SpanAttributes.OUTPUT_MIME_TYPE: "text/plain",
        SpanAttributes.LLM_INVOCATION_PARAMETERS: "secret",
    }
    with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attributes(hidden_attributes)
        # hide_inputs also removes the input messages, so fill the span with other keys.
        for i in range(140):
            span.set_attribute(f"filler.{i}", i)
        span.set_attributes(hidden_attributes)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.dropped_attributes > 0
    assert {k: attributes[k] for k in hidden_attributes if k in attributes} == {
        SpanAttributes.INPUT_VALUE: REDACTED_VALUE,
        SpanAttributes.OUTPUT_VALUE: REDACTED_VALUE,
    }


def test_replayed_sequence_is_snapshotted_when_set(
    default_limits_tracer: OITracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """The replayed tag list is the one the caller set, not a later mutation of it."""
    tags = ["a"]
    with default_limits_tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attribute(SpanAttributes.TAG_TAGS, tags)
        tags.append("b")
        _fill_span_past_attribute_limit(span)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    assert finished.dropped_attributes > 0
    assert (finished.attributes or {}).get(SpanAttributes.TAG_TAGS) == ("a",)


@pytest.mark.parametrize(
    "key,value",
    [
        pytest.param(SpanAttributes.LLM_MODEL_NAME, "gpt-4o", id="llm-model-name"),
        pytest.param(SpanAttributes.SESSION_ID, "s-1", id="context-session-id"),
        pytest.param(SpanAttributes.INPUT_VALUE, "hi", id="input-value"),
        pytest.param(SpanAttributes.OUTPUT_VALUE, "hello", id="output-value"),
        pytest.param(SpanAttributes.LLM_TOKEN_COUNT_TOTAL, 3, id="llm-token-count-total"),
    ],
)
def test_replayed_attribute_set_after_span_is_full_survives(
    in_memory_span_exporter: InMemorySpanExporter,
    key: str,
    value: AttributeValue,
) -> None:
    """A replayed attribute first set once the span already holds the maximum
    number of attributes must still be on the finished span. Which unprotected
    attributes are dropped to make room is SDK policy, so it is not asserted."""
    max_attributes = 4
    provider = SDKTracerProvider(span_limits=SpanLimits(max_attributes=max_attributes))
    provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = OITracer(provider.get_tracer(__name__), config=TraceConfig())

    with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        for i in range(10):
            span.set_attribute(f"filler.{i}", i)
        span.set_attribute(key, value)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.get(key) == value
    assert len(attributes) == max_attributes
    assert finished.dropped_attributes > 0


def test_tool_schemas_are_dropped_before_messages(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    provider = SDKTracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = OITracer(provider.get_tracer(__name__), config=TraceConfig())
    message_attributes = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.role": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.content": "hi",
    }
    with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attributes(message_attributes)
        for i in range(125):
            span.set_attribute(f"{SpanAttributes.LLM_TOOLS}.{i}.tool.json_schema", "{}")
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, 11)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert {k: attributes.get(k) for k in message_attributes} == message_attributes
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 11
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "LLM"


def test_ending_a_full_span_whose_wrapped_span_already_ended_does_not_raise(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """An ended SDK span's attributes are immutable, so end() must not try to
    make room on it."""
    provider = SDKTracerProvider(span_limits=SpanLimits(max_attributes=4))
    provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = OITracer(provider.get_tracer(__name__), config=TraceConfig())

    span = tracer.start_span("llm", openinference_span_kind="llm")
    for i in range(10):
        span.set_attribute(f"filler.{i}", i)
    span.set_attribute(SpanAttributes.LLM_MODEL_NAME, "gpt-4o")
    getattr(span, "__wrapped__").end()  # end the SDK span behind the proxy
    span.end()

    (finished,) = in_memory_span_exporter.get_finished_spans()
    assert len(finished.attributes or {}) == 4
