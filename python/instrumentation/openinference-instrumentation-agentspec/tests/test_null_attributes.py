"""Fields a span leaves empty must not reach the span as the string ``"null"``."""

from typing import Any, Dict, Generator

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pyagentspec.llms import OpenAiConfig
from pyagentspec.tracing.events import LlmGenerationRequest, LlmGenerationResponse
from pyagentspec.tracing.messages.message import Message
from pyagentspec.tracing.spans import LlmGenerationSpan

from openinference.instrumentation.agentspec import AgentSpecInstrumentor
from openinference.instrumentation.agentspec._opentelemetry_spanprocessor import (
    _serialize_attribute_values,
)
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes


@pytest.fixture(autouse=True)
def ensure_that_tests_are_finally_uninstrumented() -> Generator[None, Any, None]:
    try:
        yield
    finally:
        if AgentSpecInstrumentor().is_instrumented_by_opentelemetry:
            AgentSpecInstrumentor().uninstrument()


def test_none_values_are_dropped_instead_of_serialized() -> None:
    attributes: Dict[str, Any] = {
        "none": None,
        "zero": 0,
        "empty_string": "",
        "nested": {"none": None, "kept": 1},
        "list": [None, 1],
    }

    assert _serialize_attribute_values(attributes) == {
        "zero": 0,
        "empty_string": "",
        "nested.kept": 1,
        "list.1": 1,
    }


def test_llm_span_records_no_empty_attributes(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    AgentSpecInstrumentor().instrument(skip_dep_check=True, tracer_provider=tracer_provider)
    llm_config = OpenAiConfig(name="openai-llm", model_id="non-existent-model")

    # A message without an id or a sender, and a tool-only turn that reports neither
    # content nor token counts.
    with LlmGenerationSpan(llm_config=llm_config) as span:
        span.add_event(
            LlmGenerationRequest(
                request_id="request-id",
                llm_config=llm_config,
                prompt=[Message(role="user", content="hi")],
                tools=[],
            )
        )
        span.add_event(
            LlmGenerationResponse(
                request_id="request-id",
                llm_config=llm_config,
                content=None,
                tool_calls=[],
                input_tokens=None,
                output_tokens=None,
            )
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    for empty_attribute in (
        "llm.input_messages.0.message.id",
        "llm.input_messages.0.message.sender",
        "llm.output_messages.0.message.content",
        "llm.token_count.prompt",
        "llm.token_count.completion",
    ):
        assert empty_attribute not in attributes
    assert "null" not in attributes.values()

    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == (
        OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "non-existent-model"
    assert attributes.pop("llm.input_messages.0.message.role") == "user"
    assert attributes.pop("llm.input_messages.0.message.content") == "hi"
    assert attributes.pop("llm.output_messages.0.message.role") == "assistant"
    attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)
    attributes.pop(SpanAttributes.SESSION_ID)
    attributes.pop("description")
    assert not attributes
