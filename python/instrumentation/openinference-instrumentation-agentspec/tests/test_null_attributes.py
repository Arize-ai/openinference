"""Fields a span leaves empty must not reach the span as the string ``"null"``."""

from typing import Any, Dict, Generator

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pyagentspec.llms import OpenAiConfig
from pyagentspec.tracing.events import LlmGenerationRequest, LlmGenerationResponse
from pyagentspec.tracing.spans import LlmGenerationSpan

from openinference.instrumentation.agentspec import AgentSpecInstrumentor
from openinference.instrumentation.agentspec._opentelemetry_spanprocessor import (
    _serialize_attribute_values,
)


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


def test_llm_span_records_no_null_message_attributes(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    AgentSpecInstrumentor().instrument(skip_dep_check=True, tracer_provider=tracer_provider)
    llm_config = OpenAiConfig(name="openai-llm", model_id="non-existent-model")

    with LlmGenerationSpan(llm_config=llm_config) as span:
        span.add_event(
            LlmGenerationRequest(
                request_id="request-id",
                llm_config=llm_config,
                prompt=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        )
        span.add_event(
            LlmGenerationResponse(
                request_id="request-id",
                llm_config=llm_config,
                content="hello",
                tool_calls=[],
                input_tokens=10,
                output_tokens=5,
            )
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    assert attributes["llm.input_messages.0.message.role"] == "user"
    # The message carries neither an id nor a sender, so neither is recorded.
    assert "llm.input_messages.0.message.id" not in attributes
    assert "llm.input_messages.0.message.sender" not in attributes
    assert "null" not in attributes.values()
