import json
from typing import Dict, List, Mapping, Optional, Sequence, cast

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings

from openinference.instrumentation import REDACTED_VALUE, TraceConfig
from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor
from openinference.semconv.trace import (
    EmbeddingAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)


def _run_agent(config: Optional[TraceConfig] = None) -> Sequence[ReadableSpan]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    # The OpenInference processor runs first, so the exporter sees the span as it leaves.
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor(config=config))
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))

    def respond(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for m in messages for part in m.parts):
            return ModelResponse(parts=[TextPart("It is sunny in Paris.")])
        return ModelResponse(parts=[ToolCallPart("get_weather", {"city": "Paris"})])

    agent = Agent(FunctionModel(respond))
    agent.instrument = InstrumentationSettings(tracer_provider=tracer_provider)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f"It's sunny in {city}."

    agent.run_sync("What's the weather in Paris?")
    return exporter.get_finished_spans()


def _attributes_by_kind(
    spans: Sequence[ReadableSpan], kind: OpenInferenceSpanKindValues
) -> List[Dict[str, AttributeValue]]:
    return [
        dict(cast(Mapping[str, AttributeValue], span.attributes))
        for span in spans
        if span.attributes
        and span.attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == kind.value
    ]


def _exported_keys(spans: Sequence[ReadableSpan]) -> set[str]:
    return {key for span in spans for key in (span.attributes or {})}


RAW_INPUT_KEYS = {
    "gen_ai.input.messages",
    "gen_ai.tool.call.arguments",
    "pydantic_ai.all_messages",
}
RAW_OUTPUT_KEYS = {
    "gen_ai.output.messages",
    "gen_ai.tool.call.result",
    "final_result",
    "pydantic_ai.all_messages",
}


def _has_key_with_prefix(attributes: Mapping[str, AttributeValue], prefix: str) -> bool:
    return any(key.startswith(prefix) for key in attributes)


def test_default_config_records_inputs_and_outputs() -> None:
    spans = _run_agent()
    llm_spans = _attributes_by_kind(spans, OpenInferenceSpanKindValues.LLM)
    assert len(llm_spans) == 2
    for attributes in llm_spans:
        assert attributes[SpanAttributes.INPUT_VALUE] != REDACTED_VALUE
        assert _has_key_with_prefix(attributes, SpanAttributes.LLM_INPUT_MESSAGES)
        assert attributes[SpanAttributes.OUTPUT_VALUE] != REDACTED_VALUE
        assert _has_key_with_prefix(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES)
    (tool,) = _attributes_by_kind(spans, OpenInferenceSpanKindValues.TOOL)
    assert json.loads(cast(str, tool[SpanAttributes.TOOL_PARAMETERS])) == {"city": "Paris"}
    assert json.loads(cast(str, tool[SpanAttributes.INPUT_VALUE])) == {"city": "Paris"}
    # Positive control for the hide tests: every raw key they look for is emitted by default.
    assert (RAW_INPUT_KEYS | RAW_OUTPUT_KEYS) <= _exported_keys(spans)


def test_hide_inputs() -> None:
    spans = _run_agent(TraceConfig(hide_inputs=True))
    llm_spans = _attributes_by_kind(spans, OpenInferenceSpanKindValues.LLM)
    assert len(llm_spans) == 2
    for attributes in llm_spans:
        assert attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
        assert SpanAttributes.INPUT_MIME_TYPE not in attributes
        assert not _has_key_with_prefix(attributes, SpanAttributes.LLM_INPUT_MESSAGES)
        assert not _has_key_with_prefix(attributes, SpanAttributes.LLM_TOOLS)
        assert attributes[SpanAttributes.OUTPUT_VALUE] != REDACTED_VALUE
    (tool,) = _attributes_by_kind(spans, OpenInferenceSpanKindValues.TOOL)
    assert tool[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.TOOL_PARAMETERS not in tool
    assert tool[SpanAttributes.TOOL_NAME] == "get_weather"
    assert not RAW_INPUT_KEYS & _exported_keys(spans)
    assert RAW_OUTPUT_KEYS - {"pydantic_ai.all_messages"} <= _exported_keys(spans)


def test_hide_outputs() -> None:
    spans = _run_agent(TraceConfig(hide_outputs=True))
    llm_spans = _attributes_by_kind(spans, OpenInferenceSpanKindValues.LLM)
    assert len(llm_spans) == 2
    for attributes in llm_spans:
        assert attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
        assert SpanAttributes.OUTPUT_MIME_TYPE not in attributes
        assert not _has_key_with_prefix(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES)
        assert attributes[SpanAttributes.INPUT_VALUE] != REDACTED_VALUE
    (tool,) = _attributes_by_kind(spans, OpenInferenceSpanKindValues.TOOL)
    assert tool[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert not RAW_OUTPUT_KEYS & _exported_keys(spans)
    assert RAW_INPUT_KEYS - {"pydantic_ai.all_messages"} <= _exported_keys(spans)


def test_hide_inputs_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    spans = _run_agent()
    for attributes in _attributes_by_kind(spans, OpenInferenceSpanKindValues.LLM):
        assert attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
        assert not _has_key_with_prefix(attributes, SpanAttributes.LLM_INPUT_MESSAGES)
    assert not RAW_INPUT_KEYS & _exported_keys(spans)


@pytest.mark.parametrize(
    "config,hidden",
    [
        (TraceConfig(), set()),
        (TraceConfig(hide_embeddings_vectors=True), {EmbeddingAttributes.EMBEDDING_VECTOR}),
        (TraceConfig(hide_embeddings_text=True), {EmbeddingAttributes.EMBEDDING_TEXT}),
    ],
)
def test_embedding_masking(config: TraceConfig, hidden: set[str]) -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor(config=config))
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    with tracer_provider.get_tracer(__name__).start_as_current_span("embeddings") as span:
        span.set_attribute("gen_ai.operation.name", "embeddings")
        span.set_attribute("gen_ai.request.model", "test-embedder")
        span.set_attribute("inputs", json.dumps(["first"]))
        span.set_attribute("embeddings", json.dumps([[0.1, 0.2]]))

    (finished,) = exporter.get_finished_spans()
    attributes = dict(cast(Mapping[str, AttributeValue], finished.attributes))
    prefix = f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0."
    text = attributes[prefix + EmbeddingAttributes.EMBEDDING_TEXT]
    vector = attributes[prefix + EmbeddingAttributes.EMBEDDING_VECTOR]
    assert ("inputs" in attributes) == (EmbeddingAttributes.EMBEDDING_TEXT not in hidden)
    assert ("embeddings" in attributes) == (EmbeddingAttributes.EMBEDDING_VECTOR not in hidden)
    if EmbeddingAttributes.EMBEDDING_TEXT in hidden:
        assert text == REDACTED_VALUE
    else:
        assert text == "first"
    if EmbeddingAttributes.EMBEDDING_VECTOR in hidden:
        assert vector == REDACTED_VALUE
    else:
        assert list(cast(Sequence[float], vector)) == [0.1, 0.2]
