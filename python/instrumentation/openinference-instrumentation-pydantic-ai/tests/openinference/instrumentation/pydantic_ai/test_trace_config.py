import json
from typing import Any, Mapping, cast

import pytest
from openinference.instrumentation.config import REDACTED_VALUE
from openinference.semconv.trace import (
    EmbeddingAttributes,
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_TOOL_CALL_ID,
    GEN_AI_TOOL_NAME,
    GenAiOperationNameValues,
)
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import TraceConfig, using_trace_config
from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor


def _build_tracer(
    config: TraceConfig | None = None,
) -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(OpenInferenceSpanProcessor(config=config))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _chat_span_attributes() -> dict[str, AttributeValue]:
    return {
        GEN_AI_OPERATION_NAME: GenAiOperationNameValues.CHAT.value,
        GEN_AI_REQUEST_MODEL: "gpt-4o",
        GEN_AI_SYSTEM_INSTRUCTIONS: json.dumps([{"type": "text", "content": "Be concise."}]),
        GEN_AI_INPUT_MESSAGES: json.dumps(
            [{"role": "user", "parts": [{"type": "text", "content": "secret prompt"}]}]
        ),
        GEN_AI_OUTPUT_MESSAGES: json.dumps(
            [{"role": "assistant", "parts": [{"type": "text", "content": "secret reply"}]}]
        ),
    }


def _span_attrs(exporter: InMemorySpanExporter) -> dict[str, Any]:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    return dict(cast(Mapping[str, Any], spans[0].attributes))


def test_hide_inputs() -> None:
    provider, exporter = _build_tracer(TraceConfig(hide_inputs=True))
    tracer = provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat", attributes=_chat_span_attributes()):
        pass

    attrs = _span_attrs(exporter)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.INPUT_MIME_TYPE not in attrs
    assert not any(k.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for k in attrs)
    assert GEN_AI_INPUT_MESSAGES not in attrs
    assert GEN_AI_SYSTEM_INSTRUCTIONS not in attrs

    assert attrs[SpanAttributes.OUTPUT_VALUE] == "secret reply"
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "secret reply"
    )


def test_hide_outputs() -> None:
    provider, exporter = _build_tracer(TraceConfig(hide_outputs=True))
    tracer = provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat", attributes=_chat_span_attributes()):
        pass

    attrs = _span_attrs(exporter)
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.OUTPUT_MIME_TYPE not in attrs
    assert not any(k.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES) for k in attrs)
    assert GEN_AI_OUTPUT_MESSAGES not in attrs

    assert attrs[SpanAttributes.INPUT_VALUE] == "secret prompt"
    assert any(k.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for k in attrs)


def test_hide_input_and_output_text() -> None:
    provider, exporter = _build_tracer(TraceConfig(hide_input_text=True, hide_output_text=True))
    tracer = provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat", attributes=_chat_span_attributes()):
        pass

    attrs = _span_attrs(exporter)
    assert (
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == REDACTED_VALUE
    )
    assert (
        attrs[
            f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}"
            f".0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
        ]
        == REDACTED_VALUE
    )
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == REDACTED_VALUE
    )


def test_hide_inputs_on_tool_span() -> None:
    provider, exporter = _build_tracer(TraceConfig(hide_inputs=True))
    tracer = provider.get_tracer(__name__)

    tool_attrs: dict[str, AttributeValue] = {
        GEN_AI_OPERATION_NAME: GenAiOperationNameValues.EXECUTE_TOOL.value,
        GEN_AI_TOOL_NAME: "get_weather",
        GEN_AI_TOOL_CALL_ID: "call_1",
        "gen_ai.tool.call.arguments": '{"city": "Paris"}',
        "gen_ai.tool.call.result": '{"temp": 20}',
    }
    with tracer.start_as_current_span("execute_tool", attributes=tool_attrs):
        pass

    attrs = _span_attrs(exporter)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.TOOL_PARAMETERS not in attrs
    assert "gen_ai.tool.call.arguments" not in attrs
    assert attrs[SpanAttributes.OUTPUT_VALUE] == '{"temp": 20}'


def test_hide_embeddings_vectors_and_text() -> None:
    embedding_attrs: dict[str, AttributeValue] = {
        GEN_AI_OPERATION_NAME: GenAiOperationNameValues.EMBEDDINGS.value,
        GEN_AI_REQUEST_MODEL: "text-embedding-3-small",
        "inputs": json.dumps(["hello", "world"]),
        "embeddings": json.dumps([[0.1, 0.2], [0.3, 0.4]]),
    }

    provider, exporter = _build_tracer(TraceConfig(hide_embeddings_vectors=True))
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("embeddings", attributes=embedding_attrs):
        pass

    attrs = _span_attrs(exporter)
    prefix = SpanAttributes.EMBEDDING_EMBEDDINGS
    assert attrs[f"{prefix}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"] == "hello"
    assert attrs[f"{prefix}.1.{EmbeddingAttributes.EMBEDDING_TEXT}"] == "world"
    assert attrs[f"{prefix}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"] == REDACTED_VALUE
    assert attrs[f"{prefix}.1.{EmbeddingAttributes.EMBEDDING_VECTOR}"] == REDACTED_VALUE
    assert "embeddings" not in attrs

    provider_text, exporter_text = _build_tracer(TraceConfig(hide_embeddings_text=True))
    tracer_text = provider_text.get_tracer(__name__)
    with tracer_text.start_as_current_span("embeddings", attributes=embedding_attrs):
        pass

    attrs_text = _span_attrs(exporter_text)
    assert attrs_text[f"{prefix}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"] == REDACTED_VALUE
    assert attrs_text[f"{prefix}.1.{EmbeddingAttributes.EMBEDDING_TEXT}"] == REDACTED_VALUE
    assert list(attrs_text[f"{prefix}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"]) == [0.1, 0.2]
    assert "inputs" not in attrs_text


def test_env_var_trace_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS", "true")

    provider, exporter = _build_tracer()
    tracer = provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat", attributes=_chat_span_attributes()):
        pass

    attrs = _span_attrs(exporter)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert not any(k.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for k in attrs)

    exporter.clear()
    embedding_attrs: dict[str, AttributeValue] = {
        GEN_AI_OPERATION_NAME: GenAiOperationNameValues.EMBEDDINGS.value,
        GEN_AI_REQUEST_MODEL: "text-embedding-3-small",
        "inputs": json.dumps(["hello"]),
        "embeddings": json.dumps([[0.1, 0.2]]),
    }
    with tracer.start_as_current_span("embeddings", attributes=embedding_attrs):
        pass

    emb_attrs = _span_attrs(exporter)
    prefix = SpanAttributes.EMBEDDING_EMBEDDINGS
    assert emb_attrs[f"{prefix}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"] == REDACTED_VALUE
    assert emb_attrs[f"{prefix}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"] == "hello"


def test_using_trace_config_scope() -> None:
    provider, exporter = _build_tracer(TraceConfig())
    tracer = provider.get_tracer(__name__)

    with using_trace_config(hide_inputs=True):
        with tracer.start_as_current_span("chat_hidden", attributes=_chat_span_attributes()):
            pass

    with tracer.start_as_current_span("chat_visible", attributes=_chat_span_attributes()):
        pass

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    hidden_attrs = dict(cast(Mapping[str, Any], spans[0].attributes))
    visible_attrs = dict(cast(Mapping[str, Any], spans[1].attributes))
    assert hidden_attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert visible_attrs[SpanAttributes.INPUT_VALUE] == "secret prompt"


def test_invalid_config_raises_type_error() -> None:
    with pytest.raises(TypeError, match="TraceConfig"):
        OpenInferenceSpanProcessor(config="not-a-config")  # type: ignore[arg-type]
