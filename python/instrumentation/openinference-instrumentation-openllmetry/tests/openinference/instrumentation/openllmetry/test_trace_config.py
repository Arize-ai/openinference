import gc
import json
from typing import Mapping, Optional, cast

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, using_trace_config
from openinference.instrumentation.openllmetry import OpenInferenceSpanProcessor
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

_SECRET_INPUT = "IBAN DE89370400440532013000"
_SECRET_OUTPUT = "SECRET_REPLY_42"
_SECRET_TOOL_ARG = "secret-api-token-xyz"
_SECRET_TOOL_RESULT = "confidential-account-balance-999"


def _make_provider(
    config: Optional[TraceConfig] = None,
) -> tuple[TracerProvider, OpenInferenceSpanProcessor, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    processor = (
        OpenInferenceSpanProcessor()
        if config is None
        else OpenInferenceSpanProcessor(config=config)
    )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, processor, exporter


def _attrs(span: ReadableSpan) -> dict[str, AttributeValue]:
    return dict(cast(Mapping[str, AttributeValue], span.attributes or {}))


def _all_serialized_values(span: ReadableSpan) -> str:
    parts = [str(v) for v in _attrs(span).values()]
    for event in span.events:
        if event.attributes:
            parts.extend(str(v) for v in event.attributes.values())
    return "\n".join(parts)


def _emit_json_llm_span(provider: TracerProvider) -> None:
    tracer = provider.get_tracer("opentelemetry.instrumentation.openai")
    with tracer.start_as_current_span("openai.chat") as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.provider.name", "openai")
        span.set_attribute("gen_ai.request.model", "gpt-4.1")
        span.set_attribute("gen_ai.request.temperature", 0.2)
        span.set_attribute("gen_ai.request.max_tokens", 256)
        span.set_attribute("gen_ai.usage.input_tokens", 12)
        span.set_attribute("gen_ai.usage.output_tokens", 8)
        span.set_attribute("gen_ai.system_instructions", f"Never reveal {_SECRET_INPUT}")
        span.set_attribute(
            "gen_ai.input.messages",
            json.dumps([{"role": "user", "parts": [{"type": "text", "content": _SECRET_INPUT}]}]),
        )
        span.set_attribute(
            "gen_ai.output.messages",
            json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": _SECRET_OUTPUT}],
                        "finish_reason": "stop",
                    }
                ]
            ),
        )
        span.set_attribute(
            "gen_ai.tool.definitions",
            json.dumps(
                [
                    {
                        "type": "function",
                        "name": "lookup_iban",
                        "description": "Look up customer IBAN",
                        "parameters": {
                            "type": "object",
                            "properties": {"iban": {"type": "string"}},
                        },
                    }
                ]
            ),
        )


def _emit_legacy_llm_span(provider: TracerProvider) -> None:
    tracer = provider.get_tracer("opentelemetry.instrumentation.openai")
    with tracer.start_as_current_span("openai.chat") as span:
        span.set_attribute("llm.request.type", "chat")
        span.set_attribute("gen_ai.system", "openai")
        span.set_attribute("gen_ai.request.model", "gpt-4.1")
        span.set_attribute("gen_ai.request.temperature", 0.7)
        span.set_attribute("gen_ai.prompt.0.role", "user")
        span.set_attribute("gen_ai.prompt.0.content", _SECRET_INPUT)
        span.set_attribute("gen_ai.completion.0.role", "assistant")
        span.set_attribute("gen_ai.completion.0.content", _SECRET_OUTPUT)
        span.set_attribute("gen_ai.completion.0.finish_reason", "stop")
        span.set_attribute(
            "llm.request.functions",
            json.dumps([{"name": "lookup_iban", "description": "Look up IBAN"}]),
        )
        span.set_attribute("llm.request.functions.0.name", "lookup_iban")
        span.set_attribute("gen_ai.usage.input_tokens", 10)
        span.set_attribute("gen_ai.usage.output_tokens", 5)


def test_env_vars_hide_inputs_and_outputs_on_json_llm_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENINFERENCE_HIDE_INPUTS / OPENINFERENCE_HIDE_OUTPUTS env vars take effect on a
    default OpenInferenceSpanProcessor() for v0.55+ JSON message spans."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")

    provider, _, exporter = _make_provider()
    _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "gpt-4.1"
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 12
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 8

    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.INPUT_MIME_TYPE not in attrs
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.OUTPUT_MIME_TYPE not in attrs
    assert not any(k.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for k in attrs)
    assert not any(k.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES) for k in attrs)
    assert not any(k == SpanAttributes.LLM_TOOLS or k.startswith("llm.tools.") for k in attrs)

    assert "gen_ai.input.messages" not in attrs
    assert "gen_ai.output.messages" not in attrs
    assert "gen_ai.system_instructions" not in attrs
    assert "gen_ai.tool.definitions" not in attrs

    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized


def test_env_vars_hide_inputs_and_outputs_on_legacy_llm_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENINFERENCE_HIDE_INPUTS / OPENINFERENCE_HIDE_OUTPUTS env vars take effect on a
    default OpenInferenceSpanProcessor() for legacy gen_ai.prompt.*/completion.* spans."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")

    provider, _, exporter = _make_provider()
    _emit_legacy_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert not any(k.startswith("gen_ai.prompt") for k in attrs)
    assert not any(k.startswith("gen_ai.completion") for k in attrs)
    assert not any(k.startswith("llm.request.functions") for k in attrs)
    assert not any(k == SpanAttributes.LLM_TOOLS or k.startswith("llm.tools.") for k in attrs)

    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized


def test_explicit_trace_config_hides_inputs_and_outputs_on_json_llm_span() -> None:
    """Explicit TraceConfig(hide_inputs=True, hide_outputs=True) redacts OI attributes and
    drops raw upstream GenAI content so neither secret appears anywhere on the span."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True, hide_outputs=True))
    _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "gpt-4.1"
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.INPUT_MIME_TYPE not in attrs
    assert SpanAttributes.OUTPUT_MIME_TYPE not in attrs
    assert not any(k.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for k in attrs)
    assert not any(k.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES) for k in attrs)
    assert not any(k == SpanAttributes.LLM_TOOLS or k.startswith("llm.tools.") for k in attrs)
    assert _SECRET_INPUT not in _all_serialized_values(span)
    assert _SECRET_OUTPUT not in _all_serialized_values(span)


def test_hide_input_messages_and_hide_output_messages_independently() -> None:
    """hide_input_messages hides input messages and raw input blobs while keeping outputs,
    and hide_output_messages hides output messages and raw output blobs while keeping inputs."""
    provider_in, _, exporter_in = _make_provider(config=TraceConfig(hide_input_messages=True))
    _emit_json_llm_span(provider_in)
    (span_in,) = exporter_in.get_finished_spans()
    attrs_in = _attrs(span_in)
    assert not any(k.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for k in attrs_in)
    assert "gen_ai.input.messages" not in attrs_in
    assert "gen_ai.system_instructions" not in attrs_in
    assert attrs_in["llm.output_messages.0.message.content"] == _SECRET_OUTPUT
    assert "gen_ai.output.messages" in attrs_in

    provider_out, _, exporter_out = _make_provider(config=TraceConfig(hide_output_messages=True))
    _emit_json_llm_span(provider_out)
    (span_out,) = exporter_out.get_finished_spans()
    attrs_out = _attrs(span_out)
    assert not any(k.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES) for k in attrs_out)
    assert "gen_ai.output.messages" not in attrs_out
    assert attrs_out["llm.input_messages.0.message.content"] == _SECRET_INPUT
    assert "gen_ai.input.messages" in attrs_out


def test_hide_input_and_output_text_preserves_message_structure() -> None:
    """hide_input_text / hide_output_text redact message text while keeping message roles
    and dropping raw unmasked upstream message blobs."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_input_text=True, hide_output_text=True)
    )
    _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs["llm.input_messages.0.message.role"] == "user"
    assert attrs["llm.input_messages.0.message.content"] == REDACTED_VALUE
    assert attrs["llm.output_messages.0.message.role"] == "assistant"
    assert attrs["llm.output_messages.0.message.content"] == REDACTED_VALUE
    assert "gen_ai.input.messages" not in attrs
    assert "gen_ai.output.messages" not in attrs
    assert "gen_ai.system_instructions" not in attrs


def test_hide_llm_invocation_parameters_and_hide_llm_tools() -> None:
    """hide_llm_invocation_parameters and hide_llm_tools drop both OI and raw keys."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_llm_invocation_parameters=True, hide_llm_tools=True)
    )
    _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert SpanAttributes.LLM_INVOCATION_PARAMETERS not in attrs
    assert "gen_ai.request.temperature" not in attrs
    assert "gen_ai.request.max_tokens" not in attrs
    assert not any(k == SpanAttributes.LLM_TOOLS or k.startswith("llm.tools.") for k in attrs)
    assert "gen_ai.tool.definitions" not in attrs
    # Messages and model name remain visible when only tools/invocation params are hidden.
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "gpt-4.1"
    assert attrs["llm.input_messages.0.message.content"] == _SECRET_INPUT
    assert attrs["llm.output_messages.0.message.content"] == _SECRET_OUTPUT


def test_tool_span_masks_input_output_and_drops_tool_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TOOL spans must redact input.value / output.value AND drop tool.parameters (which
    carries runtime argument values) when hide_inputs / hide_outputs are set."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")
    provider, _, exporter = _make_provider()
    tracer = provider.get_tracer("traceloop.tracer")

    with tracer.start_as_current_span("fetch_account.tool") as recording_span:
        recording_span.set_attribute("traceloop.span.kind", "tool")
        recording_span.set_attribute("traceloop.entity.name", "fetch_account")
        recording_span.set_attribute(
            "traceloop.entity.input",
            json.dumps({"inputs": {"token": _SECRET_TOOL_ARG}}),
        )
        recording_span.set_attribute(
            "traceloop.entity.output",
            json.dumps({"output": _SECRET_TOOL_RESULT}),
        )

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.TOOL.value
    assert attrs[SpanAttributes.TOOL_NAME] == "fetch_account"
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.INPUT_MIME_TYPE not in attrs
    assert SpanAttributes.TOOL_PARAMETERS not in attrs
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.OUTPUT_MIME_TYPE not in attrs

    serialized = _all_serialized_values(span)
    assert _SECRET_TOOL_ARG not in serialized
    assert _SECRET_TOOL_RESULT not in serialized


def test_tool_span_hide_inputs_only_preserves_output() -> None:
    """hide_inputs=True drops tool.parameters and redacts input.value while keeping output."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True))
    tracer = provider.get_tracer("traceloop.tracer")

    with tracer.start_as_current_span("fetch_account.tool") as recording_span:
        recording_span.set_attribute("traceloop.span.kind", "tool")
        recording_span.set_attribute("traceloop.entity.name", "fetch_account")
        recording_span.set_attribute(
            "traceloop.entity.input",
            json.dumps({"inputs": {"token": _SECRET_TOOL_ARG}}),
        )
        recording_span.set_attribute(
            "traceloop.entity.output",
            json.dumps({"output": _SECRET_TOOL_RESULT}),
        )

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert SpanAttributes.TOOL_PARAMETERS not in attrs
    assert attrs[SpanAttributes.OUTPUT_VALUE] == _SECRET_TOOL_RESULT
    assert _SECRET_TOOL_ARG not in _all_serialized_values(span)


def test_workflow_span_masks_inputs_and_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generic workflow/chain spans must respect hide_inputs and hide_outputs."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")
    provider, _, exporter = _make_provider()
    tracer = provider.get_tracer("traceloop.tracer")

    with tracer.start_as_current_span("pipeline.workflow") as recording_span:
        recording_span.set_attribute("traceloop.span.kind", "workflow")
        recording_span.set_attribute(
            "traceloop.entity.input", json.dumps({"prompt": _SECRET_INPUT})
        )
        recording_span.set_attribute(
            "traceloop.entity.output", json.dumps({"answer": _SECRET_OUTPUT})
        )

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.CHAIN.value
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized


def test_retriever_span_masks_documents_and_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RETRIEVER spans respect hide_retrieval_documents (keeping id/score) and hide_inputs."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_RETRIEVAL_DOCUMENTS", "true")
    provider, _, exporter = _make_provider()
    tracer = provider.get_tracer("traceloop.tracer")

    with tracer.start_as_current_span("vector_db_retrieve") as recording_span:
        recording_span.set_attribute("traceloop.span.kind", "task")
        recording_span.set_attribute("gen_ai.operation.name", "vector_db_retrieve")
        recording_span.set_attribute("gen_ai.task.input", json.dumps({"query": _SECRET_INPUT}))
        recording_span.set_attribute(
            "gen_ai.task.output",
            json.dumps(
                {
                    "documents": [
                        {
                            "page_content": _SECRET_OUTPUT,
                            "metadata": {"owner": _SECRET_TOOL_ARG},
                            "id": "doc-42",
                            "score": 0.95,
                        }
                    ]
                }
            ),
        )

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0"
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_CONTENT}"] == REDACTED_VALUE
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_METADATA}"] == REDACTED_VALUE
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_ID}"] == "doc-42"
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}"] == 0.95

    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert _SECRET_TOOL_ARG not in serialized


def test_retriever_span_hide_outputs_redacts_documents_and_preserves_query() -> None:
    """hide_outputs=True implies hide_retrieval_documents while keeping the query visible."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_outputs=True))
    tracer = provider.get_tracer("traceloop.tracer")

    with tracer.start_as_current_span("vector_db_retrieve") as recording_span:
        recording_span.set_attribute("traceloop.span.kind", "task")
        recording_span.set_attribute("gen_ai.operation.name", "retrieval")
        recording_span.set_attribute("gen_ai.task.input", json.dumps({"query": _SECRET_INPUT}))
        recording_span.set_attribute(
            "gen_ai.task.output",
            json.dumps(
                {
                    "documents": [
                        {
                            "page_content": _SECRET_OUTPUT,
                            "metadata": {"owner": _SECRET_TOOL_ARG},
                            "id": "doc-7",
                            "score": 0.8,
                        }
                    ]
                }
            ),
        )

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0"
    assert attrs[SpanAttributes.INPUT_VALUE] == _SECRET_INPUT
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_CONTENT}"] == REDACTED_VALUE
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_METADATA}"] == REDACTED_VALUE
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_ID}"] == "doc-7"
    assert attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}"] == 0.8
    assert _SECRET_OUTPUT not in _all_serialized_values(span)
    assert _SECRET_TOOL_ARG not in _all_serialized_values(span)


def test_early_return_genai_span_strips_hidden_raw_attributes_and_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GenAI spans without prompt attributes (early-return path) still drop hidden raw
    attributes and hidden gen_ai.* events while preserving OK status and safe metadata."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")
    provider, _, exporter = _make_provider()
    tracer = provider.get_tracer("opentelemetry.instrumentation.openai")

    with tracer.start_as_current_span("execute_tool lookup") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "execute_tool")
        recording_span.set_attribute("gen_ai.tool.name", "lookup")
        recording_span.set_attribute(
            "gen_ai.tool.call.arguments", json.dumps({"token": _SECRET_TOOL_ARG})
        )
        recording_span.set_attribute("gen_ai.tool.call.result", _SECRET_TOOL_RESULT)
        recording_span.add_event("gen_ai.user.message", {"content": _SECRET_INPUT})
        recording_span.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.output.messages": _SECRET_OUTPUT},
        )
        recording_span.record_exception(RuntimeError("tool warning"))

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs["gen_ai.operation.name"] == "execute_tool"
    assert attrs["gen_ai.tool.name"] == "lookup"
    assert "gen_ai.tool.call.arguments" not in attrs
    assert "gen_ai.tool.call.result" not in attrs
    assert [e.name for e in span.events] == ["exception"]
    serialized = _all_serialized_values(span)
    assert _SECRET_TOOL_ARG not in serialized
    assert _SECRET_TOOL_RESULT not in serialized
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized


def test_using_trace_config_scopes_masking_and_survives_scope_exit() -> None:
    """using_trace_config() applies to spans started inside its block (even if ended after
    leaving the block, as with streaming) and does not affect spans started outside."""
    provider, _, exporter = _make_provider()
    tracer = provider.get_tracer("opentelemetry.instrumentation.openai")

    # Span started inside using_trace_config, ended after leaving the block.
    with using_trace_config(hide_inputs=True, hide_outputs=True):
        streamed_span = tracer.start_span("openai.chat.streamed")
        streamed_span.set_attribute("gen_ai.operation.name", "chat")
        streamed_span.set_attribute(
            "gen_ai.input.messages",
            json.dumps([{"role": "user", "parts": [{"type": "text", "content": _SECRET_INPUT}]}]),
        )
        streamed_span.set_attribute(
            "gen_ai.output.messages",
            json.dumps(
                [{"role": "assistant", "parts": [{"type": "text", "content": _SECRET_OUTPUT}]}]
            ),
        )
    streamed_span.end()

    # Span started outside using_trace_config remains unmasked.
    _emit_json_llm_span(provider)

    spans = exporter.get_finished_spans()
    assert len(spans) == 2

    masked_span, unmasked_span = spans
    assert _attrs(masked_span)[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert _attrs(masked_span)[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert _SECRET_INPUT not in _all_serialized_values(masked_span)
    assert _SECRET_OUTPUT not in _all_serialized_values(masked_span)

    assert _attrs(unmasked_span)["llm.input_messages.0.message.content"] == _SECRET_INPUT
    assert _attrs(unmasked_span)["llm.output_messages.0.message.content"] == _SECRET_OUTPUT


def test_using_trace_config_combines_with_explicit_config() -> None:
    """using_trace_config() adds masking on top of the processor's base TraceConfig."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True))
    with using_trace_config(hide_outputs=True):
        _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert _SECRET_INPUT not in _all_serialized_values(span)
    assert _SECRET_OUTPUT not in _all_serialized_values(span)


def test_hidden_genai_events_stripped_selectively_while_exceptions_preserved() -> None:
    """Only events matching hidden sides are stripped; exception events are always preserved."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True))
    tracer = provider.get_tracer("opentelemetry.instrumentation.openai")

    with tracer.start_as_current_span("openai.chat") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "chat")
        recording_span.set_attribute(
            "gen_ai.input.messages",
            json.dumps([{"role": "user", "parts": [{"type": "text", "content": _SECRET_INPUT}]}]),
        )
        recording_span.add_event("gen_ai.user.message", {"content": _SECRET_INPUT})
        recording_span.add_event("gen_ai.choice", {"message": _SECRET_OUTPUT})
        recording_span.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.system_instructions": _SECRET_INPUT},
        )
        recording_span.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.output.messages": _SECRET_OUTPUT},
        )
        recording_span.record_exception(RuntimeError("upstream timeout"))

    (span,) = exporter.get_finished_spans()
    event_summaries = [f"{e.name}:{','.join((e.attributes or {}).keys())}" for e in span.events]
    assert "gen_ai.user.message:content" not in event_summaries
    assert "gen_ai.client.inference.operation.details:gen_ai.system_instructions" not in (
        event_summaries
    )
    assert "gen_ai.choice:message" in event_summaries
    assert "gen_ai.client.inference.operation.details:gen_ai.output.messages" in event_summaries
    assert any(e.name == "exception" for e in span.events)
    assert _SECRET_INPUT not in _all_serialized_values(span)


def test_non_openllmetry_spans_are_untouched() -> None:
    """Plain non-LLM/non-Traceloop spans (e.g. HTTP server spans) must not be mutated."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True, hide_outputs=True))
    tracer = provider.get_tracer("http.server")

    with tracer.start_as_current_span("GET /health") as recording_span:
        recording_span.set_attribute("http.method", "GET")
        recording_span.set_attribute("http.status_code", 200)

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert _attrs(span) == {"http.method": "GET", "http.status_code": 200}


def test_span_configs_cleaned_up_on_end_gc_and_shutdown() -> None:
    """Spans started under using_trace_config must not leak entries in _span_configs."""
    provider, processor, _ = _make_provider()
    tracer = provider.get_tracer("opentelemetry.instrumentation.openai")

    # Normal span end pops the entry immediately.
    with using_trace_config(hide_inputs=True):
        with tracer.start_as_current_span("normal.chat"):
            assert len(processor._span_configs) == 1
    assert not processor._span_configs

    # Unended span is cleaned up via weakref finalizer upon GC.
    def _leak_span() -> None:
        with using_trace_config(hide_inputs=True):
            tracer.start_span("leaked.chat")

    _leak_span()
    gc.collect()
    assert not processor._span_configs

    # shutdown() clears any remaining active span configs.
    with using_trace_config(hide_outputs=True):
        live_span = tracer.start_span("live.chat")
    assert len(processor._span_configs) == 1
    processor.shutdown()
    assert not processor._span_configs
    live_span.end()
