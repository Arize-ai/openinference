import gc
import json
from pathlib import Path
from typing import Mapping, Optional, cast

import openai
import pytest
from openai.types.chat import ChatCompletionUserMessageParam
from opentelemetry.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, using_trace_config
from openinference.instrumentation.openllmetry import OpenInferenceSpanProcessor
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

_SECRET_INPUT = "IBAN DE89370400440532013000"
_SECRET_OUTPUT = "SECRET_REPLY_42"
_SECRET_TOOL_ARG = "secret-api-token-xyz"
_SECRET_TOOL_RESULT = "confidential-account-balance-999"


@pytest.fixture(scope="module")
def vcr_cassette_dir() -> str:
    return str(Path(__file__).resolve().parent / "cassettes" / "test_instrumentor")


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


def _emit_legacy_llm_span(
    provider: TracerProvider,
    *,
    include_top_level_functions: bool = False,
) -> None:
    """Emit a legacy (<0.55.0) OpenLLMetry span.

    By default matches OpenAIInstrumentor 0.50.1, which writes indexed
    ``llm.request.functions.0.*`` keys without a top-level ``llm.request.functions``.
    """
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
        if include_top_level_functions:
            span.set_attribute(
                "llm.request.functions",
                json.dumps([{"name": "lookup_iban", "description": "Look up IBAN"}]),
            )
        span.set_attribute("llm.request.functions.0.name", "lookup_iban")
        span.set_attribute("llm.request.functions.0.description", "Look up IBAN")
        span.set_attribute("gen_ai.usage.input_tokens", 10)
        span.set_attribute("gen_ai.usage.output_tokens", 5)


def _pop_common_json_llm_metadata(
    attrs: dict[str, AttributeValue],
    *,
    expect_invocation_params: bool = True,
) -> None:
    assert attrs.pop("gen_ai.operation.name") == "chat"
    assert attrs.pop("gen_ai.provider.name") == "openai"
    assert attrs.pop("gen_ai.request.model") == "gpt-4.1"
    if expect_invocation_params:
        assert attrs.pop("gen_ai.request.temperature") == 0.2
        assert attrs.pop("gen_ai.request.max_tokens") == 256
        assert json.loads(str(attrs.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
            "max_tokens": 256,
            "temperature": 0.2,
            "model": "gpt-4.1",
        }
    assert attrs.pop("gen_ai.usage.input_tokens") == 12
    assert attrs.pop("gen_ai.usage.output_tokens") == 8
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attrs.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4.1"
    assert attrs.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 12
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 8
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 20
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0


@pytest.mark.vcr("TestOpenLLMetryInstrumentor.test_span_processor_with_legacy_message_format.yaml")
def test_openai_instrumentor_cassette_honors_trace_config(
    openai_api_key: str,
) -> None:
    """Drive the real OpenAI SDK through OpenAIInstrumentor against the recorded cassette
    with TraceConfig(hide_inputs=True, hide_outputs=True, hide_llm_tools=True) and assert
    exhaustively that no prompt or completion content survives on the exported span."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_inputs=True, hide_outputs=True, hide_llm_tools=True)
    )
    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        client = openai.OpenAI()
        messages: list[ChatCompletionUserMessageParam] = [
            {"role": "user", "content": "What is the capital of Yemen?"}
        ]
        response = client.chat.completions.create(model="gpt-4.1", messages=messages)
        assert response.choices[0].message.content is not None
    finally:
        instrumentor.uninstrument()

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK

    serialized = _all_serialized_values(span)
    assert "Yemen" not in serialized
    assert "Sana" not in serialized

    attrs = _attrs(span)
    is_legacy_0_50 = "llm.request.type" in attrs

    # Pop every OpenInference attribute exhaustively.
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4.1"
    assert attrs.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert json.loads(str(attrs.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "model": "gpt-4.1"
    }
    assert cast(int, attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT)) > 0
    assert cast(int, attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION)) > 0
    assert cast(int, attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL)) > 0
    attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, None)
    attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING, None)
    attrs.pop(SpanAttributes.LLM_SYSTEM, None)
    attrs.pop(SpanAttributes.LLM_PROVIDER, None)

    # No masked OpenInference keys or raw prompt/completion/tool keys may remain.
    assert not any(
        k.startswith(
            (
                "input.",
                "output.",
                "llm.input_messages",
                "llm.output_messages",
                "llm.tools",
                "llm.prompts",
                "llm.choices",
                "gen_ai.prompt",
                "gen_ai.completion",
                "llm.request.functions",
                "llm.request.tools",
            )
        )
        or k
        in {
            "gen_ai.input.messages",
            "gen_ai.output.messages",
            "gen_ai.system_instructions",
            "gen_ai.tool.definitions",
        }
        for k in attrs
    )

    if is_legacy_0_50:
        # Exhaustive check against the pinned OpenAIInstrumentor 0.50.1 non-content metadata.
        assert attrs.pop("gen_ai.openai.api_base") == "https://api.openai.com/v1/"
        assert attrs.pop("gen_ai.openai.system_fingerprint") == "fp_51e1070cf2"
        assert attrs.pop("gen_ai.request.model") == "gpt-4.1"
        assert attrs.pop("gen_ai.response.id") == "chatcmpl-BoZ5bsWOSiprchAunIwkrttGXLDYr"
        assert attrs.pop("gen_ai.response.model") == "gpt-4.1-2025-04-14"
        assert attrs.pop("gen_ai.system") == "openai"
        assert attrs.pop("gen_ai.usage.cache_read_input_tokens") == 0
        assert attrs.pop("gen_ai.usage.input_tokens") == 14
        assert attrs.pop("gen_ai.usage.output_tokens") == 48
        assert attrs.pop("llm.headers") == "None"
        assert attrs.pop("llm.is_streaming") is False
        assert attrs.pop("llm.request.reasoning_effort") == ()
        assert attrs.pop("llm.request.type") == "chat"
        assert attrs.pop("llm.usage.reasoning_tokens") == 0
        assert attrs.pop("llm.usage.total_tokens") == 62
        assert attrs.pop("openai.response.service_tier") == "default"
        assert not attrs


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
    assert _SECRET_INPUT not in _all_serialized_values(span)
    assert _SECRET_OUTPUT not in _all_serialized_values(span)

    attrs = _attrs(span)
    _pop_common_json_llm_metadata(attrs)
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


@pytest.mark.parametrize("include_top_level_functions", [False, True])
def test_env_vars_hide_inputs_and_outputs_on_legacy_llm_span(
    monkeypatch: pytest.MonkeyPatch,
    include_top_level_functions: bool,
) -> None:
    """OPENINFERENCE_HIDE_INPUTS / OPENINFERENCE_HIDE_OUTPUTS take effect on a default
    OpenInferenceSpanProcessor() for legacy gen_ai.prompt.*/completion.* spans."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")

    provider, _, exporter = _make_provider()
    _emit_legacy_llm_span(provider, include_top_level_functions=include_top_level_functions)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert "lookup_iban" not in serialized

    attrs = _attrs(span)
    assert attrs.pop("llm.request.type") == "chat"
    assert attrs.pop("gen_ai.system") == "openai"
    assert attrs.pop("gen_ai.request.model") == "gpt-4.1"
    assert attrs.pop("gen_ai.request.temperature") == 0.7
    assert attrs.pop("gen_ai.usage.input_tokens") == 10
    assert attrs.pop("gen_ai.usage.output_tokens") == 5
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert attrs.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4.1"
    assert attrs.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert json.loads(str(attrs.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "temperature": 0.7,
        "model": "gpt-4.1",
    }
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 5
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 15
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


def test_explicit_trace_config_hides_inputs_and_outputs_on_json_llm_span() -> None:
    """Explicit TraceConfig(hide_inputs=True, hide_outputs=True) redacts OI attributes and
    drops raw upstream GenAI content so neither secret appears anywhere on the span."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True, hide_outputs=True))
    _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    assert _SECRET_INPUT not in _all_serialized_values(span)
    assert _SECRET_OUTPUT not in _all_serialized_values(span)

    attrs = _attrs(span)
    _pop_common_json_llm_metadata(attrs)
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


def test_hide_input_messages_and_hide_output_messages_independently() -> None:
    """hide_input_messages hides input messages from every attribute including input.value
    while keeping outputs; hide_output_messages hides output messages from every attribute
    including output.value while keeping inputs."""
    provider_in, _, exporter_in = _make_provider(config=TraceConfig(hide_input_messages=True))
    _emit_json_llm_span(provider_in)
    (span_in,) = exporter_in.get_finished_spans()
    assert _SECRET_INPUT not in _all_serialized_values(span_in)

    attrs_in = _attrs(span_in)
    _pop_common_json_llm_metadata(attrs_in)
    input_body_in = json.loads(str(attrs_in.pop(SpanAttributes.INPUT_VALUE)))
    assert "messages" not in input_body_in
    assert input_body_in["model"] == "gpt-4.1"
    assert input_body_in["temperature"] == 0.2
    assert input_body_in["max_tokens"] == 256
    assert len(input_body_in["tools"]) == 1
    assert attrs_in.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body_in = json.loads(str(attrs_in.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body_in["choices"][0]["message"]["content"] == _SECRET_OUTPUT
    assert attrs_in.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs_in.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs_in.pop("llm.output_messages.0.message.content") == _SECRET_OUTPUT
    assert "gen_ai.output.messages" in attrs_in
    attrs_in.pop("gen_ai.output.messages")
    attrs_in.pop("gen_ai.tool.definitions")
    for k in list(attrs_in):
        if k == SpanAttributes.LLM_TOOLS or k.startswith("llm.tools."):
            attrs_in.pop(k)
    assert not attrs_in

    provider_out, _, exporter_out = _make_provider(config=TraceConfig(hide_output_messages=True))
    _emit_json_llm_span(provider_out)
    (span_out,) = exporter_out.get_finished_spans()
    assert _SECRET_OUTPUT not in _all_serialized_values(span_out)

    attrs_out = _attrs(span_out)
    _pop_common_json_llm_metadata(attrs_out)
    input_body_out = json.loads(str(attrs_out.pop(SpanAttributes.INPUT_VALUE)))
    assert input_body_out["messages"] == [{"role": "user", "content": _SECRET_INPUT}]
    assert attrs_out.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body_out = json.loads(str(attrs_out.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body_out["choices"] == [{"index": 0, "finish_reason": "stop"}]
    assert attrs_out.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs_out.pop("llm.input_messages.0.message.role") == "user"
    assert attrs_out.pop("llm.input_messages.0.message.content") == _SECRET_INPUT
    attrs_out.pop("gen_ai.system_instructions")
    attrs_out.pop("gen_ai.input.messages")
    attrs_out.pop("gen_ai.tool.definitions")
    for k in list(attrs_out):
        if k == SpanAttributes.LLM_TOOLS or k.startswith("llm.tools."):
            attrs_out.pop(k)
    assert not attrs_out


def test_hide_input_and_output_text_preserves_message_structure() -> None:
    """hide_input_text / hide_output_text redact message text, omit messages from
    input.value / output.value, and drop raw unmasked upstream message blobs."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_input_text=True, hide_output_text=True)
    )
    _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized

    attrs = _attrs(span)
    _pop_common_json_llm_metadata(attrs)
    assert attrs.pop("llm.input_messages.0.message.role") == "user"
    assert attrs.pop("llm.input_messages.0.message.content") == REDACTED_VALUE
    assert attrs.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs.pop("llm.output_messages.0.message.content") == REDACTED_VALUE
    input_body = json.loads(str(attrs.pop(SpanAttributes.INPUT_VALUE)))
    assert "messages" not in input_body
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body["choices"] == [{"index": 0, "finish_reason": "stop"}]
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    attrs.pop("gen_ai.tool.definitions")
    for k in list(attrs):
        if k == SpanAttributes.LLM_TOOLS or k.startswith("llm.tools."):
            attrs.pop(k)
    assert not attrs


def test_hide_llm_invocation_parameters_and_hide_llm_tools() -> None:
    """hide_llm_invocation_parameters and hide_llm_tools drop OI keys, raw keys, AND
    omit tools / parameters from input.value while keeping messages visible."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_llm_invocation_parameters=True, hide_llm_tools=True)
    )
    _emit_json_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert "lookup_iban" not in serialized

    attrs = _attrs(span)
    _pop_common_json_llm_metadata(attrs, expect_invocation_params=False)
    input_body = json.loads(str(attrs.pop(SpanAttributes.INPUT_VALUE)))
    assert input_body == {
        "messages": [{"role": "user", "content": _SECRET_INPUT}],
        "model": "gpt-4.1",
    }
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body["choices"][0]["message"]["content"] == _SECRET_OUTPUT
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs.pop("llm.input_messages.0.message.role") == "user"
    assert attrs.pop("llm.input_messages.0.message.content") == _SECRET_INPUT
    assert attrs.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs.pop("llm.output_messages.0.message.content") == _SECRET_OUTPUT
    attrs.pop("gen_ai.system_instructions")
    attrs.pop("gen_ai.input.messages")
    attrs.pop("gen_ai.output.messages")
    assert not attrs


def test_tool_span_masks_input_output_drops_tool_parameters_and_strips_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TOOL spans must redact input.value / output.value, drop tool.parameters (runtime
    argument values), and strip hidden gen_ai.* events while preserving exception events."""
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
        recording_span.add_event("gen_ai.user.message", {"content": _SECRET_INPUT})
        recording_span.add_event("gen_ai.choice", {"message": _SECRET_OUTPUT})
        recording_span.record_exception(RuntimeError("tool boom"))

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_TOOL_ARG not in serialized
    assert _SECRET_TOOL_RESULT not in serialized
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert [e.name for e in span.events] == ["exception"]

    attrs = _attrs(span)
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.TOOL.value
    )
    assert attrs.pop(SpanAttributes.TOOL_NAME) == "fetch_account"
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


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
    assert _SECRET_TOOL_ARG not in _all_serialized_values(span)
    attrs = _attrs(span)
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.TOOL.value
    )
    assert attrs.pop(SpanAttributes.TOOL_NAME) == "fetch_account"
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == _SECRET_TOOL_RESULT
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.TEXT.value
    assert not attrs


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
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    attrs = _attrs(span)
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.CHAIN.value
    )
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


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
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert _SECRET_TOOL_ARG not in serialized

    attrs = _attrs(span)
    prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.RETRIEVER.value
    )
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_CONTENT}") == REDACTED_VALUE
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_METADATA}") == REDACTED_VALUE
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_ID}") == "doc-42"
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}") == 0.95
    assert not attrs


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
    assert _SECRET_OUTPUT not in _all_serialized_values(span)
    assert _SECRET_TOOL_ARG not in _all_serialized_values(span)

    attrs = _attrs(span)
    prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.RETRIEVER.value
    )
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == _SECRET_INPUT
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.TEXT.value
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_CONTENT}") == REDACTED_VALUE
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_METADATA}") == REDACTED_VALUE
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_ID}") == "doc-7"
    assert attrs.pop(f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}") == 0.8
    assert not attrs


def test_early_return_retrieval_span_without_kind_drops_raw_document_keys() -> None:
    """Retrieval spans without traceloop.span.kind (early-return path) drop raw retrieval
    document keys under hide_retrieval_documents while keeping non-retrieval task outputs."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_retrieval_documents=True))
    tracer = provider.get_tracer("opentelemetry.instrumentation.langchain")

    with tracer.start_as_current_span("retrieval_no_kind") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "retrieval")
        recording_span.set_attribute("gen_ai.task.input", json.dumps({"query": _SECRET_INPUT}))
        recording_span.set_attribute(
            "gen_ai.task.output", json.dumps({"documents": [_SECRET_OUTPUT]})
        )
        recording_span.set_attribute(
            "traceloop.entity.output", json.dumps({"documents": [_SECRET_OUTPUT]})
        )
        recording_span.set_attribute("gen_ai.retrieval.documents", json.dumps([_SECRET_OUTPUT]))

    with tracer.start_as_current_span("non_retrieval_no_kind") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "invoke_agent")
        recording_span.set_attribute("gen_ai.task.output", json.dumps({"answer": _SECRET_OUTPUT}))

    retrieval_span, agent_span = exporter.get_finished_spans()
    assert _SECRET_OUTPUT not in _all_serialized_values(retrieval_span)
    retrieval_attrs = _attrs(retrieval_span)
    assert retrieval_attrs.pop("gen_ai.operation.name") == "retrieval"
    assert retrieval_attrs.pop("gen_ai.task.input") == json.dumps({"query": _SECRET_INPUT})
    assert not retrieval_attrs

    agent_attrs = _attrs(agent_span)
    assert agent_attrs.pop("gen_ai.operation.name") == "invoke_agent"
    assert agent_attrs.pop("gen_ai.task.output") == json.dumps({"answer": _SECRET_OUTPUT})
    assert not agent_attrs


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
    serialized = _all_serialized_values(span)
    assert _SECRET_TOOL_ARG not in serialized
    assert _SECRET_TOOL_RESULT not in serialized
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert [e.name for e in span.events] == ["exception"]

    attrs = _attrs(span)
    assert attrs.pop("gen_ai.operation.name") == "execute_tool"
    assert attrs.pop("gen_ai.tool.name") == "lookup"
    assert not attrs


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
    assert _SECRET_INPUT not in _all_serialized_values(span)
    assert _SECRET_OUTPUT not in _all_serialized_values(span)
    attrs = _attrs(span)
    _pop_common_json_llm_metadata(attrs)
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


def test_hidden_genai_events_stripped_selectively_per_flag() -> None:
    """Events are stripped strictly according to hide_inputs, hide_outputs, and
    hide_llm_tools while exception events are always preserved."""

    def _run_events(config: TraceConfig) -> list[str]:
        provider, _, exporter = _make_provider(config=config)
        tracer = provider.get_tracer("opentelemetry.instrumentation.openai")
        with tracer.start_as_current_span("openai.chat") as recording_span:
            recording_span.set_attribute("gen_ai.operation.name", "chat")
            recording_span.set_attribute(
                "gen_ai.input.messages",
                json.dumps(
                    [{"role": "user", "parts": [{"type": "text", "content": _SECRET_INPUT}]}]
                ),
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
            recording_span.add_event(
                "gen_ai.client.inference.operation.details",
                {"gen_ai.tool.definitions": '[{"name":"lookup_iban"}]'},
            )
            recording_span.record_exception(RuntimeError("upstream timeout"))
        (span,) = exporter.get_finished_spans()
        return [
            f"{e.name}:{','.join(sorted((e.attributes or {}).keys()))}"
            if e.name != "exception"
            else "exception"
            for e in span.events
        ]

    assert _run_events(TraceConfig(hide_inputs=True)) == [
        "gen_ai.choice:message",
        "gen_ai.client.inference.operation.details:gen_ai.output.messages",
        "exception",
    ]
    assert _run_events(TraceConfig(hide_outputs=True)) == [
        "gen_ai.user.message:content",
        "gen_ai.client.inference.operation.details:gen_ai.system_instructions",
        "gen_ai.client.inference.operation.details:gen_ai.tool.definitions",
        "exception",
    ]
    assert _run_events(TraceConfig(hide_llm_tools=True)) == [
        "gen_ai.user.message:content",
        "gen_ai.choice:message",
        "gen_ai.client.inference.operation.details:gen_ai.system_instructions",
        "gen_ai.client.inference.operation.details:gen_ai.output.messages",
        "exception",
    ]
    assert _run_events(TraceConfig(hide_inputs=True, hide_outputs=True)) == ["exception"]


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
