import gc
import json
from typing import Mapping, Optional, cast

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, using_trace_config
from openinference.instrumentation.openlit import OpenInferenceSpanProcessor
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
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


def _emit_modern_llm_span(provider: TracerProvider) -> None:
    """Emit an OpenLIT 1.37+ LLM span using gen_ai.input.messages / gen_ai.output.messages."""
    tracer = provider.get_tracer("openlit.otel.tracing")
    with tracer.start_as_current_span("openai.chat.completions") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "chat")
        recording_span.set_attribute("gen_ai.provider.name", "openai")
        recording_span.set_attribute("gen_ai.request.model", "gpt-4o-mini")
        recording_span.set_attribute("gen_ai.request.temperature", 0.2)
        recording_span.set_attribute("gen_ai.request.max_tokens", 256)
        recording_span.set_attribute("gen_ai.request.top_p", 0.9)
        recording_span.set_attribute("gen_ai.usage.input_tokens", 12)
        recording_span.set_attribute("gen_ai.usage.output_tokens", 8)
        recording_span.set_attribute("gen_ai.response.id", "chatcmpl-1")
        recording_span.set_attribute("gen_ai.response.finish_reasons", ("stop",))
        recording_span.set_attribute("gen_ai.system_instructions", f"Never reveal {_SECRET_INPUT}")
        recording_span.set_attribute(
            "gen_ai.input.messages",
            json.dumps([{"role": "user", "parts": [{"type": "text", "content": _SECRET_INPUT}]}]),
        )
        recording_span.set_attribute(
            "gen_ai.output.messages",
            json.dumps(
                [{"role": "assistant", "parts": [{"type": "text", "content": _SECRET_OUTPUT}]}]
            ),
        )
        recording_span.set_attribute(
            "gen_ai.tool.definitions",
            json.dumps([{"name": "lookup_iban", "description": "Look up IBAN"}]),
        )
        recording_span.set_attribute(
            "gen_ai.tool.args",
            json.dumps({"token": _SECRET_TOOL_ARG}),
        )
        recording_span.set_attribute(
            "gen_ai.content.reasoning", f"chain of thought {_SECRET_OUTPUT}"
        )
        recording_span.set_attribute("gen_ai.content.revised_prompt", f"revised {_SECRET_OUTPUT}")


def _emit_legacy_event_llm_span(provider: TracerProvider) -> None:
    """Emit an OpenLIT <1.37 LLM span carrying prompt/completion in gen_ai.content.* events."""
    tracer = provider.get_tracer("openlit.otel.tracing")
    with tracer.start_as_current_span("openai.chat.completions") as recording_span:
        recording_span.set_attribute("gen_ai.system", "openai")
        recording_span.set_attribute("gen_ai.request.model", "gpt-4o-mini")
        recording_span.set_attribute("gen_ai.request.temperature", 0.5)
        recording_span.set_attribute("gen_ai.usage.input_tokens", 10)
        recording_span.set_attribute("gen_ai.usage.output_tokens", 6)
        recording_span.set_attribute("gen_ai.response.id", "chatcmpl-legacy")
        recording_span.set_attribute(
            "gen_ai.response.tool_calls",
            json.dumps(
                [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "lookup_iban",
                            "arguments": json.dumps({"token": _SECRET_TOOL_ARG}),
                        },
                    }
                ]
            ),
        )
        recording_span.add_event(
            "gen_ai.content.prompt", {"gen_ai.prompt": f"user: {_SECRET_INPUT}"}
        )
        recording_span.add_event("gen_ai.content.completion", {"gen_ai.completion": _SECRET_OUTPUT})
        recording_span.record_exception(RuntimeError("transient retry"))


def _pop_common_modern_llm_metadata(
    attrs: dict[str, AttributeValue],
    *,
    expect_invocation_params: bool = True,
) -> None:
    assert attrs.pop("gen_ai.operation.name") == "chat"
    assert attrs.pop("gen_ai.provider.name") == "openai"
    assert attrs.pop("gen_ai.request.model") == "gpt-4o-mini"
    assert attrs.pop("gen_ai.usage.input_tokens") == 12
    assert attrs.pop("gen_ai.usage.output_tokens") == 8
    assert attrs.pop("gen_ai.response.id") == "chatcmpl-1"
    assert attrs.pop("gen_ai.response.finish_reasons") == ("stop",)
    if expect_invocation_params:
        assert attrs.pop("gen_ai.request.temperature") == 0.2
        assert attrs.pop("gen_ai.request.max_tokens") == 256
        assert attrs.pop("gen_ai.request.top_p") == 0.9
        assert json.loads(str(attrs.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
            "model": "gpt-4o-mini",
            "temperature": 0.2,
            "max_tokens": 256,
            "top_p": 0.9,
        }
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert attrs.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attrs.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 12
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 8


def test_env_vars_hide_inputs_and_outputs_on_modern_llm_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENINFERENCE_HIDE_INPUTS / OPENINFERENCE_HIDE_OUTPUTS apply on a default
    OpenInferenceSpanProcessor() for OpenLIT 1.37+ attribute-format spans."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")

    provider, _, exporter = _make_provider()
    _emit_modern_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert "lookup_iban" not in serialized

    attrs = _attrs(span)
    _pop_common_modern_llm_metadata(attrs)
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


def test_env_vars_hide_inputs_and_outputs_on_legacy_event_llm_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy OpenLIT gen_ai.content.prompt / gen_ai.content.completion events and
    gen_ai.response.tool_calls are stripped under hide_inputs / hide_outputs while
    exception events are preserved."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")

    provider, _, exporter = _make_provider()
    _emit_legacy_event_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    assert [e.name for e in span.events] == ["exception"]
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert _SECRET_TOOL_ARG not in serialized

    attrs = _attrs(span)
    assert attrs.pop("gen_ai.system") == "openai"
    assert attrs.pop("gen_ai.request.model") == "gpt-4o-mini"
    assert attrs.pop("gen_ai.request.temperature") == 0.5
    assert attrs.pop("gen_ai.usage.input_tokens") == 10
    assert attrs.pop("gen_ai.usage.output_tokens") == 6
    assert attrs.pop("gen_ai.response.id") == "chatcmpl-legacy"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert attrs.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert json.loads(str(attrs.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "model": "gpt-4o-mini",
        "temperature": 0.5,
    }
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 6
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


def test_hide_input_messages_and_hide_output_messages_independently() -> None:
    """Narrower hide_input_messages / hide_output_messages omit hidden messages from
    input.value / output.value and strip raw message attributes without affecting the other side."""
    provider_in, _, exporter_in = _make_provider(config=TraceConfig(hide_input_messages=True))
    _emit_modern_llm_span(provider_in)
    (span_in,) = exporter_in.get_finished_spans()
    assert _SECRET_INPUT not in _all_serialized_values(span_in)

    attrs_in = _attrs(span_in)
    _pop_common_modern_llm_metadata(attrs_in)
    input_body_in = json.loads(str(attrs_in.pop(SpanAttributes.INPUT_VALUE)))
    assert "messages" not in input_body_in
    assert input_body_in == {
        "model": "gpt-4o-mini",
        "temperature": 0.2,
        "max_tokens": 256,
        "top_p": 0.9,
    }
    assert attrs_in.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body_in = json.loads(str(attrs_in.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body_in["messages"] == [{"role": "assistant", "content": _SECRET_OUTPUT}]
    assert attrs_in.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs_in.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs_in.pop("llm.output_messages.0.message.content") == _SECRET_OUTPUT
    attrs_in.pop("gen_ai.output.messages")
    attrs_in.pop("gen_ai.tool.definitions")
    attrs_in.pop("gen_ai.tool.args")
    attrs_in.pop("gen_ai.content.reasoning")
    attrs_in.pop("gen_ai.content.revised_prompt")
    assert not attrs_in

    provider_out, _, exporter_out = _make_provider(config=TraceConfig(hide_output_messages=True))
    _emit_modern_llm_span(provider_out)
    (span_out,) = exporter_out.get_finished_spans()
    assert _SECRET_OUTPUT not in _all_serialized_values(span_out)

    attrs_out = _attrs(span_out)
    _pop_common_modern_llm_metadata(attrs_out)
    input_body_out = json.loads(str(attrs_out.pop(SpanAttributes.INPUT_VALUE)))
    assert input_body_out["messages"] == [{"role": "user", "content": _SECRET_INPUT}]
    assert attrs_out.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body_out = json.loads(str(attrs_out.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body_out == {"id": "chatcmpl-1"}
    assert attrs_out.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs_out.pop("llm.input_messages.0.message.role") == "user"
    assert attrs_out.pop("llm.input_messages.0.message.content") == _SECRET_INPUT
    attrs_out.pop("gen_ai.system_instructions")
    attrs_out.pop("gen_ai.input.messages")
    attrs_out.pop("gen_ai.tool.definitions")
    assert not attrs_out


def test_hide_input_and_output_text_preserves_roles_without_leaking_in_values() -> None:
    """hide_input_text / hide_output_text redact message content while keeping message roles
    and omitting message payloads from input.value / output.value."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_input_text=True, hide_output_text=True)
    )
    _emit_modern_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized

    attrs = _attrs(span)
    _pop_common_modern_llm_metadata(attrs)
    assert attrs.pop("llm.input_messages.0.message.role") == "user"
    assert attrs.pop("llm.input_messages.0.message.content") == REDACTED_VALUE
    assert attrs.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs.pop("llm.output_messages.0.message.content") == REDACTED_VALUE
    input_body = json.loads(str(attrs.pop(SpanAttributes.INPUT_VALUE)))
    assert "messages" not in input_body
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body == {"id": "chatcmpl-1"}
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    attrs.pop("gen_ai.tool.definitions")
    assert not attrs


def test_hide_llm_invocation_parameters_and_hide_llm_tools() -> None:
    """hide_llm_invocation_parameters and hide_llm_tools strip OI keys, raw keys, and
    invocation parameters inside input.value while keeping messages visible."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_llm_invocation_parameters=True, hide_llm_tools=True)
    )
    _emit_modern_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    assert "lookup_iban" not in _all_serialized_values(span)

    attrs = _attrs(span)
    _pop_common_modern_llm_metadata(attrs, expect_invocation_params=False)
    input_body = json.loads(str(attrs.pop(SpanAttributes.INPUT_VALUE)))
    assert input_body == {
        "messages": [{"role": "user", "content": _SECRET_INPUT}],
        "model": "gpt-4o-mini",
    }
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output_body = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body["messages"] == [{"role": "assistant", "content": _SECRET_OUTPUT}]
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs.pop("llm.input_messages.0.message.role") == "user"
    assert attrs.pop("llm.input_messages.0.message.content") == _SECRET_INPUT
    assert attrs.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs.pop("llm.output_messages.0.message.content") == _SECRET_OUTPUT
    attrs.pop("gen_ai.system_instructions")
    attrs.pop("gen_ai.input.messages")
    attrs.pop("gen_ai.output.messages")
    attrs.pop("gen_ai.tool.args")
    attrs.pop("gen_ai.content.reasoning")
    attrs.pop("gen_ai.content.revised_prompt")
    assert not attrs


def test_hide_reasoning_and_hide_input_images_strip_raw_openlit_keys() -> None:
    """hide_reasoning drops raw gen_ai.content.reasoning and hide_input_images drops raw
    gen_ai.input.messages without falsely redacting text message attributes."""
    provider_r, _, exporter_r = _make_provider(config=TraceConfig(hide_reasoning=True))
    _emit_modern_llm_span(provider_r)
    (span_r,) = exporter_r.get_finished_spans()
    attrs_r = _attrs(span_r)
    assert "gen_ai.content.reasoning" not in attrs_r
    assert attrs_r["llm.output_messages.0.message.content"] == _SECRET_OUTPUT

    provider_i, _, exporter_i = _make_provider(config=TraceConfig(hide_input_images=True))
    _emit_modern_llm_span(provider_i)
    (span_i,) = exporter_i.get_finished_spans()
    attrs_i = _attrs(span_i)
    assert "gen_ai.input.messages" not in attrs_i
    assert attrs_i["llm.input_messages.0.message.content"] == _SECRET_INPUT


def test_tool_and_chain_spans_mask_inputs_outputs_and_events() -> None:
    """TOOL and CHAIN spans redact input/output values, drop raw tool call args/results,
    and strip hidden gen_ai.content.* events."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True, hide_outputs=True))
    tracer = provider.get_tracer("openlit.otel.tracing")

    with tracer.start_as_current_span("execute_tool fetch_account") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "execute_tool")
        recording_span.set_attribute("gen_ai.tool.name", "fetch_account")
        recording_span.set_attribute("gen_ai.tool.description", "Fetch account")
        recording_span.set_attribute(
            "gen_ai.tool.call.arguments", json.dumps({"t": _SECRET_TOOL_ARG})
        )
        recording_span.set_attribute("gen_ai.tool.call.result", _SECRET_TOOL_RESULT)
        recording_span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": _SECRET_INPUT})
        recording_span.add_event("gen_ai.content.completion", {"gen_ai.completion": _SECRET_OUTPUT})
        recording_span.record_exception(RuntimeError("tool failed"))

    with tracer.start_as_current_span("langchain.chain") as recording_span:
        recording_span.set_attribute("gen_ai.system", "langchain")
        recording_span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": _SECRET_INPUT})
        recording_span.add_event("gen_ai.content.completion", {"gen_ai.completion": _SECRET_OUTPUT})

    tool_span, chain_span = exporter.get_finished_spans()

    assert [e.name for e in tool_span.events] == ["exception"]
    tool_serialized = _all_serialized_values(tool_span)
    assert _SECRET_TOOL_ARG not in tool_serialized
    assert _SECRET_TOOL_RESULT not in tool_serialized
    assert _SECRET_INPUT not in tool_serialized
    assert _SECRET_OUTPUT not in tool_serialized
    tool_attrs = _attrs(tool_span)
    assert tool_attrs.pop("gen_ai.operation.name") == "execute_tool"
    assert tool_attrs.pop("gen_ai.tool.name") == "fetch_account"
    assert tool_attrs.pop("gen_ai.tool.description") == "Fetch account"
    assert (
        tool_attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.TOOL.value
    )
    assert tool_attrs.pop(SpanAttributes.TOOL_NAME) == "fetch_account"
    assert tool_attrs.pop(SpanAttributes.TOOL_DESCRIPTION) == "Fetch account"
    assert tool_attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert tool_attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not tool_attrs

    assert chain_span.events == ()
    chain_serialized = _all_serialized_values(chain_span)
    assert _SECRET_INPUT not in chain_serialized
    assert _SECRET_OUTPUT not in chain_serialized
    chain_attrs = _attrs(chain_span)
    assert chain_attrs.pop("gen_ai.system") == "langchain"
    assert (
        chain_attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.CHAIN.value
    )
    assert chain_attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert chain_attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not chain_attrs


def test_using_trace_config_survives_scope_exit_and_combines_with_base_config() -> None:
    """using_trace_config() captured at on_start survives scope exit and unions with
    the processor's constructor TraceConfig."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True))
    tracer = provider.get_tracer("openlit.otel.tracing")

    with using_trace_config(hide_outputs=True):
        streamed_span = tracer.start_span("openai.chat.streamed")
        streamed_span.set_attribute("gen_ai.provider.name", "openai")
        streamed_span.set_attribute("gen_ai.request.model", "gpt-4o-mini")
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

    _emit_modern_llm_span(provider)

    both_hidden, inputs_only = exporter.get_finished_spans()
    assert _SECRET_INPUT not in _all_serialized_values(both_hidden)
    assert _SECRET_OUTPUT not in _all_serialized_values(both_hidden)
    assert _attrs(both_hidden)[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert _attrs(both_hidden)[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE

    assert _SECRET_INPUT not in _all_serialized_values(inputs_only)
    assert _attrs(inputs_only)[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert _attrs(inputs_only)["llm.output_messages.0.message.content"] == _SECRET_OUTPUT


def test_hidden_events_stripped_selectively_per_flag() -> None:
    """Events are stripped strictly according to hide_inputs, hide_outputs, and
    hide_llm_tools while preserving exception events."""

    def _run_events(config: TraceConfig) -> list[str]:
        provider, _, exporter = _make_provider(config=config)
        tracer = provider.get_tracer("openlit.otel.tracing")
        with tracer.start_as_current_span("openai.chat") as recording_span:
            recording_span.set_attribute("gen_ai.provider.name", "openai")
            recording_span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": _SECRET_INPUT})
            recording_span.add_event(
                "gen_ai.content.completion", {"gen_ai.completion": _SECRET_OUTPUT}
            )
            recording_span.add_event(
                "gen_ai.client.inference.operation.details",
                {"gen_ai.tool.definitions": '[{"name":"lookup_iban"}]'},
            )
            recording_span.record_exception(RuntimeError("upstream failure"))
        (span,) = exporter.get_finished_spans()
        return [
            f"{e.name}:{','.join(sorted((e.attributes or {}).keys()))}"
            if e.name != "exception"
            else "exception"
            for e in span.events
        ]

    assert _run_events(TraceConfig(hide_inputs=True)) == [
        "gen_ai.content.completion:gen_ai.completion",
        "exception",
    ]
    assert _run_events(TraceConfig(hide_outputs=True)) == [
        "gen_ai.content.prompt:gen_ai.prompt",
        "gen_ai.client.inference.operation.details:gen_ai.tool.definitions",
        "exception",
    ]
    assert _run_events(TraceConfig(hide_llm_tools=True)) == [
        "gen_ai.content.prompt:gen_ai.prompt",
        "gen_ai.content.completion:gen_ai.completion",
        "exception",
    ]
    assert _run_events(TraceConfig(hide_inputs=True, hide_outputs=True)) == ["exception"]


def test_span_configs_cleaned_up_on_end_gc_and_shutdown() -> None:
    """Spans started under using_trace_config must not leak entries in _span_configs."""
    provider, processor, _ = _make_provider()
    tracer = provider.get_tracer("openlit.otel.tracing")

    with using_trace_config(hide_inputs=True):
        with tracer.start_as_current_span("openai.chat"):
            assert len(processor._span_configs) == 1
    assert not processor._span_configs

    def _leak_span() -> None:
        with using_trace_config(hide_inputs=True):
            tracer.start_span("leaked.chat")

    _leak_span()
    gc.collect()
    assert not processor._span_configs

    with using_trace_config(hide_outputs=True):
        live_span = tracer.start_span("live.chat")
    assert len(processor._span_configs) == 1
    processor.shutdown()
    assert not processor._span_configs
    live_span.end()


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(TraceConfig(hide_outputs=True), id="hide_outputs"),
        pytest.param(TraceConfig(hide_output_messages=True), id="hide_output_messages"),
        pytest.param(TraceConfig(hide_output_text=True), id="hide_output_text"),
    ],
)
def test_tool_call_arguments_stripped_under_output_hiding_flags(config: TraceConfig) -> None:
    """OpenLIT 1.45.1+ Anthropic and 1.44 LangChain/LangGraph emit tool-call arguments
    as model output on gen_ai.tool.call.arguments and gen_ai.tool_call.{j}.arguments."""
    provider, _, exporter = _make_provider(config=config)
    tracer = provider.get_tracer("openlit.otel.tracing")

    with tracer.start_as_current_span("anthropic.messages") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "chat")
        recording_span.set_attribute("gen_ai.provider.name", "anthropic")
        recording_span.set_attribute("gen_ai.request.model", "claude-sonnet-4-5")
        recording_span.set_attribute("gen_ai.tool.name", "lookup_balance")
        recording_span.set_attribute(
            "gen_ai.tool.call.arguments", json.dumps({"token": _SECRET_TOOL_ARG})
        )
        recording_span.set_attribute("gen_ai.tool_call.0.id", "call_0")
        recording_span.set_attribute("gen_ai.tool_call.0.name", "lookup_balance")
        recording_span.set_attribute(
            "gen_ai.tool_call.0.arguments", json.dumps({"token": _SECRET_TOOL_ARG})
        )
        recording_span.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.tool.call.arguments": json.dumps({"token": _SECRET_TOOL_ARG})},
        )

    (span,) = exporter.get_finished_spans()
    assert _SECRET_TOOL_ARG not in _all_serialized_values(span)
    assert span.events == ()
    attrs = _attrs(span)
    assert "gen_ai.tool.call.arguments" not in attrs
    assert "gen_ai.tool_call.0.arguments" not in attrs
    assert attrs["gen_ai.tool_call.0.id"] == "call_0"
    assert attrs["gen_ai.tool_call.0.name"] == "lookup_balance"


def test_langchain_chain_and_retrieval_raw_keys_stripped() -> None:
    """LangChain-shaped CHAIN spans strip gen_ai.workflow.input, gen_ai.workflow.output,
    gen_ai.retrieval.query.text, and gen_ai.retrieval.documents according to hide flags."""

    def _emit_langchain_span(config: TraceConfig) -> ReadableSpan:
        provider, _, exporter = _make_provider(config=config)
        tracer = provider.get_tracer("openlit.otel.tracing")
        with tracer.start_as_current_span("langchain.chain") as recording_span:
            recording_span.set_attribute("gen_ai.provider.name", "langchain")
            recording_span.set_attribute("gen_ai.operation.name", "invoke_workflow")
            recording_span.set_attribute("gen_ai.workflow.input", _SECRET_INPUT)
            recording_span.set_attribute("gen_ai.workflow.output", _SECRET_OUTPUT)
            recording_span.set_attribute("gen_ai.retrieval.query.text", _SECRET_INPUT)
            recording_span.set_attribute("gen_ai.retrieval.documents", _SECRET_TOOL_RESULT)
        (span,) = exporter.get_finished_spans()
        return span

    both_hidden = _emit_langchain_span(TraceConfig(hide_inputs=True, hide_outputs=True))
    both_serialized = _all_serialized_values(both_hidden)
    assert _SECRET_INPUT not in both_serialized
    assert _SECRET_OUTPUT not in both_serialized
    assert _SECRET_TOOL_RESULT not in both_serialized
    attrs = _attrs(both_hidden)
    assert attrs.pop("gen_ai.provider.name") == "langchain"
    assert attrs.pop("gen_ai.operation.name") == "invoke_workflow"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.CHAIN.value
    )
    assert not attrs

    docs_hidden = _emit_langchain_span(TraceConfig(hide_retrieval_documents=True))
    docs_attrs = _attrs(docs_hidden)
    assert "gen_ai.retrieval.documents" not in docs_attrs
    assert docs_attrs["gen_ai.workflow.input"] == _SECRET_INPUT
    assert docs_attrs["gen_ai.workflow.output"] == _SECRET_OUTPUT


def test_prefixed_prompt_completion_and_response_image_keys_stripped() -> None:
    """Prefixed LangGraph gen_ai.prompt.N.* / gen_ai.completion.N.* and image-generation
    gen_ai.response.image / gen_ai.response.image.N keys are stripped while non-content
    metadata such as gen_ai.response.image_size is preserved."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True, hide_outputs=True))
    tracer = provider.get_tracer("openlit.otel.tracing")

    with tracer.start_as_current_span("openai.images") as recording_span:
        recording_span.set_attribute("gen_ai.provider.name", "openai")
        recording_span.set_attribute("gen_ai.request.model", "gpt-image-1")
        recording_span.set_attribute("gen_ai.prompt.0.role", "user")
        recording_span.set_attribute("gen_ai.prompt.0.content", _SECRET_INPUT)
        recording_span.set_attribute("gen_ai.completion.0.content", _SECRET_OUTPUT)
        recording_span.set_attribute("gen_ai.response.image", f"https://img/{_SECRET_OUTPUT}")
        recording_span.set_attribute("gen_ai.response.image.0", f"https://img/0/{_SECRET_OUTPUT}")
        recording_span.set_attribute("gen_ai.response.image_size", "1024x1024")
        recording_span.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.prompt.0.content": _SECRET_INPUT},
        )
        recording_span.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.completion.0.content": _SECRET_OUTPUT},
        )

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert span.events == ()
    attrs = _attrs(span)
    for hidden_key in (
        "gen_ai.prompt.0.role",
        "gen_ai.prompt.0.content",
        "gen_ai.completion.0.content",
        "gen_ai.response.image",
        "gen_ai.response.image.0",
    ):
        assert hidden_key not in attrs
    assert attrs["gen_ai.response.image_size"] == "1024x1024"
