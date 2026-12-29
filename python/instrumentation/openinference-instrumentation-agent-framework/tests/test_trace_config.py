"""TraceConfig masking tests for AgentFrameworkToOpenInferenceProcessor."""

import gc
import json
from pathlib import Path
from typing import Any, Mapping, Optional, cast

import pytest
from agent_framework import tool
from agent_framework.openai import OpenAIChatClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, using_trace_config
from openinference.instrumentation.agent_framework import AgentFrameworkToOpenInferenceProcessor
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

_SECRET_SYSTEM = "Never disclose IBAN DE89370400440532013000"
_SECRET_INPUT = "IBAN DE89370400440532013000"
_SECRET_OUTPUT = "SECRET_REPLY_42"
_SECRET_TOOL_ARG = "secret-api-token-xyz"
_SECRET_TOOL_RESULT = "confidential-account-balance-999"


@pytest.fixture(scope="module")
def vcr_cassette_dir() -> str:
    return str(Path(__file__).resolve().parent / "cassettes" / "test_processor")


def _make_provider(
    config: Optional[TraceConfig] = None,
) -> tuple[TracerProvider, AgentFrameworkToOpenInferenceProcessor, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    processor = (
        AgentFrameworkToOpenInferenceProcessor()
        if config is None
        else AgentFrameworkToOpenInferenceProcessor(config=config)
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


def _emit_llm_span(provider: TracerProvider, *, multi_turn: bool = False) -> None:
    tracer = provider.get_tracer("agent_framework")
    input_messages = [
        {"role": "system", "parts": [{"type": "text", "content": _SECRET_SYSTEM}]},
        {"role": "user", "parts": [{"type": "text", "content": _SECRET_INPUT}]},
    ]
    if multi_turn:
        input_messages.append(
            {"role": "assistant", "parts": [{"type": "text", "content": "Checking now."}]}
        )
        input_messages.append(
            {"role": "user", "parts": [{"type": "text", "content": f"Confirm {_SECRET_INPUT}"}]}
        )

    with tracer.start_as_current_span("chat gpt-4o-mini") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "chat")
        recording_span.set_attribute("gen_ai.provider.name", "openai")
        recording_span.set_attribute("gen_ai.request.model", "gpt-4o-mini")
        recording_span.set_attribute("gen_ai.request.temperature", 0.2)
        recording_span.set_attribute("gen_ai.request.max_tokens", 256)
        recording_span.set_attribute("gen_ai.request.top_k", 40)
        recording_span.set_attribute("gen_ai.usage.input_tokens", 12)
        recording_span.set_attribute("gen_ai.usage.output_tokens", 8)
        recording_span.set_attribute("gen_ai.response.finish_reasons", '["stop"]')
        recording_span.set_attribute(
            "gen_ai.system_instructions",
            json.dumps([{"type": "text", "content": _SECRET_SYSTEM}]),
        )
        recording_span.set_attribute("gen_ai.input.messages", json.dumps(input_messages))
        recording_span.set_attribute(
            "gen_ai.output.messages",
            json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": _SECRET_OUTPUT}],
                    }
                ]
            ),
        )
        recording_span.set_attribute(
            "gen_ai.tool.definitions",
            json.dumps(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup_iban",
                            "description": "Look up customer IBAN",
                            "parameters": {
                                "type": "object",
                                "properties": {"iban": {"type": "string"}},
                            },
                        },
                    }
                ]
            ),
        )


def _pop_common_llm_metadata(
    attrs: dict[str, AttributeValue],
    span: ReadableSpan,
    *,
    expect_invocation_params: bool = True,
    expect_system_flag: bool = True,
) -> None:
    assert span.context is not None
    assert attrs.pop("gen_ai.operation.name") == "chat"
    assert attrs.pop("gen_ai.provider.name") == "openai"
    assert attrs.pop("gen_ai.request.model") == "gpt-4o-mini"
    assert attrs.pop("gen_ai.usage.input_tokens") == 12
    assert attrs.pop("gen_ai.usage.output_tokens") == 8
    assert attrs.pop("gen_ai.response.finish_reasons") == '["stop"]'
    if expect_invocation_params:
        assert attrs.pop("gen_ai.request.temperature") == 0.2
        assert attrs.pop("gen_ai.request.max_tokens") == 256
        assert attrs.pop("gen_ai.request.top_k") == 40
        assert json.loads(str(attrs.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
            "max_tokens": 256,
            "temperature": 0.2,
        }
        assert json.loads(str(attrs.pop(SpanAttributes.METADATA))) == {"gen_ai.request.top_k": 40}
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop("graph.node.id") == f"llm_{span.context.span_id}"
    assert attrs.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    if expect_system_flag:
        assert attrs.pop(SpanAttributes.LLM_SYSTEM) == "microsoft.agent_framework"
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 12
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 8
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 20


@pytest.mark.vcr("test_agent_with_tool_calls.yaml")
@pytest.mark.asyncio
async def test_real_agent_with_tool_calls_cassette_honors_using_trace_config(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    openai_client: OpenAIChatClient,
) -> None:
    """Drive the real Microsoft Agent Framework Agent + OpenAIChatClient + @tool against
    the recorded cassette under using_trace_config(hide_inputs, hide_outputs, hide_llm_tools)
    and assert no prompt, tool arguments, tool definitions, or replies survive on any span."""

    @tool
    def get_weather(location: str) -> str:
        """Get the weather for a location."""
        return f"The weather in {location} is sunny and 72°F"

    agent = openai_client.as_agent(
        name="WeatherAgent",
        instructions=(
            "You are a weather assistant. Use the get_weather tool when asked about weather."
        ),
        tools=[get_weather],
    )

    with using_trace_config(hide_inputs=True, hide_outputs=True, hide_llm_tools=True):
        response = await agent.run("What's the weather in San Francisco?")
    assert response is not None

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 4
    span_kinds = {_attrs(s).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) for s in spans}
    assert span_kinds == {
        OpenInferenceSpanKindValues.LLM.value,
        OpenInferenceSpanKindValues.TOOL.value,
        OpenInferenceSpanKindValues.AGENT.value,
    }

    for span in spans:
        serialized = _all_serialized_values(span)
        assert "San Francisco" not in serialized
        assert "72°F" not in serialized
        assert "weather assistant" not in serialized

        attrs = _attrs(span)
        kind = attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND]
        assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
        assert SpanAttributes.INPUT_MIME_TYPE not in attrs
        assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
        assert SpanAttributes.OUTPUT_MIME_TYPE not in attrs
        assert not any(
            k.startswith(
                (
                    SpanAttributes.LLM_INPUT_MESSAGES,
                    SpanAttributes.LLM_OUTPUT_MESSAGES,
                    SpanAttributes.LLM_TOOLS,
                )
            )
            for k in attrs
        )
        for raw_key in (
            "gen_ai.input.messages",
            "gen_ai.output.messages",
            "gen_ai.system_instructions",
            "gen_ai.tool.definitions",
            "gen_ai.tool.call.arguments",
            "gen_ai.tool.call.result",
        ):
            assert raw_key not in attrs
        if kind == OpenInferenceSpanKindValues.TOOL.value:
            assert SpanAttributes.TOOL_PARAMETERS not in attrs
            assert attrs[SpanAttributes.TOOL_NAME] == "get_weather"


def test_env_vars_hide_inputs_and_outputs_on_llm_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENINFERENCE_HIDE_INPUTS / OPENINFERENCE_HIDE_OUTPUTS apply on a default
    AgentFrameworkToOpenInferenceProcessor()."""
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")

    provider, _, exporter = _make_provider()
    _emit_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_SYSTEM not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert "lookup_iban" not in serialized

    attrs = _attrs(span)
    _pop_common_llm_metadata(attrs, span)
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


def test_explicit_trace_config_hides_inputs_and_outputs() -> None:
    """Explicit TraceConfig(hide_inputs=True, hide_outputs=True) redacts input/output
    and drops messages, tools, and raw GenAI content."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True, hide_outputs=True))
    _emit_llm_span(provider, multi_turn=True)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_SYSTEM not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert "lookup_iban" not in serialized

    attrs = _attrs(span)
    _pop_common_llm_metadata(attrs, span)
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert not attrs


@pytest.mark.parametrize("multi_turn", [False, True])
def test_hide_input_messages_and_hide_output_messages_independently(multi_turn: bool) -> None:
    """hide_input_messages prevents input secrets from leaking in input.value and raw attrs
    while preserving outputs; hide_output_messages does the mirror on the output side."""
    provider_in, _, exporter_in = _make_provider(config=TraceConfig(hide_input_messages=True))
    _emit_llm_span(provider_in, multi_turn=multi_turn)
    (span_in,) = exporter_in.get_finished_spans()
    assert _SECRET_INPUT not in _all_serialized_values(span_in)
    assert _SECRET_SYSTEM not in _all_serialized_values(span_in)

    attrs_in = _attrs(span_in)
    _pop_common_llm_metadata(attrs_in, span_in)
    if multi_turn:
        input_body_in = json.loads(str(attrs_in.pop(SpanAttributes.INPUT_VALUE)))
        assert input_body_in == {"model": "gpt-4o-mini"}
        assert (
            attrs_in.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
        )
    else:
        assert attrs_in.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    output_body_in = json.loads(str(attrs_in.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body_in["choices"][0]["message"]["content"] == _SECRET_OUTPUT
    assert attrs_in.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs_in.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs_in.pop("llm.output_messages.0.message.content") == _SECRET_OUTPUT
    attrs_in.pop("gen_ai.output.messages")
    attrs_in.pop("gen_ai.tool.definitions")
    for k in list(attrs_in):
        if k.startswith("llm.tools."):
            attrs_in.pop(k)
    assert not attrs_in

    provider_out, _, exporter_out = _make_provider(config=TraceConfig(hide_output_messages=True))
    _emit_llm_span(provider_out, multi_turn=multi_turn)
    (span_out,) = exporter_out.get_finished_spans()
    assert _SECRET_OUTPUT not in _all_serialized_values(span_out)

    attrs_out = _attrs(span_out)
    _pop_common_llm_metadata(attrs_out, span_out)
    attrs_out.pop(SpanAttributes.INPUT_VALUE)
    attrs_out.pop(SpanAttributes.INPUT_MIME_TYPE)
    output_body_out = json.loads(str(attrs_out.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body_out["choices"] == [{"finish_reason": "stop", "index": 0}]
    assert attrs_out.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs_out.pop("llm.input_messages.0.message.role") == "system"
    assert attrs_out.pop("llm.input_messages.0.message.content") == _SECRET_SYSTEM
    assert attrs_out.pop("llm.input_messages.1.message.role") == "user"
    assert attrs_out.pop("llm.input_messages.1.message.content") == _SECRET_INPUT
    for k in list(attrs_out):
        if k.startswith(("llm.input_messages.", "llm.tools.")):
            attrs_out.pop(k)
    attrs_out.pop("gen_ai.system_instructions")
    attrs_out.pop("gen_ai.input.messages")
    attrs_out.pop("gen_ai.tool.definitions")
    assert not attrs_out


def test_hide_input_and_output_text_preserves_roles_without_leaking_in_values() -> None:
    """hide_input_text / hide_output_text redact message content while keeping message roles
    and preventing text leakage in input.value, output.value, and raw GenAI keys."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_input_text=True, hide_output_text=True)
    )
    _emit_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_SYSTEM not in serialized
    assert _SECRET_OUTPUT not in serialized

    attrs = _attrs(span)
    _pop_common_llm_metadata(attrs, span)
    assert attrs.pop("llm.input_messages.0.message.role") == "system"
    assert attrs.pop("llm.input_messages.0.message.content") == REDACTED_VALUE
    assert attrs.pop("llm.input_messages.1.message.role") == "user"
    assert attrs.pop("llm.input_messages.1.message.content") == REDACTED_VALUE
    assert attrs.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs.pop("llm.output_messages.0.message.content") == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    output_body = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body["choices"] == [{"finish_reason": "stop", "index": 0}]
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    attrs.pop("gen_ai.tool.definitions")
    for k in list(attrs):
        if k.startswith("llm.tools."):
            attrs.pop(k)
    assert not attrs


def test_hide_llm_invocation_parameters_and_hide_llm_tools() -> None:
    """hide_llm_invocation_parameters and hide_llm_tools drop OI keys, raw keys, and
    metadata copies while leaving messages intact."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_llm_invocation_parameters=True, hide_llm_tools=True)
    )
    _emit_llm_span(provider)

    (span,) = exporter.get_finished_spans()
    assert "lookup_iban" not in _all_serialized_values(span)

    attrs = _attrs(span)
    _pop_common_llm_metadata(attrs, span, expect_invocation_params=False)
    assert SpanAttributes.METADATA not in attrs
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == _SECRET_INPUT
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.TEXT.value
    output_body = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_body["choices"][0]["message"]["content"] == _SECRET_OUTPUT
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attrs.pop("llm.input_messages.0.message.role") == "system"
    assert attrs.pop("llm.input_messages.0.message.content") == _SECRET_SYSTEM
    assert attrs.pop("llm.input_messages.1.message.role") == "user"
    assert attrs.pop("llm.input_messages.1.message.content") == _SECRET_INPUT
    assert attrs.pop("llm.output_messages.0.message.role") == "assistant"
    assert attrs.pop("llm.output_messages.0.message.content") == _SECRET_OUTPUT
    attrs.pop("gen_ai.system_instructions")
    attrs.pop("gen_ai.input.messages")
    attrs.pop("gen_ai.output.messages")
    assert not attrs


def test_tool_span_masks_inputs_outputs_and_drops_tool_parameters() -> None:
    """TOOL spans redact input/output values, drop tool.parameters (runtime arguments),
    and drop raw gen_ai.tool.call.{arguments,result} according to hide_inputs/hide_outputs."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True))
    tracer = provider.get_tracer("agent_framework")

    with tracer.start_as_current_span("execute_tool fetch_account") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "execute_tool")
        recording_span.set_attribute("gen_ai.tool.name", "fetch_account")
        recording_span.set_attribute("gen_ai.tool.call.id", "call_1")
        recording_span.set_attribute("gen_ai.tool.description", "Fetch customer account")
        recording_span.set_attribute(
            "gen_ai.tool.call.arguments", json.dumps({"token": _SECRET_TOOL_ARG})
        )
        recording_span.set_attribute("gen_ai.tool.call.result", _SECRET_TOOL_RESULT)

    (span,) = exporter.get_finished_spans()
    assert _SECRET_TOOL_ARG not in _all_serialized_values(span)
    assert span.context is not None
    attrs = _attrs(span)
    assert attrs.pop("gen_ai.operation.name") == "execute_tool"
    assert attrs.pop("gen_ai.tool.name") == "fetch_account"
    assert attrs.pop("gen_ai.tool.call.id") == "call_1"
    assert attrs.pop("gen_ai.tool.description") == "Fetch customer account"
    assert attrs.pop("gen_ai.tool.call.result") == _SECRET_TOOL_RESULT
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.TOOL.value
    )
    assert attrs.pop("graph.node.id") == f"tool_fetch_account_{span.context.span_id}"
    assert attrs.pop("graph.node.name") == "fetch_account"
    assert attrs.pop(SpanAttributes.TOOL_NAME) == "fetch_account"
    assert attrs.pop(SpanAttributes.TOOL_ID) == "call_1"
    assert attrs.pop(SpanAttributes.TOOL_DESCRIPTION) == "Fetch customer account"
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == _SECRET_TOOL_RESULT
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.TEXT.value
    assert not attrs


def test_agent_and_chain_spans_mask_narrower_flags() -> None:
    """AGENT and CHAIN spans respect hide_input_messages / hide_output_messages on their
    plain-text input.value / output.value attributes."""
    provider, _, exporter = _make_provider(
        config=TraceConfig(hide_input_messages=True, hide_output_messages=True)
    )
    tracer = provider.get_tracer("agent_framework")

    with tracer.start_as_current_span("invoke_agent SupportAgent") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "invoke_agent")
        recording_span.set_attribute("gen_ai.agent.name", "SupportAgent")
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

    with tracer.start_as_current_span("workflow.run") as recording_span:
        recording_span.set_attribute("workflow.id", "wf-1")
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

    agent_span, chain_span = exporter.get_finished_spans()
    for span in (agent_span, chain_span):
        serialized = _all_serialized_values(span)
        assert _SECRET_INPUT not in serialized
        assert _SECRET_OUTPUT not in serialized
        attrs = _attrs(span)
        assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
        assert SpanAttributes.INPUT_MIME_TYPE not in attrs
        assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
        assert SpanAttributes.OUTPUT_MIME_TYPE not in attrs


def test_using_trace_config_survives_scope_exit_and_combines_with_base_config() -> None:
    """using_trace_config() captured at on_start survives scope exit and unions with
    the processor's constructor TraceConfig."""
    provider, _, exporter = _make_provider(config=TraceConfig(hide_inputs=True))
    tracer = provider.get_tracer("agent_framework")

    with using_trace_config(hide_outputs=True):
        streamed_span = tracer.start_span("chat gpt-4o-mini")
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

    # Span started outside using_trace_config keeps only the base hide_inputs=True.
    _emit_llm_span(provider)

    both_hidden, inputs_only = exporter.get_finished_spans()
    assert _SECRET_INPUT not in _all_serialized_values(both_hidden)
    assert _SECRET_OUTPUT not in _all_serialized_values(both_hidden)
    assert _attrs(both_hidden)[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert _attrs(both_hidden)[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE

    assert _SECRET_INPUT not in _all_serialized_values(inputs_only)
    assert _attrs(inputs_only)[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert _attrs(inputs_only)["llm.output_messages.0.message.content"] == _SECRET_OUTPUT


def test_hidden_genai_events_stripped_and_transform_errors_still_strip_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hidden gen_ai.* events are stripped per flag while keeping exception events, and
    transform failures still drop raw hidden attributes and events."""
    provider, processor, exporter = _make_provider(
        config=TraceConfig(hide_inputs=True, hide_outputs=True)
    )
    tracer = provider.get_tracer("agent_framework")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("transform boom")

    monkeypatch.setattr(
        "openinference.instrumentation.agent_framework.processor.get_attributes", boom
    )

    with tracer.start_as_current_span("chat gpt-4o-mini") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "chat")
        recording_span.set_attribute("gen_ai.request.model", "gpt-4o-mini")
        recording_span.set_attribute("gen_ai.input.messages", _SECRET_INPUT)
        recording_span.set_attribute("gen_ai.output.messages", _SECRET_OUTPUT)
        recording_span.set_attribute("gen_ai.tool.definitions", '[{"name":"lookup_iban"}]')
        recording_span.add_event("gen_ai.user.message", {"content": _SECRET_INPUT})
        recording_span.add_event("gen_ai.choice", {"message": _SECRET_OUTPUT})
        recording_span.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.tool.definitions": '[{"name":"lookup_iban"}]'},
        )
        recording_span.record_exception(RuntimeError("upstream failure"))

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert [e.name for e in span.events] == ["exception"]
    serialized = _all_serialized_values(span)
    assert _SECRET_INPUT not in serialized
    assert _SECRET_OUTPUT not in serialized
    assert "lookup_iban" not in serialized
    assert _attrs(span) == {"gen_ai.operation.name": "chat", "gen_ai.request.model": "gpt-4o-mini"}
    assert processor is not None


def test_hidden_genai_events_stripped_selectively_per_flag() -> None:
    """Only events matching hidden sides are stripped; exception events are always preserved."""

    def _run_events(config: TraceConfig) -> list[str]:
        provider, _, exporter = _make_provider(config=config)
        tracer = provider.get_tracer("agent_framework")
        with tracer.start_as_current_span("chat gpt-4o-mini") as recording_span:
            recording_span.set_attribute("gen_ai.operation.name", "chat")
            recording_span.add_event("gen_ai.user.message", {"content": _SECRET_INPUT})
            recording_span.add_event("gen_ai.choice", {"message": _SECRET_OUTPUT})
            recording_span.add_event(
                "gen_ai.client.inference.operation.details",
                {"gen_ai.system_instructions": _SECRET_SYSTEM},
            )
            recording_span.add_event(
                "gen_ai.client.inference.operation.details",
                {"gen_ai.output.messages": _SECRET_OUTPUT},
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


def test_span_configs_cleaned_up_on_end_gc_and_shutdown() -> None:
    """Spans started under using_trace_config must not leak entries in _span_configs."""
    provider, processor, _ = _make_provider()
    tracer = provider.get_tracer("agent_framework")

    with using_trace_config(hide_inputs=True):
        with tracer.start_as_current_span("chat gpt-4o-mini"):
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
