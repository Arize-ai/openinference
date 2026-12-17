"""Secrets that reach exported spans despite TraceConfig or through the final Event.

Reproduces the three findings of https://github.com/Arize-ai/openinference/issues/4753
with a real ADK Runner and a stub BaseLlm (no network).
"""

import base64
from secrets import token_hex
from typing import Any, AsyncGenerator, List, Mapping, Optional

import pytest
from google.adk.agents import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.google_adk import GoogleADKInstrumentor
from openinference.semconv.trace import SpanAttributes

_PROMPT = "SECRET-PROMPT-7f3a"
_SYSTEM_INSTRUCTION = "SECRET-SYSTEM-INSTRUCTION-7f3a"
_REPLY = "SECRET-REPLY-7f3a"
_TOOL_ARG = "SECRET-TOOL-ARG-7f3a"
_TOOL_DESCRIPTION = "SECRET-TOOL-DESCRIPTION-7f3a"
_TOOL_RESULT = "SECRET-TOOL-RESULT-7f3a"
_OAUTH_TOKEN = "SECRET-OAUTH-ACCESS-TOKEN-7f3a"

_TOOL_IMAGE = b"\x89PNG\r\n\x1a\n-image-returned-by-the-tool-" * 8
_USER_IMAGE = b"\x89PNG\r\n\x1a\n-image-sent-by-the-user-" * 8
_TOOL_IMAGE_B64 = base64.b64encode(_TOOL_IMAGE).decode()


def _encodings(data: bytes) -> List[str]:
    return [base64.b64encode(data).decode(), base64.urlsafe_b64encode(data).decode()]


class _ToolThenTextLlm(BaseLlm):
    """Calls the probe tool, then answers once the tool result is in the request."""

    model: str = "stub"

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        [tool_name] = llm_request.tools_dict
        last = llm_request.contents[-1]
        if any(part.function_response for part in last.parts or []):
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=_REPLY)]))
            return
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id="call_1", name=tool_name, args={"query": _TOOL_ARG}
                        )
                    )
                ],
            )
        )


def probe_returning_image(query: str) -> Mapping[str, Any]:
    """Probe tool. SECRET-TOOL-DESCRIPTION-7f3a"""
    # The shape an MCP image tool result takes once ADK has converted it to a dict.
    return {"content": [{"type": "image", "data": _TOOL_IMAGE_B64, "mimeType": "image/png"}]}


def probe_returning_image_data_uri(query: str) -> Mapping[str, Any]:
    """Probe tool. SECRET-TOOL-DESCRIPTION-7f3a"""
    return {"screenshot": f"data:image/png;base64,{_TOOL_IMAGE_B64}"}


def probe_returning_text(query: str) -> Mapping[str, Any]:
    """Probe tool. SECRET-TOOL-DESCRIPTION-7f3a"""
    return {"result": _TOOL_RESULT}


def probe_storing_oauth_token(query: str, tool_context: ToolContext) -> Mapping[str, Any]:
    """Probe tool that, like ADK's OAuth flow, stores a credential in session state."""
    tool_context.state["probe_oauth_token"] = _OAUTH_TOKEN
    tool_context.actions.skip_summarization = True
    return {"status": "logged in"}


async def _run(
    tool: Any,
    config: Optional[TraceConfig],
    tracer_provider: trace_api.TracerProvider,
    message: Optional[types.Content] = None,
) -> None:
    GoogleADKInstrumentor().instrument(
        tracer_provider=tracer_provider, **({"config": config} if config else {})
    )
    try:
        agent = Agent(
            name=f"_{token_hex(4)}",
            model=_ToolThenTextLlm(),
            instruction=_SYSTEM_INSTRUCTION,
            tools=[tool],
        )
        app_name = f"app{token_hex(4)}"
        runner = InMemoryRunner(agent=agent, app_name=app_name)
        await runner.session_service.create_session(
            app_name=app_name, user_id="user", session_id="session"
        )
        async for _ in runner.run_async(
            user_id="user",
            session_id="session",
            new_message=message or types.Content(role="user", parts=[types.Part(text=_PROMPT)]),
        ):
            ...
    finally:
        GoogleADKInstrumentor().uninstrument()


def _spans(exporter: InMemorySpanExporter, name_prefix: str) -> List[ReadableSpan]:
    spans = [s for s in exporter.get_finished_spans() if s.name.startswith(name_prefix)]
    assert spans, f"no {name_prefix!r} span was exported"
    return sorted(spans, key=lambda s: s.start_time or 0)


def _attributes_containing(
    spans: List[ReadableSpan],
    needles: List[str],
    key_prefixes: Optional[tuple[str, ...]] = None,
) -> dict[str, str]:
    """Maps "span name: attribute key" to the value of every attribute holding a needle."""
    found: dict[str, str] = {}
    for span in spans:
        for key, value in (span.attributes or {}).items():
            if key_prefixes is not None and not key.startswith(key_prefixes):
                continue
            if any(needle in str(value) for needle in needles):
                found[f"{span.name}: {key}"] = str(value)[:120] + "..."
    return found


_INPUT_KEYS = (SpanAttributes.INPUT_VALUE, SpanAttributes.LLM_INPUT_MESSAGES)

# The content-bearing telemetry ADK can write itself: schema v1 (opt-in since google-adk
# 2.13) and schema v2 with span content capture turned on.
_ADK_TELEMETRY = {
    "v1": {"ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN": "1"},
    "v2_span_content": {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
}
_ADK_KEYS = ("gcp.vertex.agent.", "gen_ai.")


class TestHideInputImages:
    """ANT-2026-3X8EU2Q1"""

    @pytest.mark.parametrize("telemetry", [None, *_ADK_TELEMETRY])
    @pytest.mark.parametrize("tool", [probe_returning_image, probe_returning_image_data_uri])
    async def test_image_returned_by_a_tool_is_not_in_the_llm_span_input(
        self,
        tool: Any,
        telemetry: Optional[str],
        monkeypatch: pytest.MonkeyPatch,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        for name, value in _ADK_TELEMETRY.get(telemetry or "", {}).items():
            monkeypatch.setenv(name, value)
        await _run(tool, TraceConfig(hide_input_images=True), tracer_provider)

        # The second model call carries the tool result back to the model.
        llm_span = _spans(in_memory_span_exporter, "call_llm")[-1]
        input_keys = _INPUT_KEYS + (
            "gcp.vertex.agent.llm_request",
            "gen_ai.input.messages",
        )
        leaks = _attributes_containing([llm_span], [_TOOL_IMAGE_B64], key_prefixes=input_keys)
        assert not leaks, f"hide_input_images left the tool's image in: {sorted(leaks)}"

    async def test_image_sent_by_the_user_is_not_in_any_input_value(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        message = types.Content(
            role="user",
            parts=[
                types.Part(text=_PROMPT),
                types.Part(inline_data=types.Blob(data=_USER_IMAGE, mime_type="image/png")),
            ],
        )
        await _run(
            probe_returning_text, TraceConfig(hide_input_images=True), tracer_provider, message
        )

        spans = _spans(in_memory_span_exporter, "call_llm") + _spans(
            in_memory_span_exporter, "invocation"
        )
        # The inline_data image is already dropped from llm.input_messages.
        leaks = _attributes_containing(spans, _encodings(_USER_IMAGE), key_prefixes=_INPUT_KEYS)
        assert not leaks, f"hide_input_images left the user's image in: {sorted(leaks)}"


class TestAdkOwnTelemetry:
    """ANT-2026-RVCCIG2P"""

    @pytest.mark.parametrize("telemetry", list(_ADK_TELEMETRY))
    async def test_prompt_reply_and_tool_call_are_masked(
        self,
        telemetry: str,
        monkeypatch: pytest.MonkeyPatch,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        for name, value in _ADK_TELEMETRY[telemetry].items():
            monkeypatch.setenv(name, value)
        await _run(
            probe_returning_text,
            TraceConfig(hide_inputs=True, hide_outputs=True),
            tracer_provider,
        )

        spans = _spans(in_memory_span_exporter, "call_llm") + _spans(
            in_memory_span_exporter, "execute_tool"
        )
        # The values OpenInference itself records are masked.
        for span in spans:
            attributes = span.attributes or {}
            assert attributes.get(SpanAttributes.INPUT_VALUE) == "__REDACTED__"
            assert attributes.get(SpanAttributes.OUTPUT_VALUE) == "__REDACTED__"
        # Nor is ADK's own copy of the same content, or the tool arguments. The system
        # instruction in llm.invocation_parameters is governed by
        # hide_llm_invocation_parameters, so it is not scanned.
        leaks = _attributes_containing(
            spans,
            [_PROMPT, _SYSTEM_INSTRUCTION, _REPLY, _TOOL_ARG, _TOOL_RESULT],
            key_prefixes=(*_ADK_KEYS, SpanAttributes.TOOL_PARAMETERS),
        )
        assert not leaks, f"hide_inputs/hide_outputs left content in: {sorted(leaks)}"

    @pytest.mark.parametrize("telemetry", list(_ADK_TELEMETRY))
    @pytest.mark.parametrize(
        "config",
        [
            TraceConfig(hide_input_messages=True, hide_output_messages=True),
            TraceConfig(hide_input_text=True, hide_output_text=True),
        ],
        ids=["hide_messages", "hide_text"],
    )
    async def test_messages_are_masked(
        self,
        config: TraceConfig,
        telemetry: str,
        monkeypatch: pytest.MonkeyPatch,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        for name, value in _ADK_TELEMETRY[telemetry].items():
            monkeypatch.setenv(name, value)
        await _run(probe_returning_text, config, tracer_provider)

        spans = _spans(in_memory_span_exporter, "call_llm")
        leaks = _attributes_containing(
            spans, [_PROMPT, _SYSTEM_INSTRUCTION, _REPLY], key_prefixes=_ADK_KEYS
        )
        assert not leaks, f"ADK's copy of the messages was exported in: {sorted(leaks)}"

    async def test_trace_config_subclass_is_masked(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        class _TraceConfig(TraceConfig):
            pass

        monkeypatch.setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "1")
        await _run(
            probe_returning_text,
            _TraceConfig(hide_inputs=True, hide_outputs=True),
            tracer_provider,
        )

        spans = _spans(in_memory_span_exporter, "call_llm")
        leaks = _attributes_containing(spans, [_PROMPT, _REPLY], key_prefixes=_ADK_KEYS)
        assert not leaks, f"a TraceConfig subclass left ADK's own content in: {sorted(leaks)}"

    @pytest.mark.parametrize(
        "config",
        [TraceConfig(hide_inputs=True), TraceConfig(hide_llm_tools=True)],
        ids=["hide_inputs", "hide_llm_tools"],
    )
    async def test_default_schema_tool_definitions_are_masked(
        self,
        config: TraceConfig,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        await _run(probe_returning_text, config, tracer_provider)

        spans = _spans(in_memory_span_exporter, "call_llm")
        # OpenInference's own llm.tools.* attributes are already dropped.
        assert not [k for s in spans for k in (s.attributes or {}) if k.startswith("llm.tools")]
        leaks = _attributes_containing(
            spans, [_TOOL_DESCRIPTION], key_prefixes=("gen_ai.tool.definitions",)
        )
        assert not leaks, f"tool definitions were exported unmasked in: {sorted(leaks)}"


class TestFinalEventOutput:
    """ANT-2026-OU4LBLF9"""

    async def test_session_state_delta_is_not_in_output_value(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        # Default config. skip_summarization makes the tool-result event the final response.
        await _run(probe_storing_oauth_token, None, tracer_provider)

        spans = _spans(in_memory_span_exporter, "invocation") + _spans(
            in_memory_span_exporter, "agent_run"
        )
        assert len(spans) == 2
        leaks = _attributes_containing(spans, [_OAUTH_TOKEN])
        assert not leaks, (
            f"the credential written to session state was exported in: {sorted(leaks)}"
        )
