"""Tests that sensitive content in Pipecat spans is withheld per TraceConfig and by default."""

import json
import time
from typing import Any, Dict, List, Optional

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.frames.frames import (
    FunctionCallResultFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.pipecat._observer import OpenInferenceObserver
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes

SUBSCRIPTION_KEY = "sub-key-7f3a9c1e-not-a-real-secret"
USER_SECRET = "card number 4111-1111-1111-1111"
SYSTEM_SECRET = "internal code ZX-PROMPT-8841"
TOOL_ARGUMENT_SECRET = "acct-998877-argument"
TOOL_RESULT_SECRET = "Jane Q. Holder-result"


def _frame_pushed(source: Any, destination: Any, frame: Any) -> FramePushed:
    return FramePushed(
        source=source,
        destination=destination,
        frame=frame,
        direction=FrameDirection.DOWNSTREAM,
        timestamp=time.time(),
    )


def _make_observer(
    config: TraceConfig,
) -> "tuple[OpenInferenceObserver, InMemorySpanExporter]":
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = OITracer(trace_api.get_tracer(__name__, "1.0.0", provider), config=config)
    return OpenInferenceObserver(tracer=tracer, config=config), exporter


def _make_llm_service(extra: Optional[Dict[str, Any]] = None) -> OpenAILLMService:
    return OpenAILLMService(
        api_key="sk-test",
        settings=OpenAILLMService.Settings(
            model="gpt-4o-mini",
            system_instruction=SYSTEM_SECRET,
            extra=extra or {},
        ),
    )


async def _run_llm_turn(observer: OpenInferenceObserver, llm: OpenAILLMService) -> None:
    context = LLMContext(messages=[{"role": "user", "content": USER_SECRET}])
    await observer.on_push_frame(_frame_pushed(None, llm, LLMContextFrame(context=context)))
    await observer.on_push_frame(_frame_pushed(llm, None, LLMTextFrame(text="Reply text.")))
    await observer.on_push_frame(_frame_pushed(llm, None, LLMFullResponseEndFrame()))


def _llm_spans(exporter: InMemorySpanExporter) -> List[ReadableSpan]:
    return [
        s
        for s in exporter.get_finished_spans()
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    ]


def _all_attribute_text(spans: List[ReadableSpan]) -> str:
    """Every attribute key and value of every span, flattened for substring checks."""
    return "\n".join(f"{k}={v}" for s in spans for k, v in (s.attributes or {}).items())


@pytest.mark.asyncio
async def test_llm_span_does_not_export_credentials_from_settings_extra() -> None:
    """Credentials passed via Settings.extra must not appear in default-config spans."""
    observer, exporter = _make_observer(TraceConfig())
    llm = _make_llm_service(
        extra={"extra_headers": {"Ocp-Apim-Subscription-Key": SUBSCRIPTION_KEY}}
    )

    await _run_llm_turn(observer, llm)

    spans = _llm_spans(exporter)
    assert len(spans) == 1
    assert SUBSCRIPTION_KEY not in _all_attribute_text(spans)
    # Scalar settings, including the system instruction, are still recorded by default
    metadata = json.loads(str((spans[0].attributes or {})[SpanAttributes.METADATA]))
    assert metadata["model"] == "gpt-4o-mini"
    assert metadata["system_instruction"] == SYSTEM_SECRET
    assert "extra" not in metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(TraceConfig(hide_inputs=True, hide_outputs=True), id="hide_inputs_outputs"),
        pytest.param(TraceConfig(hide_input_messages=True), id="hide_input_messages"),
        pytest.param(TraceConfig(hide_input_text=True), id="hide_input_text"),
    ],
)
async def test_llm_span_hides_user_message_content(config: TraceConfig) -> None:
    """The user message must not be exported in any attribute when input messages are hidden."""
    observer, exporter = _make_observer(config)

    await _run_llm_turn(observer, _make_llm_service())

    spans = _llm_spans(exporter)
    assert len(spans) == 1
    assert USER_SECRET not in _all_attribute_text(spans)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(TraceConfig(hide_inputs=True, hide_outputs=True), id="hide_inputs_outputs"),
        pytest.param(TraceConfig(hide_input_messages=True), id="hide_input_messages"),
        pytest.param(TraceConfig(hide_input_text=True), id="hide_input_text"),
    ],
)
async def test_llm_span_hides_system_instruction_when_inputs_hidden(config: TraceConfig) -> None:
    """The system_instruction setting must not be exported in metadata when inputs are hidden."""
    observer, exporter = _make_observer(config)

    await _run_llm_turn(observer, _make_llm_service())

    spans = _llm_spans(exporter)
    assert len(spans) == 1
    assert SYSTEM_SECRET not in _all_attribute_text(spans)
    metadata = json.loads(str((spans[0].attributes or {})[SpanAttributes.METADATA]))
    assert metadata["model"] == "gpt-4o-mini"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(TraceConfig(hide_inputs=True, hide_outputs=True), id="hide_inputs_outputs"),
        pytest.param(
            TraceConfig(hide_inputs=True, hide_outputs=True, enable_genai_semconv=True),
            id="hide_inputs_outputs_genai",
        ),
    ],
)
async def test_tool_span_hides_arguments_and_result(config: TraceConfig) -> None:
    """Tool arguments and result must not be exported when inputs and outputs are hidden."""
    observer, exporter = _make_observer(config)
    llm = _make_llm_service()

    await observer.on_push_frame(_frame_pushed(None, None, VADUserStartedSpeakingFrame()))
    await observer.on_push_frame(
        _frame_pushed(
            llm,
            None,
            FunctionCallResultFrame(
                tool_call_id="call_1",
                function_name="lookup_account",
                arguments={"account": TOOL_ARGUMENT_SECRET},
                result={"holder": TOOL_RESULT_SECRET},
            ),
        )
    )
    await observer._end_turn(
        _frame_pushed(None, None, VADUserStartedSpeakingFrame()), was_interrupted=False
    )

    tool_spans = [s for s in exporter.get_finished_spans() if "pipecat.tool" in s.name]
    assert len(tool_spans) == 1
    text = _all_attribute_text(tool_spans)
    assert TOOL_ARGUMENT_SECRET not in text
    assert TOOL_RESULT_SECRET not in text
