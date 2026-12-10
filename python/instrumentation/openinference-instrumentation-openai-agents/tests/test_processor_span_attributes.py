"""Tests for span attributes the OpenAI Agents SDK leaves off spans.

The SDK stamps ``llm.system`` on every span kind, omits ``agent.name`` from agent
spans, omits the tool schema from function spans, and leaves handoff spans without
input or output. The processor fills those gaps using values the SDK does supply.

Note what is deliberately *not* done here: input/output are not inferred onto agent,
task, or turn spans from their child LLM spans. Those span data types carry no
input/output fields, so any value would be a guess -- see
``test_ancestor_spans_do_not_infer_input_output``.
"""

from __future__ import annotations

import json
from typing import Any, Optional, cast

import pytest
from agents.tracing.span_data import (
    AgentSpanData,
    CustomSpanData,
    FunctionSpanData,
    GenerationSpanData,
    GuardrailSpanData,
    HandoffSpanData,
    ResponseSpanData,
    SpanData,
)
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionTool,
    Response,
    ResponseComputerToolCall,
    ResponseComputerToolCallOutputScreenshot,
    ResponseComputerToolCallOutputScreenshotParam,
    ResponseComputerToolCallParam,
    ResponseFileSearchToolCall,
    ResponseFileSearchToolCallParam,
    ResponseFunctionWebSearch,
    ResponseFunctionWebSearchParam,
    ResponseInputItemParam,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseReasoningItemParam,
)
from openai.types.responses.response_file_search_tool_call import Result as FileSearchResult
from openai.types.responses.response_function_web_search import ActionSearch
from openai.types.responses.response_input_item_param import ComputerCallOutput
from openai.types.responses.response_output_item import ImageGenerationCall
from openai.types.responses.response_reasoning_item import Summary
from openai.types.responses.tool import ImageGeneration
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import (
    OITracer,
    TraceConfig,
    safe_json_dumps,
    suppress_tracing,
    using_metadata,
    using_session,
    using_tags,
    using_user,
)
from openinference.instrumentation.config import REDACTED_VALUE
from openinference.instrumentation.openai_agents._processor import OpenInferenceTracingProcessor

_TRACE_ID = "trace_abc"
_STARTED_AT = "2020-01-01T00:00:00+00:00"
_ENDED_AT = "2020-01-01T00:00:01+00:00"

_TOOL_DESCRIPTION = "Get the current weather for a city."
_TOOL_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}


class _FakeTrace:
    def __init__(self, trace_id: str = _TRACE_ID, name: str = "Agent workflow") -> None:
        self.trace_id = trace_id
        self.name = name


class _FakeSpan:
    def __init__(
        self,
        span_id: str,
        parent_id: Optional[str],
        span_data: SpanData,
        trace_id: str = _TRACE_ID,
    ) -> None:
        self.span_id = span_id
        self.parent_id = parent_id
        self.span_data = span_data
        self.trace_id = trace_id
        self.started_at = _STARTED_AT
        self.ended_at = _ENDED_AT
        self.error: Optional[dict[str, Any]] = None


def _function_tool(name: str = "get_weather") -> FunctionTool:
    return FunctionTool(
        type="function",
        name=name,
        description=_TOOL_DESCRIPTION,
        parameters=dict(_TOOL_PARAMETERS),
        strict=True,
    )


def _text_response(text: str = "It is 21C and sunny in London.", **kwargs: Any) -> Response:
    return Response(
        id="resp-1",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseOutputMessage(
                id="m1",
                type="message",
                role="assistant",
                status="completed",
                content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
            )
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=kwargs.pop("tools", [_function_tool()]),
        **kwargs,
    )


def _make_processor(
    config: Optional[TraceConfig] = None,
    tool_span_kinds: Optional[dict[str, str]] = None,
) -> tuple[OpenInferenceTracingProcessor, InMemorySpanExporter]:
    """Build a processor over an OITracer, matching how the instrumentor wires it up so
    that TraceConfig masking is exercised the same way it is in production.
    """
    exporter = InMemorySpanExporter()
    provider = trace_sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = OITracer(provider.get_tracer(__name__), config=config or TraceConfig())
    return (
        OpenInferenceTracingProcessor(tracer, tool_span_kinds=tool_span_kinds),  # type: ignore[arg-type]
        exporter,
    )


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def _run(
    processor: OpenInferenceTracingProcessor,
    trace: _FakeTrace,
    spans: list[_FakeSpan],
) -> None:
    """Drive ``spans`` through the processor, ending children before their parents."""
    processor.on_trace_start(trace)  # type: ignore[arg-type]
    for span in spans:
        processor.on_span_start(span)  # type: ignore[arg-type]
    for span in reversed(spans):
        processor.on_span_end(span)  # type: ignore[arg-type]
    processor.on_trace_end(trace)  # type: ignore[arg-type]


def _kinds(spans: list[ReadableSpan]) -> dict[str, dict[str, Any]]:
    """Map span kind -> attributes. Assumes one span per kind in the trace."""
    return {str(_attrs(s).get("openinference.span.kind")): _attrs(s) for s in spans}


def _one_of_kind(spans: list[ReadableSpan], kind: str, name: str) -> dict[str, Any]:
    matching = [
        _attrs(s)
        for s in spans
        if _attrs(s).get("openinference.span.kind") == kind and s.name == name
    ]
    assert len(matching) == 1, f"expected exactly one {kind} span named {name!r}"
    return matching[0]


# --- llm.system is scoped to LLM spans ----------------------------------------------


def test_llm_system_set_on_llm_spans() -> None:
    processor, exporter = _make_processor()
    response_span = _FakeSpan("resp", None, ResponseSpanData(response=_text_response(), input=None))
    generation_span = _FakeSpan(
        "gen", None, GenerationSpanData(input=None, output=None, model="gpt-4o-mini")
    )
    _run(processor, _FakeTrace(), [response_span, generation_span])

    llm_spans = [s for s in exporter.get_finished_spans() if _attrs(s).get("llm.system")]
    assert len(llm_spans) == 2
    for span in llm_spans:
        assert _attrs(span)["openinference.span.kind"] == "LLM"
        assert _attrs(span)["llm.system"] == "openai"


@pytest.mark.parametrize(
    "span_data,expected_kind",
    [
        (AgentSpanData(name="WeatherAgent"), "AGENT"),
        (FunctionSpanData(name="get_weather", input=None, output=None), "TOOL"),
        (HandoffSpanData(from_agent="Triage", to_agent="WeatherAgent"), "TOOL"),
        (CustomSpanData(name="custom", data={}), "CHAIN"),
        (GuardrailSpanData(name="length_check"), "GUARDRAIL"),
    ],
)
def test_llm_system_absent_on_non_llm_spans(span_data: SpanData, expected_kind: str) -> None:
    processor, exporter = _make_processor()
    _run(processor, _FakeTrace(), [_FakeSpan("s1", None, span_data)])

    non_root = [s for s in exporter.get_finished_spans() if s.name != "Agent workflow"]
    assert len(non_root) == 1
    attrs = _attrs(non_root[0])
    assert attrs["openinference.span.kind"] == expected_kind
    assert "llm.system" not in attrs


def test_llm_system_absent_on_trace_root_span() -> None:
    processor, exporter = _make_processor()
    _run(processor, _FakeTrace(), [])

    root = next(s for s in exporter.get_finished_spans() if s.name == "Agent workflow")
    assert _attrs(root)["openinference.span.kind"] == "AGENT"
    assert "llm.system" not in _attrs(root)


# --- tools offered on Chat Completions generation spans --------------------------------

_GENERATION_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": _TOOL_DESCRIPTION,
        "parameters": _TOOL_PARAMETERS,
    },
}

requires_generation_tools = pytest.mark.skipif("'tools' not in GenerationSpanData.__slots__")


def _run_generation_with_tools(
    config: Optional[TraceConfig] = None,
) -> dict[str, Any]:
    """The SDK sets the tools while the generation span is open, after it has started."""
    processor, exporter = _make_processor(config)
    trace = _FakeTrace()
    span = _FakeSpan("gen", None, GenerationSpanData(model="gpt-4o-mini"))
    processor.on_trace_start(trace)  # type: ignore[arg-type]
    processor.on_span_start(span)  # type: ignore[arg-type]
    span.span_data.tools = [_GENERATION_TOOL]  # type: ignore[attr-defined, unused-ignore]
    processor.on_span_end(span)  # type: ignore[arg-type]
    processor.on_trace_end(trace)  # type: ignore[arg-type]
    return _one_of_kind(list(exporter.get_finished_spans()), "LLM", "generation")


@requires_generation_tools
def test_generation_span_records_offered_tools() -> None:
    attrs = _run_generation_with_tools()
    assert attrs["llm.tools.0.tool.json_schema"] == safe_json_dumps(_GENERATION_TOOL)
    assert not [k for k in attrs if k.startswith("llm.tools.1.")]


@requires_generation_tools
@pytest.mark.parametrize(
    "config",
    [TraceConfig(hide_llm_tools=True), TraceConfig(hide_inputs=True)],
    ids=["hide_llm_tools", "hide_inputs"],
)
def test_generation_span_tools_respect_trace_config_masking(config: TraceConfig) -> None:
    attrs = _run_generation_with_tools(config)
    assert not [k for k in attrs if k.startswith("llm.tools.")]


# --- generation spans under the OTel span attribute count limit ------------------------


def _run_long_generation(
    turns: int, tools: Optional[list[dict[str, Any]]] = None
) -> tuple[ReadableSpan, dict[str, Any]]:
    """Run a chat-completions generation span whose conversation has ``turns`` messages
    through a processor using the SDK's default span limits (128 attributes per span).
    """
    processor, exporter = _make_processor()
    trace = _FakeTrace()
    span = _FakeSpan(
        "gen",
        None,
        GenerationSpanData(
            input=[
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"message {i}"}
                for i in range(turns)
            ],
            output=[{"role": "assistant", "content": "ok"}],
            model="gpt-4o-mini",
            model_config={"temperature": 0.2},
            usage={"requests": 1, "input_tokens": 900, "output_tokens": 3, "total_tokens": 903},
        ),
    )
    processor.on_trace_start(trace)  # type: ignore[arg-type]
    processor.on_span_start(span)  # type: ignore[arg-type]
    if tools is not None:
        span.span_data.tools = tools  # type: ignore[attr-defined, unused-ignore]
    processor.on_span_end(span)  # type: ignore[arg-type]
    processor.on_trace_end(trace)  # type: ignore[arg-type]
    [llm_span] = [s for s in exporter.get_finished_spans() if s.name == "generation"]
    return llm_span, _attrs(llm_span)


@pytest.mark.parametrize("turns", [60, 80, 200])
def test_long_generation_span_keeps_fixed_size_attributes(turns: int) -> None:
    """A long conversation must evict its oldest input messages, not the model name,
    invocation parameters, output or token counts (#4315).
    """
    llm_span, attrs = _run_long_generation(turns)

    assert len(attrs) == SpanLimits().max_span_attributes, "the conversation should fill the span"
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.model_name"] == "gpt-4o-mini"
    assert attrs["llm.invocation_parameters"] == '{"temperature": 0.2}'
    assert attrs["output.value"] == '[{"role": "assistant", "content": "ok"}]'
    assert attrs["output.mime_type"] == "application/json"
    assert attrs["llm.output_messages.0.message.content"] == "ok"
    assert attrs["llm.token_count.prompt"] == 900
    assert attrs["llm.token_count.completion"] == 3
    assert attrs["llm.token_count.total"] == 903
    # input.value is one attribute however long the conversation, so it survives too.
    assert len(json.loads(attrs["input.value"])) == turns
    assert attrs["input.mime_type"] == "application/json"
    # What gets left out is the oldest input messages; the newest one survives.
    last = turns - 1
    assert attrs[f"llm.input_messages.{last}.message.content"] == f"message {last}"
    assert "llm.input_messages.0.message.content" not in attrs


@requires_generation_tools
def test_long_tool_list_does_not_evict_model_name() -> None:
    """The offered tools also grow with the request, so they must not push the model
    name or token counts out either.
    """
    tools = [
        {**_GENERATION_TOOL, "function": {**_GENERATION_TOOL["function"], "name": f"tool_{i}"}}
        for i in range(40)
    ]
    llm_span, attrs = _run_long_generation(50, tools=tools)

    assert len(attrs) == SpanLimits().max_span_attributes
    assert attrs["llm.model_name"] == "gpt-4o-mini"
    assert attrs["llm.token_count.total"] == 903
    assert attrs["output.value"] == '[{"role": "assistant", "content": "ok"}]'


def test_response_spans_round_trip_reasoning_output_to_follow_up_input() -> None:
    processor, exporter = _make_processor()
    reasoning_id = "reason-123"
    reasoning_text = "The trains meet six hours after the first departure."
    encrypted_content = "encrypted-reasoning"

    first_response = _text_response("The answer is 6 hours.")
    first_response.output.insert(
        0,
        ResponseReasoningItem(
            id=reasoning_id,
            type="reasoning",
            summary=[Summary(type="summary_text", text=reasoning_text)],
            encrypted_content=encrypted_content,
        ),
    )
    follow_up_input: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="When do the trains meet?"),
        ResponseReasoningItemParam(
            id=reasoning_id,
            type="reasoning",
            summary=[{"type": "summary_text", "text": reasoning_text}],
            encrypted_content=encrypted_content,
        ),
        EasyInputMessageParam(role="assistant", content="The answer is 6 hours."),
        EasyInputMessageParam(role="user", content="Restate the answer in minutes."),
    ]
    spans = [
        _FakeSpan(
            "first-response",
            None,
            ResponseSpanData(response=first_response, input=follow_up_input[:1]),
        ),
        _FakeSpan(
            "follow-up-response",
            None,
            ResponseSpanData(
                response=_text_response("The answer is 360 minutes."),
                input=follow_up_input,
            ),
        ),
    ]
    _run(processor, _FakeTrace(), spans)

    llm_spans = [
        _attrs(span)
        for span in exporter.get_finished_spans()
        if _attrs(span).get("openinference.span.kind") == "LLM"
    ]
    first_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.output_messages.0.message.contents.0.message_content.type") == "reasoning"
    )
    follow_up_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.input_messages.2.message.contents.0.message_content.type") == "reasoning"
    )

    for attribute in ("type", "text", "id", "encrypted_content"):
        output_key = f"llm.output_messages.0.message.contents.0.message_content.{attribute}"
        input_key = f"llm.input_messages.2.message.contents.0.message_content.{attribute}"
        assert follow_up_attrs[input_key] == first_attrs[output_key]

    assert follow_up_attrs["llm.input_messages.4.message.role"] == "user"
    assert (
        follow_up_attrs["llm.input_messages.4.message.content"] == "Restate the answer in minutes."
    )


def test_response_spans_round_trip_computer_call_output_to_follow_up_input() -> None:
    processor, exporter = _make_processor()
    call_id = "call-comp-999"
    item_id = "comp-item-111"

    first_response = Response(
        id="resp-1",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseComputerToolCall(
                id=item_id,
                call_id=call_id,
                type="computer_call",
                pending_safety_checks=[],
                status="completed",
            )
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    screenshot = ResponseComputerToolCallOutputScreenshotParam(
        type="computer_screenshot",
        file_id="file-shot-123",
        image_url="https://example.com/shot.png",
    )
    follow_up_input: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="Click the submit button."),
        ResponseComputerToolCallParam(
            id=item_id,
            call_id=call_id,
            type="computer_call",
            action={"type": "click", "x": 100, "y": 200, "button": "left"},
            pending_safety_checks=[],
            status="completed",
        ),
        ComputerCallOutput(
            type="computer_call_output",
            call_id=call_id,
            output=screenshot,
            id="out-comp-1",
            status="completed",
        ),
    ]
    spans = [
        _FakeSpan(
            "first-response",
            None,
            ResponseSpanData(response=first_response, input=follow_up_input[:1]),
        ),
        _FakeSpan(
            "follow-up-response",
            None,
            ResponseSpanData(
                response=_text_response("Clicked successfully."),
                input=follow_up_input,
            ),
        ),
    ]
    _run(processor, _FakeTrace(), spans)

    llm_spans = [
        _attrs(span)
        for span in exporter.get_finished_spans()
        if _attrs(span).get("openinference.span.kind") == "LLM"
    ]
    first_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.output_messages.0.message.tool_calls.0.tool_call.function.name")
        == "computer_call"
    )
    follow_up_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.input_messages.2.message.tool_calls.0.tool_call.function.name")
        == "computer_call"
    )

    # First turn LLM output asserts
    assert first_attrs["llm.output_messages.0.message.role"] == "assistant"
    assert first_attrs["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == call_id
    assert (
        first_attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"]
        == "computer_call"
    )

    # Continuation turn LLM input asserts - replayed computer_call
    assert follow_up_attrs["llm.input_messages.2.message.role"] == "assistant"
    assert follow_up_attrs["llm.input_messages.2.message.tool_calls.0.tool_call.id"] == call_id
    assert (
        follow_up_attrs["llm.input_messages.2.message.tool_calls.0.tool_call.function.name"]
        == "computer_call"
    )

    # Continuation turn LLM input asserts - tool output correlated via call_id
    assert follow_up_attrs["llm.input_messages.3.message.role"] == "tool"
    assert follow_up_attrs["llm.input_messages.3.message.tool_call_id"] == call_id
    assert json.loads(str(follow_up_attrs["llm.input_messages.3.message.content"])) == {
        "type": "computer_screenshot",
        "file_id": "file-shot-123",
    }
    assert (
        follow_up_attrs["llm.input_messages.3.message.contents.0.message_content.image.image.url"]
        == "https://example.com/shot.png"
    )

    # Cross-turn correlation check
    assert (
        follow_up_attrs["llm.input_messages.2.message.tool_calls.0.tool_call.id"]
        == first_attrs["llm.output_messages.0.message.tool_calls.0.tool_call.id"]
    )
    assert (
        follow_up_attrs["llm.input_messages.3.message.tool_call_id"]
        == first_attrs["llm.output_messages.0.message.tool_calls.0.tool_call.id"]
    )


def test_response_spans_round_trip_computer_call_output_pydantic_model() -> None:
    processor, exporter = _make_processor()
    call_id = "call-comp-pydantic-999"
    item_id = "comp-item-pydantic-111"

    first_response = Response(
        id="resp-pydantic",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseComputerToolCall(
                id=item_id,
                call_id=call_id,
                type="computer_call",
                pending_safety_checks=[],
                status="completed",
            )
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    screenshot = ResponseComputerToolCallOutputScreenshot(
        type="computer_screenshot",
        file_id="file-shot-pydantic",
        image_url="https://example.com/pydantic.png",
    )
    follow_up_input: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="Click the submit button."),
        ResponseComputerToolCallParam(
            id=item_id,
            call_id=call_id,
            type="computer_call",
            action={"type": "click", "x": 100, "y": 200, "button": "left"},
            pending_safety_checks=[],
            status="completed",
        ),
        ComputerCallOutput(
            type="computer_call_output",
            call_id=call_id,
            output=screenshot,  # type: ignore[typeddict-item]
            id="out-comp-pydantic",
            status="completed",
        ),
    ]
    spans = [
        _FakeSpan(
            "first-response",
            None,
            ResponseSpanData(response=first_response, input=follow_up_input[:1]),
        ),
        _FakeSpan(
            "follow-up-response",
            None,
            ResponseSpanData(
                response=_text_response("Clicked successfully."),
                input=follow_up_input,
            ),
        ),
    ]
    _run(processor, _FakeTrace(), spans)

    llm_spans = [
        _attrs(span)
        for span in exporter.get_finished_spans()
        if _attrs(span).get("openinference.span.kind") == "LLM"
    ]
    follow_up_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.input_messages.2.message.tool_calls.0.tool_call.function.name")
        == "computer_call"
    )

    assert follow_up_attrs["llm.input_messages.3.message.role"] == "tool"
    assert follow_up_attrs["llm.input_messages.3.message.tool_call_id"] == call_id
    assert json.loads(str(follow_up_attrs["llm.input_messages.3.message.content"])) == {
        "type": "computer_screenshot",
        "file_id": "file-shot-pydantic",
    }
    assert (
        follow_up_attrs["llm.input_messages.3.message.contents.0.message_content.image.image.url"]
        == "https://example.com/pydantic.png"
    )


def test_response_spans_round_trip_search_output_to_follow_up_input() -> None:
    processor, exporter = _make_processor()
    file_search_id = "file-search-123"
    web_search_id = "web-search-456"

    first_response = Response(
        id="resp-1",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseFileSearchToolCall(
                id=file_search_id,
                type="file_search_call",
                queries=["project roadmap"],
                status="completed",
            ),
            ResponseFunctionWebSearch(
                id=web_search_id,
                type="web_search_call",
                status="completed",
                action=ActionSearch(type="search", query="market trends 2026"),
            ),
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    follow_up_input: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="Find roadmap and market trends."),
        ResponseFileSearchToolCallParam(
            id=file_search_id,
            type="file_search_call",
            queries=["project roadmap"],
            status="completed",
        ),
        ResponseFunctionWebSearchParam(
            id=web_search_id,
            type="web_search_call",
            status="completed",
            action={"type": "search", "query": "market trends 2026"},
        ),
        EasyInputMessageParam(role="user", content="Summarize findings."),
    ]
    spans = [
        _FakeSpan(
            "first-response",
            None,
            ResponseSpanData(response=first_response, input=follow_up_input[:1]),
        ),
        _FakeSpan(
            "follow-up-response",
            None,
            ResponseSpanData(
                response=_text_response("Here is the combined summary."),
                input=follow_up_input,
            ),
        ),
    ]
    _run(processor, _FakeTrace(), spans)

    llm_spans = [
        _attrs(span)
        for span in exporter.get_finished_spans()
        if _attrs(span).get("openinference.span.kind") == "LLM"
    ]
    first_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.output_messages.0.message.tool_calls.0.tool_call.id") == file_search_id
    )
    follow_up_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.input_messages.2.message.tool_calls.0.tool_call.id") == file_search_id
    )

    # First turn output attributes:
    assert first_attrs["llm.output_messages.0.message.role"] == "assistant"
    assert first_attrs["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == file_search_id
    assert (
        first_attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"]
        == "file_search_call"
    )
    assert first_attrs["llm.output_messages.0.message.tool_calls.1.tool_call.id"] == web_search_id
    assert (
        first_attrs["llm.output_messages.0.message.tool_calls.1.tool_call.function.name"]
        == "web_search_call"
    )
    assert first_attrs[
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"
    ] == safe_json_dumps({"queries": ["project roadmap"]})
    assert first_attrs[
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments"
    ] == safe_json_dumps({"query": "market trends 2026", "type": "search"})

    # Continuation turn input attributes:
    # Input 0: user message at index 1
    assert follow_up_attrs["llm.input_messages.1.message.role"] == "user"
    assert (
        follow_up_attrs["llm.input_messages.1.message.content"] == "Find roadmap and market trends."
    )
    # Input 1: file_search_call at index 2
    assert follow_up_attrs["llm.input_messages.2.message.role"] == "assistant"
    assert (
        follow_up_attrs["llm.input_messages.2.message.tool_calls.0.tool_call.id"] == file_search_id
    )
    assert (
        follow_up_attrs["llm.input_messages.2.message.tool_calls.0.tool_call.function.name"]
        == "file_search_call"
    )
    # Input 2: web_search_call at index 3
    assert follow_up_attrs["llm.input_messages.3.message.role"] == "assistant"
    assert (
        follow_up_attrs["llm.input_messages.3.message.tool_calls.0.tool_call.id"] == web_search_id
    )
    assert (
        follow_up_attrs["llm.input_messages.3.message.tool_calls.0.tool_call.function.name"]
        == "web_search_call"
    )
    assert follow_up_attrs[
        "llm.input_messages.3.message.tool_calls.0.tool_call.function.arguments"
    ] == safe_json_dumps({"query": "market trends 2026", "type": "search"})
    # Input 3: user message at index 4
    assert follow_up_attrs["llm.input_messages.4.message.role"] == "user"
    assert follow_up_attrs["llm.input_messages.4.message.content"] == "Summarize findings."


def test_response_spans_file_search_results_become_tool_messages() -> None:
    """With include_search_results=True the retrieved chunks follow the call as a tool message."""
    processor, exporter = _make_processor()
    file_search_id = "file-search-789"
    result_text = "The Aurora X200 ships with a 27-month limited warranty."
    first_response = Response(
        id="resp-results",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseFileSearchToolCall(
                id=file_search_id,
                type="file_search_call",
                queries=["warranty period"],
                status="completed",
                results=[
                    FileSearchResult(
                        file_id="file-1", filename="faq.txt", score=0.9, text=result_text
                    )
                ],
            ),
            ResponseOutputMessage(
                id="msg-1",
                role="assistant",
                type="message",
                status="completed",
                content=[ResponseOutputText(type="output_text", text="27 months.", annotations=[])],
            ),
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    follow_up_input: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="What is the warranty period?"),
        ResponseFileSearchToolCallParam(
            id=file_search_id,
            type="file_search_call",
            queries=["warranty period"],
            status="completed",
            results=[
                {"file_id": "file-1", "filename": "faq.txt", "score": 0.9, "text": result_text}
            ],
        ),
        EasyInputMessageParam(role="assistant", content="27 months."),
        EasyInputMessageParam(role="user", content="Thanks!"),
    ]
    spans = [
        _FakeSpan(
            "first-response",
            None,
            ResponseSpanData(response=first_response, input=follow_up_input[:1]),
        ),
        _FakeSpan(
            "follow-up-response",
            None,
            ResponseSpanData(response=_text_response("You're welcome."), input=follow_up_input),
        ),
    ]
    _run(processor, _FakeTrace(), spans)

    llm_spans = [
        _attrs(span)
        for span in exporter.get_finished_spans()
        if _attrs(span).get("openinference.span.kind") == "LLM"
    ]
    first_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.output_messages.0.message.tool_calls.0.tool_call.id") == file_search_id
    )
    follow_up_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.input_messages.2.message.tool_calls.0.tool_call.id") == file_search_id
    )

    # Output: assistant tool call, then a tool message with the results, then the assistant text.
    assert first_attrs["llm.output_messages.0.message.role"] == "assistant"
    assert first_attrs[
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"
    ] == safe_json_dumps({"queries": ["warranty period"]})
    assert first_attrs["llm.output_messages.1.message.role"] == "tool"
    assert first_attrs["llm.output_messages.1.message.tool_call_id"] == file_search_id
    assert result_text in first_attrs["llm.output_messages.1.message.content"]
    assert first_attrs["llm.output_messages.2.message.role"] == "assistant"
    assert first_attrs["llm.output_messages.2.message.content"] == "27 months."
    assert "llm.output_messages.3.message.role" not in first_attrs

    # Replayed input: the results message is inserted and later indices stay contiguous.
    assert follow_up_attrs["llm.input_messages.1.message.role"] == "user"
    assert follow_up_attrs["llm.input_messages.2.message.role"] == "assistant"
    assert follow_up_attrs["llm.input_messages.3.message.role"] == "tool"
    assert follow_up_attrs["llm.input_messages.3.message.tool_call_id"] == file_search_id
    assert result_text in follow_up_attrs["llm.input_messages.3.message.content"]
    assert follow_up_attrs["llm.input_messages.4.message.role"] == "assistant"
    assert follow_up_attrs["llm.input_messages.4.message.content"] == "27 months."
    assert follow_up_attrs["llm.input_messages.5.message.role"] == "user"
    assert follow_up_attrs["llm.input_messages.5.message.content"] == "Thanks!"


def test_response_spans_output_interleaved_tool_calls_and_messages() -> None:
    processor, exporter = _make_processor()
    file_search_id = "file-search-123"
    web_search_id = "web-search-456"

    response = Response(
        id="resp-interleaved",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseFileSearchToolCall(
                id=file_search_id,
                type="file_search_call",
                queries=["search query"],
                status="completed",
            ),
            ResponseOutputMessage(
                id="msg-1",
                role="assistant",
                content=[
                    ResponseOutputText(
                        type="output_text", text="Intermediate file findings", annotations=[]
                    )
                ],
                status="completed",
                type="message",
            ),
            ResponseFunctionWebSearch(
                id=web_search_id,
                type="web_search_call",
                status="completed",
                action=ActionSearch(type="search", query="web query"),
            ),
            ResponseOutputMessage(
                id="msg-2",
                role="assistant",
                content=[
                    ResponseOutputText(
                        type="output_text", text="Final combined answer", annotations=[]
                    )
                ],
                status="completed",
                type="message",
            ),
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    spans = [
        _FakeSpan(
            "resp-interleaved-span",
            None,
            ResponseSpanData(
                response=response,
                input=[EasyInputMessageParam(role="user", content="Research topic.")],
            ),
        ),
    ]
    _run(processor, _FakeTrace(), spans)

    llm_spans = [
        _attrs(span)
        for span in exporter.get_finished_spans()
        if _attrs(span).get("openinference.span.kind") == "LLM"
    ]
    assert len(llm_spans) == 1
    attrs = llm_spans[0]

    # Message 0: file_search_call and its text response
    assert attrs["llm.output_messages.0.message.role"] == "assistant"
    assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == file_search_id
    assert (
        attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"]
        == "file_search_call"
    )
    assert attrs["llm.output_messages.0.message.content"] == "Intermediate file findings"

    # Message 1: web_search_call and its text response; tool_call index MUST start at 0
    assert attrs["llm.output_messages.1.message.role"] == "assistant"
    assert attrs["llm.output_messages.1.message.tool_calls.0.tool_call.id"] == web_search_id
    assert (
        attrs["llm.output_messages.1.message.tool_calls.0.tool_call.function.name"]
        == "web_search_call"
    )
    assert attrs["llm.output_messages.1.message.content"] == "Final combined answer"


# --- agent.name on agent spans ------------------------------------------------------


def test_agent_span_records_agent_name() -> None:
    processor, exporter = _make_processor()
    _run(processor, _FakeTrace(), [_FakeSpan("a1", None, AgentSpanData(name="WeatherAgent"))])

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "AGENT", "WeatherAgent")
    assert attrs.pop("openinference.span.kind") == "AGENT"
    assert attrs.pop("agent.name") == "WeatherAgent"
    # graph.node.id is pre-existing behaviour and must be preserved
    assert attrs.pop("graph.node.id") == "WeatherAgent"
    assert not attrs


# --- handoff span input/output ------------------------------------------------------


def test_handoff_span_records_from_and_to_agent() -> None:
    processor, exporter = _make_processor()
    _run(
        processor,
        _FakeTrace(),
        [_FakeSpan("h1", None, HandoffSpanData(from_agent="TriageAgent", to_agent="WeatherAgent"))],
    )

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "TOOL", "handoff to WeatherAgent")
    assert attrs.pop("openinference.span.kind") == "TOOL"
    assert attrs.pop("input.value") == "TriageAgent"
    assert attrs.pop("output.value") == "WeatherAgent"
    assert not attrs


def test_handoff_span_does_not_guess_tool_name() -> None:
    """A handoff created with ``tool_name_override`` has a tool name that
    HandoffSpanData does not carry, so no tool.name is reported rather than a
    reconstructed one that could be wrong.
    """
    processor, exporter = _make_processor()
    _run(
        processor,
        _FakeTrace(),
        [_FakeSpan("h1", None, HandoffSpanData(from_agent="TriageAgent", to_agent="WeatherAgent"))],
    )

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "TOOL", "handoff to WeatherAgent")
    assert "tool.name" not in attrs


def test_partial_handoff_span_records_only_known_agent() -> None:
    processor, exporter = _make_processor()
    _run(
        processor,
        _FakeTrace(),
        [_FakeSpan("h1", None, HandoffSpanData(from_agent="TriageAgent", to_agent=None))],
    )

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "TOOL", "handoff")
    assert attrs["input.value"] == "TriageAgent"
    assert "output.value" not in attrs


@pytest.mark.parametrize(
    "config,masked_key,masked_value,kept_key,kept_value",
    [
        (TraceConfig(hide_inputs=True), "input.value", REDACTED_VALUE, "output.value", "Weather"),
        (TraceConfig(hide_outputs=True), "output.value", REDACTED_VALUE, "input.value", "Triage"),
    ],
)
def test_handoff_span_io_respects_trace_config_masking(
    config: TraceConfig,
    masked_key: str,
    masked_value: str,
    kept_key: str,
    kept_value: str,
) -> None:
    """The agent names recorded on handoff spans are input/output values, so they must
    be maskable like any other I/O.
    """
    processor, exporter = _make_processor(config)
    _run(
        processor,
        _FakeTrace(),
        [_FakeSpan("h1", None, HandoffSpanData(from_agent="Triage", to_agent="Weather"))],
    )

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "TOOL", "handoff to Weather")
    assert attrs[masked_key] == masked_value
    assert attrs[kept_key] == kept_value


def test_handoff_still_populates_graph_node_parent_id() -> None:
    """Pre-existing graph edge behaviour must survive the added input/output."""
    processor, exporter = _make_processor()
    handoff = _FakeSpan("h1", None, HandoffSpanData(from_agent="TriageAgent", to_agent="Weather"))
    agent = _FakeSpan("a1", None, AgentSpanData(name="Weather"))

    processor.on_trace_start(_FakeTrace())  # type: ignore[arg-type]
    for span in (handoff, agent):
        processor.on_span_start(span)  # type: ignore[arg-type]
        processor.on_span_end(span)  # type: ignore[arg-type]

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "AGENT", "Weather")
    assert attrs["graph.node.parent_id"] == "TriageAgent"


# --- agent/task/turn spans keep empty I/O ------------------------------------------


def test_ancestor_spans_do_not_infer_input_output() -> None:
    """Agent spans and the trace root must not borrow I/O from child LLM spans.

    The SDK's agent span data has no input/output fields, so a value derived from
    child spans would be inferred rather than observed. This asserts the processor
    leaves them unset.
    """
    processor, exporter = _make_processor()
    trace = _FakeTrace()
    agent = _FakeSpan("a1", None, AgentSpanData(name="WeatherAgent"))
    response = _FakeSpan(
        "r1",
        "a1",
        ResponseSpanData(
            response=_text_response("It is 21C and sunny in London."),
            input=[{"role": "user", "content": "What's the weather in London?"}],
        ),
    )
    _run(processor, trace, [agent, response])

    spans = list(exporter.get_finished_spans())
    # The trace root carries nothing but its span kind.
    assert _one_of_kind(spans, "AGENT", "Agent workflow") == {"openinference.span.kind": "AGENT"}
    # The agent span carries only its own identity, no borrowed I/O.
    assert _one_of_kind(spans, "AGENT", "WeatherAgent") == {
        "openinference.span.kind": "AGENT",
        "agent.name": "WeatherAgent",
        "graph.node.id": "WeatherAgent",
    }

    # The LLM span itself still carries the real I/O.
    llm = _kinds(spans)["LLM"]
    assert "What's the weather in London?" in str(llm["input.value"])
    assert "It is 21C and sunny in London." in str(llm["output.value"])


# --- suppress tracing ---------------------------------------------------------------


def test_no_spans_when_tracing_suppressed() -> None:
    """Nothing is exported while suppressed, so none of the added attributes appear.

    Suppression has to be active across the whole run: the tracer reads the key when
    the span starts, which is where the processor asks for it.
    """
    processor, exporter = _make_processor()
    spans = [
        _FakeSpan("a1", None, AgentSpanData(name="WeatherAgent")),
        _FakeSpan("h1", "a1", HandoffSpanData(from_agent="Triage", to_agent="Weather")),
        _FakeSpan("f1", "a1", FunctionSpanData(name="get_weather", input=None, output=None)),
    ]

    with suppress_tracing():
        _run(processor, _FakeTrace(), spans)

    assert exporter.get_finished_spans() == ()


# --- context attribute propagation --------------------------------------------------


@pytest.mark.parametrize(
    "span_data,kind,span_name,expected",
    [
        pytest.param(
            AgentSpanData(name="WeatherAgent"),
            "AGENT",
            "WeatherAgent",
            {"agent.name": "WeatherAgent"},
            id="agent-name",
        ),
        pytest.param(
            HandoffSpanData(from_agent="Triage", to_agent="Weather"),
            "TOOL",
            "handoff to Weather",
            {"input.value": "Triage", "output.value": "Weather"},
            id="handoff-io",
        ),
    ],
)
def test_context_attributes_propagate_to_new_span_attributes(
    span_data: SpanData,
    kind: str,
    span_name: str,
    expected: dict[str, Any],
) -> None:
    """Context attributes must land on the spans carrying the added attributes."""
    processor, exporter = _make_processor()

    with (
        using_session("s-1"),
        using_user("u-1"),
        using_metadata({"k": "v"}),
        using_tags(["t1", "t2"]),
    ):
        _run(processor, _FakeTrace(), [_FakeSpan("s1", None, span_data)])

    attrs = _one_of_kind(list(exporter.get_finished_spans()), kind, span_name)
    assert attrs["session.id"] == "s-1"
    assert attrs["user.id"] == "u-1"
    assert json.loads(str(attrs["metadata"])) == {"k": "v"}
    assert list(attrs["tag.tags"]) == ["t1", "t2"]
    # The added attributes must survive alongside the context attributes.
    for key, value in expected.items():
        assert attrs[key] == value


@pytest.mark.parametrize("pydantic_output", [False, True])
@pytest.mark.parametrize(
    "config,expected",
    [
        (TraceConfig(), "data:image/png;base64,c2NyZWVuc2hvdA=="),
        (TraceConfig(hide_input_images=True), None),
        (TraceConfig(base64_image_max_length=10), REDACTED_VALUE),
        (TraceConfig(hide_inputs=True), None),
    ],
)
def test_computer_screenshot_masking(
    pydantic_output: bool, config: TraceConfig, expected: Optional[str]
) -> None:
    image_url = "data:image/png;base64,c2NyZWVuc2hvdA=="
    output: Any = {"type": "computer_screenshot", "image_url": image_url}
    if pydantic_output:
        output = ResponseComputerToolCallOutputScreenshot(**output)
    processor, exporter = _make_processor(config)
    data = ResponseSpanData(
        input=[{"type": "computer_call_output", "call_id": "call-shot", "output": output}],
        response=_text_response(),
    )
    _run(processor, _FakeTrace(), [_FakeSpan("shot", None, data)])
    attrs = next(
        dict(span.attributes or {})
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("openinference.span.kind") == "LLM"
    )
    key = "llm.input_messages.1.message.contents.0.message_content.image.image.url"
    assert attrs.get(key) == expected
    if expected != image_url:
        assert image_url not in json.dumps(dict(attrs))


_IMAGE_A = "A" * 10_000
_IMAGE_B = "B" * 10_000
_OUTPUT_IMAGE_KEY = "llm.output_messages.{}.message.contents.0.message_content.image.image.url"


@pytest.mark.parametrize(
    "config,expected",
    [
        (
            TraceConfig(),
            (f"data:image/webp;base64,{_IMAGE_A}", f"data:image/webp;base64,{_IMAGE_B}"),
        ),
        (TraceConfig(base64_image_max_length=100), (REDACTED_VALUE, REDACTED_VALUE)),
        (TraceConfig(hide_outputs=True), (None, None)),
        (TraceConfig(hide_output_messages=True), (None, None)),
    ],
)
def test_generated_image_masking(config: TraceConfig, expected: tuple[Any, Any]) -> None:
    response = _text_response(
        tools=[
            _function_tool(),
            ImageGeneration(type="image_generation", output_format="webp"),
        ]
    )
    message = response.output[0]
    response.output = [
        ImageGenerationCall(
            id="ig_1", type="image_generation_call", status="completed", result=_IMAGE_A
        ),
        ImageGenerationCall(
            id="ig_2", type="image_generation_call", status="completed", result=_IMAGE_B
        ),
        message,
    ]
    processor, exporter = _make_processor(config)
    _run(
        processor,
        _FakeTrace(),
        [_FakeSpan("image", None, ResponseSpanData(response=response))],
    )
    attrs = next(
        dict(span.attributes or {})
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("openinference.span.kind") == "LLM"
    )
    assert attrs.get(_OUTPUT_IMAGE_KEY.format(0)) == expected[0]
    assert attrs.get(_OUTPUT_IMAGE_KEY.format(1)) == expected[1]
    if expected[0] is not None and expected[0] == f"data:image/webp;base64,{_IMAGE_A}":
        for index in (0, 1):
            assert attrs[f"llm.output_messages.{index}.message.role"] == "assistant"
            type_key = f"llm.output_messages.{index}.message.contents.0.message_content.type"
            assert attrs[type_key] == "image"
        text_key = "llm.output_messages.2.message.contents.0.message_content.text"
        assert attrs[text_key] == "It is 21C and sunny in London."
    output_value = str(attrs.get("output.value", ""))
    assert _IMAGE_A not in output_value
    assert _IMAGE_B not in output_value
    if output_value and output_value != REDACTED_VALUE:
        items = json.loads(output_value)["output"]
        for item, id_ in zip(items[:2], ("ig_1", "ig_2")):
            assert (
                item.items()
                >= {"id": id_, "type": "image_generation_call", "status": "completed"}.items()
            )
            assert "result" not in item
    if expected[0] != f"data:image/webp;base64,{_IMAGE_A}":
        assert _IMAGE_A not in json.dumps(attrs)
        assert _IMAGE_B not in json.dumps(attrs)


@pytest.mark.parametrize(
    "config,expected",
    [
        (TraceConfig(), f"data:image/png;base64,{_IMAGE_A}"),
        (TraceConfig(hide_input_images=True), None),
        (TraceConfig(base64_image_max_length=100), REDACTED_VALUE),
        (TraceConfig(hide_inputs=True), None),
    ],
)
def test_replayed_generated_image_masking(config: TraceConfig, expected: Optional[str]) -> None:
    processor, exporter = _make_processor(config)
    data = ResponseSpanData(
        input=[
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "result": _IMAGE_A,
            },
            {"role": "user", "content": "edit it"},
        ],
        response=_text_response(),
    )
    _run(processor, _FakeTrace(), [_FakeSpan("replay", None, data)])
    attrs = next(
        dict(span.attributes or {})
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("openinference.span.kind") == "LLM"
    )
    key = "llm.input_messages.1.message.contents.0.message_content.image.image.url"
    assert attrs.get(key) == expected
    if expected == f"data:image/png;base64,{_IMAGE_A}":
        assert attrs["llm.input_messages.2.message.content"] == "edit it"
    input_value = str(attrs.get("input.value", ""))
    assert _IMAGE_A not in input_value
    if input_value and input_value != REDACTED_VALUE:
        first = json.loads(input_value)[0]
        assert first["id"] == "ig_1"
        assert first["type"] == "image_generation_call"
        assert first["status"] == "completed"
        assert "result" not in first
    if expected != f"data:image/png;base64,{_IMAGE_A}":
        assert _IMAGE_A not in json.dumps(attrs)


@pytest.mark.parametrize(
    "tools",
    [
        [_function_tool()],
        [_function_tool(), ImageGeneration(type="image_generation", output_format="webp")],
    ],
)
def test_generated_image_format_from_item(tools: list[Any]) -> None:
    response = _text_response(tools=tools)
    response.output = [
        ImageGenerationCall.model_construct(
            id="ig_2",
            type="image_generation_call",
            status="completed",
            result=_IMAGE_B,
            output_format="jpeg",
        )
    ]
    replayed: list[Any] = [
        {
            "type": "image_generation_call",
            "id": "ig_1",
            "status": "completed",
            "result": _IMAGE_A,
            "output_format": "jpeg",
        }
    ]
    processor, exporter = _make_processor(TraceConfig())
    data = ResponseSpanData(input=replayed, response=response)
    _run(processor, _FakeTrace(), [_FakeSpan("image", None, data)])
    attrs = next(
        dict(span.attributes or {})
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("openinference.span.kind") == "LLM"
    )
    input_key = "llm.input_messages.1.message.contents.0.message_content.image.image.url"
    assert attrs[input_key] == f"data:image/jpeg;base64,{_IMAGE_A}"
    assert attrs[_OUTPUT_IMAGE_KEY.format(0)] == f"data:image/jpeg;base64,{_IMAGE_B}"
    assert _IMAGE_A not in str(attrs["input.value"])
    assert _IMAGE_B not in str(attrs["output.value"])


@pytest.mark.parametrize("batched", [False, True])
def test_computer_actions_survive_output_and_replayed_input(batched: bool) -> None:
    action = {"type": "click", "x": 100, "y": 200, "button": "left"}
    payload: dict[str, Any] = (
        {"actions": [action, {"type": "type", "text": "Hello"}]} if batched else {"action": action}
    )
    call = ResponseComputerToolCall.model_construct(
        id="computer-item",
        call_id="computer-call",
        type="computer_call",
        pending_safety_checks=[],
        status="completed",
        **payload,
    )
    response = _text_response()
    response.output = [call]
    processor, exporter = _make_processor()
    _run(
        processor,
        _FakeTrace(),
        [
            _FakeSpan("first", None, ResponseSpanData(response=response)),
            _FakeSpan(
                "second",
                None,
                ResponseSpanData(
                    input=[cast(ResponseInputItemParam, call.model_dump(exclude_unset=True))],
                    response=_text_response(),
                ),
            ),
        ],
    )
    attrs = [dict(span.attributes or {}) for span in exporter.get_finished_spans()]
    out_key = "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"
    in_key = "llm.input_messages.1.message.tool_calls.0.tool_call.function.arguments"
    assert json.loads(str(next(a[out_key] for a in attrs if out_key in a))) == payload
    assert json.loads(str(next(a[in_key] for a in attrs if in_key in a))) == payload


@pytest.mark.parametrize("name", ["computer", "computer_use_preview"])
def test_computer_tool_does_not_duplicate_screenshot_in_raw_output(name: str) -> None:
    processor, exporter = _make_processor()
    image = "data:image/png;base64,c2NyZWVuc2hvdA=="
    _run(
        processor,
        _FakeTrace(),
        [_FakeSpan("tool", None, FunctionSpanData(name=name, input="{}", output=image))],
    )
    attrs = _one_of_kind(list(exporter.get_finished_spans()), "TOOL", name)
    assert json.loads(attrs["output.value"]) == {"type": "computer_screenshot"}
    assert image not in json.dumps(attrs)


# --- tool_span_kinds maps function tools to RETRIEVER ---------------------------------

_RETRIEVED_DOCUMENTS = [
    {"id": "doc-1", "content": "Paris is the capital of France.", "score": 0.92, "source": "wiki"},
    {"id": 2, "content": "Lyon is in France.", "score": 1},
]


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(json.dumps(_RETRIEVED_DOCUMENTS), id="json-string"),
        pytest.param(json.dumps(_RETRIEVED_DOCUMENTS) + "\n", id="json-string-with-whitespace"),
        pytest.param(_RETRIEVED_DOCUMENTS, id="list"),
    ],
)
def test_tool_mapped_to_retriever_records_documents(output: Any) -> None:
    processor, exporter = _make_processor(tool_span_kinds={"search_documents": "retriever"})
    data = FunctionSpanData(name="search_documents", input='{"query": "France"}', output=output)
    _run(processor, _FakeTrace(), [_FakeSpan("tool", None, data)])

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "RETRIEVER", "search_documents")
    assert attrs["tool.name"] == "search_documents"
    assert attrs["input.value"] == '{"query": "France"}'
    assert json.loads(attrs["output.value"]) == _RETRIEVED_DOCUMENTS
    assert attrs["output.mime_type"] == "application/json"
    assert attrs["retrieval.documents.0.document.id"] == "doc-1"
    assert attrs["retrieval.documents.0.document.content"] == "Paris is the capital of France."
    assert attrs["retrieval.documents.0.document.score"] == 0.92
    assert json.loads(attrs["retrieval.documents.0.document.metadata"]) == {"source": "wiki"}
    assert attrs["retrieval.documents.1.document.id"] == "2"
    assert attrs["retrieval.documents.1.document.score"] == 1.0
    assert "retrieval.documents.1.document.metadata" not in attrs


def test_unmapped_tool_stays_tool_span() -> None:
    processor, exporter = _make_processor(tool_span_kinds={"search_documents": "RETRIEVER"})
    data = FunctionSpanData(name="get_weather", input="{}", output=json.dumps(_RETRIEVED_DOCUMENTS))
    _run(processor, _FakeTrace(), [_FakeSpan("tool", None, data)])

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "TOOL", "get_weather")
    assert not any(key.startswith("retrieval.documents") for key in attrs)


def test_tool_span_kinds_apply_to_function_spans_only() -> None:
    processor, exporter = _make_processor(tool_span_kinds={"search_documents": "RETRIEVER"})
    _run(processor, _FakeTrace(), [_FakeSpan("a1", None, AgentSpanData(name="search_documents"))])

    _one_of_kind(list(exporter.get_finished_spans()), "AGENT", "search_documents")


@pytest.mark.parametrize(
    "output",
    [
        pytest.param("No documents matched.", id="plain-text"),
        pytest.param('{"id": "doc-1", "content": "not a list"}', id="json-object"),
        pytest.param('[{"id": "doc-1"}, "not an object"]', id="mixed-list"),
    ],
)
def test_retriever_output_that_is_not_a_document_list_falls_back(output: str) -> None:
    processor, exporter = _make_processor(tool_span_kinds={"search_documents": "RETRIEVER"})
    data = FunctionSpanData(name="search_documents", input="{}", output=output)
    _run(processor, _FakeTrace(), [_FakeSpan("tool", None, data)])

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "RETRIEVER", "search_documents")
    assert attrs["output.value"] == output
    assert not any(key.startswith("retrieval.documents") for key in attrs)


def test_retriever_document_content_is_masked_by_trace_config() -> None:
    processor, exporter = _make_processor(
        config=TraceConfig(hide_outputs=True),
        tool_span_kinds={"search_documents": "RETRIEVER"},
    )
    data = FunctionSpanData(
        name="search_documents", input="{}", output=json.dumps(_RETRIEVED_DOCUMENTS)
    )
    _run(processor, _FakeTrace(), [_FakeSpan("tool", None, data)])

    attrs = _one_of_kind(list(exporter.get_finished_spans()), "RETRIEVER", "search_documents")
    assert attrs["retrieval.documents.0.document.content"] == REDACTED_VALUE
    assert attrs["retrieval.documents.0.document.metadata"] == REDACTED_VALUE
    assert attrs["retrieval.documents.0.document.id"] == "doc-1"


@pytest.mark.parametrize("kind", ["EMBEDDING", "TOOL", "not-a-kind"])
def test_unsupported_tool_span_kind_is_rejected(kind: str) -> None:
    with pytest.raises(ValueError, match="tool_span_kinds"):
        _make_processor(tool_span_kinds={"search_documents": kind})


def test_undumpable_computer_call_output_does_not_break_span() -> None:
    class _Undumpable:
        def model_dump(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("cannot serialize")

    processor, exporter = _make_processor()
    item = {"type": "computer_call_output", "call_id": "call-x", "output": _Undumpable()}
    data = ResponseSpanData(
        input=[cast(ResponseInputItemParam, item)],
        response=_text_response(),
    )
    _run(processor, _FakeTrace(), [_FakeSpan("shot", None, data)])
    attrs = _one_of_kind(list(exporter.get_finished_spans()), "LLM", "response")
    assert attrs["llm.input_messages.1.message.tool_call_id"] == "call-x"
    assert "_Undumpable" in str(attrs["llm.input_messages.1.message.content"])
    assert "_Undumpable" in str(attrs["input.value"])


# --- Trace.group_id maps to session.id on the root span ----------------------------


class _FakeTraceWithGroupId(_FakeTrace):
    def __init__(self, group_id: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.group_id = group_id


def _root_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    """Return the root AGENT span (the one produced by on_trace_start)."""
    spans = exporter.get_finished_spans()
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1, f"Expected 1 root span, got {[s.name for s in roots]}"
    return roots[0]


def test_group_id_mapped_to_session_id() -> None:
    """group_id present → root span carries session.id."""
    processor, exporter = _make_processor()
    _run(processor, _FakeTraceWithGroupId("conv-abc"), [])
    assert _attrs(_root_span(exporter))["session.id"] == "conv-abc"


def test_none_group_id_omits_session_id() -> None:
    """group_id=None → session.id must not be set on the root span."""
    processor, exporter = _make_processor()
    _run(processor, _FakeTraceWithGroupId(None), [])
    assert "session.id" not in _attrs(_root_span(exporter))


def test_empty_group_id_omits_session_id() -> None:
    """group_id='' → session.id absent, consistent with using_session()."""
    processor, exporter = _make_processor()
    _run(processor, _FakeTraceWithGroupId(""), [])
    assert "session.id" not in _attrs(_root_span(exporter))


def test_missing_group_id_attr_no_crash() -> None:
    """Trace whose type lacks group_id (abstract Trace) → no crash, session.id omitted."""
    processor, exporter = _make_processor()
    _run(processor, _FakeTrace(), [])  # _FakeTrace has no group_id attr
    assert "session.id" not in _attrs(_root_span(exporter))


def test_using_session_overrides_group_id() -> None:
    """using_session() context takes precedence over group_id on root span."""
    processor, exporter = _make_processor()
    with using_session("ctx-sess"):
        _run(processor, _FakeTraceWithGroupId("g1"), [])
    assert _attrs(_root_span(exporter))["session.id"] == "ctx-sess"


def test_group_id_sdk_integration() -> None:
    """Real agents.trace(group_id=...) → session.id on root span, no extra attributes."""
    import agents
    from agents import set_trace_processors
    from agents.tracing import get_trace_provider

    processor, exporter = _make_processor()
    # Restore whatever was registered before, rather than leaving the global list empty.
    saved = list(get_trace_provider()._multi_processor._processors)  # type: ignore[attr-defined]
    set_trace_processors([processor])
    try:
        with agents.trace("wf", group_id="conv-1"):
            pass
    finally:
        set_trace_processors(saved)

    attrs = _attrs(_root_span(exporter))
    assert attrs.pop("openinference.span.kind") == "AGENT"
    assert attrs.pop("session.id") == "conv-1"
    assert not attrs, f"unexpected attributes: {attrs}"
