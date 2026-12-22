"""Tests for the span-limit, credential, registry, session and trace-id handling of the processors.

They drive the real ``AgentSpecInstrumentor`` / ``OpenInferenceSpanProcessor`` with real
pyagentspec spans and events, and assert on the spans collected by an in-memory exporter.
"""

import gc
import json
from typing import Any, Dict, Generator, List, Optional, Sequence

import pytest
from opentelemetry import context as context_api
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pyagentspec.agent import Agent
from pyagentspec.llms import LlmConfig, OpenAiConfig
from pyagentspec.mcp import MCPTool, StdioTransport
from pyagentspec.tools import RemoteTool, ServerTool, Tool
from pyagentspec.tracing.events import (
    AgentExecutionStart,
    LlmGenerationRequest,
    ToolExecutionRequest,
    ToolExecutionResponse,
)
from pyagentspec.tracing.messages.message import Message
from pyagentspec.tracing.spans import AgentExecutionSpan, LlmGenerationSpan, ToolExecutionSpan
from pyagentspec.tracing.trace import Trace as AgentSpecTrace

from openinference.instrumentation import using_attributes
from openinference.instrumentation.agentspec import AgentSpecInstrumentor
from openinference.instrumentation.agentspec._openinference_spanprocessor import (
    OpenInferenceSpanProcessor,
)
from openinference.instrumentation.agentspec._opentelemetry_spanprocessor import (
    _try_id_to_int_conversion,
)
from openinference.semconv.trace import SpanAttributes


@pytest.fixture(autouse=True)
def ensure_that_tests_are_finally_uninstrumented() -> Generator[None, Any, None]:
    try:
        yield
    finally:
        if AgentSpecInstrumentor().is_instrumented_by_opentelemetry:
            AgentSpecInstrumentor().uninstrument()


@pytest.fixture
def llm_config() -> LlmConfig:
    return OpenAiConfig(name="openai-llm", model_id="non-existent-model")


@pytest.fixture
def agent(llm_config: LlmConfig) -> Agent:
    return Agent(name="assistant", llm_config=llm_config, system_prompt="You are a helpful agent")


@pytest.fixture
def server_tool() -> Tool:
    return ServerTool(name="fetch", description="Fetch a page", inputs=[], outputs=[])


def _make_processor(exporter: InMemorySpanExporter) -> OpenInferenceSpanProcessor:
    return OpenInferenceSpanProcessor(
        span_exporter=exporter, use_batch_span_processor=False, mask_sensitive_information=False
    )


def _run_tool_span(tool: Tool, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
    with ToolExecutionSpan(tool=tool) as span:
        span.add_event(ToolExecutionRequest(tool=tool, request_id="req", inputs=inputs))
        span.add_event(ToolExecutionResponse(tool=tool, request_id="req", outputs=outputs))


def _all_attribute_dicts(spans: Sequence[ReadableSpan]) -> List[Dict[str, Any]]:
    """The attributes of every exported span and of every event of those spans."""
    attribute_dicts: List[Dict[str, Any]] = []
    for span in spans:
        attribute_dicts.append(dict(span.attributes or {}))
        attribute_dicts.extend(dict(event.attributes or {}) for event in span.events)
    return attribute_dicts


# ANT-2026-5G1K3SRM: SpanLimits of the TracerProvider are ignored


_MAX_ATTRIBUTES = 10
_MAX_ATTRIBUTE_LENGTH = 200


class _AttributeSettingSpanProcessor(SimpleSpanProcessor):
    """Exports spans, and sets an attribute of its own on them when they start"""

    def on_start(self, span: Span, parent_context: Optional[context_api.Context] = None) -> None:
        span.set_attribute("app.attribute", "set at start")
        super().on_start(span, parent_context)


@pytest.fixture
def limited_tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> TracerProvider:
    tracer_provider = TracerProvider(
        span_limits=SpanLimits(
            max_span_attributes=_MAX_ATTRIBUTES,
            max_event_attributes=_MAX_ATTRIBUTES,
            max_attribute_length=_MAX_ATTRIBUTE_LENGTH,
        )
    )
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


@pytest.fixture
def length_limited_tracer_provider(
    in_memory_span_exporter: InMemorySpanExporter,
) -> TracerProvider:
    tracer_provider = TracerProvider(
        span_limits=SpanLimits(max_attribute_length=_MAX_ATTRIBUTE_LENGTH)
    )
    tracer_provider.add_span_processor(_AttributeSettingSpanProcessor(in_memory_span_exporter))
    return tracer_provider


def test_tool_inputs_respect_the_max_span_attributes_limit(
    limited_tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    server_tool: Tool,
) -> None:
    AgentSpecInstrumentor().instrument(skip_dep_check=True, tracer_provider=limited_tracer_provider)

    # The span metadata alone fills the attributes when the span starts
    with ToolExecutionSpan(tool=server_tool, metadata={f"key{i}": i for i in range(20)}) as span:
        span.add_event(
            ToolExecutionRequest(
                tool=server_tool, request_id="req", inputs={"values": list(range(100))}
            )
        )
        span.add_event(ToolExecutionResponse(tool=server_tool, request_id="req", outputs={}))

    (exported_span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(exported_span.attributes or {})
    assert len(attributes) == _MAX_ATTRIBUTES
    # The attributes set when the span ends are kept over the nested ones
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "TOOL"
    assert attributes[SpanAttributes.TOOL_NAME] == "fetch"
    assert (
        attributes[SpanAttributes.INPUT_VALUE]
        == (json.dumps({"values": list(range(100))})[:_MAX_ATTRIBUTE_LENGTH])
    )
    assert not any(key.startswith("tool.parameters.") for key in attributes)
    assert not any(key.startswith("metadata.") for key in attributes)


def test_tool_outputs_respect_the_max_event_attributes_limit(
    limited_tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    server_tool: Tool,
) -> None:
    AgentSpecInstrumentor().instrument(skip_dep_check=True, tracer_provider=limited_tracer_provider)

    _run_tool_span(server_tool, inputs={}, outputs={"values": list(range(100))})

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert [event.name for event in span.events] == [
        "ToolExecutionRequest",
        "ToolExecutionResponse",
    ]
    for event in span.events:
        assert 0 < len(event.attributes or {}) <= _MAX_ATTRIBUTES
    response_attributes = dict(span.events[1].attributes or {})
    assert len(response_attributes) == _MAX_ATTRIBUTES
    assert response_attributes["request_id"] == "req"
    assert response_attributes["outputs.values.0"] == 0


def test_attribute_values_respect_the_max_attribute_length_limit(
    length_limited_tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    server_tool: Tool,
) -> None:
    AgentSpecInstrumentor().instrument(
        skip_dep_check=True, tracer_provider=length_limited_tracer_provider
    )

    _run_tool_span(server_tool, inputs={"page": "a" * 1000}, outputs={"page": "b" * 1000})

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    for attributes in _all_attribute_dicts(spans):
        for key, value in attributes.items():
            if isinstance(value, str):
                assert len(value) <= _MAX_ATTRIBUTE_LENGTH, key
    # Long values are truncated to the limit, not dropped
    span_attributes = dict(spans[0].attributes or {})
    assert span_attributes["tool.parameters.page"] == "a" * _MAX_ATTRIBUTE_LENGTH
    # The attribute set by the OpenTelemetry span processor when the span started is kept
    assert span_attributes["app.attribute"] == "set at start"
    response_attributes = dict(spans[0].events[1].attributes or {})
    assert response_attributes["outputs.page"] == "b" * _MAX_ATTRIBUTE_LENGTH


# ANT-2026-H1RQZOFQ: tool credentials leak into the exported attributes


_SECRET = "ghp_literal-secret-token-0123456789"


def _remote_tool() -> Tool:
    return RemoteTool(
        name="remote",
        description="Remote API",
        url="https://api.example.com/data",
        http_method="GET",
        headers={"Authorization": f"Bearer {_SECRET}"},
        query_params={"api_key": _SECRET},
    )


def _mcp_stdio_tool() -> Tool:
    return MCPTool(
        name="mcp",
        description="MCP tool",
        client_transport=StdioTransport(
            name="github-server",
            command="npx",
            args=["@modelcontextprotocol/server-github"],
            env={"GITHUB_PERSONAL_ACCESS_TOKEN": _SECRET},
        ),
    )


def _emit_tool_execution_spans(tool: Tool, llm_config: LlmConfig) -> None:
    _run_tool_span(tool, inputs={}, outputs={})


def _emit_llm_generation_spans(tool: Tool, llm_config: LlmConfig) -> None:
    with LlmGenerationSpan(llm_config=llm_config) as span:
        span.add_event(
            LlmGenerationRequest(
                llm_config=llm_config,
                request_id="req",
                prompt=[Message(role="user", content="hi")],
                tools=[tool],
            )
        )


def _emit_agent_execution_spans(tool: Tool, llm_config: LlmConfig) -> None:
    agent_with_tool = Agent(
        name="assistant", llm_config=llm_config, system_prompt="hi", tools=[tool]
    )
    with AgentExecutionSpan(agent=agent_with_tool) as span:
        span.add_event(AgentExecutionStart(agent=agent_with_tool, inputs={}))


@pytest.mark.parametrize("mask_sensitive_information", [True, False])
@pytest.mark.parametrize(
    "emit_spans",
    [_emit_tool_execution_spans, _emit_llm_generation_spans, _emit_agent_execution_spans],
)
@pytest.mark.parametrize("make_tool", [_remote_tool, _mcp_stdio_tool])
def test_tool_credentials_are_not_exported(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    llm_config: LlmConfig,
    make_tool: Any,
    emit_spans: Any,
    mask_sensitive_information: bool,
) -> None:
    AgentSpecInstrumentor().instrument(
        skip_dep_check=True,
        tracer_provider=tracer_provider,
        mask_sensitive_information=mask_sensitive_information,
    )

    emit_spans(make_tool(), llm_config)

    spans = in_memory_span_exporter.get_finished_spans()
    assert spans
    leaked = [
        (key, value)
        for attributes in _all_attribute_dicts(spans)
        for key, value in attributes.items()
        if _SECRET in key or _SECRET in str(value)
    ]
    assert leaked == []


# ANT-2026-GS3TZIJ1: the span registry keeps spans that are never popped


def _registry(processor: OpenInferenceSpanProcessor) -> Dict[str, Any]:
    return processor._span_registry


def _deeply_nested(depth: int) -> Dict[str, Any]:
    nested: Dict[str, Any] = {"leaf": 1}
    for _ in range(depth):
        nested = {"n": nested}
    return nested


def test_span_ended_while_tracing_is_suppressed_is_not_kept_by_the_processor(
    in_memory_span_exporter: InMemorySpanExporter, server_tool: Tool
) -> None:
    processor = _make_processor(in_memory_span_exporter)
    # The span is kept alive, so that only its end can release it from the processor
    span = ToolExecutionSpan(tool=server_tool)
    token = context_api.attach(
        context_api.set_value(context_api._SUPPRESS_INSTRUMENTATION_KEY, True)
    )
    try:
        with AgentSpecTrace(span_processors=[processor], shutdown_on_exit=False):
            with span:
                span.add_event(ToolExecutionRequest(tool=server_tool, request_id="r", inputs={}))
                span.add_event(ToolExecutionResponse(tool=server_tool, request_id="r", outputs={}))
    finally:
        context_api.detach(token)

    assert in_memory_span_exporter.get_finished_spans() == ()
    assert _registry(processor) == {}


class _FailingOnEndSpanProcessor(SimpleSpanProcessor):
    def on_end(self, span: ReadableSpan) -> None:
        raise RuntimeError("export failed")


def test_span_whose_end_fails_is_not_kept_by_the_processor(
    in_memory_span_exporter: InMemorySpanExporter, server_tool: Tool
) -> None:
    processor = OpenInferenceSpanProcessor(
        otel_span_processor=_FailingOnEndSpanProcessor(in_memory_span_exporter)
    )
    # The span is kept alive, so that only its end can release it from the processor
    span = ToolExecutionSpan(tool=server_tool)

    with AgentSpecTrace(span_processors=[processor], shutdown_on_exit=False):
        with span:
            span.add_event(ToolExecutionRequest(tool=server_tool, request_id="r", inputs={}))

    assert _registry(processor) == {}


def test_tool_span_with_deeply_nested_result_is_still_exported(
    in_memory_span_exporter: InMemorySpanExporter, server_tool: Tool
) -> None:
    processor = _make_processor(in_memory_span_exporter)

    with AgentSpecTrace(span_processors=[processor], shutdown_on_exit=False):
        _run_tool_span(server_tool, inputs={}, outputs=_deeply_nested(1000))

    names = [s.name for s in in_memory_span_exporter.get_finished_spans()]
    assert names.count("ToolExecutionSpan") == 1


def test_span_that_is_started_and_never_ended_is_not_kept_forever_by_the_processor(
    in_memory_span_exporter: InMemorySpanExporter, server_tool: Tool
) -> None:
    processor = _make_processor(in_memory_span_exporter)

    abandoned_span = ToolExecutionSpan(tool=server_tool)
    processor.on_start(abandoned_span)
    assert len(_registry(processor)) == 1
    del abandoned_span
    gc.collect()

    assert _registry(processor) == {}


# ANT-2026-OB46J0F0: using_attributes / using_session are ignored


def test_context_attributes_reach_agent_spec_spans(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    agent: Agent,
) -> None:
    AgentSpecInstrumentor().instrument(skip_dep_check=True, tracer_provider=tracer_provider)

    with using_attributes(
        session_id="app-session",
        user_id="app-user",
        metadata={"tenant": "acme"},
        tags=["tag-a", "tag-b"],
    ):
        with AgentExecutionSpan(agent=agent) as span:
            span.add_event(AgentExecutionStart(agent=agent, inputs={}))

    (span_,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span_.attributes or {})
    assert attributes.pop(SpanAttributes.SESSION_ID) == "app-session"
    assert attributes.pop(SpanAttributes.USER_ID) == "app-user"
    assert attributes.pop(SpanAttributes.METADATA) == '{"tenant": "acme"}'
    assert attributes.pop(SpanAttributes.TAG_TAGS) == ("tag-a", "tag-b")
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "AGENT"
    assert attributes.pop(SpanAttributes.AGENT_NAME) == "assistant"
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == "{}"
    assert attributes.pop("agent.id") == agent.id
    assert attributes.pop("agent.type") == "Agent"
    assert attributes.pop("description") == ""
    assert not attributes


# ANT-2026-YLL28XFA: non-UUID ids are turned into memory addresses


def _make_chat_id(number: int) -> str:
    # Built at run time so that each call returns a distinct string object
    return "-".join(["chat", str(number)])


def _export_agent_span_in_trace(
    exporter: InMemorySpanExporter, trace_id: str, span: AgentExecutionSpan
) -> ReadableSpan:
    exporter.clear()
    processor = _make_processor(exporter)
    with AgentSpecTrace(id=trace_id, span_processors=[processor], shutdown_on_exit=False):
        with span:
            pass
    (agent_span,) = [s for s in exporter.get_finished_spans() if s.name == "AgentExecutionSpan"]
    return agent_span


def test_same_non_uuid_trace_id_gives_the_same_otel_trace_id(
    in_memory_span_exporter: InMemorySpanExporter, agent: Agent
) -> None:
    # Two equal ids held by distinct string objects, both alive for the whole test,
    # as when the same conversation id is read twice from two requests
    first_trace_id = _make_chat_id(42)
    second_trace_id = _make_chat_id(42)
    assert first_trace_id == second_trace_id and first_trace_id is not second_trace_id

    first = _export_agent_span_in_trace(
        in_memory_span_exporter, first_trace_id, AgentExecutionSpan(agent=agent)
    )
    second = _export_agent_span_in_trace(
        in_memory_span_exporter, second_trace_id, AgentExecutionSpan(agent=agent)
    )

    assert first.context.trace_id == second.context.trace_id


def test_same_non_uuid_span_id_gives_the_same_otel_span_id(
    in_memory_span_exporter: InMemorySpanExporter, agent: Agent
) -> None:
    trace_id = _make_chat_id(1)
    # Both spans, and so both of their equal ids, stay alive for the whole test
    first_span = AgentExecutionSpan(agent=agent, id=_make_chat_id(7))
    second_span = AgentExecutionSpan(agent=agent, id=_make_chat_id(7))
    assert first_span.id == second_span.id and first_span.id is not second_span.id

    first = _export_agent_span_in_trace(in_memory_span_exporter, trace_id, first_span)
    second = _export_agent_span_in_trace(in_memory_span_exporter, trace_id, second_span)

    assert first.context.span_id == second.context.span_id


def test_different_non_uuid_ids_give_different_otel_ids() -> None:
    # Each id is a temporary that is freed right after the conversion,
    # as when each request opens a Trace with its own conversation id
    converted = [_try_id_to_int_conversion(_make_chat_id(number)) for number in range(200)]

    assert len(set(converted)) == len(converted)
