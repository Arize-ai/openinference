"""Tests that TraceConfig hiding and secret handling hold for CrewAI spans.

Every test drives real CrewAI code through `CrewAIInstrumentor` and inspects the finished spans
from the in-memory exporter. LLM traffic is answered by the existing
`test_crewai_instrumentation_with_agent` cassette (VCR matches on method and URI, so the
request body does not need to match; the cassette holds a single completion).
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from crewai import LLM, Agent, Crew, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.flow.flow import Flow, start  # type: ignore[import-untyped, unused-ignore]
from crewai.mcp import MCPServerHTTP  # type: ignore[import-untyped, unused-ignore]
from crewai.tools import BaseTool  # type: ignore[import-untyped, unused-ignore]
from mcp.server.fastmcp import FastMCP
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, Field

from openinference.instrumentation import TraceConfig, using_trace_config
from openinference.instrumentation.crewai import CrewAIInstrumentor
from openinference.semconv.trace import OpenInferenceSpanKindValues

from ._scenarios import MockScrapeWebsiteTool, _get_test_llm
from ._span_helpers import OUTPUT_VALUE, get_spans_by_kind

pytestmark = pytest.mark.no_autoinstrument

CASSETTE = "test_crewai_instrumentation_with_agent"
SECRET = "sk-canary-0123456789abcdef"
MCP_SECRET = "Bearer mcp-canary-0123456789abcdef"
CARD_NUMBER = "4111-1111-1111-1111"
TOOL_DESCRIPTION = "Looks up the billing record for the canary-tool-description"


@pytest.fixture(scope="module")
def vcr_cassette_dir() -> str:
    return str(Path(__file__).with_name("cassettes") / "test_instrumentor")


@pytest.fixture(scope="module")
def vcr_config(vcr_config: dict[str, Any]) -> dict[str, Any]:
    # Let the local MCP server through; only the OpenAI traffic is replayed.
    return {**vcr_config, "ignore_hosts": ["localhost", "127.0.0.1"]}


@pytest.fixture(scope="module")
def mcp_server_url() -> Iterator[str]:
    """A local streamable-HTTP MCP server that rejects requests without `MCP_SECRET`."""
    mcp = FastMCP("canary")

    @mcp.tool()  # type: ignore[misc, unused-ignore]
    def ping() -> str:
        return "pong"

    app = mcp.streamable_http_app()

    async def authenticated_app(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != (
            MCP_SECRET.encode()
        ):
            await send({"type": "http.response.start", "status": 401, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(authenticated_app, host="127.0.0.1", port=port, log_level="critical")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        # CrewAI names MCP tools after the host, and OpenAI names must not start with a digit.
        yield f"http://localhost:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@contextmanager
def _instrumented(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    *,
    use_event_listener: bool = False,
    config: TraceConfig | None = None,
) -> Iterator[None]:
    with crewai_event_bus.scoped_handlers():
        instrumentor = CrewAIInstrumentor()
        instrumentor.instrument(
            tracer_provider=tracer_provider,
            use_event_listener=use_event_listener,
            config=config,
        )
        in_memory_span_exporter.clear()
        try:
            yield
        finally:
            crewai_event_bus.flush(timeout=10.0)
            instrumentor.uninstrument()


def _finished_spans(exporter: InMemorySpanExporter) -> Sequence[ReadableSpan]:
    crewai_event_bus.flush(timeout=10.0)
    return exporter.get_finished_spans()


def _leaks(spans: Sequence[ReadableSpan], needle: str) -> list[str]:
    """Return every span name and attribute that contains `needle`."""
    found = []
    for span in spans:
        if needle in span.name:
            found.append(f"{span.name!r}: span name")
        for key, value in (span.attributes or {}).items():
            if needle in str(value):
                found.append(f"{span.name!r}: {key}={str(value)[:200]!r}")
    return found


class _LookupSchema(BaseModel):
    query: str = Field(..., description="What to look up")


class _SecretTool(BaseTool):  # type: ignore[misc, unused-ignore]
    name: str = "billing_lookup"
    description: str = TOOL_DESCRIPTION
    args_schema: type[BaseModel] = _LookupSchema
    api_key: str = ""

    def _run(self, query: str = "", **kwargs: Any) -> str:
        return "no record"


def _make_agent(**kwargs: Any) -> Agent:
    return Agent(
        role="Teller",
        goal="Answer questions clearly and concisely",
        backstory="You are a helpful assistant.",
        allow_delegation=False,
        llm=_get_test_llm(),
        **kwargs,
    )


def _make_crew(agent: Agent) -> Crew:
    task = Task(
        description="Answer the customer message: {message}",
        expected_output="A short reply.",
        agent=agent,
    )
    return Crew(agents=[agent], tasks=[task])


@pytest.mark.vcr
@pytest.mark.default_cassette(CASSETTE)
@pytest.mark.parametrize("vector", ["tool_api_key", "embedder_api_key", "mcp_headers"])
def test_task_execute_core_span_does_not_contain_agent_or_tool_secrets(
    vector: str,
    mcp_server_url: str,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-52NKQH77: credentials on tools, embedders and MCP configs must stay out of spans."""
    secret = SECRET
    agent_kwargs: dict[str, Any] = {}
    if vector == "tool_api_key":
        agent_kwargs["tools"] = [_SecretTool(api_key=SECRET)]
    elif vector == "embedder_api_key":
        agent_kwargs["embedder"] = {
            "provider": "openai",
            "config": {"api_key": SECRET, "model_name": "text-embedding-3-small"},
        }
    else:
        secret = MCP_SECRET
        agent_kwargs["mcps"] = [
            MCPServerHTTP(url=mcp_server_url, headers={"Authorization": MCP_SECRET})
        ]

    agent = _make_agent(**agent_kwargs)
    with _instrumented(tracer_provider, in_memory_span_exporter):
        _make_crew(agent).kickoff(inputs={"message": "hello"})
        spans = _finished_spans(in_memory_span_exporter)

    assert get_spans_by_kind(spans, OpenInferenceSpanKindValues.AGENT.value), "no task span"
    leaks = _leaks(spans, secret)
    assert not leaks, "\n".join(leaks)


@pytest.mark.vcr
@pytest.mark.default_cassette(CASSETTE)
def test_hide_inputs_keeps_inputs_out_of_crew_and_task_output_value(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-A6EPZSJ0: TaskOutput/CrewOutput dumps repeat the inputs in output.value."""
    with _instrumented(
        tracer_provider, in_memory_span_exporter, config=TraceConfig(hide_inputs=True)
    ):
        _make_crew(_make_agent()).kickoff(inputs={"message": CARD_NUMBER})
        spans = _finished_spans(in_memory_span_exporter)

    assert [s for s in spans if s.name.endswith("kickoff")], "no crew span"
    assert [s for s in spans if s.name.endswith("_execute_core")], "no task span"
    leaks = [
        f"{span.name!r}: {str((span.attributes or {})[OUTPUT_VALUE])[:200]!r}"
        for span in spans
        if CARD_NUMBER in str((span.attributes or {}).get(OUTPUT_VALUE, ""))
    ]
    assert not leaks, "\n".join(leaks)


@pytest.mark.vcr
@pytest.mark.default_cassette(CASSETTE)
def test_hide_inputs_keeps_prompt_out_of_agent_kickoff_output_value(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-A6EPZSJ0: the LiteAgentOutput dump repeats the user message in output.value."""
    with _instrumented(
        tracer_provider, in_memory_span_exporter, config=TraceConfig(hide_inputs=True)
    ):
        _make_agent().kickoff(f"My card number is {CARD_NUMBER}")
        spans = _finished_spans(in_memory_span_exporter)

    agent_spans = [s for s in spans if s.name == "Teller.kickoff"]
    assert agent_spans, "no Agent.kickoff span"
    output_value = str((agent_spans[0].attributes or {})[OUTPUT_VALUE])
    assert CARD_NUMBER not in output_value, output_value


@pytest.mark.vcr
@pytest.mark.default_cassette(CASSETTE)
def test_hide_inputs_keeps_kickoff_inputs_out_of_wrapper_mode_crew_attributes(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-JO5J60SW: crew_inputs, kickoff_id and crew_tasks repeat the kickoff inputs."""
    with _instrumented(
        tracer_provider, in_memory_span_exporter, config=TraceConfig(hide_inputs=True)
    ):
        _make_crew(_make_agent()).kickoff(inputs={"message": CARD_NUMBER, "id": CARD_NUMBER})
        spans = _finished_spans(in_memory_span_exporter)

    assert [s for s in spans if s.name.endswith(".kickoff")], "no crew span"
    # output.value is covered by ANT-2026-A6EPZSJ0, so only look at the other attributes.
    leaks = [leak for leak in _leaks(spans, CARD_NUMBER) if f"{OUTPUT_VALUE}=" not in leak]
    assert not leaks, "\n".join(leaks)


def test_hide_inputs_keeps_kickoff_inputs_out_of_wrapper_mode_flow_attributes(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-JO5J60SW: flow_inputs and kickoff_id repeat the flow kickoff inputs."""

    class EchoFlow(Flow[Any]):  # type: ignore[misc, unused-ignore]
        @start()  # type: ignore[misc, unused-ignore]
        def step_one(self) -> str:
            return "done"

    with _instrumented(
        tracer_provider, in_memory_span_exporter, config=TraceConfig(hide_inputs=True)
    ):
        EchoFlow().kickoff(inputs={"message": CARD_NUMBER, "id": CARD_NUMBER})
        spans = _finished_spans(in_memory_span_exporter)

    assert [s for s in spans if s.name.endswith(".kickoff")], "no flow span"
    leaks = _leaks(spans, CARD_NUMBER)
    assert not leaks, "\n".join(leaks)


@pytest.mark.vcr
# One tool call, then the answer; the tool call is answered by `MockScrapeWebsiteTool`.
@pytest.mark.default_cassette("../test_context_propagation/tool_call_then_answer")
@pytest.mark.parametrize("use_event_listener", [False, True], ids=["wrapper", "event_listener"])
def test_hide_inputs_keeps_interpolated_inputs_out_of_names_and_attributes(
    use_event_listener: bool,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-JO5J60SW: CrewAI interpolates kickoff inputs into the agent's role and the task
    description, which end up in span names, graph.node.id, task_description, tool.task_name,
    tool.agent_role and output.value when only hide_inputs is set."""
    agent = Agent(
        role="{message} Teller",
        goal="Answer questions clearly and concisely",
        backstory="You are a helpful assistant.",
        allow_delegation=False,
        llm=_get_test_llm(),
        tools=[MockScrapeWebsiteTool()],
        max_iter=3,
        max_retry_limit=0,
    )
    task = Task(
        description="Call the scrape_website tool for the customer message: {message}",
        expected_output="A short reply.",
        agent=agent,
    )
    with _instrumented(
        tracer_provider,
        in_memory_span_exporter,
        use_event_listener=use_event_listener,
        config=TraceConfig(hide_inputs=True),
    ):
        Crew(agents=[agent], tasks=[task]).kickoff(inputs={"message": CARD_NUMBER})
        spans = _finished_spans(in_memory_span_exporter)

    assert get_spans_by_kind(spans, OpenInferenceSpanKindValues.AGENT.value), "no agent span"
    assert get_spans_by_kind(spans, OpenInferenceSpanKindValues.TOOL.value), "no tool span"
    leaks = _leaks(spans, CARD_NUMBER)
    assert not leaks, "\n".join(leaks)


@pytest.mark.vcr
@pytest.mark.default_cassette(CASSETTE)
def test_using_trace_config_hide_inputs_keeps_kickoff_inputs_out_of_spans(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-JO5J60SW, ANT-2026-A6EPZSJ0: a per-request using_trace_config(hide_inputs=True)
    hides the kickoff inputs as TraceConfig(hide_inputs=True) does."""
    with _instrumented(tracer_provider, in_memory_span_exporter):
        with using_trace_config(hide_inputs=True):
            _make_crew(_make_agent()).kickoff(inputs={"message": CARD_NUMBER, "id": CARD_NUMBER})
        spans = _finished_spans(in_memory_span_exporter)

    assert [s for s in spans if s.name.endswith(".kickoff")], "no crew span"
    leaks = _leaks(spans, CARD_NUMBER)
    assert not leaks, "\n".join(leaks)


def test_hide_inputs_keeps_application_output_fields(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Only CrewAI's own result objects lose their input fields: a model the application
    returns keeps fields that happen to be named like them."""

    class Report(BaseModel):
        name: str
        summary: str

    class ReportFlow(Flow[Any]):  # type: ignore[misc, unused-ignore]
        @start()  # type: ignore[misc, unused-ignore]
        def report(self) -> Report:
            return Report(name="Acme", summary="all good")

    with _instrumented(
        tracer_provider, in_memory_span_exporter, config=TraceConfig(hide_inputs=True)
    ):
        ReportFlow().kickoff()
        spans = _finished_spans(in_memory_span_exporter)

    node_span = next(s for s in spans if s.name.endswith(".report"))
    assert json.loads(str((node_span.attributes or {})[OUTPUT_VALUE])) == {
        "name": "Acme",
        "summary": "all good",
    }


@pytest.mark.vcr
@pytest.mark.default_cassette(CASSETTE)
def test_event_listener_llm_available_functions_does_not_leak_tool_fields(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-NBCY8JF9: llm.available_functions repr()s bound BaseTool methods, api_key too."""
    tool = _SecretTool(api_key=SECRET)
    llm = LLM(model="gpt-4.1-nano", api_key="sk-test", temperature=0)
    with _instrumented(tracer_provider, in_memory_span_exporter, use_event_listener=True):
        llm.call("hello", available_functions={"billing_lookup": tool.run})
        spans = _finished_spans(in_memory_span_exporter)

    assert get_spans_by_kind(spans, OpenInferenceSpanKindValues.LLM.value), "no LLM span"
    leaks = _leaks(spans, SECRET)
    assert not leaks, "\n".join(leaks)
