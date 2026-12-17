import asyncio
import contextvars
from typing import Any, Generator

import pytest
from crewai import Agent, Crew, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.experimental.agent_executor import AgentExecutor
from crewai.flow.flow import Flow, listen, start  # type: ignore[import-untyped, unused-ignore]
from crewai.tools import BaseTool  # type: ignore[import-untyped, unused-ignore]
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, Field

from openinference.instrumentation import suppress_tracing
from openinference.instrumentation.crewai import CrewAIInstrumentor

from ._scenarios import _get_test_llm

_TOOL_CONTEXT_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "tool_context_var", default="unset"
)


class _NoArgs(BaseModel):
    url: str = Field(..., description="The website URL to scrape")


class _ContextVarSettingTool(BaseTool):  # type: ignore[misc, unused-ignore]
    """Tool that records its result in a ContextVar, like a tool setting a request-scoped value."""

    name: str = "scrape_website"
    description: str = "Scrape text content from a website URL"
    args_schema: type[BaseModel] = _NoArgs

    def _run(self, url: str = "http://quotes.toscrape.com/", **kwargs: Any) -> str:
        _TOOL_CONTEXT_VAR.set("set-by-tool")
        return "scraped text"


def _agent(**kwargs: Any) -> Agent:
    return Agent(
        role="Helpful Assistant",
        goal="Answer questions clearly and concisely",
        backstory="You are a helpful assistant.",
        allow_delegation=False,
        llm=_get_test_llm(),
        **kwargs,
    )


def _task(agent: Agent, **kwargs: Any) -> Task:
    return Task(
        description="What is 2+2?",
        expected_output="The answer.",
        agent=agent,
        **kwargs,
    )


def _span_names(exporter: InMemorySpanExporter) -> list[str]:
    return [span.name for span in exporter.get_finished_spans()]


@pytest.mark.vcr
@pytest.mark.default_cassette("simple_completion")
def test_async_execution_task_thread_honors_suppress_tracing(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-BVPVTEJN: Task(async_execution=True) thread drops suppress_tracing."""
    agent = _agent()
    task = _task(agent, async_execution=True)
    crew = Crew(agents=[agent], tasks=[task])

    with suppress_tracing():
        crew.kickoff()

    assert _span_names(in_memory_span_exporter) == []


@pytest.mark.vcr
@pytest.mark.default_cassette("simple_completion")
def test_async_execution_task_span_is_child_of_crew_span(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-BVPVTEJN: the Task(async_execution=True) thread keeps the caller's parent span."""
    agent = _agent()
    crew = Crew(agents=[agent], tasks=[_task(agent, async_execution=True)])

    crew.kickoff()

    spans = in_memory_span_exporter.get_finished_spans()
    crew_span = next(span for span in spans if span.name.endswith(".kickoff"))
    task_span = next(span for span in spans if span.name.endswith("._execute_core"))
    assert task_span.parent is not None
    assert task_span.parent.span_id == crew_span.context.span_id


@pytest.mark.vcr
@pytest.mark.default_cassette("streaming_completion")
def test_streaming_crew_thread_honors_suppress_tracing(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-BVPVTEJN: Crew(stream=True) re-enters kickoff on a thread that drops suppress."""
    agent = _agent()
    crew = Crew(agents=[agent], tasks=[_task(agent)], stream=True)

    with suppress_tracing():
        streaming_output = crew.kickoff()
        for _ in streaming_output:
            pass

    assert _span_names(in_memory_span_exporter) == []


def test_flow_kickoff_in_running_loop_honors_suppress_tracing(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-BVPVTEJN: Flow.kickoff in a running loop hops to a pool thread dropping suppress."""

    class TwoStepFlow(Flow[Any]):  # type: ignore[misc, unused-ignore]
        @start()  # type: ignore[misc, unused-ignore]
        def step_one(self) -> str:
            return "one"

        @listen(step_one)  # type: ignore[misc, unused-ignore]
        def step_two(self, previous: str) -> str:
            return f"{previous} two"

    async def main() -> None:
        with suppress_tracing():
            TwoStepFlow().kickoff()

    asyncio.run(main())

    assert _span_names(in_memory_span_exporter) == []


@pytest.mark.vcr
@pytest.mark.default_cassette("parallel_tool_calls_then_answer")
def test_experimental_agent_executor_tool_pool_honors_suppress_tracing(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-BVPVTEJN: AgentExecutor runs parallel tool calls on pool threads (no suppress)."""
    agent = _agent(
        tools=[_ContextVarSettingTool()],
        max_iter=3,
        max_retry_limit=0,
        executor_class=AgentExecutor,
    )
    crew = Crew(agents=[agent], tasks=[_task(agent)])

    with suppress_tracing():
        crew.kickoff()

    assert _span_names(in_memory_span_exporter) == []


def _guardrail_sees_context_var_set_by_tool() -> list[str]:
    seen_by_guardrail: list[str] = []

    def guardrail(output: Any) -> tuple[bool, Any]:
        seen_by_guardrail.append(_TOOL_CONTEXT_VAR.get())
        return True, output

    agent = _agent(tools=[_ContextVarSettingTool()], max_iter=3, max_retry_limit=0)
    task = _task(agent, guardrail=guardrail)
    contextvars.copy_context().run(Crew(agents=[agent], tasks=[task]).kickoff)
    return seen_by_guardrail


@pytest.mark.vcr
@pytest.mark.default_cassette("tool_call_then_answer_twice")
def test_context_var_set_by_tool_is_visible_after_agent_run(
    tracer_provider: trace_api.TracerProvider,
) -> None:
    """ANT-2026-5XV1EHRO: ContextVar values set by a tool are lost (copied context).

    Whether CrewAI itself carries the value from the tool to the guardrail depends on its
    version: newer releases run tools in a copied context of their own. The same run is
    made uninstrumented first, and the test is skipped where CrewAI alone loses the value,
    since the instrumentor's effect cannot be observed there.
    """
    CrewAIInstrumentor().uninstrument()
    try:
        uninstrumented = _guardrail_sees_context_var_set_by_tool()
    finally:
        CrewAIInstrumentor().instrument(tracer_provider=tracer_provider)
    if uninstrumented != ["set-by-tool"]:
        pytest.skip(
            f"this CrewAI version loses the value without instrumentation: {uninstrumented}"
        )
    instrumented = _guardrail_sees_context_var_set_by_tool()

    assert instrumented == ["set-by-tool"]


@pytest.fixture()
def event_listener_instrumented(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Generator[None, None, None]:
    with crewai_event_bus.scoped_handlers():
        instrumentor = CrewAIInstrumentor()
        instrumentor.instrument(tracer_provider=tracer_provider, use_event_listener=True)
        in_memory_span_exporter.clear()
        try:
            yield
        finally:
            crewai_event_bus.flush(timeout=10.0)
            instrumentor.uninstrument()
            in_memory_span_exporter.clear()


@pytest.mark.no_autoinstrument
@pytest.mark.vcr
@pytest.mark.default_cassette("simple_completion")
def test_event_listener_run_after_cancelled_akickoff_stays_in_callers_trace(
    event_listener_instrumented: None,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """ANT-2026-5ZKZO5HP: a cancelled akickoff leaves its event ids on the scope stack.

    A worker runs each job under a span of its own and cancels one job's akickoff. The
    next job's crew span must sit in that job's trace, not in the cancelled job's trace.
    """
    tracer = tracer_provider.get_tracer(__name__)

    async def never_finishes(_: Any) -> None:
        await asyncio.sleep(3600)

    async def main() -> None:
        with tracer.start_as_current_span("cancelled-job"):
            slow_agent = _agent(step_callback=never_finishes)
            slow_crew = Crew(agents=[slow_agent], tasks=[_task(slow_agent)])
            asyncio.get_running_loop().call_later(1.0, asyncio.current_task().cancel)  # type: ignore[union-attr]
            with pytest.raises(asyncio.CancelledError):
                await slow_crew.akickoff()

        with tracer.start_as_current_span("next-job"):
            agent = _agent()
            await Crew(agents=[agent], tasks=[_task(agent)]).akickoff()

    asyncio.run(main())
    crewai_event_bus.flush(timeout=10.0)

    spans: list[ReadableSpan] = list(in_memory_span_exporter.get_finished_spans())
    next_job = next(span for span in spans if span.name == "next-job")
    crew_spans = [span for span in spans if span.name.endswith(".kickoff")]
    assert len(crew_spans) == 1, [span.name for span in spans]
    assert crew_spans[0].parent is not None
    assert crew_spans[0].parent.span_id == next_job.context.span_id
    assert crew_spans[0].context.trace_id == next_job.context.trace_id
