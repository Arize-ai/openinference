"""Work agno hands to an agent's or team's background thread pool runs in the caller's context.

Agno creates user memories on Agent/Team.background_executor. Without the caller's context, the
memory manager's model call ignores suppress_tracing() and is exported as its own trace.
"""

import json
from typing import Any, Generator, List

import httpx
import pytest
from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.memory.manager import MemoryManager
from agno.models.openai.chat import OpenAIChat
from agno.team import Team
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import suppress_tracing, using_session
from openinference.instrumentation.agno import AgnoInstrumentor
from openinference.semconv.trace import SpanAttributes


@pytest.fixture()
def span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def instrumented(span_exporter: InMemorySpanExporter) -> Generator[None, None, None]:
    provider = TracerProvider(resource=Resource(attributes={}))
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    AgnoInstrumentor().instrument(tracer_provider=provider)
    yield
    AgnoInstrumentor().uninstrument()


def _model(requests: List[Any]) -> OpenAIChat:
    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        message = {"role": "assistant", "content": "noted"}
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    # The memory manager deep-copies its model, which drops http_client but keeps
    # client_params, so the mock transport is passed there.
    client = httpx.Client(transport=httpx.MockTransport(reply))
    return OpenAIChat(id="gpt-4o-mini", api_key="fake", client_params={"http_client": client})


def _agent(requests: List[Any]) -> Agent:
    return Agent(
        name="MemoryAgent",
        model=_model(requests),
        memory_manager=MemoryManager(model=_model(requests)),
        db=InMemoryDb(),  # type: ignore[no-untyped-call]
        update_memory_on_run=True,
        telemetry=False,
    )


def test_suppressed_run_exports_no_background_memory_span(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    requests: List[Any] = []
    agent = _agent(requests)

    with suppress_tracing():
        response = agent.run("I like green tea", user_id="u1")

    assert response.content == "noted"
    assert len(requests) == 2, "the memory manager's model call did not run"
    assert span_exporter.get_finished_spans() == ()


def test_suppressed_team_run_exports_no_background_memory_span(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    requests: List[Any] = []
    member = Agent(name="Member", model=_model(requests), telemetry=False)
    team = Team(
        name="MemoryTeam",
        members=[member],
        model=_model(requests),
        memory_manager=MemoryManager(model=_model(requests)),
        db=InMemoryDb(),  # type: ignore[no-untyped-call]
        update_memory_on_run=True,
        telemetry=False,
    )

    with suppress_tracing():
        response = team.run("I like green tea", user_id="u1")

    assert response.content == "noted"
    assert len(requests) == 2, "the memory manager's model call did not run"
    assert span_exporter.get_finished_spans() == ()


def test_background_memory_span_joins_the_run_trace_and_session(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    requests: List[Any] = []
    agent = _agent(requests)

    with using_session("s1"):
        agent.run("I like green tea", user_id="u1")

    assert len(requests) == 2
    spans = span_exporter.get_finished_spans()
    (agent_span,) = [s for s in spans if s.name == "MemoryAgent.run"]
    llm_spans = [s for s in spans if s.name.endswith(".invoke")]
    assert len(llm_spans) == 2
    for span in llm_spans:
        assert span.context.trace_id == agent_span.context.trace_id
        assert dict(span.attributes or {})[SpanAttributes.SESSION_ID] == "s1"
