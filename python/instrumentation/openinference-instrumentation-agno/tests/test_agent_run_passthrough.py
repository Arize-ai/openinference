"""The instrumentor must not change the result of an agent run.

Naming a bound-method tool must not format its owner, runs inside suppress_tracing() must
return the model's reply, a streamed tool call whose arguments arrive as an object must not
fail the run, and input/output extraction that raises must not fail the run. The model is an
OpenAIChat whose HTTP client is a mock transport.
"""

import json
from typing import Any, Generator, List, Union, cast

import httpx
import pytest
from agno.agent import Agent
from agno.models.openai.chat import OpenAIChat
from agno.run.agent import RunCompletedEvent, RunErrorEvent, RunOutput
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import suppress_tracing
from openinference.instrumentation.agno import AgnoInstrumentor
from openinference.instrumentation.agno._runs_wrapper import (
    _extract_completed_event_output,
    _extract_run_response_output,
)
from openinference.semconv.trace import MessageAttributes, SpanAttributes, ToolCallAttributes


@pytest.fixture()
def span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(span_exporter: InMemorySpanExporter) -> TracerProvider:
    provider = TracerProvider(resource=Resource(attributes={}))
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider


@pytest.fixture()
def instrumented(tracer_provider: TracerProvider) -> Generator[None, None, None]:
    AgnoInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    AgnoInstrumentor().uninstrument()


def _sse(*deltas: Any) -> httpx.Response:
    lines = []
    for index, delta in enumerate(deltas):
        finish = "stop" if index == len(deltas) - 1 else None
        chunk = {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return httpx.Response(200, text="".join(lines), headers={"content-type": "text/event-stream"})


def _text_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream"):
        return _sse({"role": "assistant", "content": "hello"})
    message = {"role": "assistant", "content": "hello"}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return httpx.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [choice],
        },
    )


def _model(handler: Any, is_async: bool) -> OpenAIChat:
    transport = httpx.MockTransport(handler)
    http_client: Union[httpx.Client, httpx.AsyncClient]
    if is_async:
        http_client = httpx.AsyncClient(transport=transport)
    else:
        http_client = httpx.Client(transport=transport)
    return OpenAIChat(id="gpt-4o-mini", api_key="fake", http_client=http_client)


class _Notes:
    """A bound method of this object is used as a tool; formatting the object fails."""

    def __repr__(self) -> str:
        raise RuntimeError("repr must not be called to name a tool")

    def lookup_note(self, topic: str) -> str:
        """Look up a note."""
        return topic


def test_agent_run_with_bound_method_tool_does_not_format_the_tool_owner(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    agent = Agent(
        name="NoteAgent",
        model=_model(_text_reply, is_async=False),
        tools=[_Notes().lookup_note],
        telemetry=False,
    )

    response = agent.run("hi")

    assert response.content == "hello"
    (agent_span,) = [s for s in span_exporter.get_finished_spans() if s.name == "NoteAgent.run"]
    assert list(cast(Any, agent_span.attributes)["agno.tools"]) == ["lookup_note"]


@pytest.mark.parametrize("mode", ["arun", "run_stream", "arun_stream"])
async def test_suppressed_agent_run_still_returns_the_model_reply(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
    mode: str,
) -> None:
    agent = Agent(
        name="QuietAgent",
        model=_model(_text_reply, is_async=mode.startswith("a")),
        telemetry=False,
    )

    with suppress_tracing():
        if mode == "arun":
            content = (await agent.arun("hi")).content
        elif mode == "run_stream":
            content = "".join(str(e.content) for e in agent.run("hi", stream=True) if e.content)
        else:
            content = "".join(
                [str(e.content) async for e in agent.arun("hi", stream=True) if e.content]
            )

    assert content == "hello"
    assert span_exporter.get_finished_spans() == ()


def test_streamed_tool_call_with_dict_arguments_does_not_fail_the_run(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    requests: List[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) > 1:
            return _sse({"role": "assistant", "content": "It is sunny in Paris."})
        # Some OpenAI-compatible servers stream the arguments as a JSON object, not a string.
        function = {"name": "get_weather", "arguments": {"city": "Paris"}}
        tool_call = {"index": 0, "id": "call_1", "type": "function", "function": function}
        return _sse({"role": "assistant", "content": None, "tool_calls": [tool_call]})

    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return f"sunny in {city}"

    agent = Agent(
        name="WeatherAgent",
        model=_model(reply, is_async=False),
        tools=[get_weather],
        telemetry=False,
    )

    events = list(agent.run("weather?", stream=True))

    errors = [e.content for e in events if isinstance(e, RunErrorEvent)]
    assert errors == []
    assert "It is sunny in Paris." in "".join(str(e.content) for e in events if e.content)
    arguments_key = (
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
        f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
    )
    recorded = [
        dict(s.attributes or {})[arguments_key]
        for s in span_exporter.get_finished_spans()
        if arguments_key in (s.attributes or {})
    ]
    assert recorded == ['{"city": "Paris"}']


def test_agent_dict_input_is_recorded_as_compact_json(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    agent = Agent(name="DictAgent", model=_model(_text_reply, is_async=False), telemetry=False)

    agent.run(input={"topic": {"name": "notes"}})

    (agent_span,) = [s for s in span_exporter.get_finished_spans() if s.name == "DictAgent.run"]
    assert dict(agent_span.attributes or {})[SpanAttributes.INPUT_VALUE] == (
        '{"topic": {"name": "notes"}}'
    )


class _Unprintable:
    def __str__(self) -> str:
        raise RuntimeError("cannot format")

    __repr__ = __str__


def test_agent_run_with_input_that_cannot_be_recorded_still_completes(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    agent = Agent(name="OddAgent", model=_model(_text_reply, is_async=False), telemetry=False)

    # json.dumps raises TypeError on the set while input.value is built.
    response = agent.run(input={"tags": {"a"}})

    assert response.content == "hello"
    (agent_span,) = [s for s in span_exporter.get_finished_spans() if s.name == "OddAgent.run"]
    assert dict(agent_span.attributes or {})[SpanAttributes.INPUT_VALUE] == ""


def test_run_output_that_cannot_be_formatted_is_recorded_as_empty() -> None:
    assert _extract_run_response_output(RunOutput(content=_Unprintable())) == ""
    assert _extract_completed_event_output(RunCompletedEvent(content=_Unprintable())) == ""
