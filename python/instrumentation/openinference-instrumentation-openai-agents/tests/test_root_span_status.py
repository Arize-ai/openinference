"""Tests that the root (trace-level) span gets ERROR status when the agent run raises."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from agents import (
    Agent,
    ModelSettings,
    OpenAIChatCompletionsModel,
    OpenAIResponsesModel,
    Runner,
    function_tool,
    handoff,
    trace,
)
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, UserError
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai import AsyncOpenAI, InternalServerError
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor


@function_tool
def get_weather(city: str) -> str:
    """Get weather."""
    return f"sunny in {city}"


class _LoopForeverModel(Model):
    """Model that always asks for a tool call, causing MaxTurnsExceeded."""

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        output: list[Any] = [
            ResponseFunctionToolCall(
                type="function_call",
                call_id="call-1",
                name="get_weather",
                arguments='{"city": "London"}',
            )
        ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class _SuccessModel(Model):
    """Model that succeeds on the first turn."""

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        output: list[Any] = [
            ResponseOutputMessage(
                id="m1",
                type="message",
                role="assistant",
                status="completed",
                content=[ResponseOutputText(type="output_text", text="Hello!", annotations=[])],
            )
        ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class _ToolRaisesModel(Model):
    """Model that calls a tool on turn 1 (tool raises), then answers on turn 2."""

    def __init__(self) -> None:
        self._calls = 0

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        self._calls += 1
        if self._calls == 1:
            output: list[Any] = [
                ResponseFunctionToolCall(
                    type="function_call",
                    call_id="call-1",
                    name="get_weather_raises",
                    arguments='{"city": "London"}',
                )
            ]
        else:
            output = [
                ResponseOutputMessage(
                    id="m1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponseOutputText(type="output_text", text="It is sunny.", annotations=[])
                    ],
                )
            ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


@pytest.fixture
def exporter() -> Any:
    _exporter = InMemorySpanExporter()
    provider = trace_sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(_exporter))
    OpenAIAgentsInstrumentor().instrument(tracer_provider=provider)
    yield _exporter
    OpenAIAgentsInstrumentor().uninstrument()


def _root_span(spans: list[ReadableSpan]) -> ReadableSpan:
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1, f"expected 1 root span, got {len(roots)}: {[s.name for s in roots]}"
    return roots[0]


def _openai_client(http_client: httpx.AsyncClient) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test",
        base_url="http://fake/v1",
        max_retries=0,
        http_client=http_client,  # type: ignore[arg-type]
    )


async def test_root_span_is_error_when_max_turns_exceeded(exporter: InMemorySpanExporter) -> None:
    """When MaxTurnsExceeded is raised the root span must be ERROR."""
    agent = Agent(name="helper", model=_LoopForeverModel(), tools=[get_weather])
    with pytest.raises(MaxTurnsExceeded):
        await Runner.run(agent, "hi", max_turns=2)

    spans = list(exporter.get_finished_spans())
    root = _root_span(spans)
    assert root.status.status_code == StatusCode.ERROR, (
        f"root span status should be ERROR, got {root.status.status_code}"
    )


def test_root_span_is_error_when_sync_run_fails(exporter: InMemorySpanExporter) -> None:
    agent = Agent(name="helper", model=_LoopForeverModel(), tools=[get_weather])
    with pytest.raises(MaxTurnsExceeded):
        Runner.run_sync(agent, "hi", max_turns=1)

    assert _root_span(list(exporter.get_finished_spans())).status.status_code == StatusCode.ERROR


async def test_root_span_is_error_when_model_returns_http_500(
    exporter: InMemorySpanExporter,
) -> None:
    """A failed model request must mark the workflow as failed."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(500, json={"error": {"message": "boom"}})
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = _openai_client(http_client)
        agent = Agent(name="helper", model=OpenAIResponsesModel("m", client))
        with pytest.raises(InternalServerError, match="boom"):
            await Runner.run(agent, "hi")

    spans = list(exporter.get_finished_spans())
    assert _root_span(spans).status.status_code == StatusCode.ERROR


async def test_root_span_is_error_when_model_calls_unknown_tool(
    exporter: InMemorySpanExporter,
) -> None:
    agent = Agent(name="helper", model=_ScriptedModel([_tool_call("missing_tool")]))
    with pytest.raises(ModelBehaviorError):
        await Runner.run(agent, "hi")

    spans = list(exporter.get_finished_spans())
    assert _root_span(spans).status.status_code == StatusCode.ERROR


async def test_root_span_is_error_when_streamed_model_returns_http_500(
    exporter: InMemorySpanExporter,
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(500, json={"error": {"message": "boom"}})
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = _openai_client(http_client)
        agent = Agent(name="helper", model=OpenAIResponsesModel("m", client))
        result = Runner.run_streamed(agent, "hi")
        with pytest.raises(InternalServerError, match="boom"):
            async for _ in result.stream_events():
                pass

    spans = list(exporter.get_finished_spans())
    assert _root_span(spans).status.status_code == StatusCode.ERROR


async def test_root_span_is_ok_when_run_succeeds(exporter: InMemorySpanExporter) -> None:
    """A successful run must keep the root span as OK (regression guard)."""
    agent = Agent(name="helper", model=_SuccessModel())
    result = await Runner.run(agent, "hi")
    assert result.final_output == "Hello!"

    spans = list(exporter.get_finished_spans())
    root = _root_span(spans)
    assert root.status.status_code == StatusCode.OK, (
        f"root span status should be OK, got {root.status.status_code}"
    )


async def test_root_span_is_ok_when_run_succeeds_inside_exception_handler(
    exporter: InMemorySpanExporter,
) -> None:
    """An exception already being handled by the caller is not a run failure."""
    agent = Agent(name="helper", model=_SuccessModel())
    try:
        raise ValueError("earlier failure")
    except ValueError:
        result = await Runner.run(agent, "hi")

    assert result.final_output == "Hello!"
    assert _root_span(list(exporter.get_finished_spans())).status.status_code == StatusCode.OK


async def test_root_span_is_ok_when_tool_raises_but_run_succeeds(
    exporter: InMemorySpanExporter,
) -> None:
    """A non-fatal tool error must NOT mark the root span as ERROR."""

    @function_tool
    def get_weather_raises(city: str) -> str:
        """Get weather but always raises."""
        raise RuntimeError("Tool execution failed")

    agent = Agent(name="helper", model=_ToolRaisesModel(), tools=[get_weather_raises])
    result = await Runner.run(agent, "hi")
    assert result.final_output == "It is sunny."

    spans = list(exporter.get_finished_spans())
    root = _root_span(spans)
    assert root.status.status_code == StatusCode.OK, (
        f"root span status should be OK for non-fatal tool error, got {root.status.status_code}"
    )


class _ScriptedModel(Model):
    """Model that returns the given outputs, one turn at a time."""

    def __init__(self, *turns: list[Any]) -> None:
        self._turns = list(turns)

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        return ModelResponse(output=self._turns.pop(0), usage=Usage(), response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="m1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


def _tool_call(name: str, call_id: str = "call-1", arguments: str = "{}") -> Any:
    return ResponseFunctionToolCall(
        type="function_call", call_id=call_id, name=name, arguments=arguments
    )


async def test_root_span_is_ok_when_agent_tool_fails_but_run_succeeds(
    exporter: InMemorySpanExporter,
) -> None:
    """A sub-agent run as a tool that fails is a tool error: the outer run still finishes."""
    sub_agent = Agent(name="sub", model=_LoopForeverModel(), tools=[get_weather])
    agent = Agent(
        name="helper",
        model=_ScriptedModel(
            [_tool_call("sub_tool", arguments='{"input": "hi"}')], [_message("Done.")]
        ),
        tools=[sub_agent.as_tool(tool_name="sub_tool", tool_description="sub", max_turns=1)],
    )
    result = await Runner.run(agent, "hi")
    assert result.final_output == "Done."

    spans = list(exporter.get_finished_spans())
    sub_span = next(s for s in spans if s.name == "sub")
    assert sub_span.status.status_code == StatusCode.ERROR
    assert _root_span(spans).status.status_code == StatusCode.OK


async def test_root_span_is_ok_when_multiple_handoffs_requested(
    exporter: InMemorySpanExporter,
) -> None:
    """The SDK takes the first of several requested handoffs, and the run finishes."""
    first = Agent(name="first", model=_SuccessModel())
    second = Agent(name="second", model=_SuccessModel())
    agent = Agent(
        name="triage",
        model=_ScriptedModel(
            [
                _tool_call("transfer_to_first", call_id="call-1"),
                _tool_call("transfer_to_second", call_id="call-2"),
            ]
        ),
        handoffs=[first, second],
    )
    result = await Runner.run(agent, "hi")
    assert result.final_output == "Hello!"

    assert _root_span(list(exporter.get_finished_spans())).status.status_code == StatusCode.OK


# The root span's status follows how the run ended, not the errors on its child spans: the
# SDK records some errors before it knows whether the run recovers, and some failed runs
# record none.


class _StreamingModel(_ScriptedModel):
    """A scripted model that also streams: each turn closes with a response.completed event.

    A turn given as None closes without one, like a stream that ends early.
    """

    async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        output = self._turns.pop(0)
        if output is None:
            return
        yield ResponseCompletedEvent(
            type="response.completed",
            sequence_number=0,
            response=Response(
                id="r1",
                object="response",
                created_at=0,
                model="scripted",
                status="completed",
                output=output,
                parallel_tool_calls=True,
                tool_choice="auto",
                tools=[],
            ),
        )


class _StreamingLoopForeverModel(_LoopForeverModel):
    async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        response = await self.get_response()
        async for event in _StreamingModel(response.output).stream_response():
            yield event


async def _consume(result: Any) -> None:
    async for _ in result.stream_events():
        pass


def _root_status(exporter: InMemorySpanExporter) -> Any:
    return _root_span(list(exporter.get_finished_spans())).status


async def test_root_span_is_ok_when_max_turns_error_handler_recovers(
    exporter: InMemorySpanExporter,
) -> None:
    """The SDK marks the agent span ERROR, then the handler gives the run its final output."""
    agent = Agent(name="helper", model=_LoopForeverModel(), tools=[get_weather])
    result = await Runner.run(
        agent, "hi", max_turns=1, error_handlers={"max_turns": lambda _: "fallback answer"}
    )
    assert result.final_output == "fallback answer"

    spans = list(exporter.get_finished_spans())
    assert next(s for s in spans if s.name == "helper").status.status_code == StatusCode.ERROR
    assert _root_span(spans).status.status_code == StatusCode.OK


async def test_root_span_is_ok_when_streamed_max_turns_error_handler_recovers(
    exporter: InMemorySpanExporter,
) -> None:
    agent = Agent(name="helper", model=_StreamingLoopForeverModel(), tools=[get_weather])
    result = Runner.run_streamed(
        agent, "hi", max_turns=1, error_handlers={"max_turns": lambda _: "fallback answer"}
    )
    await _consume(result)
    assert result.final_output == "fallback answer"
    assert _root_status(exporter).status_code == StatusCode.OK


async def test_root_span_is_ok_when_streamed_run_succeeds(
    exporter: InMemorySpanExporter,
) -> None:
    agent = Agent(name="helper", model=_StreamingModel([_message("Hello!")]))
    result = Runner.run_streamed(agent, "hi")
    await _consume(result)
    assert result.final_output == "Hello!"
    assert _root_status(exporter).status_code == StatusCode.OK


async def test_root_span_is_error_when_stream_ends_without_final_response(
    exporter: InMemorySpanExporter,
) -> None:
    """The run raises, but the SDK records no error on any span."""
    agent = Agent(name="helper", model=_StreamingModel(None))  # type: ignore[arg-type]
    result = Runner.run_streamed(agent, "hi")
    with pytest.raises(ModelBehaviorError):
        await _consume(result)
    assert _root_status(exporter).status_code == StatusCode.ERROR


async def test_root_span_is_error_when_handoff_input_is_invalid(
    exporter: InMemorySpanExporter,
) -> None:
    """The SDK records this error on the handoff span, then the run raises."""

    class Reason(BaseModel):
        reason: str

    async def on_handoff(ctx: Any, input: Reason) -> None:
        pass

    target = Agent(name="target", model=_SuccessModel())
    agent = Agent(
        name="triage",
        model=_ScriptedModel([_tool_call("transfer_to_target", arguments="not json")]),
        handoffs=[handoff(target, on_handoff=on_handoff, input_type=Reason)],
    )
    with pytest.raises(ModelBehaviorError):
        await Runner.run(agent, "hi")
    assert _root_status(exporter).status_code == StatusCode.ERROR


async def test_root_span_is_error_when_tool_error_is_not_handed_to_model(
    exporter: InMemorySpanExporter,
) -> None:
    """With failure_error_function=None a tool's error ends the run instead of going back
    to the model."""

    @function_tool(failure_error_function=None)
    def fragile(city: str) -> str:
        """Always fails."""
        raise RuntimeError("tool broke")

    agent = Agent(
        name="helper",
        model=_ScriptedModel([_tool_call("fragile", arguments='{"city": "London"}')]),
        tools=[fragile],
    )
    with pytest.raises(UserError):
        await Runner.run(agent, "hi")
    assert _root_status(exporter).status_code == StatusCode.ERROR


async def test_root_span_is_error_when_chat_completions_model_returns_http_500(
    exporter: InMemorySpanExporter,
) -> None:
    """On openai-agents 0.11.0 the chat completions model records no error on any span."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(500, json={"error": {"message": "boom"}})
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = _openai_client(http_client)
        agent = Agent(name="helper", model=OpenAIChatCompletionsModel("m", client))
        with pytest.raises(InternalServerError, match="boom"):
            await Runner.run(agent, "hi")

    status = _root_status(exporter)
    assert status.status_code == StatusCode.ERROR
    assert status.description is not None
    assert status.description.startswith("InternalServerError: ")


async def test_root_span_is_ok_when_model_retry_recovers(
    exporter: InMemorySpanExporter,
) -> None:
    """A failed attempt leaves an ERROR response span, and the retry succeeds."""
    agents_module = pytest.importorskip("agents")
    if not hasattr(agents_module, "ModelRetrySettings"):
        pytest.skip("model retries need a newer openai-agents")
    responses = [
        httpx.Response(500, json={"error": {"message": "boom"}}),
        httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "model": "m",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        ),
    ]
    retry_settings: dict[str, Any] = {
        "retry": agents_module.ModelRetrySettings(
            max_retries=2, policy=agents_module.retry_policies.http_status([500])
        )
    }
    transport = httpx.MockTransport(lambda request: responses.pop(0))
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = _openai_client(http_client)
        agent = Agent(
            name="helper",
            model=OpenAIResponsesModel("m", client),
            # Passed as a dict so the test still type-checks against SDKs without retries.
            model_settings=ModelSettings(**retry_settings),
        )
        result = await Runner.run(agent, "hi")
    assert result.final_output == "Hello!"
    assert _root_status(exporter).status_code == StatusCode.OK


async def test_root_span_follows_how_a_user_trace_ends(
    exporter: InMemorySpanExporter,
) -> None:
    """Under a trace the caller opened, the root span is ERROR only when an exception leaves
    the ``with trace(...)`` block. A failure the caller catches, such as a guardrail
    tripwire followed by a fallback run, leaves it OK."""
    with trace("caught failure"):
        try:
            await Runner.run(
                Agent(name="helper", model=_LoopForeverModel(), tools=[get_weather]),
                "hi",
                max_turns=1,
            )
        except MaxTurnsExceeded:
            await Runner.run(Agent(name="fallback", model=_SuccessModel()), "hi")
    with pytest.raises(MaxTurnsExceeded):
        with trace("uncaught failure"):
            await Runner.run(
                Agent(name="helper", model=_LoopForeverModel(), tools=[get_weather]),
                "hi",
                max_turns=1,
            )

    roots = {s.name: s for s in exporter.get_finished_spans() if s.parent is None}
    assert roots["caught failure"].status.status_code == StatusCode.OK
    assert roots["uncaught failure"].status.status_code == StatusCode.ERROR


# A run that is cancelled or timed out did not raise an ``Exception``: the run itself only
# sees ``CancelledError``. Its root span stays OK.


class _HangingModel(Model):
    """Model whose call never returns, so the run can only end by being cancelled."""

    def __init__(self) -> None:
        self.called = asyncio.Event()

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        self.called.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        self.called.set()
        await asyncio.Event().wait()
        yield None


async def test_root_span_is_ok_when_run_is_cancelled(exporter: InMemorySpanExporter) -> None:
    model = _HangingModel()
    task = asyncio.ensure_future(Runner.run(Agent(name="helper", model=model), "hi"))
    await model.called.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _root_status(exporter).status_code == StatusCode.OK


async def test_root_span_is_ok_when_run_times_out(exporter: InMemorySpanExporter) -> None:
    """The caller gets ``TimeoutError``, but ``asyncio.wait_for`` ends the run by cancelling
    it."""
    model = _HangingModel()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(Runner.run(Agent(name="helper", model=model), "hi"), 0.1)
    assert model.called.is_set()
    assert _root_status(exporter).status_code == StatusCode.OK


async def test_root_span_is_ok_when_streamed_run_is_cancelled(
    exporter: InMemorySpanExporter,
) -> None:
    model = _HangingModel()
    result = Runner.run_streamed(Agent(name="helper", model=model), "hi")
    await model.called.wait()
    result.cancel()
    await _consume(result)
    assert _root_status(exporter).status_code == StatusCode.OK
