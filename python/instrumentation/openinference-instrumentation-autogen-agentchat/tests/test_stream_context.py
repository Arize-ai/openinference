import asyncio
import gc
from typing import Any, AsyncGenerator, Awaitable, Callable, Optional, Sequence

import pytest
from autogen_agentchat.agents import AssistantAgent, BaseChatAgent
from autogen_agentchat.base import Response
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.messages import BaseChatMessage, TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import CancellationToken
from autogen_core.models import UserMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.replay import ReplayChatCompletionClient
from openai.types.chat import ChatCompletionChunk
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.autogen_agentchat._wrappers import (
    _BaseGroupChatRunStreamWrapper,
    _SpanStream,
)

_MESSAGES = [TextMessage(content="hello", source="user")]


class _EchoAgent(BaseChatAgent):
    def __init__(self) -> None:
        super().__init__("echo", "echoes")

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        return (TextMessage,)

    async def on_messages(
        self, messages: Sequence[BaseChatMessage], cancellation_token: CancellationToken
    ) -> Response:
        return Response(chat_message=TextMessage(content="echo", source=self.name))

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        return None


def _assistant_stream() -> AsyncGenerator[Any, None]:
    agent = AssistantAgent("a", model_client=ReplayChatCompletionClient(["one", "two"]))
    return agent.on_messages_stream(_MESSAGES, CancellationToken())


def _base_chat_agent_stream() -> AsyncGenerator[Any, None]:
    return _EchoAgent().on_messages_stream(_MESSAGES, CancellationToken())


def _team_stream() -> AsyncGenerator[Any, None]:
    agent = AssistantAgent("a", model_client=ReplayChatCompletionClient(["one", "two", "three"]))
    team = RoundRobinGroupChat([agent], termination_condition=MaxMessageTermination(3))
    return team.run_stream(task="go")


def _model_client_stream() -> AsyncGenerator[Any, None]:
    deltas: list[dict[str, Any]] = [{"content": "he"}, {"content": "llo"}, {}]
    chunks = [
        ChatCompletionChunk.model_validate(
            {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o",
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": "stop" if not delta else None}
                ],
            }
        )
        for delta in deltas
    ]

    async def create(*args: Any, **kwargs: Any) -> AsyncGenerator[ChatCompletionChunk, None]:
        async def stream() -> AsyncGenerator[ChatCompletionChunk, None]:
            for chunk in chunks:
                yield chunk

        return stream()

    client = OpenAIChatCompletionClient(model="gpt-4o", api_key="test")
    client._client.chat.completions.create = create  # type: ignore[method-assign,assignment]
    return client.create_stream([UserMessage(content="hi", source="user")])


_STREAMS: dict[str, Callable[[], AsyncGenerator[Any, None]]] = {
    "AssistantAgent.on_messages_stream": _assistant_stream,
    "BaseChatAgent.on_messages_stream": _base_chat_agent_stream,
    "RoundRobinGroupChat.run_stream": _team_stream,
    "OpenAIChatCompletionClient.create_stream": _model_client_stream,
}


async def _read_all(stream: AsyncGenerator[Any, None]) -> None:
    async for _ in stream:
        pass


async def _abandon(stream: AsyncGenerator[Any, None]) -> None:
    async for _ in stream:
        break


async def _close_early(stream: AsyncGenerator[Any, None]) -> None:
    await stream.__anext__()
    await stream.aclose()


async def _raise_in_loop(stream: AsyncGenerator[Any, None]) -> None:
    with pytest.raises(ZeroDivisionError):
        async for _ in stream:
            1 / 0


_READERS: dict[str, Callable[[AsyncGenerator[Any, None]], Awaitable[None]]] = {
    "reads everything": _read_all,
    "abandons the stream": _abandon,
    "closes the stream early": _close_early,
    "raises in the loop": _raise_in_loop,
}


def _current_span_id() -> int:
    return trace_api.get_current_span().get_span_context().span_id


@pytest.fixture(params=list(_STREAMS))
def open_stream(request: pytest.FixtureRequest) -> Callable[[], AsyncGenerator[Any, None]]:
    return _STREAMS[request.param]


@pytest.mark.parametrize("reader", list(_READERS))
async def test_work_after_a_stream_is_not_traced_under_it(
    reader: str,
    open_stream: Callable[[], AsyncGenerator[Any, None]],
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    await _READERS[reader](open_stream())
    tracer.start_span("right after").end()
    gc.collect()
    await asyncio.sleep(0.05)
    tracer.start_span("later").end()

    spans = {span.name: span for span in in_memory_span_exporter.get_finished_spans()}
    assert spans["right after"].parent is None
    assert spans["later"].parent is None
    assert "Failed to detach context" not in caplog.text
    roots = [name for name, span in spans.items() if span.parent is None]
    assert len(roots) == 3, "the stream's own span never ended"


async def test_reader_sees_the_span_it_opened_itself(
    open_stream: Callable[[], AsyncGenerator[Any, None]],
    tracer_provider: trace_api.TracerProvider,
) -> None:
    with tracer_provider.get_tracer(__name__).start_as_current_span("request") as request_span:
        request_id = request_span.get_span_context().span_id
        async for _ in open_stream():
            assert _current_span_id() == request_id
        assert _current_span_id() == request_id


async def test_team_agent_and_request_spans_stay_nested(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with tracer_provider.get_tracer(__name__).start_as_current_span("request"):
        await _read_all(_team_stream())

    spans = in_memory_span_exporter.get_finished_spans()
    names = {span.context.span_id: span.name for span in spans}
    parents = {span.name: names[span.parent.span_id] for span in spans if span.parent}
    assert parents["RoundRobinGroupChat.run_stream"] == "request"
    assert "a.on_messages_stream" in parents
    assert len({span.context.trace_id for span in spans}) == 1


async def test_two_streams_read_in_turns_get_a_trace_each(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    left, right = _assistant_stream(), _assistant_stream()
    await left.__anext__()
    await right.__anext__()
    await _read_all(left)
    await _read_all(right)

    roots = [s for s in in_memory_span_exporter.get_finished_spans() if s.parent is None]
    assert len({span.context.trace_id for span in roots}) == len(roots) == 2


async def test_model_failure_is_still_recorded_on_the_agent_span(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = AssistantAgent("a", model_client=ReplayChatCompletionClient([]))
    with pytest.raises(ValueError):
        await _read_all(agent.on_messages_stream(_MESSAGES, CancellationToken()))

    spans = {span.name: span for span in in_memory_span_exporter.get_finished_spans()}
    assert [event.name for event in spans["a.on_messages_stream"].events] == ["exception"]
    assert _current_span_id() == trace_api.INVALID_SPAN_ID


class _ClosableSource:
    def __init__(self) -> None:
        self.closed_under: Optional[int] = None

    async def items(self) -> AsyncGenerator[int, None]:
        try:
            yield 1
            yield 2
        finally:
            self.closed_under = _current_span_id()


async def test_leaving_the_block_closes_the_source_under_the_span_and_ends_it(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    source = _ClosableSource()
    span = tracer_provider.get_tracer(__name__).start_span("source")
    async with _SpanStream(span, source.items) as items:
        async for _ in items:
            break
        assert source.closed_under is None
    assert source.closed_under == span.get_span_context().span_id
    assert [s.name for s in in_memory_span_exporter.get_finished_spans()] == ["source"]


async def test_run_stream_failing_at_the_call_still_ends_its_span(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    def run_stream(task: str) -> AsyncGenerator[Any, None]:
        raise RuntimeError("no team")

    wrapper = _BaseGroupChatRunStreamWrapper(tracer=tracer_provider.get_tracer(__name__))
    with pytest.raises(RuntimeError, match="no team"):
        await _read_all(wrapper(run_stream, object(), (), {"task": "go"}))  # type: ignore[arg-type]

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert [event.name for event in span.events] == ["exception"]
    assert _current_span_id() == trace_api.INVALID_SPAN_ID


async def test_context_set_by_the_reader_between_items_reaches_the_source(
    tracer_provider: trace_api.TracerProvider,
) -> None:
    async def source() -> AsyncGenerator[Any, None]:
        yield context_api.get_value("tenant")
        yield context_api.get_value("tenant")

    span = tracer_provider.get_tracer("test").start_span("stream")
    async with _SpanStream(span, source) as items:
        assert await items.__anext__() is None
        token = context_api.attach(context_api.set_value("tenant", "acme"))
        try:
            assert await items.__anext__() == "acme"
        finally:
            context_api.detach(token)
