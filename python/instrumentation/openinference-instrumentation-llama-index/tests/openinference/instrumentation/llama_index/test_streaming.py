import asyncio
import time
from contextvars import ContextVar
from typing import Any, AsyncGenerator, Generator, cast

import pytest
from llama_index.core.base.llms.types import (
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
    LLMMetadata,
)
from llama_index.core.base.response.schema import AsyncStreamingResponse, StreamingResponse
from llama_index.core.instrumentation import get_dispatcher  # type: ignore[attr-defined]
from llama_index.core.llms import ChatMessage, CustomLLM
from llama_index.core.llms.callbacks import llm_completion_callback
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

dispatcher = get_dispatcher(__name__)


@pytest.mark.parametrize("separate_trace", [False, True])
@pytest.mark.parametrize("completion", ["exhaust", "error", "close", "cancel", "throw"])
def test_async_response_context(
    completion: str,
    separate_trace: bool,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LlamaIndexInstrumentor().instrument(
        tracer_provider=tracer_provider, separate_trace_from_runtime_context=separate_trace
    )
    state: ContextVar[str] = ContextVar("producer_state", default="consumer")

    async def run() -> None:
        entered = asyncio.Event()

        @dispatcher.span
        async def child() -> None:
            await asyncio.sleep(0)
            if completion == "cancel":
                entered.set()
                await asyncio.Event().wait()
            if completion == "error":
                raise ValueError("stream failed")

        async def tokens(label: str) -> AsyncGenerator[str, None]:
            token = state.set(label)
            try:
                await asyncio.sleep(0)
                yield label
                assert state.get() == label
                await child()
                yield "!"
            finally:
                await asyncio.sleep(0)
                assert state.get() == label
                state.reset(token)

        @dispatcher.span
        def query(label: str) -> AsyncStreamingResponse:
            return AsyncStreamingResponse(response_gen=tokens(label))

        streams = [query(label).response_gen for label in ("first", "second")]
        for label, stream in zip(("first", "second"), streams):
            assert await stream.__anext__() == label
            assert state.get() == "consumer"
            assert not trace_api.get_current_span().get_span_context().is_valid
        with tracer_provider.get_tracer(__name__).start_as_current_span("unrelated"):
            pass
        for stream in streams:
            if completion == "close":
                await stream.aclose()
            elif completion == "cancel":
                entered.clear()

                async def consume() -> str:
                    return await stream.__anext__()

                task = asyncio.create_task(consume())
                await entered.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif completion in ("error", "throw"):
                with pytest.raises(ValueError, match="stream failed"):
                    if completion == "throw":
                        await stream.athrow(ValueError("stream failed"))
                    else:
                        await stream.__anext__()
            else:
                assert await stream.asend(None) == "!"
                assert [token async for token in stream] == []
            await stream.aclose()
            with pytest.raises(StopAsyncIteration):
                await stream.__anext__()
            assert state.get() == "consumer"
            assert not trace_api.get_current_span().get_span_context().is_valid

    asyncio.run(run())
    spans = in_memory_span_exporter.get_finished_spans()
    queries = [span for span in spans if span.name.endswith("query")]
    children = [span for span in spans if span.name.endswith("child")]
    assert len(queries) == 2
    assert len(children) == (0 if completion in ("close", "throw") else 2)
    assert len(spans) == len(queries) + len(children) + 1
    assert len({span.context.trace_id for span in queries}) == 2
    assert next(span for span in spans if span.name == "unrelated").parent is None
    for query in queries:
        assert query.status.status_code == (
            trace_api.StatusCode.ERROR
            if completion in ("error", "cancel", "throw")
            else trace_api.StatusCode.OK
        )
    for child in children:
        query = next(span for span in queries if span.context.trace_id == child.context.trace_id)
        assert child.parent is not None
        assert child.parent.span_id == query.context.span_id
        assert query.start_time is not None and query.end_time is not None
        assert child.start_time is not None and child.end_time is not None
        assert query.start_time <= child.start_time <= child.end_time <= query.end_time


@pytest.mark.parametrize("completion", ["exhaust", "error", "close", "throw"])
def test_sync_response_context(
    completion: str,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    state: ContextVar[str] = ContextVar("producer_state", default="consumer")

    @dispatcher.span
    def child() -> None:
        if completion == "error":
            raise ValueError("stream failed")

    def tokens(label: str) -> Generator[str, None, None]:
        token = state.set(label)
        try:
            yield label
            assert state.get() == label
            child()
            yield "!"
        finally:
            assert state.get() == label
            state.reset(token)

    @dispatcher.span
    def query(label: str) -> StreamingResponse:
        return StreamingResponse(response_gen=tokens(label))

    streams = [cast(Any, query(label).response_gen) for label in ("first", "second")]
    for label, stream in zip(("first", "second"), streams):
        assert next(stream) == label
        assert state.get() == "consumer"
        assert not trace_api.get_current_span().get_span_context().is_valid
    for stream in streams:
        if completion == "close":
            stream.close()
        elif completion in ("error", "throw"):
            with pytest.raises(ValueError, match="stream failed"):
                if completion == "throw":
                    stream.throw(ValueError("stream failed"))
                else:
                    next(stream)
        else:
            assert stream.send(None) == "!"
            assert list(stream) == []
        stream.close()
        assert state.get() == "consumer"
        assert not trace_api.get_current_span().get_span_context().is_valid

    spans = in_memory_span_exporter.get_finished_spans()
    queries = [span for span in spans if span.name.endswith("query")]
    children = [span for span in spans if span.name.endswith("child")]
    assert len(queries) == 2
    assert len(children) == (0 if completion in ("close", "throw") else 2)
    assert len(spans) == len(queries) + len(children)
    assert len({span.context.trace_id for span in queries}) == 2
    for query_span in queries:
        assert query_span.status.status_code == (
            trace_api.StatusCode.ERROR
            if completion in ("error", "throw")
            else trace_api.StatusCode.OK
        )
    for child_span in children:
        query_span = next(
            span for span in queries if span.context.trace_id == child_span.context.trace_id
        )
        assert child_span.parent is not None
        assert child_span.parent.span_id == query_span.context.span_id


class _StreamingLLM(CustomLLM):
    last_token_at: int = 0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata()

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        return CompletionResponse(text="ab")

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        def gen() -> CompletionResponseGen:
            text = ""
            for delta in "ab":
                time.sleep(0.01)
                text += delta
                self.last_token_at = time.time_ns()
                yield CompletionResponse(text=text, delta=delta)

        return gen()

    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        async def gen() -> CompletionResponseAsyncGen:
            text = ""
            for delta in "ab":
                await asyncio.sleep(0.01)
                text += delta
                self.last_token_at = time.time_ns()
                yield CompletionResponse(text=text, delta=delta)

        return gen()


@pytest.mark.parametrize("is_async", [False, True])
def test_streamed_llm_span_ends_after_last_token(
    is_async: bool,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    llm = _StreamingLLM()

    async def consume() -> None:
        async for _ in await llm.astream_complete("hi"):
            pass

    if is_async:
        asyncio.run(consume())
    else:
        for _ in llm.stream_complete("hi"):
            pass

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.end_time is not None
    assert span.end_time >= llm.last_token_at
    assert any(event.name == "First Token Stream Event" for event in span.events)
    assert all(event.timestamp <= span.end_time for event in span.events)


def test_streamed_llm_parent_span_ends_after_last_token(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    llm = _StreamingLLM()

    # CustomLLM.stream_chat streams over stream_complete, so the chat span waits on its child.
    for _ in llm.stream_chat([ChatMessage(role="user", content="hi")]):
        pass

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    parent = next(span for span in spans if span.parent is None)
    child = next(span for span in spans if span.parent is not None)
    assert child.parent is not None and child.parent.span_id == parent.context.span_id
    assert parent.end_time is not None and child.end_time is not None
    assert parent.end_time >= child.end_time >= llm.last_token_at


class _FailingStreamingLLM(_StreamingLLM):
    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        def gen() -> CompletionResponseGen:
            time.sleep(0.01)
            self.last_token_at = time.time_ns()
            yield CompletionResponse(text="a", delta="a")
            time.sleep(0.01)
            raise ValueError("stream failed")

        return gen()


def test_streamed_llm_span_ends_after_stream_error(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    llm = _FailingStreamingLLM()

    with pytest.raises(ValueError, match="stream failed"):
        for _ in llm.stream_complete("hi"):
            pass

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert span.end_time is not None
    assert span.end_time >= llm.last_token_at
    exception = next(event for event in span.events if event.name == "exception")
    assert exception.timestamp <= span.end_time


def test_openai_responses_token_counts_chat_and_stream_chat(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """OpenAIResponses records prompt/completion/total and cache/reasoning details for chat & stream_chat (#4575)."""
    from unittest.mock import patch

    from llama_index.core.base.llms.types import ChatMessage
    from llama_index.llms.openai import OpenAIResponses
    from openai.resources.responses import Responses
    from openai.types.responses import Response, ResponseCompletedEvent

    from openinference.semconv.trace import SpanAttributes

    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)

    response = Response.model_validate(
        {
            "id": "resp_1",
            "created_at": 0,
            "model": "gpt-5-mini",
            "object": "response",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Paris.", "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1200,
                "output_tokens": 980,
                "total_tokens": 2180,
                "input_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 128},
                "output_tokens_details": {"reasoning_tokens": 900},
            },
        }
    )
    events = [
        ResponseCompletedEvent(type="response.completed", response=response, sequence_number=0)
    ]

    llm = OpenAIResponses(model="gpt-5-mini", api_key="sk-fake")
    messages = [ChatMessage(role="user", content="Capital of France?")]
    with patch.object(Responses, "create", return_value=response):
        llm.chat(messages)
    with patch.object(Responses, "create", return_value=iter(events)):
        for _ in llm.stream_chat(messages):
            pass

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        attrs = dict(span.attributes or {})
        assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 1200
        assert attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 980
        assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 2180
        assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 1024
        assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE] == 128
        assert attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] == 900
