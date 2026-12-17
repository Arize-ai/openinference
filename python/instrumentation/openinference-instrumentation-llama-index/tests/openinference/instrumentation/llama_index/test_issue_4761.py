"""Regression tests for the OSS Scanner findings in #4761."""

import json
import os
import signal
import threading
import time
from typing import Any, Iterator, List

import httpx
import pytest
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.chat_engine import SimpleChatEngine
from llama_index.core.memory import ChatSummaryMemoryBuffer
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.openai import OpenAI
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from openinference.instrumentation.llama_index._handler import _Encoder
from openinference.semconv.trace import SpanAttributes


def _sse_body() -> bytes:
    def chunk(delta: Any, finish: Any = None) -> str:
        body = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(body)}\n\n"

    events = [
        chunk({"role": "assistant", "content": ""}),
        chunk({"content": "Par"}),
        chunk({"content": "is."}),
        chunk({}, "stop"),
        "data: [DONE]\n\n",
    ]
    return "".join(events).encode()


def _answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_body())


def _llm(api_key: str = "sk-test") -> OpenAI:
    return OpenAI(
        model="gpt-4o-mini",
        api_key=api_key,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(_answer)),
    )


@pytest.fixture
def instrumented(tracer_provider: TracerProvider) -> Iterator[None]:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    LlamaIndexInstrumentor().uninstrument()


class TestMemoryReprIsNotExported:
    """ANT-2026-XJDD22R1: the chat memory must not be exported through its repr."""

    API_KEY = "sk-issue4761-service-api-key"
    OTHER_USERS_MESSAGE = "bob-secret-message-issue-4761"

    def test_stream_chat_does_not_export_the_memory_repr(
        self,
        instrumented: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        chat_store = SimpleChatStore()
        chat_store.add_message("bob", ChatMessage(role="user", content=self.OTHER_USERS_MESSAGE))
        memory = ChatSummaryMemoryBuffer(
            token_limit=3000,
            llm=_llm(self.API_KEY),
            chat_store=chat_store,
            chat_store_key="alice",
        )
        engine = SimpleChatEngine.from_defaults(llm=_llm(), memory=memory)

        response = engine.stream_chat("Capital of France?")
        assert "".join(response.response_gen) == "Paris."

        spans = in_memory_span_exporter.get_finished_spans()
        assert any(s.name == "StreamingAgentChatResponse.write_response_to_history" for s in spans)
        for span in spans:
            for key, value in (span.attributes or {}).items():
                assert self.API_KEY not in str(value), f"{span.name} {key} leaks the API key"
                assert self.OTHER_USERS_MESSAGE not in str(value), (
                    f"{span.name} {key} leaks another user's chat"
                )

    def test_chat_store_is_encoded_as_a_placeholder(self) -> None:
        chat_store = SimpleChatStore()
        chat_store.add_message("bob", ChatMessage(role="user", content=self.OTHER_USERS_MESSAGE))
        encoded = safe_json_dumps({"chat_store": chat_store}, cls=_Encoder)
        assert json.loads(encoded) == {"chat_store": "<SimpleChatStore object>"}


def _fork_and_run(child: Any, timeout: float = 30) -> int:
    """Run `child` in a forked process; return its exit code (-1 on timeout)."""
    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 2
        try:
            code = child()
        except BaseException:
            code = 2
        finally:
            os._exit(code)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return -1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_streamed_spans_are_released_in_a_forked_child(instrumented: None) -> None:
    """ANT-2026-BNEQS5QG: the export queue must be swept in a process forked after instrument()."""
    handler = LlamaIndexInstrumentor()._span_handler  # type: ignore[attr-defined]
    queue = handler._export_queue

    def streamed_span_is_released() -> bool:
        # A streamed LLM call read to the end, so its span has ended.
        chunks = list(_llm().stream_chat([ChatMessage(role="user", content="Capital of France?")]))
        assert chunks[-1].message.content == "Paris."
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not queue.spans:
                return True
            time.sleep(0.1)
        return False

    # In the process that called instrument(), the sweeper thread releases the span.
    assert streamed_span_is_released()

    # A forked child has the queue but not the sweeper thread, nor the thread that may
    # hold the queue's lock at the time of the fork.
    held, release = threading.Event(), threading.Event()

    def hold_lock() -> None:
        with queue.lock:
            held.set()
            release.wait()

    holder = threading.Thread(target=hold_lock)
    holder.start()
    held.wait()
    try:
        code = _fork_and_run(lambda: 0 if streamed_span_is_released() else 1)
    finally:
        release.set()
        holder.join()
    assert code == 0, "the ended streamed span is never released in the forked child"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_a_forked_child_releases_the_spans_still_streaming_in_the_parent(
    instrumented: None,
) -> None:
    queue = LlamaIndexInstrumentor()._span_handler._export_queue  # type: ignore[attr-defined]
    stream = _llm().stream_chat([ChatMessage(role="user", content="Capital of France?")])
    assert len(queue.spans) == 1
    # The parent ends and exports the span, so the child must neither keep nor end it.
    assert _fork_and_run(lambda: 0 if not queue.spans else 1) == 0
    assert list(stream)[-1].message.content == "Paris."


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_a_forked_child_does_not_sweep_the_queue_of_an_uninstrumented_handler(
    tracer_provider: TracerProvider,
) -> None:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    queue = LlamaIndexInstrumentor()._span_handler._export_queue  # type: ignore[attr-defined]
    LlamaIndexInstrumentor().uninstrument()
    # Guards the fix: no sweeper is restarted for a queue that no longer gets spans.
    assert _fork_and_run(lambda: 1 if queue.sweeper.is_alive() else 0) == 0


class TestUnknownModel:
    """ANT-2026-FHQRX43J: a failing span set-up must not leave the span current."""

    @pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
    def test_unknown_model_does_not_leave_its_span_current(
        self,
        instrumented: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        # Starts with a model name that anthropic>=1 accepts without a temperature, and
        # is not in LlamaIndex's table.
        llm = Anthropic(model="claude-opus-4-7-not-a-real-model", api_key="sk-ant-")
        try:
            response = llm.chat([ChatMessage(role="user", content="Hello!")])
        except ValueError as e:
            # Newer llama-index-core reads the LLM's metadata inside chat() itself.
            assert "Unknown model" in str(e)
        else:
            assert response.message.content

        assert not trace_api.get_current_span().get_span_context().is_valid, (
            "the span of the call is still the current span"
        )
        spans: List[Any] = list(in_memory_span_exporter.get_finished_spans())
        assert [s.name for s in spans] == ["Anthropic.chat"]
        attributes = dict(spans[0].attributes or {})
        assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
        assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "anthropic"
        assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "anthropic"
