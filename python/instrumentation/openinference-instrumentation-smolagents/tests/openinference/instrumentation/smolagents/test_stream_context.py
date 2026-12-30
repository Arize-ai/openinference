import gc
import logging
import threading
from contextvars import ContextVar, copy_context
from typing import Any, Callable, Generator, Optional, Sequence

import pytest
from openai.types.chat import ChatCompletion
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from smolagents import Tool
from smolagents.agents import CodeAgent  # type: ignore[import-untyped]
from smolagents.models import ChatMessage, OpenAIServerModel  # type: ignore[import-untyped]

from openinference.instrumentation import suppress_tracing, using_session
from openinference.semconv.trace import SpanAttributes

_STEP_ONE = """
Thought: First look around.
Code:
```py
print("looking")
```<end_code>
"""

_FINAL = """
Thought: Done.
Code:
```py
final_answer("42")
```<end_code>
"""


class _ScriptedModel:
    def __init__(self, replies: list[str]) -> None:
        self._replies = replies
        self.model_id = "scripted"

    def generate(
        self,
        messages: list[dict[str, Any]],
        stop_sequences: Optional[list[str]] = None,
        grammar: Optional[Any] = None,
        tools_to_call_from: Optional[list[Tool]] = None,
    ) -> Any:
        return ChatMessage(role="assistant", content=self._replies.pop(0))

    __call__ = generate


def _agent(replies: Optional[list[str]] = None, **kwargs: Any) -> CodeAgent:
    return CodeAgent(
        tools=[],
        model=_ScriptedModel(replies or [_STEP_ONE, _FINAL]),
        max_steps=3,
        verbosity_level=-1,
        **kwargs,
    )


def _span(spans: Sequence[ReadableSpan], name: str) -> ReadableSpan:
    (span,) = [s for s in spans if s.name == name]
    return span


@pytest.fixture
def caller_span(tracer_provider: trace_api.TracerProvider) -> Generator[trace_api.Span, None, None]:
    tracer = tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("caller") as span:
        yield span


def _assert_caller_context(caller_span: trace_api.Span) -> None:
    assert trace_api.get_current_span() is caller_span


class TestStreamContext:
    def test_caller_context_is_untouched_between_items(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        for _ in _agent().run("task", stream=True):
            _assert_caller_context(caller_span)
        _assert_caller_context(caller_span)

    @pytest.mark.parametrize("close", [True, False], ids=["close", "drop"])
    def test_abandoned_stream_ends_run_span_and_restores_context(
        self,
        close: bool,
        caller_span: trace_api.Span,
        caplog: pytest.LogCaptureFixture,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        stream = _agent().run("task", stream=True)
        next(stream)
        if close:
            stream.close()
        else:
            del stream
            gc.collect()
        assert not caplog.records
        _assert_caller_context(caller_span)
        spans = in_memory_span_exporter.get_finished_spans()
        run_span = _span(spans, "CodeAgent.run")
        assert run_span.end_time is not None
        assert run_span.parent is not None
        assert run_span.parent.span_id == caller_span.get_span_context().span_id
        assert _span(spans, "Step 1").parent is not None

    def test_close_does_not_raise_when_smolagents_ignores_generator_exit(
        self, caller_span: trace_api.Span
    ) -> None:
        stream = _agent().run("task", stream=True)
        next(stream)
        stream.close()

    def test_step_callback_failing_on_close_still_ends_the_run_span(
        self,
        caller_span: trace_api.Span,
        caplog: pytest.LogCaptureFixture,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        def fail(*args: Any, **kwargs: Any) -> None:
            raise ValueError("callback failed")

        stream = _agent(step_callbacks=[fail]).run("task", stream=True)
        next(stream)
        stream.close()
        _assert_caller_context(caller_span)
        assert _span(in_memory_span_exporter.get_finished_spans(), "CodeAgent.run").end_time
        (record,) = caplog.records
        assert record.getMessage() == "Failed to close the smolagents stream"
        assert record.exc_info is not None
        assert str(record.exc_info[1]) == "callback failed"

    def test_exception_in_consumer_loop_restores_context(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        with pytest.raises(ValueError, match="consumer"):
            for _ in _agent().run("task", stream=True):
                raise ValueError("consumer")
        gc.collect()
        _assert_caller_context(caller_span)
        assert _span(in_memory_span_exporter.get_finished_spans(), "CodeAgent.run").end_time

    def test_stream_that_is_never_iterated_leaves_context_alone(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _agent().run("task", stream=True)
        _assert_caller_context(caller_span)
        del stream
        gc.collect()
        _assert_caller_context(caller_span)

    def test_interleaved_streams_stay_independent(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        first = _agent().run("first", stream=True)
        second = _agent().run("second", stream=True)
        next(first)
        next(second)
        list(first)
        _assert_caller_context(caller_span)
        list(second)
        _assert_caller_context(caller_span)
        run_spans = [
            s for s in in_memory_span_exporter.get_finished_spans() if s.name == "CodeAgent.run"
        ]
        assert len(run_spans) == 2
        for run_span in run_spans:
            assert run_span.parent is not None
            assert run_span.parent.span_id == caller_span.get_span_context().span_id

    def test_stream_iterated_on_another_thread_does_not_leak_into_creator(
        self,
        caller_span: trace_api.Span,
        caplog: pytest.LogCaptureFixture,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        stream = _agent().run("task", stream=True)
        worker = threading.Thread(target=lambda: list(stream))
        with caplog.at_level(logging.ERROR, logger="opentelemetry.context"):
            worker.start()
            worker.join()
        _assert_caller_context(caller_span)
        assert "Failed to detach context" not in caplog.text
        assert _span(in_memory_span_exporter.get_finished_spans(), "CodeAgent.run").end_time

    def test_each_item_can_be_read_in_a_different_context(
        self, caplog: pytest.LogCaptureFixture, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _agent().run("task", stream=True)
        with caplog.at_level(logging.ERROR, logger="opentelemetry.context"):
            while copy_context().run(next, stream, None) is not None:
                pass
        assert "Failed to detach context" not in caplog.text
        spans = in_memory_span_exporter.get_finished_spans()
        run_span = _span(spans, "CodeAgent.run")
        for name in ("Step 1", "Step 2"):
            step_span = _span(spans, name)
            assert step_span.parent is not None
            assert step_span.parent.span_id == run_span.context.span_id

    def test_tracing_suppressed_while_reading_applies_to_the_steps(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _agent().run("task", stream=True)
        with suppress_tracing():
            list(stream)
        names = [span.name for span in in_memory_span_exporter.get_finished_spans()]
        assert names == ["CodeAgent.run"]

    def test_session_set_while_reading_applies_to_the_steps(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        stream = _agent().run("task", stream=True)
        with using_session("s-1"):
            list(stream)
        spans = in_memory_span_exporter.get_finished_spans()
        for name in ("Step 1", "FinalAnswerTool", "Step 2"):
            attributes = _span(spans, name).attributes
            assert attributes is not None
            assert attributes.get(SpanAttributes.SESSION_ID) == "s-1"

    def test_llm_span_nests_under_its_step(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        model = OpenAIServerModel(model_id="gpt-4o", api_key="test")
        completion = ChatCompletion.model_validate(
            {
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": _FINAL},
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )
        model.client.chat.completions.create = lambda **kwargs: completion
        agent = CodeAgent(tools=[], model=model, max_steps=1, verbosity_level=-1)
        list(agent.run("task", stream=True))
        spans = in_memory_span_exporter.get_finished_spans()
        (llm_span,) = [span for span in spans if span.name.endswith(".generate")]
        assert llm_span.parent is not None
        assert llm_span.parent.span_id == _span(spans, "Step 1").context.span_id

    def test_context_variables_set_by_the_reader_reach_the_model(self) -> None:
        tenant: ContextVar[str] = ContextVar("tenant", default="unset")
        seen: list[str] = []
        agent = _agent()
        generate = agent.model.generate

        def generate_for_tenant(*args: Any, **kwargs: Any) -> Any:
            seen.append(tenant.get())
            return generate(*args, **kwargs)

        agent.model.generate = generate_for_tenant
        stream = agent.run("task", stream=True)
        token = tenant.set("acme")
        try:
            list(stream)
        finally:
            tenant.reset(token)
        assert seen == ["acme", "acme"]

    def test_consumer_spans_are_not_children_of_agent_spans(
        self,
        caller_span: trace_api.Span,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        tracer = tracer_provider.get_tracer("test")
        for _ in _agent().run("task", stream=True):
            with tracer.start_as_current_span("consumer"):
                pass
        spans = in_memory_span_exporter.get_finished_spans()
        consumer_spans = [s for s in spans if s.name == "consumer"]
        assert consumer_spans
        for span in consumer_spans:
            assert span.parent is not None
            assert span.parent.span_id == caller_span.get_span_context().span_id

    def test_step_spans_still_nest_under_the_run_span(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        list(_agent().run("task", stream=True))
        spans = in_memory_span_exporter.get_finished_spans()
        run_span = _span(spans, "CodeAgent.run")
        assert run_span.parent is None
        for name in ("Step 1", "Step 2"):
            step_span = _span(spans, name)
            assert step_span.parent is not None
            assert step_span.parent.span_id == run_span.context.span_id
            assert step_span.context.trace_id == run_span.context.trace_id
        tool_span = _span(spans, "FinalAnswerTool")
        assert tool_span.parent is not None
        assert tool_span.parent.span_id == _span(spans, "Step 2").context.span_id

    def test_failed_stream_marks_run_span_as_error_and_restores_context(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        agent = _agent([_STEP_ONE])
        agent.model.generate = _raise
        with pytest.raises(Exception):
            list(agent.run("task", stream=True))
        _assert_caller_context(caller_span)
        run_span = _span(in_memory_span_exporter.get_finished_spans(), "CodeAgent.run")
        assert run_span.status.status_code == trace_api.StatusCode.ERROR

    def test_non_streaming_run_restores_context(
        self, caller_span: trace_api.Span, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        assert _agent().run("task") == "42"
        _assert_caller_context(caller_span)


def _raise(*args: Any, **kwargs: Any) -> Callable[..., Any]:
    raise RuntimeError("provider failed")
