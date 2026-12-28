from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping
from threading import Thread
from typing import Annotated, Any, cast

import pytest
from autogen import ConversableAgent
from autogen.agentchat import conversable_agent, run_group_chat
from autogen.agentchat.group import multi_agent_chat
from autogen.agentchat.group.patterns import RoundRobinPattern
from opentelemetry.instrumentation.utils import suppress_instrumentation
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util._importlib_metadata import entry_points
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import (
    TraceConfig,
    suppress_tracing,
    using_attributes,
    using_trace_config,
)
from openinference.instrumentation.ag2 import AG2Instrumentor
from openinference.semconv.trace import (
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
)


def _agent(name: str, default_auto_reply: str = "done") -> ConversableAgent:
    return ConversableAgent(
        name,
        llm_config=False,
        code_execution_config=False,
        human_input_mode="NEVER",
        default_auto_reply=default_auto_reply,
    )


def _attributes(span: ReadableSpan) -> Mapping[str, AttributeValue]:
    return cast(Mapping[str, AttributeValue], span.attributes)


def test_entrypoints() -> None:
    for group in ("opentelemetry_instrumentor", "openinference_instrumentor"):
        (entrypoint,) = entry_points(group=group, name="ag2")
        assert isinstance(entrypoint.load()(), AG2Instrumentor)


def test_instrumentation_dependencies() -> None:
    assert tuple(AG2Instrumentor().instrumentation_dependencies()) == ("ag2 >= 0.14.0, < 1.0.0",)


def test_generate_reply_has_agent_and_context_attributes(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("writer", "draft")
    messages = [{"role": "user", "content": "Write a title"}]

    with using_attributes(
        session_id="session-1",
        user_id="user-1",
        metadata={"tenant": "acme"},
        tags=["test"],
    ):
        assert agent.generate_reply(messages=messages) == "draft"

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert span.name == "writer.generate_reply"
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == (
        OpenInferenceSpanKindValues.AGENT.value
    )
    assert attributes[SpanAttributes.AGENT_NAME] == "writer"
    assert attributes[SpanAttributes.SESSION_ID] == "session-1"
    assert attributes[SpanAttributes.USER_ID] == "user-1"
    assert json.loads(cast(str, attributes[SpanAttributes.INPUT_VALUE])) == messages
    assert attributes[SpanAttributes.OUTPUT_VALUE] == "draft"
    assert span.status.status_code is StatusCode.OK


def test_unserializable_output_does_not_change_agent_behavior(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    class Unserializable:
        def model_dump(self, **kwargs: object) -> object:
            raise RuntimeError("cannot serialize")

    output = Unserializable()
    agent = _agent("custom")
    cast(Any, agent).register_reply(
        lambda sender: sender is None,
        lambda *args, **kwargs: (True, output),
        position=0,
    )

    result = cast(Any, agent.generate_reply(messages=[{"role": "user", "content": "hello"}]))
    assert result is output
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert "Unserializable" in cast(str, _attributes(span)[SpanAttributes.OUTPUT_VALUE])


@pytest.mark.asyncio
async def test_async_generate_reply(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("reviewer", "approved")

    assert (
        await agent.a_generate_reply(messages=[{"role": "user", "content": "Review this"}])
        == "approved"
    )

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.name == "reviewer.a_generate_reply"
    assert _attributes(span)[SpanAttributes.OPENINFERENCE_SPAN_KIND] == (
        OpenInferenceSpanKindValues.AGENT.value
    )


def test_sync_chat_parents_reply_span(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")

    result = sender.initiate_chat(recipient, message="hello", max_turns=1, silent=True)

    spans = in_memory_span_exporter.get_finished_spans()
    chat_span = next(span for span in spans if span.name == "sender.initiate_chat")
    reply_span = next(span for span in spans if span.name == "recipient.generate_reply")
    assert result.chat_history[-1]["content"] == "done"
    assert reply_span.parent is not None
    assert reply_span.parent.span_id == chat_span.context.span_id
    chat_attributes = _attributes(chat_span)
    assert chat_attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == (
        OpenInferenceSpanKindValues.AGENT.value
    )
    assert chat_attributes[SpanAttributes.OUTPUT_VALUE] == "done"


@pytest.mark.asyncio
async def test_async_chat_parents_reply_span(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")

    result = await sender.a_initiate_chat(recipient, message="hello", max_turns=1, silent=True)

    spans = in_memory_span_exporter.get_finished_spans()
    chat_span = next(span for span in spans if span.name == "sender.a_initiate_chat")
    reply_span = next(span for span in spans if span.name == "recipient.a_generate_reply")
    assert result.chat_history[-1]["content"] == "done"
    assert reply_span.parent is not None
    assert reply_span.parent.span_id == chat_span.context.span_id


def test_tool_success_and_failure(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("executor")

    def add(a: int, b: int) -> int:
        return a + b

    agent.register_function({"add": add})
    success, output = agent.execute_function(
        {"name": "add", "arguments": '{"a": 2, "b": 3}'}, call_id="call-1"
    )
    missing, _ = agent.execute_function({"name": "missing", "arguments": "{}"})

    assert success is True
    assert output["content"] == 5
    assert missing is False
    add_span, missing_span = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(add_span)
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == (
        OpenInferenceSpanKindValues.TOOL.value
    )
    assert attributes[ToolCallAttributes.TOOL_CALL_ID] == "call-1"
    assert json.loads(
        cast(str, attributes[ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON])
    ) == {"a": 2, "b": 3}
    assert json.loads(cast(str, attributes[SpanAttributes.TOOL_PARAMETERS])) == {
        "a": "int",
        "b": "int",
    }
    assert add_span.status.status_code is StatusCode.OK
    assert missing_span.status.status_code is StatusCode.ERROR


def test_tool_execution_with_string_func_call(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("executor")

    def now() -> str:
        return "noon"

    agent.register_function({"now": now})
    success, output = cast(Any, agent).execute_function("now")

    assert success is True
    assert output["content"] == "noon"
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.name == "now"
    assert _attributes(span)[SpanAttributes.TOOL_NAME] == "now"


@pytest.mark.asyncio
async def test_async_tool_execution(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("executor")

    async def multiply(a: int, b: int) -> int:
        return a * b

    agent.register_function({"multiply": multiply})
    success, output = await agent.a_execute_function(
        {"name": "multiply", "arguments": '{"a": 4, "b": 5}'}
    )

    assert success is True
    assert output["content"] == 20
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.name == "multiply"
    assert span.status.status_code is StatusCode.OK


def test_annotated_parameters_report_their_types(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("executor")

    def convert(amount: Annotated[float, "The amount"], base: Annotated[str, "From"]) -> str:
        return f"{amount} {base}"

    agent.register_function({"convert": convert})
    agent.execute_function({"name": "convert", "arguments": '{"amount": 2, "base": "USD"}'})

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert json.loads(cast(str, _attributes(span)[SpanAttributes.TOOL_PARAMETERS])) == {
        "amount": "float",
        "base": "str",
    }


def test_declined_reply_does_not_record_an_output(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("silent")
    cast(Any, agent).register_reply(lambda sender: sender is None, lambda *a, **k: (True, None))

    assert agent.generate_reply(messages=[{"role": "user", "content": "hello"}]) is None
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert SpanAttributes.OUTPUT_VALUE not in _attributes(span)


def test_async_tool_span_is_parented_when_awaited_on_another_thread(
    instrumentor: AG2Instrumentor,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("executor")

    async def double(a: int) -> int:
        return a * 2

    agent.register_function({"double": double})

    # AG2 runs async tools from its sync reply path on a fresh thread.
    with tracer_provider.get_tracer(__name__).start_as_current_span("caller") as caller:
        coroutine = agent.a_execute_function({"name": "double", "arguments": '{"a": 4}'})
    thread = Thread(target=lambda: asyncio.run(coroutine))
    thread.start()
    thread.join()

    tool_span = next(
        span for span in in_memory_span_exporter.get_finished_spans() if span.name == "double"
    )
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == caller.get_span_context().span_id


def test_suppression(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with suppress_instrumentation():
        _agent("quiet").generate_reply(messages=[{"role": "user", "content": "hello"}])

    assert in_memory_span_exporter.get_finished_spans() == ()


def test_suppression_still_normalizes_string_func_call(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent("executor")
    agent.register_function({"now": lambda: "noon"})

    with suppress_instrumentation():
        success, output = cast(Any, agent).execute_function("now")

    assert success is True
    assert output["content"] == "noon"
    assert in_memory_span_exporter.get_finished_spans() == ()


def test_trace_config_masks_input_and_output(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrumentor = AG2Instrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_inputs=True, hide_outputs=True),
    )
    try:
        _agent("private", "secret output").generate_reply(
            messages=[{"role": "user", "content": "secret input"}]
        )
    finally:
        instrumentor.uninstrument()

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert attributes[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
    assert attributes[SpanAttributes.OUTPUT_VALUE] == "__REDACTED__"


def test_hidden_inputs_do_not_leak_through_output_of_unanswered_chat(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrumentor = AG2Instrumentor()
    instrumentor.instrument(tracer_provider=tracer_provider, config=TraceConfig(hide_inputs=True))
    try:
        sender = _agent("approver")
        recipient = ConversableAgent(
            "refunds",
            llm_config=False,
            code_execution_config=False,
            human_input_mode="NEVER",
            is_termination_msg=lambda message: True,
        )
        result = sender.initiate_chat(
            recipient,
            message="Approve a refund to card 4111-2222-3333-4444?",
            max_turns=1,
            silent=True,
        )
    finally:
        instrumentor.uninstrument()

    # The recipient never replied, so the chat holds only the initiator's own message.
    assert [message["content"] for message in result.chat_history] == [
        "Approve a refund to card 4111-2222-3333-4444?"
    ]
    chat_span = next(
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "approver.initiate_chat"
    )
    attributes = _attributes(chat_span)
    assert attributes[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
    assert "4111-2222-3333-4444" not in repr(dict(attributes))


def test_resumed_chat_without_reply_records_no_output(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")
    sender.initiate_chat(recipient, message="hello", max_turns=1, silent=True)
    cast(Any, recipient)._is_termination_msg = lambda message: True
    in_memory_span_exporter.clear()

    result = sender.initiate_chat(
        recipient, message="follow up", max_turns=1, clear_history=False, silent=True
    )

    assert [message["content"] for message in result.chat_history] == [
        "hello",
        "done",
        "follow up",
    ]
    chat_span = next(
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "sender.initiate_chat"
    )
    assert SpanAttributes.OUTPUT_VALUE not in _attributes(chat_span)


def _consume(response: Any) -> None:
    """Drain a ``RunResponse``; its chat has finished once the completion event arrives."""
    for _ in response.events:
        pass


def test_run_parents_chat_span_and_keeps_context_attributes(
    instrumentor: AG2Instrumentor,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")

    # ``run`` starts the chat on a thread AG2 creates, which does not inherit the context.
    with tracer_provider.get_tracer(__name__).start_as_current_span("caller") as caller:
        with using_attributes(session_id="session-1", user_id="user-1"):
            _consume(sender.run(recipient, message="hello", max_turns=1, silent=True))

    spans = in_memory_span_exporter.get_finished_spans()
    chat_span = next(span for span in spans if span.name == "sender.initiate_chat")
    assert chat_span.parent is not None
    assert chat_span.parent.span_id == caller.get_span_context().span_id
    assert _attributes(chat_span)[SpanAttributes.SESSION_ID] == "session-1"
    assert _attributes(chat_span)[SpanAttributes.USER_ID] == "user-1"


def test_run_iter_parents_chat_span(
    instrumentor: AG2Instrumentor,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")

    with tracer_provider.get_tracer(__name__).start_as_current_span("caller") as caller:
        for _ in sender.run_iter(recipient, message="hello", max_turns=1, silent=True):
            pass

    spans = in_memory_span_exporter.get_finished_spans()
    chat_span = next(span for span in spans if span.name == "sender.initiate_chat")
    assert chat_span.parent is not None
    assert chat_span.parent.span_id == caller.get_span_context().span_id


def test_sequential_run_parents_chat_span(
    instrumentor: AG2Instrumentor,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")

    with tracer_provider.get_tracer(__name__).start_as_current_span("caller") as caller:
        (response,) = sender.sequential_run(
            [{"recipient": recipient, "message": "hello", "max_turns": 1, "silent": True}]
        )
        _consume(response)

    spans = in_memory_span_exporter.get_finished_spans()
    chat_span = next(span for span in spans if span.name == "sender.initiate_chat")
    assert chat_span.parent is not None
    assert chat_span.parent.span_id == caller.get_span_context().span_id


def test_run_group_chat_keeps_caller_context(
    instrumentor: AG2Instrumentor,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    first = _agent("first", "first reply")
    second = _agent("second", "second reply")
    pattern = RoundRobinPattern(initial_agent=first, agents=[first, second])

    with tracer_provider.get_tracer(__name__).start_as_current_span("caller") as caller:
        with using_attributes(session_id="session-1"):
            _consume(run_group_chat(pattern=pattern, messages="hello", max_rounds=3))

    spans = [span for span in in_memory_span_exporter.get_finished_spans() if span.name != "caller"]
    chat_span = next(span for span in spans if span.name.endswith(".initiate_chat"))
    assert chat_span.parent is not None
    assert chat_span.parent.span_id == caller.get_span_context().span_id
    assert all(_attributes(span)[SpanAttributes.SESSION_ID] == "session-1" for span in spans)


def test_run_respects_scoped_trace_config(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")

    with using_trace_config(hide_inputs=True, hide_outputs=True):
        _consume(sender.run(recipient, message="secret input", max_turns=1, silent=True))

    chat_span = next(
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "sender.initiate_chat"
    )
    attributes = _attributes(chat_span)
    assert attributes[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
    assert attributes[SpanAttributes.OUTPUT_VALUE] == "__REDACTED__"


def test_run_respects_suppression(
    instrumentor: AG2Instrumentor,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    sender = _agent("sender")
    recipient = _agent("recipient")

    with suppress_tracing():
        _consume(sender.run(recipient, message="hello", max_turns=1, silent=True))

    assert in_memory_span_exporter.get_finished_spans() == ()


def test_uninstrument_restores_methods(tracer_provider: TracerProvider) -> None:
    original = ConversableAgent.generate_reply
    instrumentor = AG2Instrumentor()
    instrumentor.instrument(tracer_provider=tracer_provider)
    assert ConversableAgent.generate_reply is not original
    instrumentor.uninstrument()
    assert ConversableAgent.generate_reply is original
    assert getattr(conversable_agent, "threading") is threading
    assert getattr(multi_agent_chat, "threading") is threading
