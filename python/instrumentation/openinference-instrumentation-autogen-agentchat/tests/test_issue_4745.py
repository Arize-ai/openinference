"""Reproducers for the findings bundled in issue #4745 (Anthropic OSS Scanner)."""

import json
from typing import Any, AsyncIterator, Mapping, Sequence, cast

import httpx
import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import TraceConfig, suppress_tracing, using_trace_config
from openinference.instrumentation.autogen_agentchat import AutogenAgentChatInstrumentor
from openinference.semconv.trace import SpanAttributes


def _attrs(span: ReadableSpan) -> Mapping[str, Any]:
    return dict(cast(Mapping[str, Any], span.attributes))


def _leaks(spans: Sequence[ReadableSpan], canary: str) -> list[str]:
    return [
        f"{span.name}: {key}"
        for span in spans
        for key, value in _attrs(span).items()
        if canary in str(value)
    ]


def _reinstrument(tracer_provider: trace_api.TracerProvider, config: TraceConfig) -> None:
    # The autouse `instrument` fixture in conftest.py has already instrumented with the
    # default config; swap in the config under test. conftest's teardown uninstruments.
    AutogenAgentChatInstrumentor().uninstrument()
    AutogenAgentChatInstrumentor().instrument(tracer_provider=tracer_provider, config=config)


@pytest.fixture()
def hide_inputs(tracer_provider: trace_api.TracerProvider, instrument: None) -> None:
    _reinstrument(tracer_provider, TraceConfig(hide_inputs=True))


@pytest.fixture()
def hide_input_text(tracer_provider: trace_api.TracerProvider, instrument: None) -> None:
    _reinstrument(tracer_provider, TraceConfig(hide_input_text=True))


class TestHideInputsTeamOutput:
    """ANT-2026-2KLM0EL7: the task leaks into the team span's output.value."""

    @pytest.mark.asyncio
    async def test_task_not_leaked_to_team_output_when_inputs_hidden(
        self,
        hide_inputs: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import TextMentionTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_ext.models.replay import ReplayChatCompletionClient

        canary = "My card number is 4111-CANARY-7f3a9c, where is my order?"
        agent = AssistantAgent(
            "support",
            model_client=ReplayChatCompletionClient(["Your order has shipped. TERMINATE"]),
        )
        team = RoundRobinGroupChat(
            [agent], termination_condition=TextMentionTermination("TERMINATE")
        )
        await team.run(task=canary)

        spans = in_memory_span_exporter.get_finished_spans()
        team_span = next(s for s in spans if s.name == "RoundRobinGroupChat.run_stream")
        # sanity check: input is redacted on the team span
        assert _attrs(team_span)[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
        # the team's own output is still recorded
        assert "Your order has shipped." in str(_attrs(team_span)[SpanAttributes.OUTPUT_VALUE])
        assert _leaks(spans, "4111-CANARY-7f3a9c") == []

    @pytest.mark.asyncio
    async def test_task_not_leaked_to_team_output_under_using_trace_config(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import TextMentionTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_ext.models.replay import ReplayChatCompletionClient

        agent = AssistantAgent(
            "support",
            model_client=ReplayChatCompletionClient(["Your order has shipped. TERMINATE"]),
        )
        team = RoundRobinGroupChat(
            [agent], termination_condition=TextMentionTermination("TERMINATE")
        )
        with using_trace_config(hide_inputs=True):
            await team.run(task="My card number is 4111-CANARY-7f3a9c, where is my order?")

        spans = in_memory_span_exporter.get_finished_spans()
        team_span = next(s for s in spans if s.name == "RoundRobinGroupChat.run_stream")
        assert _attrs(team_span)[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
        assert "Your order has shipped." in str(_attrs(team_span)[SpanAttributes.OUTPUT_VALUE])
        assert _leaks(spans, "4111-CANARY-7f3a9c") == []

    @pytest.mark.asyncio
    async def test_task_not_leaked_by_magentic_one_ledger_when_inputs_hidden(
        self,
        hide_inputs: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.teams import MagenticOneGroupChat
        from autogen_ext.models.replay import ReplayChatCompletionClient

        canary = "My card number is 4111-CANARY-7f3a9c, where is my order?"
        progress_ledger = json.dumps(
            {
                "is_request_satisfied": {"reason": "answered", "answer": True},
                "is_in_loop": {"reason": "no", "answer": False},
                "is_progress_being_made": {"reason": "yes", "answer": True},
                "next_speaker": {"reason": "only one", "answer": "support"},
                "instruction_or_question": {"reason": "done", "answer": "none"},
            }
        )
        orchestrator_client = ReplayChatCompletionClient(
            ["Some facts.", "A plan.", progress_ledger, "Your order has shipped."]
        )
        agent = AssistantAgent(
            "support",
            model_client=ReplayChatCompletionClient(["unused"]),
        )
        team = MagenticOneGroupChat([agent], model_client=orchestrator_client)
        await team.run(task=canary)

        spans = in_memory_span_exporter.get_finished_spans()
        team_span = next(s for s in spans if s.name == "MagenticOneGroupChat.run_stream")
        assert _attrs(team_span)[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
        output_value = str(_attrs(team_span)[SpanAttributes.OUTPUT_VALUE])
        # the orchestrator's own messages are still recorded, minus the quoted task
        assert "A plan." in output_value
        assert "Your order has shipped." in output_value
        assert _leaks(spans, "4111-CANARY-7f3a9c") == []

    @pytest.mark.asyncio
    async def test_multimodal_task_not_leaked_to_team_output_when_inputs_hidden(
        self,
        hide_inputs: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import TextMentionTermination
        from autogen_agentchat.messages import MultiModalMessage
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_core import Image
        from autogen_ext.models.replay import ReplayChatCompletionClient

        # 1x1 PNG
        image = Image.from_base64(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        agent = AssistantAgent(
            "support",
            model_client=ReplayChatCompletionClient(
                ["Looks like a pixel. TERMINATE"],
                model_info={
                    "vision": True,
                    "function_calling": False,
                    "json_output": False,
                    "family": "unknown",
                    "structured_output": False,
                },
            ),
        )
        team = RoundRobinGroupChat(
            [agent], termination_condition=TextMentionTermination("TERMINATE")
        )
        await team.run(
            task=MultiModalMessage(
                content=["IMAGE-CANARY-5b1e what is this?", image], source="user"
            )
        )

        spans = in_memory_span_exporter.get_finished_spans()
        team_span = next(s for s in spans if s.name == "RoundRobinGroupChat.run_stream")
        assert "Looks like a pixel." in str(_attrs(team_span)[SpanAttributes.OUTPUT_VALUE])
        assert _leaks([team_span], "IMAGE-CANARY-5b1e") == []
        assert _leaks([team_span], image.to_base64()) == []


class TestToolOutputMimeType:
    """ANT-2026-6J4X0UFB: json.loads on tool output raises into the agent run."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_output",
        [
            pytest.param("9" * 5000, id="int-over-4300-digits"),
            pytest.param("[" * 100000, id="deeply-nested"),
        ],
    )
    async def test_hostile_tool_output_does_not_break_run(
        self,
        tool_output: str,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_core import FunctionCall
        from autogen_core.models import CreateResult, RequestUsage
        from autogen_ext.models.replay import ReplayChatCompletionClient

        def lookup() -> str:
            """Return some text."""
            return tool_output

        agent = AssistantAgent(
            "reader",
            model_client=ReplayChatCompletionClient(
                [
                    CreateResult(
                        finish_reason="function_calls",
                        content=[FunctionCall(id="call_1", name="lookup", arguments="{}")],
                        usage=RequestUsage(prompt_tokens=1, completion_tokens=1),
                        cached=False,
                    )
                ],
                model_info={
                    "vision": False,
                    "function_calling": True,
                    "json_output": False,
                    "family": "unknown",
                    "structured_output": False,
                },
            ),
            tools=[lookup],
        )
        result = await agent.run(task="read it")
        assert result.messages[-1].type == "ToolCallSummaryMessage"

        spans = in_memory_span_exporter.get_finished_spans()
        tool_span = next(s for s in spans if s.name == "reader.lookup")
        assert tool_span.status.is_ok
        assert _attrs(tool_span)[SpanAttributes.OUTPUT_MIME_TYPE] == "text/plain"


def _chat_completion_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-2024-08-06",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    return httpx.MockTransport(handler)


THOUGHT_CANARY = "THOUGHT-CANARY-1f9e"
RESULT_CANARY = "RESULT-CANARY-8c2d"


async def _create_with_thought_and_tool_result() -> None:
    from autogen_core import FunctionCall
    from autogen_core.models import (
        AssistantMessage,
        FunctionExecutionResult,
        FunctionExecutionResultMessage,
        UserMessage,
    )
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-2024-08-06",
        api_key="sk-test",
        http_client=httpx.AsyncClient(transport=_chat_completion_transport()),
    )
    await model_client.create(
        [
            UserMessage(content="look it up", source="user"),
            AssistantMessage(
                content=[FunctionCall(id="call_1", name="lookup", arguments="{}")],
                thought=THOUGHT_CANARY,
                source="assistant",
            ),
            FunctionExecutionResultMessage(
                content=[
                    FunctionExecutionResult(
                        content=RESULT_CANARY,
                        name="lookup",
                        call_id="call_1",
                        is_error=False,
                    )
                ]
            ),
        ]
    )
    await model_client.close()


def _assert_thought_and_tool_result_redacted(spans: Sequence[ReadableSpan]) -> None:
    llm_span = next(s for s in spans if s.name.endswith(".create"))
    attributes = _attrs(llm_span)
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "LLM"
    # sanity check: plain user text is redacted by hide_input_text
    assert attributes["llm.input_messages.0.message.content"] == "__REDACTED__"
    assert attributes["llm.input_messages.1.thought"] == "__REDACTED__"
    function_result = json.loads(attributes["llm.input_messages.2.function.0"])
    assert function_result == {
        "name": "lookup",
        "content": "__REDACTED__",
        "call_id": "call_1",
        "is_error": False,
    }
    assert _leaks(spans, THOUGHT_CANARY) == []
    assert _leaks(spans, RESULT_CANARY) == []


class TestHideInputTextLlmSpan:
    """ANT-2026-HL184RL6: hide_input_text does not redact tool results or thoughts."""

    @pytest.mark.asyncio
    async def test_thought_and_tool_result_redacted_when_input_text_hidden(
        self,
        hide_input_text: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        await _create_with_thought_and_tool_result()
        _assert_thought_and_tool_result_redacted(in_memory_span_exporter.get_finished_spans())

    @pytest.mark.asyncio
    async def test_thought_and_tool_result_redacted_under_using_trace_config(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        with using_trace_config(hide_input_text=True):
            await _create_with_thought_and_tool_result()
        _assert_thought_and_tool_result_redacted(in_memory_span_exporter.get_finished_spans())


class TestRunStreamAclose:
    """ANT-2026-2IPU86U5: aclose() on run_stream returns before the team has stopped."""

    @staticmethod
    async def _close_then_reset() -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import MaxMessageTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_ext.models.replay import ReplayChatCompletionClient

        agent = AssistantAgent(
            "writer",
            model_client=ReplayChatCompletionClient([f"reply {i}" for i in range(100)]),
        )
        team = RoundRobinGroupChat([agent], termination_condition=MaxMessageTermination(50))
        stream = cast(AsyncIterator[Any], team.run_stream(task="go"))
        await stream.__anext__()
        await stream.aclose()  # type: ignore[attr-defined]
        await team.reset()
        await team.run(task="again")

    @pytest.mark.asyncio
    async def test_reset_after_aclose_with_instrumentation(self) -> None:
        await self._close_then_reset()

    @pytest.mark.asyncio
    async def test_reset_after_aclose_with_tracing_suppressed(self) -> None:
        with suppress_tracing():
            await self._close_then_reset()
