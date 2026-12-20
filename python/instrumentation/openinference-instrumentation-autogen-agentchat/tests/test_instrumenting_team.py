import json
from typing import Any, Mapping, cast

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.semconv.trace import SpanAttributes


class TestTeam:
    @pytest.mark.asyncio
    @pytest.mark.vcr
    async def test_team_run(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import TextMentionTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        model_client = OpenAIChatCompletionClient(
            model="gpt-4o-2024-08-06",
        )

        # Create two agents: a primary and a critic
        primary_agent = AssistantAgent(
            "primary",
            model_client=model_client,
            system_message="You are a helpful AI assistant.",
        )

        critic_agent = AssistantAgent(
            "critic",
            model_client=model_client,
            system_message="""
            Provide constructive feedback.
            Respond with 'APPROVE' when your feedbacks are addressed.
            """,
        )

        # Termination condition: stop when the critic says "APPROVE"
        text_termination = TextMentionTermination("APPROVE")

        # Create a team with both agents
        team = RoundRobinGroupChat(
            [primary_agent, critic_agent], termination_condition=text_termination
        )

        # Run the team on a task
        _ = await team.run(task="Write a short poem about the fall season.")
        await model_client.close()

        # Verify that spans were created
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 9
        final_span = spans[-1]
        assert "RoundRobinGroupChat" in final_span.name
        assert final_span.status.is_ok

        attributes = dict(cast(Mapping[str, AttributeValue], final_span.attributes))
        # Verify input value
        input_value = json.loads(attributes["input.value"])
        assert isinstance(input_value, dict)
        assert "task" in input_value
        assert input_value["task"] == "Write a short poem about the fall season."

        # Verify participant information
        assert attributes["participant_names"] == ("primary", "critic")
        assert len(attributes["participant_descriptions"]) == 2
        assert attributes["openinference.span.kind"] == "CHAIN"

        # Check span attributes:
        primary_span = next(s for s in spans if s.name == "primary.on_messages_stream")
        primary_attrs = dict(cast(Mapping[str, AttributeValue], primary_span.attributes))
        assert primary_attrs[SpanAttributes.GRAPH_NODE_ID] == "primary"
        assert primary_attrs[SpanAttributes.GRAPH_NODE_PARENT_ID] == "start"

        critic_span = next(s for s in spans if s.name == "critic.on_messages_stream")
        critic_attrs = dict(cast(Mapping[str, AttributeValue], critic_span.attributes))
        assert critic_attrs[SpanAttributes.GRAPH_NODE_ID] == "critic"
        assert critic_attrs[SpanAttributes.GRAPH_NODE_PARENT_ID] == "primary"

    @staticmethod
    def _fake_model_client() -> object:
        from typing import Any, Mapping, Optional, Sequence

        from autogen_core import CancellationToken
        from autogen_core.models import (
            ChatCompletionClient,
            CreateResult,
            LLMMessage,
            ModelInfo,
            RequestUsage,
        )
        from autogen_core.tools import Tool, ToolSchema
        from pydantic import BaseModel

        class _FakeModelClient(ChatCompletionClient):
            def __init__(self) -> None:
                self._info: ModelInfo = {
                    "vision": False,
                    "function_calling": False,
                    "json_output": False,
                    "family": "unknown",
                    "structured_output": False,
                }

            async def create(
                self,
                messages: Sequence[LLMMessage],
                *,
                tools: Sequence[Tool | ToolSchema] = (),
                json_output: Optional[bool | type[BaseModel]] = None,
                extra_create_args: Mapping[str, Any] = {},
                cancellation_token: Optional[CancellationToken] = None,
            ) -> CreateResult:
                return CreateResult(
                    finish_reason="stop",
                    content="secret-reply",
                    usage=RequestUsage(prompt_tokens=1, completion_tokens=1),
                    cached=False,
                )

            def create_stream(self, *args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError

            async def close(self) -> None:
                return None

            def actual_usage(self) -> RequestUsage:
                return RequestUsage(prompt_tokens=0, completion_tokens=0)

            def total_usage(self) -> RequestUsage:
                return RequestUsage(prompt_tokens=0, completion_tokens=0)

            def count_tokens(
                self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = ()
            ) -> int:
                return 0

            def remaining_tokens(
                self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = ()
            ) -> int:
                return 100

            @property
            def capabilities(self) -> Any:
                return self._info

            @property
            def model_info(self) -> ModelInfo:
                return self._info

        return _FakeModelClient()

    @pytest.mark.asyncio
    async def test_shared_runtime_propagates_trace_config_attributes_and_suppression(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import MaxMessageTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_core import SingleThreadedAgentRuntime

        from openinference.instrumentation import (
            REDACTED_VALUE,
            suppress_tracing,
            using_session,
            using_trace_config,
            using_user,
        )

        runtime = SingleThreadedAgentRuntime()
        # Start the shared runtime under Alice's context, outside the request below.
        with using_session("alice-session"), using_user("alice"):
            runtime.start()
        try:
            agent = AssistantAgent("helper", model_client=cast(Any, self._fake_model_client()))
            team = RoundRobinGroupChat(
                [agent],
                termination_condition=MaxMessageTermination(2),
                runtime=runtime,
            )
            with (
                using_trace_config(hide_inputs=True, hide_outputs=True),
                using_session("bob-session"),
                using_user("bob"),
            ):
                await team.run(task="Refund my card 4929-CANARY-7f3a.")

            spans = list(in_memory_span_exporter.get_finished_spans())
            assert [s.name for s in spans] == [
                "helper.on_messages_stream",
                "RoundRobinGroupChat.run_stream",
            ]
            agent_attrs = dict(spans[0].attributes or {})
            assert agent_attrs.pop(SpanAttributes.SESSION_ID) == "bob-session"
            assert agent_attrs.pop(SpanAttributes.USER_ID) == "bob"
            assert agent_attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "AGENT"
            assert agent_attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
            assert agent_attrs.pop(SpanAttributes.GRAPH_NODE_ID) == "helper"
            assert agent_attrs.pop(SpanAttributes.GRAPH_NODE_PARENT_ID) == "start"
            assert not agent_attrs, f"Unexpected attributes on {spans[0].name}: {agent_attrs}"

            team_attrs = dict(spans[1].attributes or {})
            assert team_attrs.pop(SpanAttributes.SESSION_ID) == "bob-session"
            assert team_attrs.pop(SpanAttributes.USER_ID) == "bob"
            assert team_attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "CHAIN"
            assert team_attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
            assert team_attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
            assert isinstance(team_attrs.pop("team_id"), str)
            assert team_attrs.pop("participant_names") == ("helper",)
            assert team_attrs.pop("participant_descriptions") == (
                "An agent that provides assistance with ability to use tools.",
            )
            assert not team_attrs, f"Unexpected attributes on {spans[1].name}: {team_attrs}"

            in_memory_span_exporter.clear()
            await team.reset()
            with suppress_tracing():
                await team.run(task="Suppressed request.")
            assert in_memory_span_exporter.get_finished_spans() == ()
        finally:
            await runtime.stop()

    @pytest.mark.asyncio
    async def test_agent_on_messages_stream_captures_call_context(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from typing import Any

        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.messages import TextMessage
        from autogen_core import CancellationToken

        from openinference.instrumentation import REDACTED_VALUE, using_trace_config

        agent = AssistantAgent("lazy", model_client=cast(Any, self._fake_model_client()))
        with using_trace_config(hide_inputs=True, hide_outputs=True):
            stream = agent.on_messages_stream(
                [TextMessage(content="secret-stream-input", source="user")],
                cancellation_token=CancellationToken(),
            )
        _ = [item async for item in stream]
        spans = list(in_memory_span_exporter.get_finished_spans())
        assert [s.name for s in spans] == ["lazy.on_messages_stream"]
        attrs = dict(spans[0].attributes or {})
        assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "AGENT"
        assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
        assert attrs.pop(SpanAttributes.GRAPH_NODE_ID) == "lazy"
        assert attrs.pop(SpanAttributes.GRAPH_NODE_PARENT_ID) == "start"
        assert not attrs, f"Unexpected attributes on {spans[0].name}: {attrs}"

    @pytest.mark.asyncio
    async def test_streams_preserve_consumer_context_between_yields(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import MaxMessageTermination
        from autogen_agentchat.messages import TextMessage
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_core import CancellationToken

        from openinference.instrumentation import (
            REDACTED_VALUE,
            TraceConfig,
            get_attributes_from_context,
            get_current_trace_config,
            using_session,
            using_trace_config,
        )

        base_config = TraceConfig()
        agent = AssistantAgent("lazy", model_client=cast(Any, self._fake_model_client()))
        with using_trace_config(hide_inputs=True, hide_outputs=True), using_session("call-session"):
            agent_stream = agent.on_messages_stream(
                [TextMessage(content="secret-agent-input", source="user")],
                cancellation_token=CancellationToken(),
            )

        agent_items = 0
        with using_session("consumer-session"):
            async for _ in agent_stream:
                agent_items += 1
                assert (
                    dict(get_attributes_from_context()).get(SpanAttributes.SESSION_ID)
                    == "consumer-session"
                )
                assert get_current_trace_config(base_config).hide_inputs is False
            assert (
                dict(get_attributes_from_context()).get(SpanAttributes.SESSION_ID)
                == "consumer-session"
            )
        assert agent_items > 0

        team_agent = AssistantAgent("helper", model_client=cast(Any, self._fake_model_client()))
        team = RoundRobinGroupChat(
            [team_agent],
            termination_condition=MaxMessageTermination(2),
        )
        with using_trace_config(hide_inputs=True, hide_outputs=True), using_session("call-session"):
            team_stream = team.run_stream(task="secret-team-input")

        team_items = 0
        with using_session("consumer-session"):
            async for _ in team_stream:
                team_items += 1
                assert (
                    dict(get_attributes_from_context()).get(SpanAttributes.SESSION_ID)
                    == "consumer-session"
                )
                assert get_current_trace_config(base_config).hide_inputs is False
            assert (
                dict(get_attributes_from_context()).get(SpanAttributes.SESSION_ID)
                == "consumer-session"
            )
        assert team_items > 0

        spans = list(in_memory_span_exporter.get_finished_spans())
        assert [s.name for s in spans] == [
            "lazy.on_messages_stream",
            "helper.on_messages_stream",
            "RoundRobinGroupChat.run_stream",
        ]
        for span, node_id in ((spans[0], "lazy"), (spans[1], "helper")):
            attrs = dict(span.attributes or {})
            assert attrs.pop(SpanAttributes.SESSION_ID) == "call-session"
            assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "AGENT"
            assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
            assert attrs.pop(SpanAttributes.GRAPH_NODE_ID) == node_id
            assert attrs.pop(SpanAttributes.GRAPH_NODE_PARENT_ID) == "start"
            assert not attrs, f"Unexpected attributes on {span.name}: {attrs}"

        team_attrs = dict(spans[2].attributes or {})
        assert team_attrs.pop(SpanAttributes.SESSION_ID) == "call-session"
        assert team_attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "CHAIN"
        assert team_attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
        assert team_attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
        assert isinstance(team_attrs.pop("team_id"), str)
        assert team_attrs.pop("participant_names") == ("helper",)
        assert team_attrs.pop("participant_descriptions") == (
            "An agent that provides assistance with ability to use tools.",
        )
        assert not team_attrs, f"Unexpected attributes on {spans[2].name}: {team_attrs}"

    @pytest.mark.asyncio
    async def test_streams_preserve_suppression_when_consumed_outside_scope(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import MaxMessageTermination
        from autogen_agentchat.messages import TextMessage
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_core import CancellationToken

        from openinference.instrumentation import (
            get_attributes_from_context,
            suppress_tracing,
            using_session,
        )

        agent = AssistantAgent("suppressed", model_client=cast(Any, self._fake_model_client()))
        with suppress_tracing():
            agent_stream = agent.on_messages_stream(
                [TextMessage(content="secret", source="user")],
                cancellation_token=CancellationToken(),
            )

        agent_items = 0
        with using_session("consumer-session"):
            async for _ in agent_stream:
                agent_items += 1
                assert (
                    dict(get_attributes_from_context()).get(SpanAttributes.SESSION_ID)
                    == "consumer-session"
                )
        assert agent_items > 0

        team_agent = AssistantAgent("helper", model_client=cast(Any, self._fake_model_client()))
        team = RoundRobinGroupChat(
            [team_agent],
            termination_condition=MaxMessageTermination(2),
        )
        with suppress_tracing():
            team_stream = team.run_stream(task="secret")

        team_items = 0
        with using_session("consumer-session"):
            async for _ in team_stream:
                team_items += 1
                assert (
                    dict(get_attributes_from_context()).get(SpanAttributes.SESSION_ID)
                    == "consumer-session"
                )
        assert team_items > 0
        assert in_memory_span_exporter.get_finished_spans() == ()
