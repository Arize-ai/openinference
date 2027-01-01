import asyncio
from typing import Mapping, cast

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue


class TestAssistantAgent:
    @pytest.mark.asyncio
    @pytest.mark.vcr
    async def test_agent_run(
        self,
        tracer_provider: trace_api.TracerProvider,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        model_client = OpenAIChatCompletionClient(
            model="gpt-3.5-turbo",
        )

        # Define a simple function tool that the agent can use
        def get_weather(city: str) -> str:
            """Get the weather for a given city."""
            return f"The weather in {city} is 73 degrees and Sunny."

        # Define an AssistantAgent with the model, tool, system message, and reflection enabled
        agent = AssistantAgent(
            name="weather_agent",
            model_client=model_client,
            tools=[get_weather],
            system_message="You are a helpful assistant that can check the weather.",
            reflect_on_tool_use=True,
            model_client_stream=True,
        )

        # Run the agent and stream the messages to the console
        _ = await agent.run(task="What is the weather in New York?")
        await model_client.close()

        # Verify that spans were created (LLM + TOOL + LLM; may include extra e.g. reflection)
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) >= 3, f"Expected at least 3 spans (LLM + TOOL + LLM), got {len(spans)}"
        final_span = spans[-1]
        assert final_span.status.is_ok

        # Find and verify the tool execution span
        tool_span = next((s for s in spans if "get_weather" in s.name), None)
        assert tool_span is not None, "Expected to find tool execution span"
        assert tool_span.status.status_code == trace_api.StatusCode.OK

        tool_attrs = dict(tool_span.attributes or {})
        assert tool_attrs.get("openinference.span.kind") == "TOOL"
        assert tool_attrs.get("tool.name") == "get_weather"
        assert tool_attrs.get("tool.id") == "call_MgGVx3hRe0DbWL6BURPysHqs"
        assert tool_attrs.get("tool.description") == "Get the weather for a given city."
        assert "New York" in tool_attrs.get("input.value", "")
        assert "73 degrees and Sunny" in tool_attrs.get("output.value", "")

        attributes = dict(cast(Mapping[str, AttributeValue], final_span.attributes))

        assert attributes.pop("llm.input_messages.0.message.role") == "developer"
        assert (
            attributes.pop("llm.input_messages.0.message.content")
            == "You are a helpful assistant that can check the weather."
        )
        assert attributes.pop("llm.input_messages.1.message.role") == "user"
        assert (
            attributes.pop("llm.input_messages.1.message.content")
            == "What is the weather in New York?"
        )
        assert attributes.pop("llm.input_messages.2.message.role") == "assistant"

        # Check for tool call attributes instead of serialized FunctionCall content
        tool_call_id = attributes.pop(
            "llm.input_messages.2.message.tool_calls.0.tool_call.id", None
        )
        assert tool_call_id is not None, "Expected tool call ID to be present"

        tool_call_function_name = attributes.pop(
            "llm.input_messages.2.message.tool_calls.0.tool_call.function.name", None
        )
        assert tool_call_function_name == "get_weather", (
            f"Expected function name 'get_weather', got {tool_call_function_name}"
        )

        tool_call_arguments = attributes.pop(
            "llm.input_messages.2.message.tool_calls.0.tool_call.function.arguments", None
        )
        assert tool_call_arguments is not None, "Expected tool call arguments to be present"

        # Verify the arguments are valid JSON and contain the expected city parameter
        import json

        args_dict = json.loads(tool_call_arguments)  # Should always be valid JSON
        assert "city" in args_dict, f"Expected 'city' in arguments, got {args_dict}"
        assert args_dict["city"] == "New York", (
            f"Expected city to be 'New York', got {args_dict['city']}"
        )
        assert attributes.pop("llm.input_messages.3.message.role") == "function"
        assert "get_weather" in str(attributes.pop("llm.input_messages.3.function.0"))

        # Check for tool calls in OUTPUT messages (LLM response)
        output_tool_call_id = attributes.pop(
            "llm.output_messages.0.message.tool_calls.0.tool_call.id", None
        )
        if output_tool_call_id is not None:
            # If output tool calls are present, verify they match our expectations
            output_tool_call_function_name = attributes.pop(
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.name", None
            )
            assert output_tool_call_function_name == "get_weather", (
                f"Expected function name 'get_weather' in output, "
                f"got {output_tool_call_function_name}"
            )

            output_tool_call_arguments = attributes.pop(
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments", None
            )
            assert output_tool_call_arguments is not None, "Expected tool call arguments in output"

            output_args_dict = json.loads(output_tool_call_arguments)
            assert "city" in output_args_dict, (
                f"Expected 'city' in output arguments, got {output_args_dict}"
            )
            assert output_args_dict["city"] == "New York", (
                f"Expected city to be 'New York' in output, got {output_args_dict['city']}"
            )

            output_message_role = attributes.pop("llm.output_messages.0.message.role", None)
            assert output_message_role == "assistant", (
                f"Expected output message role to be 'assistant', got {output_message_role}"
            )

        assert attributes.pop("output.mime_type") == "application/json"
        assert attributes.pop("openinference.span.kind") == "LLM"
        output_value = json.loads(str(attributes.pop("output.value")))
        content_lower = output_value["content"].lower()
        assert "the weather in new york" in content_lower
        assert "73 degrees" in content_lower
        assert "sunny" in content_lower
        assert attributes.pop("llm.model_name") == "gpt-3.5-turbo-0125"
        expected_content = "The weather in New York is currently 73 degrees and sunny."
        assert attributes.pop("llm.output_messages.0.message.content") == expected_content
        assert attributes.pop("llm.output_messages.0.message.role") == "assistant"
        assert attributes.pop("llm.token_count.completion") == 0
        assert attributes.pop("llm.token_count.prompt") == 0
        assert attributes.pop("llm.token_count.total") == 0
        assert not attributes

    @pytest.mark.asyncio
    @pytest.mark.parametrize("outcome", ["complete", "close"])
    async def test_successful_agent_stream(
        self, outcome: str, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.base import Response
        from autogen_core import CancellationToken
        from autogen_ext.models.replay import ReplayChatCompletionClient

        agent = AssistantAgent("agent", model_client=ReplayChatCompletionClient(["done"]))
        stream = agent.on_messages_stream([], CancellationToken())
        assert isinstance(await stream.__anext__(), Response)
        if outcome == "close":
            await stream.aclose()
        else:
            with pytest.raises(StopAsyncIteration):
                await stream.__anext__()

        spans = in_memory_span_exporter.get_finished_spans()
        assert spans[-1].name == "agent.on_messages_stream"
        assert spans[-1].status.status_code == trace_api.StatusCode.OK

    def test_successful_run_that_ends_the_program(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_ext.models.replay import ReplayChatCompletionClient

        agent = AssistantAgent("agent", model_client=ReplayChatCompletionClient(["done"]))
        asyncio.run(agent.run(task="Hello"))

        (span,) = in_memory_span_exporter.get_finished_spans()
        assert span.status.status_code == trace_api.StatusCode.OK
        assert not span.events

    @pytest.mark.asyncio
    async def test_failed_agent(self, in_memory_span_exporter: InMemorySpanExporter) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_ext.models.replay import ReplayChatCompletionClient

        agent = AssistantAgent("agent", model_client=ReplayChatCompletionClient([]))
        with pytest.raises(ValueError, match="No more mock responses"):
            await agent.run(task="Hello")

        spans = in_memory_span_exporter.get_finished_spans()
        assert spans[-1].status.status_code == trace_api.StatusCode.ERROR

    @pytest.mark.asyncio
    async def test_failed_tool(self, in_memory_span_exporter: InMemorySpanExporter) -> None:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_core import FunctionCall
        from autogen_core.models import CreateResult, RequestUsage
        from autogen_ext.models.replay import ReplayChatCompletionClient

        def lookup() -> str:
            raise RuntimeError("unavailable")

        response = CreateResult(
            finish_reason="function_calls",
            content=[FunctionCall(id="1", name="lookup", arguments="{}")],
            usage=RequestUsage(prompt_tokens=1, completion_tokens=1),
            cached=False,
        )
        client = ReplayChatCompletionClient([response])
        client.model_info["function_calling"] = True
        agent = AssistantAgent("agent", model_client=client, tools=[lookup])
        await agent.run(task="Look up the result")

        spans = in_memory_span_exporter.get_finished_spans()
        tool = next(
            s for s in spans if (s.attributes or {}).get("openinference.span.kind") == "TOOL"
        )
        assert tool.status.status_code == trace_api.StatusCode.ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["error", "cancel", "complete", "close", "error_after_response", "cancel_after_response"],
)
async def test_base_agent_status(
    outcome: str, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    from typing import Sequence

    from autogen_agentchat.agents import BaseChatAgent
    from autogen_agentchat.base import Response
    from autogen_agentchat.messages import BaseChatMessage, TextMessage
    from autogen_core import CancellationToken

    class Agent(BaseChatAgent):
        @property
        def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
            return [TextMessage]

        async def on_messages(
            self, messages: Sequence[BaseChatMessage], cancellation_token: CancellationToken
        ) -> Response:
            if outcome == "error":
                raise RuntimeError("agent failed")
            if outcome == "cancel":
                raise asyncio.CancelledError
            return Response(chat_message=TextMessage(content="done", source=self.name))

        async def on_reset(self, cancellation_token: CancellationToken) -> None:
            pass

    agent = Agent("agent", "Test agent")
    stream = agent.on_messages_stream([], CancellationToken())
    if outcome == "error":
        with pytest.raises(RuntimeError, match="agent failed"):
            await stream.__anext__()
        expected = trace_api.StatusCode.ERROR
    elif outcome == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await stream.__anext__()
        expected = trace_api.StatusCode.ERROR
    else:
        assert isinstance(await stream.__anext__(), Response)
        expected = trace_api.StatusCode.OK
        if outcome == "close":
            await stream.aclose()
        elif outcome == "cancel_after_response":
            with pytest.raises(asyncio.CancelledError):
                await stream.athrow(asyncio.CancelledError())
        elif outcome == "error_after_response":
            with pytest.raises(RuntimeError, match="agent failed"):
                await stream.athrow(RuntimeError("agent failed"))
            expected = trace_api.StatusCode.ERROR
        else:
            with pytest.raises(StopAsyncIteration):
                await stream.__anext__()

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == expected
