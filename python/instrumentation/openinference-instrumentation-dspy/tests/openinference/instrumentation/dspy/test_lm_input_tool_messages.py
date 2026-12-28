from typing import Any, Dict, Generator, List
from unittest.mock import patch

import dspy
import litellm
import pytest
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.dspy import DSPyInstrumentor


@pytest.fixture()  # type: ignore[misc, unused-ignore]
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()  # type: ignore[misc, unused-ignore]
def tracer_provider(
    in_memory_span_exporter: InMemorySpanExporter,
) -> trace_sdk.TracerProvider:
    provider = trace_sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return provider


@pytest.fixture(autouse=True)  # type: ignore[misc, unused-ignore]
def instrument(
    tracer_provider: trace_sdk.TracerProvider,
) -> Generator[None, None, None]:
    DSPyInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    DSPyInstrumentor().uninstrument()


def _reply() -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-4o",
        usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
    )


def _tool_conversation() -> List[Dict[str, Any]]:
    calls = [
        {
            "id": key,
            "type": "function",
            "function": {"name": "weather", "arguments": args},
        }
        for key, args in [("a", '{"city":"Oslo"}'), ("b", '{"city":"Rome"}')]
    ]
    return [
        {"role": "user", "content": "Weather in Oslo and Rome?"},
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "b", "content": "15 C"},
        {"role": "tool", "tool_call_id": "a", "content": "2 C"},
    ]


def _input_message_attributes(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    (span,) = exporter.get_finished_spans()
    assert span.attributes is not None
    return {
        key: value
        for key, value in span.attributes.items()
        if key.startswith("llm.input_messages.")
    }


def test_input_messages_record_tool_calls_and_tool_call_ids(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    lm = dspy.LM("openai/gpt-4o", cache=False, api_key="unused")
    with patch.object(dspy.LM, "forward", return_value=_reply()):
        lm(messages=_tool_conversation())

    prefix = "llm.input_messages"
    assert _input_message_attributes(in_memory_span_exporter) == {
        f"{prefix}.0.message.role": "user",
        f"{prefix}.0.message.content": "Weather in Oslo and Rome?",
        f"{prefix}.1.message.role": "assistant",
        f"{prefix}.1.message.tool_calls.0.tool_call.id": "a",
        f"{prefix}.1.message.tool_calls.0.tool_call.function.name": "weather",
        f"{prefix}.1.message.tool_calls.0.tool_call.function.arguments": '{"city":"Oslo"}',
        f"{prefix}.1.message.tool_calls.1.tool_call.id": "b",
        f"{prefix}.1.message.tool_calls.1.tool_call.function.name": "weather",
        f"{prefix}.1.message.tool_calls.1.tool_call.function.arguments": '{"city":"Rome"}',
        f"{prefix}.2.message.role": "tool",
        f"{prefix}.2.message.content": "15 C",
        f"{prefix}.2.message.tool_call_id": "b",
        f"{prefix}.3.message.role": "tool",
        f"{prefix}.3.message.content": "2 C",
        f"{prefix}.3.message.tool_call_id": "a",
    }


async def test_input_messages_record_tool_calls_for_acall(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    lm = dspy.LM("openai/gpt-4o", cache=False, api_key="unused")

    async def fake_aforward(*args: Any, **kwargs: Any) -> litellm.ModelResponse:
        return _reply()

    with patch.object(dspy.LM, "aforward", side_effect=fake_aforward):
        await lm.acall(messages=_tool_conversation())

    attrs = _input_message_attributes(in_memory_span_exporter)
    assert attrs["llm.input_messages.1.message.tool_calls.0.tool_call.id"] == "a"
    assert attrs["llm.input_messages.1.message.tool_calls.1.tool_call.id"] == "b"
    assert attrs["llm.input_messages.2.message.tool_call_id"] == "b"
    assert attrs["llm.input_messages.3.message.tool_call_id"] == "a"
