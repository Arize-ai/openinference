import json
import os
import random
import string
from importlib import import_module
from importlib.metadata import version
from typing import List, Tuple, cast

import pytest
from httpx import Response
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.semconv.trace import OpenInferenceLLMProviderValues, SpanAttributes


@pytest.mark.vcr
def test_tool_calls(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    if _openai_version() < (1, 12, 0):
        pytest.skip("Not supported")
    openai = import_module("openai")
    from openai.types.chat import (  # type: ignore[attr-defined,unused-ignore]
        ChatCompletionToolParam,
    )

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-"))
    input_tools = [
        ChatCompletionToolParam(
            type="function",
            function={
                "name": "get_weather",
                "description": "finds the weather for a given city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "The city to find the weather for, e.g. 'London'",
                        }
                    },
                    "required": ["city"],
                },
            },
        ),
        ChatCompletionToolParam(
            type="function",
            function={
                "name": "get_population",
                "description": "finds the population for a given city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "The city to find the population for, e.g. 'London'",
                        }
                    },
                    "required": ["city"],
                },
            },
        ),
    ]
    client.chat.completions.create(
        extra_headers={"Accept-Encoding": "gzip"},
        model="gpt-4o-mini",
        tools=input_tools,
        messages=[
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_62136355",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "New York"}'},
                    },
                    {
                        "id": "call_62136356",
                        "type": "function",
                        "function": {"name": "get_population", "arguments": '{"city": "New York"}'},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_62136355",
                "content": '{"city": "New York", "weather": "fine"}',
            },
            {
                "role": "tool",
                "tool_call_id": "call_62136356",
                "content": '{"city": "New York", "weather": "large"}',
            },
            {
                "role": "assistant",
                "content": "In New York the weather is fine and the population is large.",
            },
            {
                "role": "user",
                "content": "What's the weather and population in San Francisco?",
            },
        ],
    )
    spans = get_openai_llm_spans(in_memory_span_exporter.get_finished_spans())
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})
    for i in range(len(input_tools)):
        json_schema = attributes.pop(f"llm.tools.{i}.tool.json_schema")
        assert isinstance(json_schema, str)
        assert json.loads(json_schema)
    assert (
        attributes.pop("llm.input_messages.0.message.tool_calls.0.tool_call.id") == "call_62136355"
    )
    assert (
        attributes.pop("llm.input_messages.0.message.tool_calls.0.tool_call.function.name")
        == "get_weather"
    )
    assert (
        attributes.pop("llm.input_messages.0.message.tool_calls.0.tool_call.function.arguments")
        == '{"city": "New York"}'
    )
    assert (
        attributes.pop("llm.input_messages.0.message.tool_calls.1.tool_call.id") == "call_62136356"
    )
    assert (
        attributes.pop("llm.input_messages.0.message.tool_calls.1.tool_call.function.name")
        == "get_population"
    )
    assert (
        attributes.pop("llm.input_messages.0.message.tool_calls.1.tool_call.function.arguments")
        == '{"city": "New York"}'
    )
    assert attributes.pop("llm.input_messages.1.message.role") == "tool"
    assert attributes.pop("llm.input_messages.1.message.tool_call_id") == "call_62136355"
    assert (
        attributes.pop("llm.input_messages.1.message.content")
        == '{"city": "New York", "weather": "fine"}'
    )
    assert attributes.pop("llm.input_messages.2.message.role") == "tool"
    assert attributes.pop("llm.input_messages.2.message.tool_call_id") == "call_62136356"
    assert (
        attributes.pop("llm.input_messages.2.message.content")
        == '{"city": "New York", "weather": "large"}'
    )
    assert attributes.pop("llm.output_messages.0.message.tool_calls.0.tool_call.id")
    assert (
        attributes.pop("llm.output_messages.0.message.tool_calls.0.tool_call.function.name")
        == "get_weather"
    )
    assert (
        attributes.pop("llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments")
        == '{"city": "San Francisco"}'
    )
    assert attributes.pop("llm.output_messages.0.message.tool_calls.1.tool_call.id")
    assert (
        attributes.pop("llm.output_messages.0.message.tool_calls.1.tool_call.function.name")
        == "get_population"
    )
    assert (
        attributes.pop("llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments")
        == '{"city": "San Francisco"}'
    )


@pytest.mark.vcr
def test_cached_tokens(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    if _openai_version() < (1, 12, 0):
        pytest.skip("Not supported")
    openai = import_module("openai")

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-"))
    random_1024_token_prefix = "".join(random.choices(string.ascii_letters + string.digits, k=2000))
    client.chat.completions.create(
        extra_headers={"Accept-Encoding": "gzip"},
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": "{} Write me a haiku.".format(random_1024_token_prefix),
            },
        ],
    )
    client.chat.completions.create(
        extra_headers={"Accept-Encoding": "gzip"},
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": "{} Write me a sonnet.".format(random_1024_token_prefix),
            },
        ],
    )
    spans = tuple(
        span
        for span in get_openai_llm_spans(in_memory_span_exporter.get_finished_spans())
        if random_1024_token_prefix
        in str((span.attributes or {}).get(SpanAttributes.INPUT_VALUE, ""))
    )
    assert len(spans) == 2
    cache_reads: List[int] = []
    for span in spans:
        cache_read = dict(span.attributes or {}).get("llm.token_count.prompt_details.cache_read")
        assert isinstance(cache_read, int)
        cache_reads.append(cache_read)
    assert sorted(cache_reads) == [0, 1280]


def test_custom_tool_calls(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    openai = import_module("openai")
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "custom",
                                    "custom": {"name": "code_exec", "input": "print(2 + 2)"},
                                }
                            ],
                        },
                    }
                ],
            },
        )
    )
    client = openai.OpenAI(api_key="sk-")
    client.chat.completions.create(
        model="gpt-5",
        tools=[{"type": "custom", "custom": {"name": "code_exec"}}],
        messages=[
            {"role": "user", "content": "Print 1 + 1, then 2 + 2."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "custom",
                        "custom": {"name": "code_exec", "input": "print(1 + 1)"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "2"},
        ],
    )
    spans = get_openai_llm_spans(in_memory_span_exporter.get_finished_spans())
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    tool_call_attributes = {
        key: value for key, value in attributes.items() if ".tool_calls." in key
    }
    assert tool_call_attributes == {
        "llm.input_messages.1.message.tool_calls.0.tool_call.id": "call_1",
        "llm.input_messages.1.message.tool_calls.0.tool_call.function.name": "code_exec",
        "llm.input_messages.1.message.tool_calls.0.tool_call.function.arguments": json.dumps(
            {"input": "print(1 + 1)"}
        ),
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_2",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "code_exec",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": json.dumps(
            {"input": "print(2 + 2)"}
        ),
    }


def test_streamed_custom_tool_calls(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    openai = import_module("openai")
    tool_call_deltas = [
        {"index": 0, "id": "call_1", "type": "custom", "custom": {"name": "a", "input": ""}},
        {"index": 0, "custom": {"input": "print("}},
        {"index": 0, "custom": {"input": "2 + 2)"}},
        {"index": 1, "id": "call_2", "type": "function", "function": {"name": "b"}},
        {"index": 1, "function": {"arguments": '{"x"'}},
        {"index": 1, "function": {"arguments": ": 1}"}},
    ]
    chunks = [
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5",
            "choices": [{"index": 0, "delta": {"tool_calls": [delta]}, "finish_reason": None}],
        }
        for delta in tool_call_deltas
    ]
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
        )
    )
    client = openai.OpenAI(api_key="sk-")
    for _ in client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "user", "content": "Print 2 + 2."}],
        stream=True,
    ):
        pass
    spans = get_openai_llm_spans(in_memory_span_exporter.get_finished_spans())
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    prefix = "llm.output_messages.0.message.tool_calls"
    assert {key: value for key, value in attributes.items() if ".tool_calls." in key} == {
        f"{prefix}.0.tool_call.id": "call_1",
        f"{prefix}.0.tool_call.function.name": "a",
        f"{prefix}.0.tool_call.function.arguments": json.dumps({"input": "print(2 + 2)"}),
        f"{prefix}.1.tool_call.id": "call_2",
        f"{prefix}.1.tool_call.function.name": "b",
        f"{prefix}.1.tool_call.function.arguments": '{"x": 1}',
    }


def _openai_version() -> Tuple[int, int, int]:
    return cast(Tuple[int, int, int], tuple(map(int, version("openai").split(".")[:3])))


def get_openai_llm_spans(spans: Tuple[ReadableSpan, ...]) -> Tuple[ReadableSpan, ...]:
    """Filter spans to only the primary OpenAI LLM response spans to avoid extra internal spans."""
    llm_spans = [
        span
        for span in spans
        if span.attributes
        and span.attributes.get(SpanAttributes.LLM_PROVIDER)
        == OpenInferenceLLMProviderValues.OPENAI.value
    ]
    if not llm_spans:
        raise ValueError("No OpenAI LLM spans found in spans.")
    return tuple(llm_spans)
