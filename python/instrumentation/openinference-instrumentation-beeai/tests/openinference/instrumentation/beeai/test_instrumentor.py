import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from beeai_framework.adapters.anthropic import AnthropicChatModel
from beeai_framework.adapters.openai import OpenAIChatModel
from beeai_framework.backend import SystemMessage, UserMessage
from beeai_framework.tools.search.duckduckgo import DuckDuckGoSearchTool
from beeai_framework.tools.weather import OpenMeteoTool
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from openinference.semconv.trace import (
    DocumentAttributes,
    EmbeddingAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    RerankerAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_instrumentor(
    in_memory_span_exporter: InMemorySpanExporter,
    openai_api_key: str,
) -> None:
    prompt = "Hello, How are you?"
    llm = OpenAIChatModel(model_id="gpt-4o-mini")
    await llm.run([UserMessage(prompt)], stream=False, max_tokens=10)
    spans = list(in_memory_span_exporter.get_finished_spans())
    spans.sort(key=lambda span: span.start_time or 0)
    assert len(spans) == 1
    open_ai_span = [span for span in spans if span.name == "OpenAIChatModel"][0]
    attrs: dict[str, Any] = dict(open_ai_span.attributes or {})
    assert attrs.pop(INPUT_MIME_TYPE) == JSON
    assert attrs.pop(LLM_TOKEN_COUNT_COMPLETION) == 10
    assert attrs.pop(LLM_TOKEN_COUNT_PROMPT) == 13
    assert attrs.pop(LLM_TOKEN_COUNT_TOTAL) == 23
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attrs.pop(SpanAttributes.LLM_COST_COMPLETION) == 0.0001
    assert attrs.pop(SpanAttributes.LLM_COST_PROMPT) == 3.2500000000000004e-05
    assert attrs.pop(SpanAttributes.LLM_COST_TOTAL) == 0.00013250000000000002

    assert attrs.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attrs.pop(OUTPUT_MIME_TYPE) == TEXT
    assert attrs.pop(LLM_MODEL_NAME) == "gpt-4o-mini"
    input_messages = f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{input_messages}.{MESSAGE_CONTENT_TEXT}") == "Hello, How are you?"
    assert attrs.pop(f"{input_messages}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    output_messages = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{output_messages}.{MESSAGE_CONTENT_TEXT}").startswith(
        "Hello! I'm just a computer program"
    )
    assert attrs.pop(f"{output_messages}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert attrs.pop(INPUT_VALUE).startswith(
        '{"input": [{"role": "user", "content": [{"type": "text"'
    )
    assert attrs.pop(LLM_INVOCATION_PARAMETERS).startswith('{"temperature": 0.0, "max_tokens": 10')
    assert attrs.pop(OUTPUT_VALUE).startswith("Hello! I'm just a computer program")
    assert attrs.pop(f"{METADATA}.chunks_count") == 1
    assert attrs.pop(f"{METADATA}.class_name") == "OpenAIChatModel"
    assert attrs.pop(f"{METADATA}.usage.completion_tokens") == "10"
    assert attrs.pop(f"{METADATA}.usage.prompt_tokens") == "13"
    assert attrs.pop(f"{METADATA}.usage.total_tokens") == "23"
    cached_creation_tokens = attrs.pop(f"{METADATA}.usage.cached_creation_tokens", None)
    cached_prompt_tokens = attrs.pop(f"{METADATA}.usage.cached_prompt_tokens", None)
    if cached_creation_tokens is not None:
        assert cached_creation_tokens == "0"
    if cached_prompt_tokens is not None:
        assert cached_prompt_tokens == "0"
    assert attrs == {}, f"Unexpected keys found: {attrs}"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_llm_with_tools(
    in_memory_span_exporter: InMemorySpanExporter,
    openai_api_key: str,
) -> None:
    prompt = "What's the current weather in Las Vegas?"
    llm = OpenAIChatModel(model_id="gpt-4o-mini")
    response = await llm.run(
        [
            SystemMessage("Answer the user's question using the available tools."),
            UserMessage(prompt),
        ],
        tools=[DuckDuckGoSearchTool(), OpenMeteoTool()],
        tool_choice="auto",
        stream=False,
        max_tokens=100,
    )
    assert response.get_text_content() is not None
    spans = list(in_memory_span_exporter.get_finished_spans())
    spans.sort(key=lambda span: span.start_time or 0)
    assert len(spans) == 1
    open_ai_span = [span for span in spans if span.name == "OpenAIChatModel"][0]
    attrs: dict[str, Any] = dict(open_ai_span.attributes or {})
    assert attrs.pop(INPUT_MIME_TYPE) == JSON
    assert attrs.pop(OUTPUT_MIME_TYPE) == TEXT
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attrs.pop(LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attrs.pop(LLM_TOKEN_COUNT_COMPLETION) == 39
    assert attrs.pop(LLM_TOKEN_COUNT_PROMPT) == 252
    assert attrs.pop(LLM_TOKEN_COUNT_TOTAL) == 291
    assert attrs.pop(SpanAttributes.LLM_COST_COMPLETION) == 0.00039000000000000005
    assert attrs.pop(SpanAttributes.LLM_COST_PROMPT) == 0.00063
    assert attrs.pop(SpanAttributes.LLM_COST_TOTAL) == 0.00102

    assert attrs.pop(OPENINFERENCE_SPAN_KIND) == LLM

    assert attrs.pop(LLM_INVOCATION_PARAMETERS).startswith('{"temperature": 0.0, "max_tokens": 100')
    assert attrs.pop(INPUT_VALUE).startswith('{"input": [{"role": "system", "content": "Answer the')
    input_msg_0 = f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{input_msg_0}.{MESSAGE_CONTENT_TEXT}") == (
        "Answer the user's question using the available tools."
    )
    assert attrs.pop(f"{input_msg_0}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"

    input_msg_1 = f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{input_msg_1}.{MESSAGE_CONTENT_TEXT}") == (
        "What's the current weather in Las Vegas?"
    )
    assert attrs.pop(f"{input_msg_1}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
    assert attrs.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    tool_call_base = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    assert attrs.pop(f"{tool_call_base}.{TOOL_CALL_FUNCTION_NAME}") == "OpenMeteoTool"
    assert attrs.pop(f"{tool_call_base}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}") == (
        '{"location_name":"Las Vegas","country":"USA","start_date":null,'
        '"end_date":null,"temperature_unit":"celsius"}'
    )
    assert attrs.pop(f"{METADATA}.chunks_count") == 1
    assert attrs.pop(f"{METADATA}.class_name") == "OpenAIChatModel"
    assert attrs.pop(f"{METADATA}.usage.completion_tokens") == "39"
    cached_creation_tokens = attrs.pop(f"{METADATA}.usage.cached_creation_tokens", None)
    cached_prompt_tokens = attrs.pop(f"{METADATA}.usage.cached_prompt_tokens", None)
    if cached_creation_tokens is not None:
        assert cached_creation_tokens == "0"
    if cached_prompt_tokens is not None:
        assert cached_prompt_tokens == "0"
    assert attrs.pop(f"{METADATA}.usage.prompt_tokens") == "252"
    assert attrs.pop(f"{METADATA}.usage.total_tokens") == "291"
    assert attrs.pop(OUTPUT_VALUE) == ""
    tool_call = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    assert (
        attrs.pop(f"{tool_call}.{ToolCallAttributes.TOOL_CALL_ID}")
        == "call_l3hCeqcnWalcG3C9gI5t9p1w"
    )
    assert attrs.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}").startswith(
        '{"type": "function", "function": {"name": "DuckDuckGo"'
    )
    assert attrs.pop(f"{LLM_TOOLS}.1.{TOOL_JSON_SCHEMA}").startswith(
        '{"type": "function", "function": {"name": "OpenMeteoTool"'
    )
    assert attrs == {}, f"Unexpected keys found: {attrs}"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_llm_records_prompt_cache_token_counts(
    in_memory_span_exporter: InMemorySpanExporter,
    anthropic_api_key: None,
) -> None:
    llm = AnthropicChatModel(model_id="claude-3-5-haiku-20241022")
    await llm.run(
        [SystemMessage("You are a helpful assistant."), UserMessage("Hello, How are you?")],
        stream=False,
        max_tokens=10,
    )
    spans = list(in_memory_span_exporter.get_finished_spans())
    assert len(spans) == 1
    attrs: dict[str, Any] = dict(spans[0].attributes or {})
    assert attrs.get(f"{METADATA}.usage.cached_prompt_tokens") == "2000"
    assert attrs.get(f"{METADATA}.usage.cached_creation_tokens") == "1500"
    assert attrs.get(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 2000
    assert attrs.get(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE) == 1500
    # prompt_tokens already includes the cache read and write counts (13 + 1500 + 2000)
    assert attrs.get(LLM_TOKEN_COUNT_PROMPT) == 3513
    assert attrs.get(LLM_TOKEN_COUNT_TOTAL) == 3523


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent(
    in_memory_span_exporter: InMemorySpanExporter,
    openai_api_key: str,
) -> None:
    llm = OpenAIChatModel(model_id="gpt-4o-mini")
    await llm.run(
        [
            SystemMessage("Answer the user's question using the available tools."),
            UserMessage("What's the current weather in Las Vegas?"),
        ],
        tools=[DuckDuckGoSearchTool(), OpenMeteoTool()],
        stream=False,
    )
    spans = list(in_memory_span_exporter.get_finished_spans())
    spans.sort(key=lambda span: span.start_time or 0)
    assert len(spans) == 1
    attrs: dict[str, Any] = dict(spans[0].attributes or {})
    assert attrs.pop(INPUT_MIME_TYPE) == JSON
    assert attrs.pop(OUTPUT_MIME_TYPE) == TEXT
    assert attrs.pop(INPUT_VALUE).startswith(
        '{"input": [{"role": "system", "content": "Answer the user\'s question'
    )
    assert attrs.pop(OUTPUT_VALUE) == ""
    assert attrs.pop(LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attrs.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attrs.pop(LLM_TOKEN_COUNT_PROMPT) == 252
    assert attrs.pop(LLM_TOKEN_COUNT_COMPLETION) == 39
    assert attrs.pop(LLM_TOKEN_COUNT_TOTAL) == 291
    assert attrs.pop(SpanAttributes.LLM_COST_PROMPT) == 3.78e-05
    assert attrs.pop(SpanAttributes.LLM_COST_COMPLETION) == 2.34e-05
    assert attrs.pop(SpanAttributes.LLM_COST_TOTAL) == 6.12e-05
    assert attrs.pop(LLM_INVOCATION_PARAMETERS).startswith('{"temperature": 0.0')
    sys_msg = f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{sys_msg}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{sys_msg}.{MESSAGE_CONTENT_TEXT}") == (
        "Answer the user's question using the available tools."
    )
    assert attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"

    user_msg = f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{user_msg}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{user_msg}.{MESSAGE_CONTENT_TEXT}") == (
        "What's the current weather in Las Vegas?"
    )
    assert attrs.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
    assert attrs.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    tool_call = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    assert attrs.pop(f"{tool_call}.{ToolCallAttributes.TOOL_CALL_ID}").startswith("call_")
    assert attrs.pop(f"{tool_call}.{TOOL_CALL_FUNCTION_NAME}") == "OpenMeteoTool"
    assert attrs.pop(f"{tool_call}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}") == (
        '{"location_name":"Las Vegas","country":"USA","start_date":null,'
        '"end_date":null,"temperature_unit":"celsius"}'
    )
    assert attrs.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}").startswith(
        '{"type": "function", "function": {"name": "DuckDuckGo"'
    )

    assert attrs.pop(f"{LLM_TOOLS}.1.{TOOL_JSON_SCHEMA}").startswith(
        '{"type": "function", "function": {"name": "OpenMeteoTool"'
    )
    assert attrs.pop(f"{METADATA}.class_name") == "OpenAIChatModel"
    assert attrs.pop(f"{METADATA}.chunks_count") == 1
    assert attrs.pop(f"{METADATA}.usage.prompt_tokens") == "252"
    assert attrs.pop(f"{METADATA}.usage.completion_tokens") == "39"
    assert attrs.pop(f"{METADATA}.usage.total_tokens") == "291"
    cached_creation_tokens = attrs.pop(f"{METADATA}.usage.cached_creation_tokens", None)
    cached_prompt_tokens = attrs.pop(f"{METADATA}.usage.cached_prompt_tokens", None)
    if cached_creation_tokens is not None:
        assert cached_creation_tokens == "0"
    if cached_prompt_tokens is not None:
        assert cached_prompt_tokens == "0"
    assert attrs == {}, f"Unexpected keys found: {attrs}"


@pytest.mark.asyncio
async def test_parallel_tool_calls_preserved(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "id": "chatcmpl-parallel-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_weather_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Paris"}',
                                },
                            },
                            {
                                "id": "call_time_2",
                                "type": "function",
                                "function": {
                                    "name": "get_time",
                                    "arguments": '{"city":"Tokyo"}',
                                },
                            },
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 16, "total_tokens": 36},
        }
    ).encode()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{server.server_port}/v1")
        llm = OpenAIChatModel(model_id="gpt-4o-mini")
        await llm.run([UserMessage("Weather in Paris and time in Tokyo?")], stream=False)
    finally:
        server.shutdown()
        server.server_close()

    chat_spans = [
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "OpenAIChatModel"
    ]
    assert len(chat_spans) == 1
    attrs: dict[str, Any] = dict(chat_spans[0].attributes or {})
    assert attrs.pop(INPUT_MIME_TYPE) == JSON
    assert attrs.pop(OUTPUT_MIME_TYPE) == TEXT
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attrs.pop(LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attrs.pop(LLM_TOKEN_COUNT_COMPLETION) == 16
    assert attrs.pop(LLM_TOKEN_COUNT_PROMPT) == 20
    assert attrs.pop(LLM_TOKEN_COUNT_TOTAL) == 36
    assert isinstance(attrs.pop(SpanAttributes.LLM_COST_COMPLETION), float)
    assert isinstance(attrs.pop(SpanAttributes.LLM_COST_PROMPT), float)
    assert isinstance(attrs.pop(SpanAttributes.LLM_COST_TOTAL), float)
    assert attrs.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attrs.pop(INPUT_VALUE).startswith(
        '{"input": [{"role": "user", "content": [{"type": "text"'
    )
    assert attrs.pop(OUTPUT_VALUE) == ""
    assert attrs.pop(LLM_INVOCATION_PARAMETERS).startswith('{"temperature": 0.0, "stream": false')
    input_messages = f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{input_messages}.{MESSAGE_CONTENT_TEXT}") == (
        "Weather in Paris and time in Tokyo?"
    )
    assert attrs.pop(f"{input_messages}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attrs.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    tc0 = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    tc1 = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.1"
    assert attrs.pop(f"{tc0}.{ToolCallAttributes.TOOL_CALL_ID}") == "call_weather_1"
    assert attrs.pop(f"{tc0}.{TOOL_CALL_FUNCTION_NAME}") == "get_weather"
    assert attrs.pop(f"{tc0}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}") == '{"city":"Paris"}'
    assert attrs.pop(f"{tc1}.{ToolCallAttributes.TOOL_CALL_ID}") == "call_time_2"
    assert attrs.pop(f"{tc1}.{TOOL_CALL_FUNCTION_NAME}") == "get_time"
    assert attrs.pop(f"{tc1}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}") == '{"city":"Tokyo"}'
    assert attrs.pop(f"{METADATA}.class_name") == "OpenAIChatModel"
    assert attrs.pop(f"{METADATA}.chunks_count") == 1
    assert attrs.pop(f"{METADATA}.usage.prompt_tokens") == "20"
    assert attrs.pop(f"{METADATA}.usage.completion_tokens") == "16"
    assert attrs.pop(f"{METADATA}.usage.total_tokens") == "36"
    cached_creation_tokens = attrs.pop(f"{METADATA}.usage.cached_creation_tokens", None)
    cached_prompt_tokens = attrs.pop(f"{METADATA}.usage.cached_prompt_tokens", None)
    if cached_creation_tokens is not None:
        assert cached_creation_tokens == "0"
    if cached_prompt_tokens is not None:
        assert cached_prompt_tokens == "0"
    assert attrs == {}, f"Unexpected keys found: {attrs}"


@pytest.mark.asyncio
async def test_streaming_parallel_tool_calls_preserved(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '"Paris"}'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_b",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": '{"city":'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 1,
                                "function": {"arguments": '"Tokyo"}'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]
    sse_body = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()

    class _StreamHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(sse_body)

        def log_message(self, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{server.server_port}/v1")
        llm = OpenAIChatModel(model_id="gpt-4o-mini")
        await llm.run([UserMessage("Stream weather in Paris and time in Tokyo?")], stream=True)
    finally:
        server.shutdown()
        server.server_close()

    chat_spans = [
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "OpenAIChatModel"
    ]
    assert len(chat_spans) == 1
    attrs: dict[str, Any] = dict(chat_spans[0].attributes or {})
    assert attrs.pop(INPUT_MIME_TYPE) == JSON
    assert attrs.pop(OUTPUT_MIME_TYPE) == TEXT
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attrs.pop(LLM_MODEL_NAME) == "gpt-4o-mini"
    assert isinstance(attrs.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(attrs.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(attrs.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert isinstance(attrs.pop(SpanAttributes.LLM_COST_COMPLETION), float)
    assert isinstance(attrs.pop(SpanAttributes.LLM_COST_PROMPT), float)
    assert isinstance(attrs.pop(SpanAttributes.LLM_COST_TOTAL), float)
    assert attrs.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attrs.pop(INPUT_VALUE).startswith(
        '{"input": [{"role": "user", "content": [{"type": "text"'
    )
    assert attrs.pop(OUTPUT_VALUE) == ""
    assert attrs.pop(LLM_INVOCATION_PARAMETERS).startswith('{"temperature": 0.0, "stream": true')
    input_messages = f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0"
    assert attrs.pop(f"{input_messages}.{MESSAGE_CONTENT_TEXT}") == (
        "Stream weather in Paris and time in Tokyo?"
    )
    assert attrs.pop(f"{input_messages}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attrs.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    tc0 = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    tc1 = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.1"
    assert attrs.pop(f"{tc0}.{ToolCallAttributes.TOOL_CALL_ID}") == "call_a"
    assert attrs.pop(f"{tc0}.{TOOL_CALL_FUNCTION_NAME}") == "get_weather"
    assert attrs.pop(f"{tc0}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}") == '{"city":"Paris"}'
    assert attrs.pop(f"{tc1}.{ToolCallAttributes.TOOL_CALL_ID}") == "call_b"
    assert attrs.pop(f"{tc1}.{TOOL_CALL_FUNCTION_NAME}") == "get_time"
    assert attrs.pop(f"{tc1}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}") == '{"city":"Tokyo"}'
    assert attrs.pop(f"{METADATA}.class_name") == "OpenAIChatModel"
    assert attrs.pop(f"{METADATA}.chunks_count") == 1
    assert int(attrs.pop(f"{METADATA}.usage.prompt_tokens")) > 0
    assert int(attrs.pop(f"{METADATA}.usage.completion_tokens")) > 0
    assert int(attrs.pop(f"{METADATA}.usage.total_tokens")) > 0
    cached_creation_tokens = attrs.pop(f"{METADATA}.usage.cached_creation_tokens", None)
    cached_prompt_tokens = attrs.pop(f"{METADATA}.usage.cached_prompt_tokens", None)
    if cached_creation_tokens is not None:
        assert cached_creation_tokens == "0"
    if cached_prompt_tokens is not None:
        assert cached_prompt_tokens == "0"
    assert attrs == {}, f"Unexpected keys found: {attrs}"


CHAIN = OpenInferenceSpanKindValues.CHAIN.value
EMBEDDING = OpenInferenceSpanKindValues.EMBEDDING.value
LLM = OpenInferenceSpanKindValues.LLM.value
RERANKER = OpenInferenceSpanKindValues.RERANKER.value
RETRIEVER = OpenInferenceSpanKindValues.RETRIEVER.value
JSON = OpenInferenceMimeTypeValues.JSON.value
TEXT = OpenInferenceMimeTypeValues.TEXT.value
DOCUMENT_CONTENT = DocumentAttributes.DOCUMENT_CONTENT
DOCUMENT_ID = DocumentAttributes.DOCUMENT_ID
DOCUMENT_METADATA = DocumentAttributes.DOCUMENT_METADATA
DOCUMENT_SCORE = DocumentAttributes.DOCUMENT_SCORE
EMBEDDING_EMBEDDINGS = SpanAttributes.EMBEDDING_EMBEDDINGS
EMBEDDING_INVOCATION_PARAMETERS = SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS
EMBEDDING_MODEL_NAME = SpanAttributes.EMBEDDING_MODEL_NAME
EMBEDDING_TEXT = EmbeddingAttributes.EMBEDDING_TEXT
EMBEDDING_VECTOR = EmbeddingAttributes.EMBEDDING_VECTOR
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROMPTS = SpanAttributes.LLM_PROMPTS
LLM_PROMPT_TEMPLATE = SpanAttributes.LLM_PROMPT_TEMPLATE
LLM_PROMPT_TEMPLATE_VARIABLES = SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES
LLM_PROMPT_TEMPLATE_VERSION = SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE = (
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE
)
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
METADATA = SpanAttributes.METADATA

OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
RERANKER_INPUT_DOCUMENTS = RerankerAttributes.RERANKER_INPUT_DOCUMENTS
RERANKER_MODEL_NAME = RerankerAttributes.RERANKER_MODEL_NAME
RERANKER_OUTPUT_DOCUMENTS = RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS
RERANKER_QUERY = RerankerAttributes.RERANKER_QUERY
RERANKER_TOP_K = RerankerAttributes.RERANKER_TOP_K
RETRIEVAL_DOCUMENTS = SpanAttributes.RETRIEVAL_DOCUMENTS
SESSION_ID = SpanAttributes.SESSION_ID
TAG_TAGS = SpanAttributes.TAG_TAGS
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
USER_ID = SpanAttributes.USER_ID
LLM_TOOLS = SpanAttributes.LLM_TOOLS
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
