import json
from typing import Any

import httpx
import pytest
from langchain_openai import ChatOpenAI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.instrumentation.langchain._tracer import (
    _is_lc_usage_metadata,
    _is_raw_anthropic_usage_with_cache_read_or_write,
    _token_counts_from_lc_usage_metadata,
    _token_counts_from_raw_anthropic_usage_with_cache_read_or_write,
)
from openinference.semconv.trace import SpanAttributes


@pytest.mark.parametrize(
    "usage_metadata,expected,is_valid",
    [
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="basic",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 35,
                "input_token_details": {"cache_creation": 3, "cache_read": 2},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 15,  # 10 + 3 + 2
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 35,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 3,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 2,
            },
            True,
            id="bedrock_converse",
        ),
        pytest.param(
            {
                "input_tokens": 5,
                "output_tokens": 10,
                "total_tokens": 15,
                "input_token_details": {"cache_creation": 20, "cache_read": 10},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 35,  # 5 + 20 + 10
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 10,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 45,  # adjusted
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 20,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 10,
            },
            True,
            id="bedrock_invokemodel",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
                "input_token_details": {"audio": 5},
                "output_token_details": {"reasoning": 3},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO: 5,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 3,
            },
            True,
            id="non_cache_details",
        ),
        pytest.param(
            {
                "input_tokens": 2000,
                "output_tokens": 300,
                "total_tokens": 2300,
                "input_token_details": {
                    "audio": 5,
                    "flex": 464,
                    "flex_cache_read": 1536,
                    "flex_cache_creation": 128,
                },
                "output_token_details": {"audio": 7, "flex": 108, "flex_reasoning": 192},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 2000,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 300,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 2300,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO: 5,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 1536,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 128,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_AUDIO: 7,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 192,
            },
            True,
            id="flex_service_tier",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
                "input_token_details": {"priority": 10, "priority_cache_read": 0},
                "output_token_details": {"priority": 20, "priority_reasoning": 0},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="priority_service_tier_zero_details",
        ),
        pytest.param(
            # The two "cache_read" keys are the same tokens, so they must not be added up.
            {
                "input_tokens": 2000,
                "output_tokens": 30,
                "total_tokens": 2030,
                "input_token_details": {
                    "cache_read": 1536,
                    "flex": 464,
                    "flex_cache_read": 1536,
                    "cache_creation": 128,
                    "flex_cache_creation": 0,
                    "priority_cache_creation": None,
                },
                "output_token_details": {"reasoning": 0, "flex": 20, "flex_reasoning": 10},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 2000,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 30,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 2030,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 1536,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 128,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 10,
            },
            True,
            id="keys_with_and_without_service_tier",
        ),
        pytest.param(
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 0,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 0,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 0,
            },
            True,
            id="zeros",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
                "input_token_details": {"cache_creation": 0, "cache_read": 0},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="zero_cache_no_details",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
                "input_token_details": {},
                "output_token_details": {},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="empty_details",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20},
            {},
            False,
            id="missing_total",
        ),
        pytest.param(
            {"input_tokens": "10", "output_tokens": 20, "total_tokens": 30},
            {},
            False,
            id="wrong_type",
        ),
        pytest.param(
            {"output_tokens": 20, "total_tokens": 30},
            {},
            False,
            id="missing_field",
        ),
    ],
)
def test_token_counts_from_lc_usage_metadata(
    usage_metadata: dict[str, Any], expected: dict[str, int], is_valid: bool
) -> None:
    """Test _token_counts_from_lc_usage_metadata with various inputs."""
    assert _is_lc_usage_metadata(usage_metadata) == is_valid
    if _is_lc_usage_metadata(usage_metadata):
        result = dict(_token_counts_from_lc_usage_metadata(usage_metadata))
        assert result == expected


@pytest.mark.parametrize("service_tier", ["default", "flex", "priority"])
@pytest.mark.parametrize(
    "use_responses_api",
    [
        pytest.param(False, id="chat_completions_stream"),
        pytest.param(True, id="responses_api"),
    ],
)
def test_openai_token_details_do_not_depend_on_service_tier(
    use_responses_api: bool,
    service_tier: str,
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    model = ChatOpenAI(
        model="gpt-5-mini",
        service_tier=service_tier,
        stream_usage=True,
        use_responses_api=use_responses_api,
    )
    if use_responses_api:
        respx_mock.post("https://api.openai.com/v1/responses").respond(json=_response(service_tier))
        model.invoke("hi")
    else:
        respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_chat_completion_stream(service_tier)
        )
        list(model.stream("hi"))

    (span,) = in_memory_span_exporter.get_finished_spans()
    token_counts = {
        key: value
        for key, value in (span.attributes or {}).items()
        if key.startswith("llm.token_count.")
    }
    assert token_counts == {
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 2000,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 300,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 2300,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 1536,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 192,
    }


def _response(service_tier: str) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-5-mini",
        "status": "completed",
        "service_tier": service_tier,
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 2000,
            "output_tokens": 300,
            "total_tokens": 2300,
            "input_tokens_details": {"cached_tokens": 1536},
            "output_tokens_details": {"reasoning_tokens": 192},
        },
    }


def _chat_completion_stream(service_tier: str) -> httpx.Response:
    chunks: list[dict[str, Any]] = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "hello"},
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 300,
                "total_tokens": 2300,
                "prompt_tokens_details": {"cached_tokens": 1536},
                "completion_tokens_details": {"reasoning_tokens": 192},
            },
        },
    ]
    events = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5-mini",
            "service_tier": service_tier,
            **chunk,
        }
        for chunk in chunks
    ]
    content = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})


@pytest.mark.parametrize(
    "usage,expected,is_valid",
    [
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 3,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 18,  # 10 + 5 + 3
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 5,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 3,
            },
            True,
            id="both",
        ),
        pytest.param(
            {"input_tokens": 15, "output_tokens": 25, "cache_creation_input_tokens": 8},
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 23,  # 15 + 8
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 25,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 8,
            },
            True,
            id="write",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": 18, "cache_read_input_tokens": 6},
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 18,  # 12 + 6
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 18,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 6,
            },
            True,
            id="read",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20, "cache_creation_input_tokens": 0},
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
            },
            True,
            id="zero_cache_write",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
            },
            True,
            id="zero_both_cache",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20},
            {},
            False,
            id="no_cache",
        ),
        pytest.param(
            {"input_tokens": "10", "output_tokens": 20, "cache_read_input_tokens": 5},
            {},
            False,
            id="wrong_type",
        ),
        pytest.param(
            {"output_tokens": 20, "cache_read_input_tokens": 5},
            {},
            False,
            id="missing_field",
        ),
    ],
)
def test_token_counts_from_raw_anthropic_usage(
    usage: dict[str, Any], expected: dict[str, int], is_valid: bool
) -> None:
    """Test Anthropic usage with cache."""
    assert _is_raw_anthropic_usage_with_cache_read_or_write(usage) == is_valid
    if _is_raw_anthropic_usage_with_cache_read_or_write(usage):
        result = dict(_token_counts_from_raw_anthropic_usage_with_cache_read_or_write(usage))
        assert result == expected
