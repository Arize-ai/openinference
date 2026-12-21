import json
from typing import Any, Dict

import pytest
import respx
from httpx import Response
from mistralai.client import Mistral
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import SpanAttributes

# Mistral reports cached and audio prompt tokens under usage.prompt_tokens_details.
USAGE = {
    "prompt_tokens": 1200,
    "completion_tokens": 8,
    "total_tokens": 1208,
    "prompt_tokens_details": {"cached_tokens": 1024, "audio_tokens": 16},
}


def _response() -> Dict[str, Any]:
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 1758000000,
        "model": "mistral-small-latest",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Paris.", "tool_calls": None},
                "finish_reason": "stop",
            }
        ],
        "usage": USAGE,
    }


def _stream_body() -> str:
    def chunk(delta: Dict[str, Any], **extra: Any) -> str:
        event = {
            "id": "cmpl-1",
            "object": "chat.completion.chunk",
            "created": 1758000000,
            "model": "mistral-small-latest",
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": extra.pop("finish_reason", None),
                    "logprobs": None,
                }
            ],
            **extra,
        }
        return "data: " + json.dumps(event) + "\n\n"

    return (
        chunk({"role": "assistant", "content": "Paris."})
        + chunk({"content": ""}, finish_reason="stop", usage=USAGE)
        + "data: [DONE]\n\n"
    )


@pytest.mark.parametrize("stream", [False, True])
@respx.mock
def test_prompt_token_details_are_recorded(
    stream: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    in_memory_span_exporter.clear()
    route = respx.post("https://api.mistral.ai/v1/chat/completions")
    messages: Any = [{"role": "user", "content": "What is the capital of France?"}]
    if stream:
        route.mock(
            return_value=Response(
                200, text=_stream_body(), headers={"content-type": "text/event-stream"}
            )
        )
        list(mistral_sync_client.chat.stream(model="mistral-small-latest", messages=messages))
    else:
        route.mock(return_value=Response(200, json=_response()))
        mistral_sync_client.chat.complete(model="mistral-small-latest", messages=messages)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 1200
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 8
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 1208
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 1024
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO] == 16
