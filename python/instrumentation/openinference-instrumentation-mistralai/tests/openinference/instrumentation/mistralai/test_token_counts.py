import json
from typing import Any, Dict

import pytest
import respx
from httpx import Response
from mistralai.client import Mistral
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

# Mistral reports cached and audio prompt tokens under usage.prompt_tokens_details.
USAGE = {
    "prompt_tokens": 1200,
    "completion_tokens": 8,
    "total_tokens": 1208,
    "prompt_tokens_details": {"cached_tokens": 1024, "audio_tokens": 16},
}
USAGE_WITHOUT_DETAILS = {"prompt_tokens": 1200, "completion_tokens": 8, "total_tokens": 1208}
QUESTION = "What is the capital of France?"
ANSWER = "Paris."


def _response(usage: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 1758000000,
        "model": "mistral-small-latest",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": ANSWER, "tool_calls": None},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def _stream_body(usage: Dict[str, Any]) -> str:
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
        chunk({"role": "assistant", "content": ANSWER})
        + chunk({"content": ""}, finish_reason="stop", usage=usage)
        + "data: [DONE]\n\n"
    )


def _pop_chat_attributes(
    stream: bool,
    usage: Dict[str, Any],
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Dict[str, Any]:
    # Leaves only the prompt token details, so each test can assert on exactly those.
    in_memory_span_exporter.clear()
    route = respx.post("https://api.mistral.ai/v1/chat/completions")
    messages: Any = [{"role": "user", "content": QUESTION}]
    if stream:
        route.mock(
            return_value=Response(
                200, text=_stream_body(usage), headers={"content-type": "text/event-stream"}
            )
        )
        list(mistral_sync_client.chat.stream(model="mistral-small-latest", messages=messages))
    else:
        route.mock(return_value=Response(200, json=_response(usage)))
        mistral_sync_client.chat.complete(model="mistral-small-latest", messages=messages)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    span_kind = attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
    assert span_kind == OpenInferenceSpanKindValues.LLM.value
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE))["model"] == "mistral-small-latest"
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    invocation_parameters = json.loads(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))
    assert invocation_parameters["model"] == "mistral-small-latest"
    assert invocation_parameters["stream"] is stream
    user = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{user}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{user}.{MessageAttributes.MESSAGE_CONTENT}") == QUESTION
    assert isinstance(attributes.pop(SpanAttributes.OUTPUT_VALUE), str)
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{output}.{MessageAttributes.MESSAGE_CONTENT}") == ANSWER
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "mistral-small-latest"
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert (
        attributes.pop(SpanAttributes.LLM_PROVIDER)
        == OpenInferenceLLMProviderValues.MISTRALAI.value
    )
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == OpenInferenceLLMSystemValues.MISTRALAI.value
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 1200
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 8
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 1208
    return attributes


@pytest.mark.parametrize("stream", [False, True])
@respx.mock
def test_prompt_token_details_are_recorded(
    stream: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    attributes = _pop_chat_attributes(stream, USAGE, mistral_sync_client, in_memory_span_exporter)
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 1024
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO) == 16
    assert attributes == {}


@pytest.mark.parametrize("stream", [False, True])
@respx.mock
def test_prompt_token_details_are_omitted_when_usage_has_none(
    stream: bool,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    attributes = _pop_chat_attributes(
        stream, USAGE_WITHOUT_DETAILS, mistral_sync_client, in_memory_span_exporter
    )
    assert attributes == {}
