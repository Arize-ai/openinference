import json
from typing import Any, Dict, List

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
    ToolCallAttributes,
)

# The SDK types a function call's arguments as `Union[Dict[str, Any], str]`, so an
# application, or the API, can give them as a JSON object. OpenTelemetry drops a dict
# attribute value, so they have to be recorded as a JSON string.
ARGUMENTS = {"city": "Paris"}
TOOL_CALL_ID = "abc123XYZ"
MODEL = "mistral-large-latest"
QUESTION = "Weather in Paris?"


def _tool_call() -> Dict[str, Any]:
    return {
        "id": TOOL_CALL_ID,
        "type": "function",
        "function": {"name": "get_weather", "arguments": ARGUMENTS},
    }


def _completion(message: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 1758000000,
        "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "total_tokens": 8, "completion_tokens": 3},
    }


def _sse(events: List[Dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def _pop_tool_call(attributes: Dict[str, Any], message: str) -> None:
    tool_call = f"{message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    assert attributes.pop(f"{tool_call}.{ToolCallAttributes.TOOL_CALL_ID}") == TOOL_CALL_ID
    assert (
        attributes.pop(f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}") == "get_weather"
    )
    arguments = attributes.pop(
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
    )
    assert isinstance(arguments, str) and json.loads(arguments) == ARGUMENTS


def _pop_common_attributes(attributes: Dict[str, Any], stream: bool) -> None:
    # Everything but the input messages after the first and the token counts,
    # which only the non-streaming test has.
    span_kind = attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
    assert span_kind == OpenInferenceSpanKindValues.LLM.value
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE))["model"] == MODEL
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    invocation_parameters = json.loads(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))
    assert invocation_parameters == {"model": MODEL, "stream": stream}
    user = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{user}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{user}.{MessageAttributes.MESSAGE_CONTENT}") == QUESTION
    assert isinstance(attributes.pop(SpanAttributes.OUTPUT_VALUE), str)
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    output = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    _pop_tool_call(attributes, output)
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == MODEL
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "tool_calls"
    assert (
        attributes.pop(SpanAttributes.LLM_PROVIDER)
        == OpenInferenceLLMProviderValues.MISTRALAI.value
    )
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == OpenInferenceLLMSystemValues.MISTRALAI.value


@respx.mock
def test_tool_call_arguments_given_as_an_object_are_recorded_on_input_and_output(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    in_memory_span_exporter.clear()
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(
            200,
            json=_completion({"role": "assistant", "content": "", "tool_calls": [_tool_call()]}),
        )
    )
    mistral_sync_client.chat.complete(
        model=MODEL,
        messages=[
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call()]},
            {"role": "tool", "tool_call_id": TOOL_CALL_ID, "content": "sunny"},
        ],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    _pop_common_attributes(attributes, stream=False)
    assistant = f"{SpanAttributes.LLM_INPUT_MESSAGES}.1"
    assert attributes.pop(f"{assistant}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    _pop_tool_call(attributes, assistant)
    tool = f"{SpanAttributes.LLM_INPUT_MESSAGES}.2"
    assert attributes.pop(f"{tool}.{MessageAttributes.MESSAGE_ROLE}") == "tool"
    assert attributes.pop(f"{tool}.{MessageAttributes.MESSAGE_CONTENT}") == "sunny"
    assert attributes.pop(f"{tool}.{MessageAttributes.MESSAGE_TOOL_CALL_ID}") == TOOL_CALL_ID
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 5
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 3
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 8
    assert not attributes


@respx.mock
def test_streamed_tool_call_arguments_given_as_an_object_are_recorded(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    in_memory_span_exporter.clear()

    def chunk(delta: Dict[str, Any], finish_reason: Any = None) -> Dict[str, Any]:
        return {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 1758000000,
            "model": MODEL,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    body = _sse(
        [
            chunk({"role": "assistant", "content": ""}),
            chunk({"tool_calls": [_tool_call()]}),
            chunk({"content": ""}, finish_reason="tool_calls"),
        ]
    )
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    list(
        mistral_sync_client.chat.stream(
            model=MODEL,
            messages=[{"role": "user", "content": QUESTION}],
        )
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    _pop_common_attributes(attributes, stream=True)
    assert not attributes
