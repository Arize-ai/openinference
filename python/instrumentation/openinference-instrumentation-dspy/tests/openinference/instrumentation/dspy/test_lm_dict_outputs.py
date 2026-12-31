"""LLM spans must record output messages when DSPy < 3.5 returns dicts instead of strings."""

from importlib.metadata import version
from typing import Any, Callable, Dict, Generator, Optional, Tuple, cast

import dspy
import litellm
import pytest
from openai.types.responses import Response
from opentelemetry import trace as trace_api
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pytest import MonkeyPatch

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.dspy import DSPyInstrumentor
from openinference.semconv.trace import MessageAttributes, SpanAttributes, ToolCallAttributes

VERSION = cast(Tuple[int, int, int], tuple(map(int, version("dspy").split(".")[:3])))
_OUT = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
_CALL = f"{_OUT}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> trace_api.TracerProvider:
    tracer_provider = trace_sdk.TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


@pytest.fixture()
def config() -> TraceConfig:
    return TraceConfig()


@pytest.fixture(autouse=True)
def instrument(
    tracer_provider: trace_api.TracerProvider, config: TraceConfig
) -> Generator[None, None, None]:
    DSPyInstrumentor().instrument(tracer_provider=tracer_provider, config=config)  # type: ignore[no-untyped-call,unused-ignore]
    yield
    DSPyInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]


def _chat_response(content: Optional[str] = "Let me check.") -> Any:
    return litellm.ModelResponse(
        model="gpt-4o",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
            }
        ],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


def _responses_api_response(with_tool_call: bool = True) -> Any:
    message_item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Let me check.", "annotations": []}],
    }
    function_call_item = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "get_weather",
        "arguments": '{"city": "Paris"}',
        "status": "completed",
    }
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-4o",
            "output": [message_item, function_call_item] if with_tool_call else [message_item],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
    )


def _output_message_attributes(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    (span,) = exporter.get_finished_spans()
    return {
        k: v
        for k, v in (span.attributes or {}).items()
        if k.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES)
    }


_ROLE = {f"{_OUT}.{MessageAttributes.MESSAGE_ROLE}": "assistant"}
_TEXT = {f"{_OUT}.{MessageAttributes.MESSAGE_CONTENT}": "Let me check."}
_TOOL_CALL = {
    f"{_CALL}.{ToolCallAttributes.TOOL_CALL_ID}": "call_1",
    f"{_CALL}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_weather",
    f"{_CALL}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}": '{"city": "Paris"}',
}


def _call_lm(monkeypatch: MonkeyPatch, model_type: str, response: Any, is_async: bool) -> Any:
    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        return response

    async def aforward(self: Any, *args: Any, **kwargs: Any) -> Any:
        return response

    monkeypatch.setattr(dspy.LM, "forward", forward)
    monkeypatch.setattr(dspy.LM, "aforward", aforward)
    lm = dspy.LM("openai/gpt-4o", model_type=model_type, cache=False, api_key="sk-fake-key")
    if is_async:
        return lm.acall("Weather in Paris?")
    return lm("Weather in Paris?")


@pytest.mark.skipif(VERSION >= (3, 5, 0), reason="DSPy 3.5 returns lm15 Responses instead of dicts")
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "model_type, make_response, expected",
    [
        pytest.param("chat", _chat_response, {**_ROLE, **_TEXT, **_TOOL_CALL}, id="chat"),
        pytest.param(
            "chat", lambda: _chat_response(content=None), {**_ROLE, **_TOOL_CALL}, id="chat-no-text"
        ),
        pytest.param(
            "responses", _responses_api_response, {**_ROLE, **_TEXT, **_TOOL_CALL}, id="responses"
        ),
        pytest.param(
            "responses",
            lambda: _responses_api_response(with_tool_call=False),
            {**_ROLE, **_TEXT},
            id="responses-text-only",
        ),
    ],
)
async def test_output_messages_from_dict_outputs(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: MonkeyPatch,
    model_type: str,
    make_response: Callable[[], Any],
    expected: Dict[str, Any],
    is_async: bool,
) -> None:
    outputs = _call_lm(monkeypatch, model_type, make_response(), is_async)
    if is_async:
        outputs = await outputs
    # DSPy itself returns dicts here, which is what the instrumentor must handle.
    assert isinstance(outputs[0], dict)
    assert _output_message_attributes(in_memory_span_exporter) == expected


@pytest.mark.skipif(VERSION >= (3, 5, 0), reason="DSPy 3.5 returns lm15 Responses instead of dicts")
@pytest.mark.parametrize("config", [TraceConfig(hide_output_text=True)])
def test_output_text_is_masked_in_dict_outputs(
    in_memory_span_exporter: InMemorySpanExporter, monkeypatch: MonkeyPatch
) -> None:
    _call_lm(monkeypatch, "chat", _chat_response(), is_async=False)
    assert _output_message_attributes(in_memory_span_exporter) == {
        **_ROLE,
        f"{_OUT}.{MessageAttributes.MESSAGE_CONTENT}": "__REDACTED__",
        **_TOOL_CALL,
    }
