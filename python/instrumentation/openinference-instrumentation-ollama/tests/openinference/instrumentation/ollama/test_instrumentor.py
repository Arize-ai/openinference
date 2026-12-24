import asyncio
import base64
import gc
import json
from typing import Any, AsyncGenerator, AsyncIterator, Dict, Generator, Iterator, cast

import httpx
import ollama
import pytest
from httpx import CloseError
from ollama import ChatResponse, Message
from ollama._client import AsyncClient, Client
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._importlib_metadata import entry_points

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    using_attributes,
)
from openinference.instrumentation.ollama import OllamaInstrumentor
from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

# The committed cassettes in tests/cassettes/ were recorded against a local
# Ollama server running this model. To re-record, start `ollama serve`, pull
# the model, and run pytest with `--record-mode=rewrite`.
MODEL = "qwen3.6:latest"
OPTIONS = {"temperature": 0, "seed": 42}


def _content_item(prefix: str, index: int, key: str) -> str:
    return f"{prefix}.{MessageAttributes.MESSAGE_CONTENTS}.{index}.{key}"


def _assert_reasoning_and_text(
    attrs: Dict[str, Any], prefix: str, thinking: str, content: str
) -> None:
    assert f"{prefix}.{MessageAttributes.MESSAGE_CONTENT}" not in attrs
    type_, text = (
        MessageContentAttributes.MESSAGE_CONTENT_TYPE,
        MessageContentAttributes.MESSAGE_CONTENT_TEXT,
    )
    assert attrs[_content_item(prefix, 0, type_)] == "reasoning"
    assert attrs[_content_item(prefix, 0, text)] == thinking
    assert attrs[_content_item(prefix, 1, type_)] == "text"
    assert attrs[_content_item(prefix, 1, text)] == content


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> TracerProvider:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


@pytest.fixture(autouse=True)
def instrument(tracer_provider: TracerProvider) -> Iterator[None]:
    OllamaInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]
    yield
    OllamaInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]


def test_oitracer(tracer_provider: TracerProvider) -> None:
    assert isinstance(OllamaInstrumentor()._tracer, OITracer)  # type: ignore[no-untyped-call,unused-ignore]


def test_entrypoint_for_opentelemetry_instrument() -> None:
    (instrumentor_entrypoint,) = entry_points(group="opentelemetry_instrumentor", name="ollama")
    instrumentor = instrumentor_entrypoint.load()()
    assert isinstance(instrumentor, OllamaInstrumentor)


@pytest.mark.vcr
def test_chat(in_memory_span_exporter: InMemorySpanExporter) -> None:
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
        options=OPTIONS,
    )
    assert response.message.content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs: dict[str, Any] = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert (
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"] == "user"
    )
    assert (
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "Why is the sky blue? Answer in one sentence."
    )
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"]
        == "assistant"
    )
    assert response.message.thinking
    _assert_reasoning_and_text(
        attrs,
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0",
        response.message.thinking,
        response.message.content or "",
    )
    prompt_tokens = attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT]
    completion_tokens = attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION]
    assert isinstance(prompt_tokens, int) and prompt_tokens > 0
    assert isinstance(completion_tokens, int) and completion_tokens > 0
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == prompt_tokens + completion_tokens
    assert SpanAttributes.INPUT_VALUE in attrs
    assert SpanAttributes.OUTPUT_VALUE in attrs


@pytest.mark.vcr
def test_chat_with_tool_call(in_memory_span_exporter: InMemorySpanExporter) -> None:
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "What is the weather in Paris? Use the get_current_weather tool.",
            }
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get the current weather in a city.",
                    "parameters": {
                        "type": "object",
                        "required": ["city"],
                        "properties": {"city": {"type": "string", "description": "The city name."}},
                    },
                },
            }
        ],
        options=OPTIONS,
    )
    assert response.message.tool_calls

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    assert attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] == "get_current_weather"
    raw_args = attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"]
    assert isinstance(json.loads(str(raw_args)), dict)
    # The tool schema is recorded on the request side.
    schema = json.loads(
        str(attrs[f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"])
    )
    assert schema["function"]["name"] == "get_current_weather"


@pytest.mark.vcr
def test_chat_with_callable_tool(in_memory_span_exporter: InMemorySpanExporter) -> None:
    def add_two_numbers(a: int, b: int) -> int:
        """Add two numbers.

        Args:
            a: The first number.
            b: The second number.
        """
        return a + b

    ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "What is 2 + 3? Use the add_two_numbers tool."}],
        tools=[add_two_numbers],
        options=OPTIONS,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    schema = json.loads(
        str(attrs[f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"])
    )
    # The schema must be a JSON tool definition, not the function's repr.
    assert schema["function"]["name"] == "add_two_numbers"
    assert schema["function"]["parameters"]["required"] == ["a", "b"]


@pytest.mark.vcr
async def test_async_chat(in_memory_span_exporter: InMemorySpanExporter) -> None:
    response = await AsyncClient().chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
        options=OPTIONS,
    )
    assert response.message.content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncChat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert SpanAttributes.LLM_TOKEN_COUNT_TOTAL in attrs


@pytest.mark.vcr
def test_chat_stream(in_memory_span_exporter: InMemorySpanExporter) -> None:
    stream = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Count from 1 to 5, digits only."}],
        stream=True,
        options=OPTIONS,
    )
    # The span must not finish until the stream is exhausted.
    assert len(in_memory_span_exporter.get_finished_spans()) == 0
    chunks = list(stream)
    assert len(chunks) > 1

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    streamed_content = "".join(chunk.message.content or "" for chunk in chunks)
    streamed_thinking = "".join(chunk.message.thinking or "" for chunk in chunks)
    assert streamed_thinking
    _assert_reasoning_and_text(
        attrs, f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0", streamed_thinking, streamed_content
    )
    assert SpanAttributes.LLM_TOKEN_COUNT_TOTAL in attrs
    assert "generator" not in str(attrs[SpanAttributes.OUTPUT_VALUE])


@pytest.mark.vcr
async def test_async_chat_stream(in_memory_span_exporter: InMemorySpanExporter) -> None:
    stream = await AsyncClient().chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Count from 1 to 5, digits only."}],
        stream=True,
        options=OPTIONS,
    )
    chunks = [chunk async for chunk in stream]
    assert len(chunks) > 1

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncChat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    streamed_content = "".join(chunk.message.content or "" for chunk in chunks)
    streamed_thinking = "".join(chunk.message.thinking or "" for chunk in chunks)
    assert streamed_thinking
    _assert_reasoning_and_text(
        attrs, f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0", streamed_thinking, streamed_content
    )
    assert SpanAttributes.LLM_TOKEN_COUNT_TOTAL in attrs


@pytest.mark.vcr
def test_chat_error_records_model_name(in_memory_span_exporter: InMemorySpanExporter) -> None:
    with pytest.raises(Exception):
        ollama.chat(
            model="nonexistent-model:latest",
            messages=[{"role": "user", "content": "Why is the sky blue?"}],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "nonexistent-model:latest"


def _assert_interrupted_span(
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    name: str,
    exception_type: "type[BaseException]",
) -> Dict[str, Any]:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == name
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert span.status.description is not None
    assert span.status.description.startswith(f"{exception_type.__name__}:")
    assert [event.name for event in span.events] == ["exception"]
    event_type = str(dict(span.events[0].attributes or {})["exception.type"])
    assert event_type.rsplit(".", 1)[-1] == exception_type.__name__
    assert "Calling end() on an ended span" not in caplog.text
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    return attrs


def test_chat_keyboard_interrupt_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    interrupt = KeyboardInterrupt()

    def _interrupted(self: Any, *a: Any, **k: Any) -> Any:
        raise interrupt

    monkeypatch.setattr(Client, "_request", _interrupted)

    with pytest.raises(KeyboardInterrupt) as excinfo:
        ollama.chat(model=MODEL, messages=[{"role": "user", "content": "hi"}])

    assert excinfo.value is interrupt
    attrs = _assert_interrupted_span(in_memory_span_exporter, caplog, "Chat", KeyboardInterrupt)
    assert SpanAttributes.OUTPUT_VALUE not in attrs


async def test_async_chat_cancelled_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = asyncio.Event()

    async def _hang(self: Any, *a: Any, **k: Any) -> Any:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(AsyncClient, "_request", _hang)

    task = asyncio.create_task(
        AsyncClient().chat(model=MODEL, messages=[{"role": "user", "content": "hi"}])
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert task.cancelled()
    attrs = _assert_interrupted_span(
        in_memory_span_exporter, caplog, "AsyncChat", asyncio.CancelledError
    )
    assert SpanAttributes.OUTPUT_VALUE not in attrs


def test_chat_stream_keyboard_interrupt_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    interrupt = KeyboardInterrupt()

    def _stream_chunks(self: Any, *a: Any, **k: Any) -> Iterator[ChatResponse]:
        yield ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="The sky "),
            done=False,
        )
        raise interrupt

    monkeypatch.setattr(Client, "_request", _stream_chunks)

    stream = ollama.chat(model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True)
    with pytest.raises(KeyboardInterrupt) as excinfo:
        list(stream)

    assert excinfo.value is interrupt
    attrs = _assert_interrupted_span(in_memory_span_exporter, caplog, "Chat", KeyboardInterrupt)
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "The sky "
    )


async def test_async_chat_stream_cancelled_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_chunk = asyncio.Event()

    async def _stream_chunks() -> AsyncIterator[ChatResponse]:
        yield ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="The sky "),
            done=False,
        )
        await asyncio.Event().wait()

    async def _request(self: Any, *a: Any, **k: Any) -> AsyncIterator[ChatResponse]:
        return _stream_chunks()

    monkeypatch.setattr(AsyncClient, "_request", _request)

    async def _consume() -> None:
        stream = await AsyncClient().chat(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True
        )
        async for _ in stream:
            first_chunk.set()

    task = asyncio.create_task(_consume())
    await first_chunk.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert task.cancelled()
    attrs = _assert_interrupted_span(
        in_memory_span_exporter, caplog, "AsyncChat", asyncio.CancelledError
    )
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "The sky "
    )


@pytest.mark.vcr
def test_suppress_tracing(in_memory_span_exporter: InMemorySpanExporter) -> None:
    from openinference.instrumentation import suppress_tracing

    with suppress_tracing():
        ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
            options=OPTIONS,
        )
    assert len(in_memory_span_exporter.get_finished_spans()) == 0


@pytest.mark.vcr
def test_context_attributes_propagation(in_memory_span_exporter: InMemorySpanExporter) -> None:
    with using_attributes(
        session_id="my-session",
        user_id="my-user",
        metadata={"env": "test"},
        tags=["tag-1", "tag-2"],
    ):
        ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
            options=OPTIONS,
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs: dict[str, Any] = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert attrs[SpanAttributes.SESSION_ID] == "my-session"
    assert attrs[SpanAttributes.USER_ID] == "my-user"
    assert json.loads(str(attrs[SpanAttributes.METADATA])) == {"env": "test"}
    assert list(attrs[SpanAttributes.TAG_TAGS]) == ["tag-1", "tag-2"]


@pytest.mark.vcr
def test_trace_config_masking(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
) -> None:
    instrumentor = OllamaInstrumentor()  # type: ignore[no-untyped-call,unused-ignore]
    instrumentor.uninstrument()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_inputs=True, hide_outputs=True),
    )
    ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "This contains PII"}],
        options=OPTIONS,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert not any(key.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for key in attrs)
    assert not any(key.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES) for key in attrs)


# ---------------------------------------------------------------------------
# Fault-injection tests below monkeypatch the client transport because the
# scenarios (abandoned streams, mid-stream failures, thinking-model output)
# cannot be captured deterministically in a vcr cassette.
# ---------------------------------------------------------------------------


def test_chat_stream_abandoned_before_iteration(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _stream_chunks(self: Any, *a: Any, **k: Any) -> Iterator[ChatResponse]:
        yield ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="hi"),
            done=True,
        )

    monkeypatch.setattr(Client, "_request", _stream_chunks)

    stream = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Why is the sky blue?"}],
        stream=True,
    )
    # Drop the stream without ever iterating it: the span must still be
    # finished (with status UNSET, to distinguish it from a completed stream).
    del stream
    gc.collect()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL


def test_chat_stream_error_keeps_partial_output(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _stream_chunks(self: Any, *a: Any, **k: Any) -> Iterator[ChatResponse]:
        yield ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="The sky "),
            done=False,
        )
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(Client, "_request", _stream_chunks)

    with pytest.raises(RuntimeError):
        list(
            ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": "Why is the sky blue?"}],
                stream=True,
            )
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    # The partial output that arrived before the failure is preserved.
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "The sky "
    )
    assert SpanAttributes.OUTPUT_VALUE in attrs


@pytest.mark.parametrize("close_fails", [False, True])
def test_chat_stream_close(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    close_fails: bool,
) -> None:
    def stream_chunks(self: Any, *args: Any, **kwargs: Any) -> Iterator[ChatResponse]:
        try:
            yield ChatResponse(model=MODEL, message=Message(role="assistant", content="hi"))
        finally:
            if close_fails:
                raise CloseError("connection closed with an error")

    monkeypatch.setattr(Client, "_request", stream_chunks)
    stream = cast(
        Generator[ChatResponse, None, None], ollama.Client().chat(model=MODEL, stream=True)
    )
    assert next(stream).message.content == "hi"
    if close_fails:
        with pytest.raises(CloseError, match="connection closed with an error"):
            stream.close()
    else:
        stream.close()

    (span,) = in_memory_span_exporter.get_finished_spans()
    expected_status = trace_api.StatusCode.ERROR if close_fails else trace_api.StatusCode.UNSET
    assert span.status.status_code == expected_status
    assert any(event.name == "exception" for event in span.events) == close_fails
    attrs = dict(span.attributes or {})
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "hi"
    )


@pytest.mark.parametrize("close_fails", [False, True])
async def test_async_chat_stream_close(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    close_fails: bool,
) -> None:
    async def stream_chunks() -> AsyncIterator[ChatResponse]:
        try:
            yield ChatResponse(model=MODEL, message=Message(role="assistant", content="hi"))
        finally:
            if close_fails:
                raise CloseError("connection closed with an error")

    async def request(self: Any, *args: Any, **kwargs: Any) -> AsyncIterator[ChatResponse]:
        return stream_chunks()

    monkeypatch.setattr(AsyncClient, "_request", request)
    stream = cast(
        AsyncGenerator[ChatResponse, None],
        await ollama.AsyncClient().chat(model=MODEL, stream=True),
    )
    assert (await stream.__anext__()).message.content == "hi"
    if close_fails:
        with pytest.raises(CloseError, match="connection closed with an error"):
            await stream.aclose()
    else:
        await stream.aclose()

    (span,) = in_memory_span_exporter.get_finished_spans()
    expected_status = trace_api.StatusCode.ERROR if close_fails else trace_api.StatusCode.UNSET
    assert span.status.status_code == expected_status
    assert any(event.name == "exception" for event in span.events) == close_fails
    attrs = dict(span.attributes or {})
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "hi"
    )


def test_chat_stream_merges_thinking(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _stream_chunks(self: Any, *a: Any, **k: Any) -> Iterator[ChatResponse]:
        yield ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="", thinking="Let me "),
            done=False,
        )
        yield ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="Blue.", thinking="think."),
            done=True,
            done_reason="stop",
            prompt_eval_count=26,
            eval_count=12,
        )

    monkeypatch.setattr(Client, "_request", _stream_chunks)

    list(
        ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": "Why is the sky blue?"}],
            stream=True,
        )
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Chat"
    assert span.status.status_code == trace_api.StatusCode.OK
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OLLAMA.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    output = json.loads(str(attrs[SpanAttributes.OUTPUT_VALUE]))
    assert output["message"]["thinking"] == "Let me think."
    assert output["message"]["content"] == "Blue."
    _assert_reasoning_and_text(
        attrs, f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0", "Let me think.", "Blue."
    )


def test_chat_records_thinking_on_input_assistant_message(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _reply(self: Any, *a: Any, **k: Any) -> ChatResponse:
        return ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="Green."),
            done=True,
            done_reason="stop",
        )

    monkeypatch.setattr(Client, "_request", _reply)

    ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": "Why is the sky blue?"},
            {"role": "assistant", "content": "Blue.", "thinking": "Rayleigh."},
            {"role": "user", "content": "And grass?"},
        ],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    _assert_reasoning_and_text(
        attrs, f"{SpanAttributes.LLM_INPUT_MESSAGES}.1", "Rayleigh.", "Blue."
    )
    assert (
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_CONTENT}"]
        == "And grass?"
    )
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "Green."
    )


@pytest.mark.parametrize("done_reason", ["stop", "length"])
def test_finish_reason_values(
    done_reason: str,
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Client,
        "_request",
        lambda self, *a, **k: ChatResponse(
            model=MODEL,
            message=Message(role="assistant", content="hi"),
            done=True,
            done_reason=done_reason,
            prompt_eval_count=5,
            eval_count=2,
        ),
    )

    ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs.get(SpanAttributes.LLM_FINISH_REASON) == done_reason


def test_uninstrument_deactivates_captured_aliases(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Client,
        "_request",
        lambda self, *a, **k: ChatResponse(
            model=MODEL, message=Message(role="assistant", content="hi"), done=True
        ),
    )
    # Capture an alias WHILE instrumented: it points at the wrapper.
    captured_chat = ollama.chat
    OllamaInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    try:
        captured_chat(
            model=MODEL,
            messages=[{"role": "user", "content": "Why is the sky blue?"}],
        )
        # The deactivated wrapper must pass through without tracing.
        assert len(in_memory_span_exporter.get_finished_spans()) == 0
    finally:
        # Restore for the autouse fixture's teardown symmetry.
        OllamaInstrumentor().instrument()  # type: ignore[no-untyped-call,unused-ignore]


def test_options_model_recorded_like_mapping(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ollama.Options` must land in the span the way the equivalent mapping does.

    `Client.chat` accepts either, and both send the same request body, so the
    recorded invocation parameters should not depend on which one the caller
    chose. Dumping the model with `str()` recorded its repr, carrying every
    unset field along with it.
    """
    monkeypatch.setattr(
        Client,
        "_request",
        lambda self, *a, **k: ChatResponse(
            model=MODEL, message=Message(role="assistant", content="hi"), done=True
        ),
    )
    messages = [{"role": "user", "content": "hi"}]

    ollama.chat(model=MODEL, messages=messages, options={"temperature": 0.1})
    ollama.chat(model=MODEL, messages=messages, options=ollama.Options(temperature=0.1))

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    from_mapping, from_model = (
        json.loads(str(dict(span.attributes or {})[SpanAttributes.LLM_INVOCATION_PARAMETERS]))
        for span in spans
    )
    assert from_mapping["options"] == {"temperature": 0.1}
    assert from_model["options"] == {"temperature": 0.1}


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
def test_response_image_paths_are_not_read_into_spans(
    in_memory_span_exporter: InMemorySpanExporter,
    tmp_path: Any,
    use_async: bool,
    stream: bool,
) -> None:
    # ``ollama.Image`` reads and base64-encodes any string that names an existing
    # file when it is serialized. A server that returns such an image must not
    # cause the instrumentor to copy that local file into the span.
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-TOKEN")
    leaked = base64.b64encode(secret.read_bytes()).decode()
    message = {"role": "assistant", "content": "hi", "images": [{"value": str(secret)}]}
    if stream:
        chunks = [
            {"model": MODEL, "done": False, "message": message},
            {"model": MODEL, "done": True, "message": {**message, "content": ""}},
        ]
        content = "".join(json.dumps(chunk) + "\n" for chunk in chunks).encode()
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=content))
    else:
        body = {"model": MODEL, "done": True, "message": message}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    messages = [{"role": "user", "content": "hi"}]

    if use_async:

        async def run() -> str:
            client = AsyncClient(transport=transport)
            if stream:
                parts = [
                    part
                    async for part in await client.chat(model=MODEL, messages=messages, stream=True)
                ]
                return "".join(part.message.content or "" for part in parts)
            return (await client.chat(model=MODEL, messages=messages)).message.content or ""

        text = asyncio.run(run())
    else:
        client = Client(transport=transport)
        if stream:
            parts = list(client.chat(model=MODEL, messages=messages, stream=True))
            text = "".join(part.message.content or "" for part in parts)
        else:
            text = client.chat(model=MODEL, messages=messages).message.content or ""

    assert text == "hi"
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert all(leaked not in str(value) for value in attributes.values())
    output_value = attributes.get(SpanAttributes.OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert str(secret) in output_value


def test_unserializable_response_records_no_output_value() -> None:
    from openinference.instrumentation.ollama._response_attributes_extractor import (
        _ResponseAttributesExtractor,
    )

    class Broken:
        message = Message(role="assistant", content="hi", images=[{"value": "abc"}])

        def model_dump(self, **_: Any) -> Any:
            raise RuntimeError("cannot dump")

    attributes = dict(_ResponseAttributesExtractor().get_attributes(Broken()))
    assert SpanAttributes.OUTPUT_VALUE not in attributes
