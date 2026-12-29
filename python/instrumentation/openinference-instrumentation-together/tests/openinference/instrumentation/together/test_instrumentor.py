import asyncio
import gc
import json
from typing import Any, AsyncGenerator, AsyncIterator, Dict, Generator, Iterable, Iterator, List

import pytest
import respx
from httpx import AsyncByteStream, Response
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util._importlib_metadata import entry_points
from together import AsyncTogether, Together
from together.types import ToolsParam

from openinference.instrumentation import OITracer, TraceConfig, using_attributes
from openinference.instrumentation.config import REDACTED_VALUE
from openinference.instrumentation.together import TogetherInstrumentor
from openinference.instrumentation.together._request_attributes_extractor import (
    _RequestAttributesExtractor,
)
from openinference.semconv.trace import (
    AudioAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
    VideoAttributes,
)

_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo"

_TOOLS: List[ToolsParam] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city, e.g. Paris"},
                },
                "required": ["city"],
            },
        },
    }
]


def test_oitracer() -> None:
    assert isinstance(TogetherInstrumentor()._tracer, OITracer)  # type: ignore[no-untyped-call, unused-ignore]


def test_entrypoint_for_opentelemetry_instrument() -> None:
    (entrypoint,) = entry_points(group="opentelemetry_instrumentor", name="together")
    assert isinstance(entrypoint.load()(), TogetherInstrumentor)


@pytest.mark.vcr
def test_chat(in_memory_span_exporter: InMemorySpanExporter) -> None:
    client = Together()
    response = client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
    )
    assert response.choices[0].message is not None
    assert response.choices[0].message.content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Completions"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == _MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert (
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"] == "user"
    )
    assert attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
    assert isinstance(attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT], int)
    assert isinstance(attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION], int)
    assert isinstance(attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL], int)
    assert SpanAttributes.INPUT_VALUE in attrs
    assert SpanAttributes.OUTPUT_VALUE in attrs
    invocation_parameters = json.loads(str(attrs[SpanAttributes.LLM_INVOCATION_PARAMETERS]))
    assert invocation_parameters["model"] == _MODEL
    # Unset parameters (Omit/NotGiven sentinels) must not leak into the span.
    assert "Omit" not in str(attrs[SpanAttributes.INPUT_VALUE])
    assert "NotGiven" not in str(attrs[SpanAttributes.INPUT_VALUE])


@pytest.mark.vcr
def test_chat_with_tool_call(in_memory_span_exporter: InMemorySpanExporter) -> None:
    client = Together()
    client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
        tools=_TOOLS,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Completions"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == _MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "tool_calls"
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    assert attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_ID}"]
    assert attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] == "get_current_weather"
    arguments = json.loads(
        str(attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"])
    )
    assert arguments["city"]
    assert attrs["llm.tools.0.tool.json_schema"]


@pytest.mark.vcr
async def test_async_chat(in_memory_span_exporter: InMemorySpanExporter) -> None:
    client = AsyncTogether()
    response = await client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
    )
    assert response.choices[0].message is not None
    assert response.choices[0].message.content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncCompletions"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == _MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert isinstance(attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL], int)


@pytest.mark.vcr
def test_chat_stream(in_memory_span_exporter: InMemorySpanExporter) -> None:
    client = Together()
    stream = client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": "Count from one to five."}],
        stream=True,
    )
    # No span should be exported before the stream is consumed.
    assert len(in_memory_span_exporter.get_finished_spans()) == 0
    content = ""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            content += chunk.choices[0].delta.content
    assert content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Completions"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == _MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert attrs[SpanAttributes.OUTPUT_VALUE] == content
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"]
        == "assistant"
    )
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == content
    )


@pytest.mark.vcr
async def test_async_chat_stream(in_memory_span_exporter: InMemorySpanExporter) -> None:
    client = AsyncTogether()
    stream = await client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": "Count from one to five."}],
        stream=True,
    )
    assert len(in_memory_span_exporter.get_finished_spans()) == 0
    content = ""
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            content += chunk.choices[0].delta.content
    assert content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncCompletions"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == _MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert attrs[SpanAttributes.OUTPUT_VALUE] == content


_SSE_CONTENTS = ("1", ",", " 2")
_ENDED_TWICE = "Calling end() on an ended span."


def _chunk(content: str) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1786077894,
        "choices": [
            {
                "index": 0,
                "text": content,
                "logprobs": None,
                "finish_reason": None,
                "seed": None,
                "delta": {"token_id": 16, "role": "assistant", "content": content},
            }
        ],
        "model": _MODEL,
        "usage": None,
    }


def _streaming_response() -> Response:
    """An SSE chat-completion stream in the format ``together.Stream`` decodes."""
    events = (
        "".join(f"data: {json.dumps(_chunk(content))}\n\n" for content in _SSE_CONTENTS)
        + "data: [DONE]\n\n"
    )
    return Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content=events.encode(),
    )


def test_chat_stream_explicit_close(
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_streaming_response())
        stream = Together().chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Count from one to five."}],
            stream=True,
        )
        for _ in stream:
            break
        stream.close()
    del stream
    gc.collect()

    assert _ENDED_TWICE not in caplog.text

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Completions"
    # Closing before exhaustion leaves the status UNSET so that a truncated
    # stream can still be told apart from a fully consumed one.
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.OUTPUT_VALUE] == "1"


def test_chat_stream_abandoned_after_partial_iteration(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_streaming_response())
        stream = Together().chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Count from one to five."}],
            stream=True,
        )
        for _ in stream:
            break
    del stream
    gc.collect()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Completions"
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.OUTPUT_VALUE] == "1"


async def test_async_chat_stream_explicit_close(
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_streaming_response())
        stream = await AsyncTogether().chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Count from one to five."}],
            stream=True,
        )
        async for _ in stream:
            break
        await stream.close()
    del stream
    gc.collect()

    assert _ENDED_TWICE not in caplog.text

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncCompletions"
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.OUTPUT_VALUE] == "1"


async def test_async_chat_stream_abandoned_after_partial_iteration(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_streaming_response())
        stream = await AsyncTogether().chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Count from one to five."}],
            stream=True,
        )
        async for _ in stream:
            break
    del stream
    gc.collect()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncCompletions"
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.OUTPUT_VALUE] == "1"


def test_chat_stream_context_manager_exit_raises(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _failing_close() -> None:
        raise RuntimeError("close failed")

    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_streaming_response())
        stream = Together().chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Count from one to five."}],
            stream=True,
        )
        monkeypatch.setattr(stream.response, "close", _failing_close)
        with pytest.raises(RuntimeError, match="close failed"):
            with stream:
                pass

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "Completions"
    assert span.status.status_code == StatusCode.OK


@pytest.mark.vcr
def test_suppress_tracing(in_memory_span_exporter: InMemorySpanExporter) -> None:
    from openinference.instrumentation import suppress_tracing

    client = Together()
    with suppress_tracing():
        client.chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
        )
    assert len(in_memory_span_exporter.get_finished_spans()) == 0


@pytest.mark.vcr
def test_context_attributes_propagation(in_memory_span_exporter: InMemorySpanExporter) -> None:
    client = Together()
    with using_attributes(
        session_id="session-1",
        user_id="user-1",
        metadata={"env": "test"},
        tags=["tag-1", "tag-2"],
    ):
        client.chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs: dict[str, Any] = dict(span.attributes or {})
    assert span.name == "Completions"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == _MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert attrs[SpanAttributes.SESSION_ID] == "session-1"
    assert attrs[SpanAttributes.USER_ID] == "user-1"
    assert json.loads(str(attrs[SpanAttributes.METADATA])) == {"env": "test"}
    assert list(attrs[SpanAttributes.TAG_TAGS]) == ["tag-1", "tag-2"]


@pytest.mark.vcr
def test_trace_config_hide_inputs(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrumentor = TogetherInstrumentor()  # type: ignore[no-untyped-call, unused-ignore]
    instrumentor.uninstrument()
    instrumentor.instrument(tracer_provider=tracer_provider, config=TraceConfig(hide_inputs=True))
    client = Together()
    client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": "This is sensitive input. Reply with one word."}],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "Completions"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == _MODEL
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "stop"
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert "sensitive" not in json.dumps({key: str(value) for key, value in attrs.items()})
    assert SpanAttributes.OUTPUT_VALUE in attrs


@pytest.mark.parametrize(
    "finish_reason",
    [
        "stop",
        "length",
        "tool_calls",
        "content_filter",
    ],
)
def test_finish_reason_values(
    finish_reason: str,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    in_memory_span_exporter.clear()

    with respx.mock(
        assert_all_called=True,
    ) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(
            return_value=Response(
                status_code=200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1750000000,
                    "model": _MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Hello!",
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 10,
                        "total_tokens": 15,
                    },
                },
            )
        )

        client = Together()
        client.chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": "Hello"}],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == finish_reason


def test_chat_with_multimodal_input(in_memory_span_exporter: InMemorySpanExporter) -> None:
    in_memory_span_exporter.clear()

    with respx.mock(
        assert_all_called=True,
    ) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(
            return_value=Response(
                status_code=200,
                json={
                    "id": "chatcmpl-multimodal",
                    "object": "chat.completion",
                    "created": 1750000000,
                    "model": _MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "A cat meowing on a couch.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 8,
                        "total_tokens": 28,
                    },
                },
            )
        )

        client = Together()
        client.chat.completions.create(
            model=_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this."},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/cat.png"},
                        },
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.com/cat.mp4"},
                        },
                        {
                            "type": "audio_url",
                            "audio_url": {"url": "https://example.com/cat.mp3"},
                        },
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "ZmFrZQ==", "format": "wav"},
                        },
                    ],
                }
            ],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    )
    assert attrs.pop(SpanAttributes.LLM_PROVIDER) == OpenInferenceLLMProviderValues.TOGETHER.value
    assert attrs.pop(SpanAttributes.LLM_MODEL_NAME) == _MODEL
    assert attrs.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS) == json.dumps({"model": _MODEL})
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert attrs.pop(SpanAttributes.INPUT_VALUE)
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE)
    assert attrs.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 20
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 8
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 28

    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attrs.pop(f"{message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    contents = f"{message}.{MessageAttributes.MESSAGE_CONTENTS}"
    assert attrs.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "text"
    assert (
        attrs.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}")
        == "Describe this."
    )
    assert attrs.pop(f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "image"
    assert (
        attrs.pop(
            f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}."
            f"{ImageAttributes.IMAGE_URL}"
        )
        == "https://example.com/cat.png"
    )
    assert attrs.pop(f"{contents}.2.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "video"
    assert (
        attrs.pop(
            f"{contents}.2.{MessageContentAttributes.MESSAGE_CONTENT_VIDEO}."
            f"{VideoAttributes.VIDEO_URL}"
        )
        == "https://example.com/cat.mp4"
    )
    assert attrs.pop(f"{contents}.3.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "audio"
    assert (
        attrs.pop(
            f"{contents}.3.{MessageContentAttributes.MESSAGE_CONTENT_AUDIO}."
            f"{AudioAttributes.AUDIO_URL}"
        )
        == "https://example.com/cat.mp3"
    )
    assert attrs.pop(f"{contents}.4.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "audio"
    assert (
        attrs.pop(
            f"{contents}.4.{MessageContentAttributes.MESSAGE_CONTENT_AUDIO}."
            f"{AudioAttributes.AUDIO_URL}"
        )
        == "data:audio/wav;base64,ZmFrZQ=="
    )

    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attrs.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert (
        attrs.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}")
        == "A cat meowing on a couch."
    )
    assert not attrs


def test_message_content_as_tuple() -> None:
    # The SDKs accept any iterable of content parts, not only lists.
    message = {
        "role": "user",
        "content": (
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        ),
    }
    attributes = dict(_RequestAttributesExtractor()._get_attributes_from_message_param(message))
    assert attributes.pop(MessageAttributes.MESSAGE_ROLE) == "user"
    contents = MessageAttributes.MESSAGE_CONTENTS
    assert attributes.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "text"
    assert (
        attributes.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}")
        == "What is in this image?"
    )
    assert (
        attributes.pop(f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "image"
    )
    assert (
        attributes.pop(
            f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}."
            f"{ImageAttributes.IMAGE_URL}"
        )
        == "https://example.com/cat.png"
    )
    assert not attributes


def test_chat_with_generator_content(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    in_memory_span_exporter.clear()
    parts = (
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    )
    content: Iterator[Any] = (part for part in parts)

    with respx.mock(assert_all_called=True) as respx_mock:
        route = respx_mock.post(path="/v1/chat/completions").mock(
            return_value=Response(
                status_code=200,
                json={
                    "id": "chatcmpl-generator",
                    "object": "chat.completion",
                    "created": 1750000000,
                    "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "A cat."},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        )
        client = Together()
        client.chat.completions.create(
            model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
            messages=[{"role": "user", "content": content}],
        )

    # The generator is read once for the span, and the SDK still sends every part.
    assert json.loads(route.calls.last.request.content)["messages"][0]["content"] == list(parts)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    input_messages = {
        key: value
        for key, value in (spans[0].attributes or {}).items()
        if key.startswith(SpanAttributes.LLM_INPUT_MESSAGES)
    }
    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert input_messages.pop(f"{message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    contents = f"{message}.{MessageAttributes.MESSAGE_CONTENTS}"
    assert (
        input_messages.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}")
        == "text"
    )
    assert (
        input_messages.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}")
        == "What is in this image?"
    )
    assert (
        input_messages.pop(f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}")
        == "image"
    )
    assert (
        input_messages.pop(
            f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}."
            f"{ImageAttributes.IMAGE_URL}"
        )
        == "https://example.com/cat.png"
    )
    assert not input_messages


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("generator_location", ["content", "messages"])
async def test_chat_with_raising_generator(
    is_async: bool,
    generator_location: str,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    error = RuntimeError("generator failed")

    def failing_generator() -> Iterator[Any]:
        if generator_location == "content":
            yield {"type": "text", "text": "Hello"}
        else:
            yield {"role": "user", "content": "Hello"}
        raise error

    messages: Iterable[Any] = (
        [{"role": "user", "content": failing_generator()}]
        if generator_location == "content"
        else failing_generator()
    )
    with respx.mock() as respx_mock:
        with pytest.raises(RuntimeError) as exc_info:
            if is_async:
                async with AsyncTogether() as client:
                    await client.chat.completions.create(model=_MODEL, messages=messages)
            else:
                with Together() as sync_client:
                    sync_client.chat.completions.create(model=_MODEL, messages=messages)
        assert exc_info.value is error
        assert len(respx_mock.calls) == 0

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == ("AsyncCompletions" if is_async else "Completions")
    assert span.status.status_code == StatusCode.ERROR
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.TOGETHER.value
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "exception"
    event_attrs = dict(event.attributes or {})
    assert event_attrs["exception.type"] == "RuntimeError"
    assert event_attrs["exception.message"] == "generator failed"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_chat_stream_context_body_error_sets_error(
    is_async: bool,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    error = RuntimeError("body failed")
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_streaming_response())
        with pytest.raises(RuntimeError) as exc_info:
            if is_async:
                stream = await AsyncTogether().chat.completions.create(
                    model=_MODEL, messages=[{"role": "user", "content": "Hello"}], stream=True
                )
                async with stream:
                    raise error
            else:
                sync_stream = Together().chat.completions.create(
                    model=_MODEL, messages=[{"role": "user", "content": "Hello"}], stream=True
                )
                with sync_stream:
                    raise error
        assert exc_info.value is error

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "RuntimeError: body failed"
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "exception"
    attrs = dict(event.attributes or {})
    assert attrs["exception.type"] == "RuntimeError"
    assert attrs["exception.message"] == "body failed"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_chat_stream_generator_close_is_not_error(
    is_async: bool,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    def chunks() -> Generator[Any, None, None]:
        with Together().chat.completions.create(
            model=_MODEL, messages=[{"role": "user", "content": "Hello"}], stream=True
        ) as stream:
            for chunk in stream:
                yield chunk

    async def async_chunks() -> AsyncGenerator[Any, None]:
        stream = await AsyncTogether().chat.completions.create(
            model=_MODEL, messages=[{"role": "user", "content": "Hello"}], stream=True
        )
        async with stream:
            async for chunk in stream:
                yield chunk

    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_streaming_response())
        if is_async:
            async_generator = async_chunks()
            await async_generator.__anext__()
            await async_generator.aclose()
        else:
            generator = chunks()
            next(generator)
            generator.close()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    assert not spans[0].events


async def test_async_chat_stream_cancelled_iteration_sets_error(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    error = asyncio.CancelledError("stream cancelled")

    class CancelledStream(AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield f"data: {json.dumps(_chunk('Hello'))}\n\n".encode()
            raise error

    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(
            return_value=Response(
                200, headers={"content-type": "text/event-stream"}, stream=CancelledStream()
            )
        )
        stream = await AsyncTogether().chat.completions.create(
            model=_MODEL, messages=[{"role": "user", "content": "Hello"}], stream=True
        )
        chunks = []
        with pytest.raises(asyncio.CancelledError) as exc_info:
            async for chunk in stream:
                chunks.append(chunk)
        assert exc_info.value is error
        assert len(chunks) == 1
        await stream.close()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "CancelledError: stream cancelled"
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "exception"
    attrs = dict(event.attributes or {})
    assert attrs["exception.type"] == "asyncio.exceptions.CancelledError"
    assert attrs["exception.message"] == "stream cancelled"


def test_non_stream_keyboard_interrupt_ends_span_error(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Ctrl-C during a non-stream call must not leak the span."""
    error = KeyboardInterrupt("interrupted")

    def handler(_request: Any) -> Any:
        raise error

    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(side_effect=handler)
        with Together(max_retries=0) as client:
            with pytest.raises(KeyboardInterrupt) as exc_info:
                client.chat.completions.create(
                    model=_MODEL, messages=[{"role": "user", "content": "hi"}]
                )
        assert exc_info.value is error

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "Completions"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "KeyboardInterrupt: interrupted"
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "exception"
    event_attrs = dict(event.attributes or {})
    assert event_attrs["exception.type"] == "KeyboardInterrupt"
    assert event_attrs["exception.message"] == "interrupted"


async def test_async_non_stream_cancellation_ends_span_error(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """CancelledError during a non-stream call must not leak the span."""
    error = asyncio.CancelledError("cancelled")

    async def handler(_request: Any) -> Any:
        raise error

    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(side_effect=handler)
        async with AsyncTogether(max_retries=0) as client:
            with pytest.raises(asyncio.CancelledError) as exc_info:
                await client.chat.completions.create(
                    model=_MODEL, messages=[{"role": "user", "content": "hi"}]
                )
        assert exc_info.value is error

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "AsyncCompletions"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "CancelledError: cancelled"
    assert len(span.events) == 1
    event = span.events[0]
    assert event.name == "exception"
    event_attrs = dict(event.attributes or {})
    assert event_attrs["exception.type"] == "asyncio.exceptions.CancelledError"
    assert event_attrs["exception.message"] == "cancelled"


_REASONING_MODEL = "deepseek-ai/DeepSeek-R1"
_OUTPUT_MESSAGE = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
_CONTENTS = f"{_OUTPUT_MESSAGE}.{MessageAttributes.MESSAGE_CONTENTS}"
_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT


def _reasoning_completion(content: Any) -> Response:
    return Response(
        status_code=200,
        json={
            "id": "chatcmpl-reasoning",
            "object": "chat.completion",
            "created": 1750000000,
            "model": _REASONING_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning": "The user wants 2 + 2. That is 4.",
                        "content": content,
                    },
                    "finish_reason": "stop" if content else "length",
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 14, "total_tokens": 23},
        },
    )


def test_chat_records_reasoning_as_reasoning_content(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_reasoning_completion("4"))
        Together().chat.completions.create(
            model=_REASONING_MODEL,
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[f"{_OUTPUT_MESSAGE}.{MessageAttributes.MESSAGE_ROLE}"] == "assistant"
    assert attrs[f"{_CONTENTS}.0.{_TYPE}"] == "reasoning"
    assert attrs[f"{_CONTENTS}.0.{_TEXT}"] == "The user wants 2 + 2. That is 4."
    assert attrs[f"{_CONTENTS}.1.{_TYPE}"] == "text"
    assert attrs[f"{_CONTENTS}.1.{_TEXT}"] == "4"
    # The answer is carried by the content blocks, not duplicated as message.content.
    assert f"{_OUTPUT_MESSAGE}.{MessageAttributes.MESSAGE_CONTENT}" not in attrs


def test_chat_records_reasoning_when_the_answer_was_cut_off(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_reasoning_completion(""))
        Together().chat.completions.create(
            model=_REASONING_MODEL,
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            max_tokens=14,
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[f"{_CONTENTS}.0.{_TYPE}"] == "reasoning"
    assert attrs[f"{_CONTENTS}.0.{_TEXT}"] == "The user wants 2 + 2. That is 4."
    assert f"{_CONTENTS}.1.{_TYPE}" not in attrs
    assert f"{_OUTPUT_MESSAGE}.{MessageAttributes.MESSAGE_CONTENT}" not in attrs


def _reasoning_stream_response() -> Response:
    deltas = [
        {"role": "assistant", "reasoning": "The user wants 2 + 2."},
        {"reasoning": " That is 4."},
        {"content": "4"},
    ]
    events = ""
    for delta in deltas:
        chunk = _chunk("")
        chunk["model"] = _REASONING_MODEL
        chunk["choices"][0]["text"] = delta.get("content", "")
        chunk["choices"][0]["delta"] = {"token_id": 16, **delta}
        events += f"data: {json.dumps(chunk)}\n\n"
    events += "data: [DONE]\n\n"
    return Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content=events.encode(),
    )


def test_chat_stream_records_reasoning_as_reasoning_content(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_reasoning_stream_response())
        stream = Together().chat.completions.create(
            model=_REASONING_MODEL,
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            stream=True,
        )
        for _ in stream:
            pass

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[f"{_CONTENTS}.0.{_TYPE}"] == "reasoning"
    assert attrs[f"{_CONTENTS}.0.{_TEXT}"] == "The user wants 2 + 2. That is 4."
    assert attrs[f"{_CONTENTS}.1.{_TYPE}"] == "text"
    assert attrs[f"{_CONTENTS}.1.{_TEXT}"] == "4"
    assert attrs[SpanAttributes.OUTPUT_VALUE] == "4"


def test_trace_config_hide_output_text_masks_reasoning(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrumentor = TogetherInstrumentor()  # type: ignore[no-untyped-call, unused-ignore]
    instrumentor.uninstrument()
    instrumentor.instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_output_text=True)
    )
    with respx.mock(assert_all_called=True) as respx_mock:
        respx_mock.post(path="/v1/chat/completions").mock(return_value=_reasoning_completion("4"))
        Together().chat.completions.create(
            model=_REASONING_MODEL,
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[f"{_CONTENTS}.0.{_TYPE}"] == "reasoning"
    assert attrs[f"{_CONTENTS}.0.{_TEXT}"] == REDACTED_VALUE
    assert attrs[f"{_CONTENTS}.1.{_TEXT}"] == REDACTED_VALUE
