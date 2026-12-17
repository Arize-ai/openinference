import asyncio
import gc
import json
from contextlib import ExitStack
from importlib import import_module
from typing import Any, AsyncIterator, Dict, Iterator, Tuple

import httpx
import pytest
import respx
from httpx import Response
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import (
    REDACTED_VALUE,
    TraceConfig,
    suppress_tracing,
    using_attributes,
)
from openinference.instrumentation.portkey import PortkeyInstrumentor
from openinference.instrumentation.portkey._request_attributes_extractor import (
    _RequestAttributesExtractor,
)
from openinference.semconv.trace import (
    AudioAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
)


@pytest.mark.vcr(
    before_record_request=lambda request: setattr(  # type: ignore[func-returns-value]
        request,
        "headers",
        {k: v for k, v in request.headers.items() if not k.lower().startswith("x-portkey")},
    )
    or request,
    before_record_response=lambda response: {
        **response,
        "headers": {
            k: v for k, v in response["headers"].items() if not k.lower().startswith("x-portkey")
        },
    },
)
def test_chat_completion(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    portkey = import_module("portkey_ai")
    client = portkey.Portkey(
        api_key="REDACTED",
        virtual_key="REDACTED",
    )
    resp = client.chat.completions.create(
        messages=[{"role": "user", "content": "What's the weather like?"}], model="gpt-4o-mini"
    )
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    expected_attributes = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
        f"{MessageAttributes.MESSAGE_CONTENT}": "What's the weather like?",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini-2024-07-18",
        SpanAttributes.LLM_FINISH_REASON: resp.choices[0].finish_reason,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: resp.usage.total_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: resp.usage.prompt_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: resp.usage.completion_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: (
            resp.usage.prompt_tokens_details.cached_tokens
        ),
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: (
            resp.usage.completion_tokens_details.reasoning_tokens
        ),
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": resp.choices[
            0
        ].message.role,
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": resp.choices[
            0
        ].message.content,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value


@pytest.mark.vcr(
    before_record_request=lambda request: setattr(  # type: ignore[func-returns-value]
        request,
        "headers",
        {k: v for k, v in request.headers.items() if not k.lower().startswith("x-portkey")},
    )
    or request,
    before_record_response=lambda response: {
        **response,
        "headers": {
            k: v for k, v in response["headers"].items() if not k.lower().startswith("x-portkey")
        },
    },
)
def test_prompt_template(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    prompt_id = "pp-weather-pr-b74c4f"
    portkey = import_module("portkey_ai")
    variables = {"location": "New York City"}
    client = portkey.Portkey(
        api_key="REDACTED",
        virtual_key="REDACTED",
    )
    resp = client.prompts.completions.create(
        prompt_id=prompt_id,
        variables=variables,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    expected_attributes = {
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gpt-4.1-2025-04-14",
        SpanAttributes.LLM_FINISH_REASON: resp.choices[0].finish_reason,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: resp.usage.total_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: resp.usage.prompt_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: resp.usage.completion_tokens,
        SpanAttributes.PROMPT_ID: prompt_id,
        SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES: json.dumps(variables),
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "assistant",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": resp.choices[
            0
        ].message.content,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value


@pytest.mark.asyncio
@pytest.mark.vcr(
    before_record_request=lambda request: setattr(  # type: ignore[func-returns-value]
        request,
        "headers",
        {k: v for k, v in request.headers.items() if not k.lower().startswith("x-portkey")},
    )
    or request,
    before_record_response=lambda response: {
        **response,
        "headers": {
            k: v for k, v in response["headers"].items() if not k.lower().startswith("x-portkey")
        },
    },
)
async def test_async_chat_completion(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    portkey = import_module("portkey_ai")
    client = portkey.AsyncPortkey(
        api_key="REDACTED",
        virtual_key="REDACTED",
    )
    resp = await client.chat.completions.create(
        messages=[{"role": "user", "content": "What's the weather like?"}], model="gpt-4o-mini"
    )
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "AsyncCompletions"
    attributes = dict(span.attributes or {})

    expected_attributes = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
        f"{MessageAttributes.MESSAGE_CONTENT}": "What's the weather like?",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini-2024-07-18",
        SpanAttributes.LLM_FINISH_REASON: resp.choices[0].finish_reason,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: resp.usage.total_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: resp.usage.prompt_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: resp.usage.completion_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: (
            resp.usage.prompt_tokens_details.cached_tokens
        ),
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: (
            resp.usage.completion_tokens_details.reasoning_tokens
        ),
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": resp.choices[
            0
        ].message.role,
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": resp.choices[
            0
        ].message.content,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value


@pytest.mark.asyncio
@pytest.mark.vcr(
    before_record_request=lambda request: setattr(  # type: ignore[func-returns-value]
        request,
        "headers",
        {k: v for k, v in request.headers.items() if not k.lower().startswith("x-portkey")},
    )
    or request,
    before_record_response=lambda response: {
        **response,
        "headers": {
            k: v for k, v in response["headers"].items() if not k.lower().startswith("x-portkey")
        },
    },
)
async def test_async_prompt_template(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    prompt_id = "pp-weather-pr-b74c4f"
    portkey = import_module("portkey_ai")
    variables = {"location": "New York City"}
    client = portkey.AsyncPortkey(
        api_key="REDACTED",
        virtual_key="REDACTED",
    )
    resp = await client.prompts.completions.create(
        prompt_id=prompt_id,
        variables=variables,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "AsyncCompletions"
    attributes = dict(span.attributes or {})

    expected_attributes = {
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gpt-4.1-2025-04-14",
        SpanAttributes.LLM_FINISH_REASON: resp.choices[0].finish_reason,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: resp.usage.total_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: resp.usage.prompt_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: resp.usage.completion_tokens,
        SpanAttributes.PROMPT_ID: prompt_id,
        SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES: json.dumps(variables),
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "assistant",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": resp.choices[
            0
        ].message.content,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value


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
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()

    with respx.mock(
        base_url="https://api.portkey.ai",
        assert_all_called=True,
    ) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            return_value=Response(
                status_code=200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1750000000,
                    "model": "gpt-4o-mini-2024-07-18",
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

        portkey = import_module("portkey_ai")
        client = portkey.Portkey(
            api_key="REDACTED",
            virtual_key="REDACTED",
        )
        client.chat.completions.create(
            messages=[{"role": "user", "content": "Hello"}],
            model="gpt-4o-mini",
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})
    assert attributes.get(SpanAttributes.LLM_FINISH_REASON) == finish_reason


def test_uninstrument_restores_all_wrapped_methods(
    tracer_provider: trace_api.TracerProvider,
) -> None:
    from portkey_ai.api_resources.apis import chat_complete, generation

    from openinference.instrumentation.portkey import PortkeyInstrumentor

    instrumentor = PortkeyInstrumentor()
    original_chat_create = chat_complete.Completions.create
    original_async_chat_create = chat_complete.AsyncCompletions.create
    original_prompt_create = generation.Completions.create
    original_async_prompt_create = generation.AsyncCompletions.create

    try:
        instrumentor.instrument(tracer_provider=tracer_provider)

        assert chat_complete.Completions.create is not original_chat_create
        assert chat_complete.AsyncCompletions.create is not original_async_chat_create
        assert generation.Completions.create is not original_prompt_create
        assert generation.AsyncCompletions.create is not original_async_prompt_create
    finally:
        instrumentor.uninstrument()

    assert chat_complete.Completions.create is original_chat_create
    assert chat_complete.AsyncCompletions.create is original_async_chat_create
    assert generation.Completions.create is original_prompt_create
    assert generation.AsyncCompletions.create is original_async_prompt_create


def test_chat_completion_with_multimodal_input(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()

    with respx.mock(
        base_url="https://api.portkey.ai",
        assert_all_called=True,
    ) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            return_value=Response(
                status_code=200,
                json={
                    "id": "chatcmpl-multimodal",
                    "object": "chat.completion",
                    "created": 1750000000,
                    "model": "gpt-4o-mini-2024-07-18",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "A cat sitting on a couch.",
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

        portkey = import_module("portkey_ai")
        client = portkey.Portkey(
            api_key="REDACTED",
            virtual_key="REDACTED",
        )
        client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/cat.png"},
                        },
                    ],
                }
            ],
            model="gpt-4o-mini",
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini-2024-07-18"
    assert attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.INPUT_VALUE)
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE)
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 20
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 8
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 28

    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    contents = f"{message}.{MessageAttributes.MESSAGE_CONTENTS}"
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

    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert (
        attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}")
        == "A cat sitting on a couch."
    )
    assert not attributes


def test_chat_completion_with_input_audio(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()

    with respx.mock(
        base_url="https://api.portkey.ai",
        assert_all_called=True,
    ) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            return_value=Response(
                status_code=200,
                json={
                    "id": "chatcmpl-multimodal-audio",
                    "object": "chat.completion",
                    "created": 1750000000,
                    "model": "gpt-4o-mini-2024-07-18",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "The audio says meow.",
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

        portkey = import_module("portkey_ai")
        client = portkey.Portkey(
            api_key="REDACTED",
            virtual_key="REDACTED",
        )
        client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What does this audio say?"},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "ZmFrZQ==", "format": "mp3"},
                        },
                    ],
                }
            ],
            model="gpt-4o-mini",
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini-2024-07-18"
    assert attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.INPUT_VALUE)
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE)
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 20
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 8
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 28

    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    contents = f"{message}.{MessageAttributes.MESSAGE_CONTENTS}"
    assert attributes.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "text"
    assert (
        attributes.pop(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}")
        == "What does this audio say?"
    )
    assert (
        attributes.pop(f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "audio"
    )
    assert (
        attributes.pop(
            f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_AUDIO}."
            f"{AudioAttributes.AUDIO_URL}"
        )
        == "data:audio/mpeg;base64,ZmFrZQ=="
    )

    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert (
        attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}")
        == "The audio says meow."
    )
    assert not attributes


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


def test_chat_completion_with_generator_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    parts = (
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    )
    content: Iterator[Any] = (part for part in parts)

    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        route = respx_mock.post("/v1/chat/completions").mock(
            return_value=Response(
                status_code=200,
                json={
                    "id": "chatcmpl-generator",
                    "object": "chat.completion",
                    "created": 1750000000,
                    "model": "gpt-4o-mini",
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
        portkey = import_module("portkey_ai")
        client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": content}],
        )

    # The generator is read once for the span, and the SDK still sends every part.
    assert json.loads(route.calls.last.request.content)["messages"][0]["content"] == list(parts)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    input_value = attributes.pop(SpanAttributes.INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value)["messages"][0]["content"] == list(parts)
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE)
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"

    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    contents = f"{message}.{MessageAttributes.MESSAGE_CONTENTS}"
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

    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}") == "A cat."
    assert not attributes


def _failing_content() -> Iterator[Any]:
    yield {"type": "text", "text": "What is in this image?"}
    raise RuntimeError("content failed")


def _assert_failed_content_span(in_memory_span_exporter: InMemorySpanExporter) -> None:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert span.status.description == "RuntimeError: content failed"
    assert [event.name for event in span.events] == ["exception"]


def test_chat_completion_with_failing_generator_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    portkey = import_module("portkey_ai")
    client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=False) as respx_mock:
        route = respx_mock.post("/v1/chat/completions")
        with pytest.raises(RuntimeError, match="content failed"):
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": _failing_content()}],
            )
    assert not route.called
    _assert_failed_content_span(in_memory_span_exporter)


def _tool_calls_completion_payload() -> dict[str, Any]:
    return {
        "id": "chatcmpl-tool-calls",
        "object": "chat.completion",
        "created": 1750000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_one",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "New York"}',
                            },
                        },
                        {
                            "id": "call_two",
                            "type": "function",
                            "function": {
                                "name": "get_time",
                                "arguments": '{"timezone": "EST"}',
                            },
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _assert_tool_calls_attributes(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    expected_attributes = {
        f"{message}.{MessageAttributes.MESSAGE_ROLE}": "assistant",
        f"{message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_ID}": (
            "call_one"
        ),
        (
            f"{message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
        ): "get_weather",
        (
            f"{message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ): '{"city": "New York"}',
        f"{message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.1.{ToolCallAttributes.TOOL_CALL_ID}": (
            "call_two"
        ),
        (
            f"{message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.1."
            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
        ): "get_time",
        (
            f"{message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.1."
            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ): '{"timezone": "EST"}',
        SpanAttributes.LLM_FINISH_REASON: "tool_calls",
    }
    for key, expected_value in expected_attributes.items():
        assert attributes.pop(key, "<missing>") == expected_value


def test_chat_completion_records_tool_calls_on_output_message(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            return_value=Response(status_code=200, json=_tool_calls_completion_payload())
        )
        portkey = import_module("portkey_ai")
        client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "What is the weather and time?"}],
        )
    _assert_tool_calls_attributes(in_memory_span_exporter)


@pytest.mark.parametrize("mode", ["suppress", "context", "masking"])
def test_tool_calls_respect_trace_controls(
    mode: str,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    instrumentor = PortkeyInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_outputs=mode == "masking"),
    )
    try:
        with (
            respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock,
            ExitStack() as stack,
        ):
            respx_mock.post("/v1/chat/completions").mock(
                return_value=Response(status_code=200, json=_tool_calls_completion_payload())
            )
            if mode == "suppress":
                stack.enter_context(suppress_tracing())
            elif mode == "context":
                stack.enter_context(
                    using_attributes(
                        session_id="tool-calls-session",
                        user_id="synthetic-user",
                        metadata={"source": "tool-calls-test"},
                        tags=["synthetic", "tool-calls"],
                    )
                )
            portkey = import_module("portkey_ai")
            client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "What is the weather and time?"}],
            )
    finally:
        instrumentor.uninstrument()

    assert [call.id for call in response.choices[0].message.tool_calls] == ["call_one", "call_two"]
    spans = in_memory_span_exporter.get_finished_spans()
    if mode == "suppress":
        assert not spans
        return

    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    if mode == "context":
        _assert_tool_calls_attributes(in_memory_span_exporter)
        assert attributes[SpanAttributes.SESSION_ID] == "tool-calls-session"
        assert attributes[SpanAttributes.USER_ID] == "synthetic-user"
        assert attributes[SpanAttributes.METADATA] == json.dumps({"source": "tool-calls-test"})
        assert attributes[SpanAttributes.TAG_TAGS] == ("synthetic", "tool-calls")
    else:
        assert attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
        assert not any(key.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES) for key in attributes)
        assert attributes[SpanAttributes.LLM_FINISH_REASON] == "tool_calls"


@pytest.mark.asyncio
async def test_async_chat_completion_records_tool_calls_on_output_message(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            return_value=Response(status_code=200, json=_tool_calls_completion_payload())
        )
        portkey = import_module("portkey_ai")
        client = portkey.AsyncPortkey(api_key="REDACTED", virtual_key="REDACTED")
        await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "What is the weather and time?"}],
        )
    _assert_tool_calls_attributes(in_memory_span_exporter)


@pytest.mark.asyncio
async def test_async_chat_completion_with_failing_generator_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    portkey = import_module("portkey_ai")
    client = portkey.AsyncPortkey(api_key="REDACTED", virtual_key="REDACTED")
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=False) as respx_mock:
        route = respx_mock.post("/v1/chat/completions")
        with pytest.raises(RuntimeError, match="content failed"):
            await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": _failing_content()}],
            )
    assert not route.called
    _assert_failed_content_span(in_memory_span_exporter)


_STREAM_CHUNKS: Tuple[Dict[str, Any], ...] = (
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
    {
        "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
    },
)


def _stream_events(chunks: Tuple[Dict[str, Any], ...]) -> str:
    header = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1750000000,
        "model": "gpt-4o-mini",
    }
    return "".join(f"data: {json.dumps({**header, **chunk})}\n\n" for chunk in chunks)


def _stream_response(chunks: Tuple[Dict[str, Any], ...] = _STREAM_CHUNKS) -> Response:
    """A chat-completion SSE stream, read by both the portkey_ai 1.x and 2.x clients."""
    return Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content=(_stream_events(chunks) + "data: [DONE]\n\n").encode(),
    )


def _pop_stream_span(
    in_memory_span_exporter: InMemorySpanExporter,
    name: str,
    status_code: trace_api.StatusCode,
) -> Dict[str, Any]:
    """Checks the span of a streamed call and returns its attributes, less the request's."""
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == name
    assert span.status.status_code == status_code
    attributes: Dict[str, Any] = dict(span.attributes or {})
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    assert json.loads(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)) == {
        "model": "gpt-4o-mini",
        "stream": True,
    }
    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{message}.{MessageAttributes.MESSAGE_CONTENT}") == "hi"
    return attributes


def _assert_stream_span(in_memory_span_exporter: InMemorySpanExporter, name: str) -> None:
    attributes = _pop_stream_span(in_memory_span_exporter, name, trace_api.StatusCode.OK)
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "Hello"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}") == "Hello"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 8
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 2
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 10
    assert not attributes


def _assert_truncated_stream_span(
    in_memory_span_exporter: InMemorySpanExporter,
    name: str,
    status_code: trace_api.StatusCode = trace_api.StatusCode.UNSET,
) -> None:
    """The span of a stream that was stopped after its first chunk."""
    attributes = _pop_stream_span(in_memory_span_exporter, name, status_code)
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "Hel"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}") == "Hel"
    assert not attributes


def _create_stream(**kwargs: Any) -> Any:
    portkey = import_module("portkey_ai")
    client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        **kwargs,
    )


async def _create_async_stream() -> Any:
    portkey = import_module("portkey_ai")
    client = portkey.AsyncPortkey(api_key="REDACTED", virtual_key="REDACTED")
    return await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )


def _failing_stream_response(content: Any) -> Response:
    """A stream whose connection drops after the bytes in ``content``."""
    return Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content=content,
    )


def test_chat_completion_stream(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    portkey = import_module("portkey_ai")
    client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        # The span stays open until the stream is read.
        assert not in_memory_span_exporter.get_finished_spans()
        text = "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)
    assert text == "Hello"
    _assert_stream_span(in_memory_span_exporter, "Completions")


@pytest.mark.asyncio
async def test_async_chat_completion_stream(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    portkey = import_module("portkey_ai")
    client = portkey.AsyncPortkey(api_key="REDACTED", virtual_key="REDACTED")
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        assert not in_memory_span_exporter.get_finished_spans()
        text = "".join(
            [chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices]
        )
    assert text == "Hello"
    _assert_stream_span(in_memory_span_exporter, "AsyncCompletions")


def test_chat_completion_stream_closed_early(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = _create_stream()
        next(stream)
        stream.close()
    _assert_truncated_stream_span(in_memory_span_exporter, "Completions")


@pytest.mark.asyncio
async def test_async_chat_completion_stream_closed_early(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = await _create_async_stream()
        await stream.__anext__()
        if hasattr(stream.__wrapped__, "aclose"):
            # portkey_ai 1.x: an async generator
            await stream.aclose()
        else:
            # portkey_ai 2.x: openai's AsyncStream
            await stream.close()
    _assert_truncated_stream_span(in_memory_span_exporter, "AsyncCompletions")


def test_chat_completion_stream_context_manager_exited_early(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = _create_stream()
        if not hasattr(stream.__wrapped__, "__enter__"):
            stream.close()
            pytest.skip("portkey_ai 1.x streams through a generator, not a context manager")
        with stream:
            for _ in stream:
                break
    _assert_truncated_stream_span(in_memory_span_exporter, "Completions")


@pytest.mark.asyncio
async def test_async_chat_completion_stream_context_manager_exited_early(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = await _create_async_stream()
        if not hasattr(stream.__wrapped__, "__aenter__"):
            await stream.aclose()
            pytest.skip("portkey_ai 1.x streams through an async generator")
        async with stream:
            async for _ in stream:
                break
    _assert_truncated_stream_span(in_memory_span_exporter, "AsyncCompletions")


@pytest.mark.asyncio
async def test_async_chat_completion_stream_missing_close_method(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    """A close method the stream lacks raises as it would unwrapped and leaves the span open."""
    in_memory_span_exporter.clear()
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = await _create_async_stream()
        await stream.__anext__()
        if hasattr(stream.__wrapped__, "aclose"):
            # portkey_ai 1.x: an async generator, which has no close
            with pytest.raises(AttributeError):
                stream.close()
        else:
            # portkey_ai 2.x: openai's AsyncStream, which has no aclose
            with pytest.raises(AttributeError):
                await stream.aclose()
        assert not in_memory_span_exporter.get_finished_spans()
        async for _ in stream:
            pass
    _assert_stream_span(in_memory_span_exporter, "AsyncCompletions")


def test_chat_completion_stream_abandoned(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    # portkey_ai 1.x sends the request on the first read, so it may never be called.
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=False) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response())
        stream = _create_stream()
        assert not in_memory_span_exporter.get_finished_spans()
        del stream
        gc.collect()
    attributes = _pop_stream_span(
        in_memory_span_exporter, "Completions", trace_api.StatusCode.UNSET
    )
    assert not attributes


def test_chat_completion_stream_error(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()

    def body() -> Iterator[bytes]:
        yield _stream_events(_STREAM_CHUNKS[:1]).encode()
        raise httpx.ReadError("connection lost")

    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            side_effect=lambda request: _failing_stream_response(body())
        )
        stream = _create_stream()
        with pytest.raises(httpx.ReadError, match="connection lost"):
            for _ in stream:
                pass
    events = in_memory_span_exporter.get_finished_spans()[0].events
    assert [event.name for event in events] == ["exception"]
    _assert_truncated_stream_span(
        in_memory_span_exporter, "Completions", trace_api.StatusCode.ERROR
    )


@pytest.mark.asyncio
async def test_async_chat_completion_stream_error(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()

    async def body() -> AsyncIterator[bytes]:
        yield _stream_events(_STREAM_CHUNKS[:1]).encode()
        raise httpx.ReadError("connection lost")

    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            side_effect=lambda request: _failing_stream_response(body())
        )
        stream = await _create_async_stream()
        with pytest.raises(httpx.ReadError, match="connection lost"):
            async for _ in stream:
                pass
    events = in_memory_span_exporter.get_finished_spans()[0].events
    assert [event.name for event in events] == ["exception"]
    _assert_truncated_stream_span(
        in_memory_span_exporter, "AsyncCompletions", trace_api.StatusCode.ERROR
    )


def test_chat_completion_stream_close_raises_records_error(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()

    class FailingCloseStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield _stream_events(_STREAM_CHUNKS[:1]).encode()

        def close(self) -> None:
            raise httpx.CloseError("connection closed with an error")

    def handler(request: httpx.Request) -> Response:
        return Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            stream=FailingCloseStream(),
        )

    portkey = import_module("portkey_ai")
    client = portkey.Portkey(
        api_key="REDACTED",
        virtual_key="REDACTED",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    next(stream)
    with pytest.raises(httpx.CloseError, match="connection closed with an error"):
        stream.close()
    events = in_memory_span_exporter.get_finished_spans()[0].events
    assert [event.name for event in events] == ["exception"]
    _assert_truncated_stream_span(
        in_memory_span_exporter, "Completions", trace_api.StatusCode.ERROR
    )


@pytest.mark.asyncio
async def test_async_chat_completion_stream_close_raises_records_error(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()

    class FailingCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _stream_events(_STREAM_CHUNKS[:1]).encode()

        async def aclose(self) -> None:
            raise httpx.CloseError("connection closed with an error")

    def handler(request: httpx.Request) -> Response:
        return Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            stream=FailingCloseStream(),
        )

    portkey = import_module("portkey_ai")
    client = portkey.AsyncPortkey(
        api_key="REDACTED",
        virtual_key="REDACTED",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    stream = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    await stream.__anext__()
    with pytest.raises(httpx.CloseError, match="connection closed with an error"):
        if hasattr(stream.__wrapped__, "aclose"):
            # portkey_ai 1.x: an async generator
            await stream.aclose()
        else:
            # portkey_ai 2.x: openai's AsyncStream
            await stream.close()
    events = in_memory_span_exporter.get_finished_spans()[0].events
    assert [event.name for event in events] == ["exception"]
    _assert_truncated_stream_span(
        in_memory_span_exporter, "AsyncCompletions", trace_api.StatusCode.ERROR
    )


def test_chat_completion_stream_tool_calls(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    chunks: Tuple[Dict[str, Any], ...] = (
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": ""},
                            },
                        ],
                    },
                },
            ],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]},
                },
            ],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]},
                    "finish_reason": "tool_calls",
                },
            ],
        },
    )
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(return_value=_stream_response(chunks))
        for _ in _create_stream():
            pass
    attributes = _pop_stream_span(in_memory_span_exporter, "Completions", trace_api.StatusCode.OK)
    assert json.loads(attributes.pop(SpanAttributes.OUTPUT_VALUE)) == [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                },
            ],
        },
    ]
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "tool_calls"
    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    tool_call = f"{output_message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    assert attributes.pop(f"{tool_call}.{ToolCallAttributes.TOOL_CALL_ID}") == "call_1"
    function_name = f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
    assert attributes.pop(function_name) == "get_weather"
    function_arguments = f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
    assert attributes.pop(function_arguments) == '{"city":"Paris"}'
    assert not attributes


def test_prompt_completion_stream(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    chunks: Tuple[Dict[str, Any], ...] = (
        {"choices": [{"index": 0, "text": "Hel"}]},
        {"choices": [{"index": 0, "text": "lo", "finish_reason": "stop"}]},
    )
    portkey = import_module("portkey_ai")
    client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/prompts/pp-test/completions").mock(
            return_value=_stream_response(chunks)
        )
        for _ in client.prompts.completions.create(prompt_id="pp-test", stream=True):
            pass
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == trace_api.StatusCode.OK
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == {
        "prompt_id": "pp-test",
        "stream": True,
    }
    assert json.loads(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)) == {
        "prompt_id": "pp-test",
        "stream": True,
    }
    assert attributes.pop(SpanAttributes.PROMPT_ID) == "pp-test"
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "Hello"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}") == "Hello"
    assert not attributes


_TOKEN_DETAILS_STREAM_CHUNKS: Tuple[Dict[str, Any], ...] = (
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
    {
        "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 2006,
            "completion_tokens": 300,
            "total_tokens": 2306,
            "prompt_tokens_details": {"cached_tokens": 1920},
            "completion_tokens_details": {"reasoning_tokens": 256},
        },
    },
)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_chat_completion_stream_records_cache_and_reasoning_token_counts(
    is_async: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    in_memory_span_exporter.clear()
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            return_value=_stream_response(_TOKEN_DETAILS_STREAM_CHUNKS)
        )
        if is_async:
            async for _ in await _create_async_stream():
                pass
        else:
            for _ in _create_stream():
                pass
    attributes = _pop_stream_span(
        in_memory_span_exporter,
        "AsyncCompletions" if is_async else "Completions",
        trace_api.StatusCode.OK,
    )
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "Hello"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}") == "Hello"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 2006
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 300
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 2306
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 1920
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 256
    assert not attributes


@pytest.mark.parametrize(
    "usage, expected_prompt_tokens",
    [
        pytest.param(
            {
                "prompt_tokens": 86,
                "completion_tokens": 300,
                "total_tokens": 2806,
                "prompt_tokens_details": {"cached_tokens": 1920},
                "cache_read_input_tokens": 1920,
                "cache_creation_input_tokens": 500,
            },
            2506,
            id="anthropic-prompt-excludes-cache",
        ),
        pytest.param(
            {
                "prompt_tokens": 2506,
                "completion_tokens": 300,
                "total_tokens": 2806,
                "prompt_tokens_details": {"cached_tokens": 1920},
                "cache_read_input_tokens": 1920,
                "cache_creation_input_tokens": 500,
            },
            2506,
            id="bedrock-prompt-includes-cache",
        ),
    ],
)
def test_chat_completion_records_anthropic_cache_counts_from_gateway(
    usage: Dict[str, Any],
    expected_prompt_tokens: int,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    payload = {**_tool_calls_completion_payload(), "usage": usage}
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            return_value=Response(status_code=200, json=payload)
        )
        portkey = import_module("portkey_ai")
        client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
        client.chat.completions.create(
            model="claude-sonnet-4-5", messages=[{"role": "user", "content": "hi"}]
        )
    (span,) = in_memory_span_exporter.get_finished_spans()
    token_counts = {
        key: value
        for key, value in (span.attributes or {}).items()
        if key.startswith("llm.token_count.")
    }
    assert token_counts == {
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: expected_prompt_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 300,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 2806,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 1920,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 500,
    }


def _assert_interrupted_span(
    in_memory_span_exporter: InMemorySpanExporter,
    name: str,
    exception_type: str,
    description: str,
) -> None:
    """The span of a call that was cancelled or interrupted before it returned."""
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == name
    assert span.status.status_code == trace_api.StatusCode.ERROR
    assert span.status.description == description
    assert [event.name for event in span.events] == ["exception"]
    assert dict(span.events[0].attributes or {})["exception.type"] == exception_type
    attributes: Dict[str, Any] = dict(span.attributes or {})
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert json.loads(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)) == {
        "model": "gpt-4o-mini",
    }
    message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{message}.{MessageAttributes.MESSAGE_CONTENT}") == "hi"
    assert not attributes


def test_chat_completion_interrupted_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    """Ctrl-C while the request is in flight must not leave the span unended."""
    in_memory_span_exporter.clear()
    error = KeyboardInterrupt("cancelled")

    def handler(_request: Any) -> Any:
        raise error

    portkey = import_module("portkey_ai")
    client = portkey.Portkey(api_key="REDACTED", virtual_key="REDACTED")
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=False) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(side_effect=handler)
        with pytest.raises(KeyboardInterrupt) as exc_info:
            client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
            )
    assert exc_info.value is error
    _assert_interrupted_span(
        in_memory_span_exporter, "Completions", "KeyboardInterrupt", "KeyboardInterrupt: cancelled"
    )


@pytest.mark.asyncio
async def test_async_chat_completion_cancelled_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    """A cancelled task must not leave the span unended."""
    in_memory_span_exporter.clear()
    error = asyncio.CancelledError("cancelled")

    async def handler(_request: Any) -> Any:
        raise error

    portkey = import_module("portkey_ai")
    client = portkey.AsyncPortkey(api_key="REDACTED", virtual_key="REDACTED")
    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=False) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(side_effect=handler)
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
            )
    assert exc_info.value is error
    _assert_interrupted_span(
        in_memory_span_exporter,
        "AsyncCompletions",
        "asyncio.exceptions.CancelledError",
        "CancelledError: cancelled",
    )


def test_chat_completion_stream_interrupted(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    """Ctrl-C mid-stream must end the span with the interruption, not as a plain truncation."""
    in_memory_span_exporter.clear()

    def body() -> Iterator[bytes]:
        yield _stream_events(_STREAM_CHUNKS[:1]).encode()
        raise KeyboardInterrupt("cancelled")

    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            side_effect=lambda request: _failing_stream_response(body())
        )
        stream = _create_stream()
        with pytest.raises(KeyboardInterrupt):
            for _ in stream:
                pass
    _assert_truncated_stream_span(
        in_memory_span_exporter, "Completions", trace_api.StatusCode.ERROR
    )
    events = in_memory_span_exporter.get_finished_spans()[0].events
    assert [event.name for event in events] == ["exception"]
    assert dict(events[0].attributes or {})["exception.type"] == "KeyboardInterrupt"


@pytest.mark.asyncio
async def test_async_chat_completion_stream_cancelled(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
    setup_portkey_instrumentation: None,
) -> None:
    """A stream cancelled mid-read must end the span with the cancellation."""
    in_memory_span_exporter.clear()

    async def body() -> AsyncIterator[bytes]:
        yield _stream_events(_STREAM_CHUNKS[:1]).encode()
        raise asyncio.CancelledError("cancelled")

    with respx.mock(base_url="https://api.portkey.ai", assert_all_called=True) as respx_mock:
        respx_mock.post("/v1/chat/completions").mock(
            side_effect=lambda request: _failing_stream_response(body())
        )
        stream = await _create_async_stream()
        with pytest.raises(asyncio.CancelledError):
            async for _ in stream:
                pass
    _assert_truncated_stream_span(
        in_memory_span_exporter, "AsyncCompletions", trace_api.StatusCode.ERROR
    )
    events = in_memory_span_exporter.get_finished_spans()[0].events
    assert [event.name for event in events] == ["exception"]
    assert dict(events[0].attributes or {})["exception.type"] == "asyncio.exceptions.CancelledError"
