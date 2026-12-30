from typing import Any, Dict, Iterator

import pytest
import respx
from httpx import Response
from mistralai.client import Mistral
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, using_trace_config
from openinference.instrumentation.mistralai import MistralAIInstrumentor
from openinference.semconv.trace import (
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
)

INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
INPUT_CONTENTS_0 = f"{INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}"
CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
CONTENT_IMAGE_URL = f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"

BASE64_IMAGE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="  # noqa: E501
IMAGE_DATA_URI = f"data:image/png;base64,{BASE64_IMAGE}"
QUESTION = "What is in this image?"

CHAT_COMPLETION_RESPONSE = {
    "id": "a21b3c92f73642ccb6352ff9883c327b",
    "object": "chat.completion",
    "created": 1711044439,
    "model": "pixtral-large-latest",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "A single pixel.", "tool_calls": None},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 15, "total_tokens": 20, "completion_tokens": 5},
}

IMAGE_URL_FORMS = [
    pytest.param(IMAGE_DATA_URI, id="string"),
    pytest.param({"url": IMAGE_DATA_URI, "detail": "low"}, id="object"),
]


def _instrument(tracer_provider: trace_api.TracerProvider, config: TraceConfig) -> None:
    MistralAIInstrumentor().uninstrument()
    MistralAIInstrumentor().instrument(tracer_provider=tracer_provider, config=config)


def _messages(image_url: Any) -> Any:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": QUESTION},
                {"type": "image_url", "image_url": image_url},
            ],
        }
    ]


def _chat_complete_with_image(client: Mistral, image_url: Any) -> None:
    respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=Response(200, json=CHAT_COMPLETION_RESPONSE)
    )
    client.chat.complete(model="pixtral-large-latest", messages=_messages(image_url))


def _agents_complete_with_image(client: Mistral, image_url: Any) -> None:
    respx.post("https://api.mistral.ai/v1/agents/completions").mock(
        return_value=Response(200, json=CHAT_COMPLETION_RESPONSE)
    )
    client.agents.complete(agent_id="my-agent", messages=_messages(image_url))


def _span_attributes(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    return dict(spans[0].attributes or {})


def _input_message_attributes(attributes: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in attributes.items() if key.startswith(INPUT_MESSAGES)}


def _leaked(attributes: Dict[str, Any]) -> Iterator[str]:
    for key, value in attributes.items():
        if BASE64_IMAGE in str(value):
            yield key


@pytest.fixture(autouse=True)
def clear_exporter(in_memory_span_exporter: InMemorySpanExporter) -> None:
    in_memory_span_exporter.clear()


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(_chat_complete_with_image, id="chat"),
        pytest.param(_agents_complete_with_image, id="agents"),
    ],
)
@pytest.mark.parametrize("image_url", IMAGE_URL_FORMS)
@respx.mock
def test_hide_input_images_does_not_export_image_in_input_messages(
    image_url: Any,
    call: Any,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    _instrument(tracer_provider, TraceConfig(hide_input_images=True))
    call(mistral_sync_client, image_url)

    attributes = _span_attributes(in_memory_span_exporter)
    assert list(_leaked(attributes)) == [], "image data leaked despite hide_input_images=True"
    # The image item keeps its type, and the rest of the message is still recorded.
    assert _input_message_attributes(attributes) == {
        f"{INPUT_MESSAGES}.0.{MESSAGE_ROLE}": "user",
        f"{INPUT_CONTENTS_0}.0.{CONTENT_TYPE}": "text",
        f"{INPUT_CONTENTS_0}.0.{CONTENT_TEXT}": QUESTION,
        f"{INPUT_CONTENTS_0}.1.{CONTENT_TYPE}": "image",
    }
    assert REDACTED_VALUE in attributes[SpanAttributes.INPUT_VALUE]


@respx.mock
def test_using_trace_config_hide_input_images_does_not_export_image(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    _instrument(tracer_provider, TraceConfig())
    with using_trace_config(hide_input_images=True):
        _chat_complete_with_image(mistral_sync_client, IMAGE_DATA_URI)

    attributes = _span_attributes(in_memory_span_exporter)
    assert list(_leaked(attributes)) == [], "image data leaked despite hide_input_images=True"
    assert f"{INPUT_CONTENTS_0}.1.{CONTENT_IMAGE_URL}" not in attributes
    assert REDACTED_VALUE in attributes[SpanAttributes.INPUT_VALUE]


@respx.mock
def test_hide_input_images_redacts_image_part_without_type(
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    _instrument(tracer_provider, TraceConfig(hide_input_images=True))
    # The SDK rejects the part only after the span has started.
    with pytest.raises(Exception):
        mistral_sync_client.chat.complete(
            model="pixtral-large-latest",
            messages=[{"role": "user", "content": [{"image_url": IMAGE_DATA_URI}]}],
        )

    attributes = _span_attributes(in_memory_span_exporter)
    assert list(_leaked(attributes)) == [], "image data leaked despite hide_input_images=True"
    assert REDACTED_VALUE in attributes[SpanAttributes.INPUT_VALUE]


@pytest.mark.parametrize("image_url", IMAGE_URL_FORMS)
@respx.mock
def test_base64_image_max_length_applies_to_input_images(
    image_url: Any,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    _instrument(tracer_provider, TraceConfig(base64_image_max_length=len(IMAGE_DATA_URI) - 1))
    _chat_complete_with_image(mistral_sync_client, image_url)

    attributes = _span_attributes(in_memory_span_exporter)
    assert list(_leaked(attributes)) == []
    assert _input_message_attributes(attributes) == {
        f"{INPUT_MESSAGES}.0.{MESSAGE_ROLE}": "user",
        f"{INPUT_CONTENTS_0}.0.{CONTENT_TYPE}": "text",
        f"{INPUT_CONTENTS_0}.0.{CONTENT_TEXT}": QUESTION,
        f"{INPUT_CONTENTS_0}.1.{CONTENT_TYPE}": "image",
        f"{INPUT_CONTENTS_0}.1.{CONTENT_IMAGE_URL}": REDACTED_VALUE,
    }
    assert REDACTED_VALUE in attributes[SpanAttributes.INPUT_VALUE]


@pytest.mark.parametrize("image_url", IMAGE_URL_FORMS)
@respx.mock
def test_list_content_is_recorded_as_message_contents(
    image_url: Any,
    mistral_sync_client: Mistral,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: trace_api.TracerProvider,
) -> None:
    _instrument(tracer_provider, TraceConfig())
    _chat_complete_with_image(mistral_sync_client, image_url)

    attributes = _span_attributes(in_memory_span_exporter)
    assert _input_message_attributes(attributes) == {
        f"{INPUT_MESSAGES}.0.{MESSAGE_ROLE}": "user",
        f"{INPUT_CONTENTS_0}.0.{CONTENT_TYPE}": "text",
        f"{INPUT_CONTENTS_0}.0.{CONTENT_TEXT}": QUESTION,
        f"{INPUT_CONTENTS_0}.1.{CONTENT_TYPE}": "image",
        f"{INPUT_CONTENTS_0}.1.{CONTENT_IMAGE_URL}": IMAGE_DATA_URI,
    }
    assert BASE64_IMAGE in attributes[SpanAttributes.INPUT_VALUE]
