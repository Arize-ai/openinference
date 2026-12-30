import base64
import json
from typing import Any, Callable, Iterator, Mapping, cast

import openai
import pytest
from httpx import Response
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue
from respx import MockRouter

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.openai import OpenAIInstrumentor

_OPENAI_BASE_URL = "https://api.openai.com/v1/"
_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"


def _png_data_url(marker: bytes) -> tuple[str, str]:
    """Return a data URL and the base64 payload inside it, distinct per marker."""
    payload = base64.b64encode(b"\x89PNG\r\n\x1a\n" + marker).decode("ascii")
    return f"data:image/png;base64,{payload}", payload


_USER_URL, _USER_PAYLOAD = _png_data_url(b"user-photo-control")
_SCREENSHOT_URL, _SCREENSHOT_PAYLOAD = _png_data_url(b"computer-screenshot")
_TOOL_IMAGE_URL, _TOOL_IMAGE_PAYLOAD = _png_data_url(b"function-tool-image")


@pytest.fixture
def hide_input_images(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Iterator[None]:
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    OpenAIInstrumentor().instrument(  # type: ignore[no-untyped-call]
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_input_images=True),
    )
    yield
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    in_memory_span_exporter.clear()


@pytest.fixture
def responses_request(respx_mock: MockRouter) -> Callable[[list[Any]], None]:
    respx_mock.post(_OPENAI_BASE_URL + "responses").mock(
        return_value=Response(
            status_code=200,
            json={
                "id": "resp_123",
                "object": "response",
                "status": "completed",
                "model": "computer-use-preview",
                "usage": None,
                "output": [],
            },
        )
    )

    def _send(items: list[Any]) -> None:
        client = openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)
        client.responses.create(model="computer-use-preview", input=items)

    return _send


def _span_attributes(exporter: InMemorySpanExporter) -> dict[str, AttributeValue]:
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    ]
    assert len(spans) == 1
    assert spans[0].status.is_ok
    return dict(cast(Mapping[str, AttributeValue], spans[0].attributes))


def _leaks(attributes: Mapping[str, AttributeValue], url: str, payload: str) -> list[str]:
    """Names of the span attributes that contain the data URL or its base64 payload."""
    needles = (url, payload, json.dumps(url)[1:-1])
    return [
        key
        for key, value in attributes.items()
        if any(needle in json.dumps(value) for needle in needles)
    ]


def _user_message_with_image() -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "What is on the screen?"},
            {"type": "input_image", "image_url": _USER_URL},
        ],
    }


def test_hide_input_images_redacts_image_in_user_message(
    hide_input_images: None,
    responses_request: Callable[[list[Any]], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """An image in an ordinary user message is redacted."""
    responses_request([_user_message_with_image()])

    attributes = _span_attributes(in_memory_span_exporter)
    assert _leaks(attributes, _USER_URL, _USER_PAYLOAD) == []


def test_hide_input_images_redacts_computer_call_output_screenshot(
    hide_input_images: None,
    responses_request: Callable[[list[Any]], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    responses_request(
        [
            _user_message_with_image(),
            {
                "type": "computer_call_output",
                "call_id": "call_computer",
                "output": {"type": "computer_screenshot", "image_url": _SCREENSHOT_URL},
            },
        ]
    )

    attributes = _span_attributes(in_memory_span_exporter)
    assert _leaks(attributes, _USER_URL, _USER_PAYLOAD) == []
    assert _leaks(attributes, _SCREENSHOT_URL, _SCREENSHOT_PAYLOAD) == []


def test_hide_input_images_redacts_function_call_output_image(
    hide_input_images: None,
    responses_request: Callable[[list[Any]], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    responses_request(
        [
            _user_message_with_image(),
            {
                "type": "function_call_output",
                "call_id": "call_function",
                "output": [
                    {"type": "input_text", "text": "scan result"},
                    {"type": "input_image", "image_url": _TOOL_IMAGE_URL},
                ],
            },
        ]
    )

    attributes = _span_attributes(in_memory_span_exporter)
    assert _leaks(attributes, _USER_URL, _USER_PAYLOAD) == []
    assert _leaks(attributes, _TOOL_IMAGE_URL, _TOOL_IMAGE_PAYLOAD) == []


_LONG_TOOL_IMAGE_URL, _LONG_TOOL_IMAGE_PAYLOAD = _png_data_url(b"long-tool-image" * 20)
_MAX_LENGTH = 100


@pytest.fixture
def small_base64_image_max_length(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Iterator[None]:
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    OpenAIInstrumentor().instrument(  # type: ignore[no-untyped-call]
        tracer_provider=tracer_provider,
        config=TraceConfig(base64_image_max_length=_MAX_LENGTH),
    )
    yield
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    in_memory_span_exporter.clear()


def test_base64_image_max_length_applies_to_function_call_output_image(
    small_base64_image_max_length: None,
    responses_request: Callable[[list[Any]], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    assert len(_LONG_TOOL_IMAGE_URL) > _MAX_LENGTH
    responses_request(
        [
            {
                "type": "function_call_output",
                "call_id": "call_function",
                "output": [{"type": "input_image", "image_url": _LONG_TOOL_IMAGE_URL}],
            },
        ]
    )

    attributes = _span_attributes(in_memory_span_exporter)
    assert _leaks(attributes, _LONG_TOOL_IMAGE_URL, _LONG_TOOL_IMAGE_PAYLOAD) == []
