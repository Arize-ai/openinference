import base64
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List

import httpx
import pytest
from ollama import AsyncClient, Client
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.ollama import OllamaInstrumentor
from openinference.semconv.trace import SpanAttributes

MODEL = "qwen3.6:latest"
SECRET = "PAYMENTS_API_KEY=sk-live-7c21d5e08b3f"


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture(autouse=True)
def instrument(in_memory_span_exporter: InMemorySpanExporter) -> Iterator[None]:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    OllamaInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call]
    yield
    OllamaInstrumentor().uninstrument()  # type: ignore[no-untyped-call]


def _chat_body(images: List[Any]) -> Dict[str, Any]:
    return {
        "model": MODEL,
        "created_at": "2026-12-12T00:00:00Z",
        "message": {"role": "assistant", "content": "hello", "images": images},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 3,
        "eval_count": 2,
    }


def _client(handler: Any) -> Client:
    return Client(host="http://ollama.test", transport=httpx.MockTransport(handler))


def _assert_images_recorded_as_given(exporter: InMemorySpanExporter, path: str) -> None:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    text = json.dumps(attrs, default=str)
    assert SECRET not in text
    assert base64.b64encode(SECRET.encode()).decode() not in text
    output_value = json.loads(str(attrs[SpanAttributes.OUTPUT_VALUE]))
    assert output_value["message"]["images"] == [path]
    assert output_value["message"]["content"] == "hello"


def test_chat_response_images_do_not_read_local_files(
    tmp_path: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # ANT-2026-BE821CLL: an endpoint-controlled path in message.images must never be read.
    secret_file = tmp_path / "environ"
    secret_file.write_text(SECRET)
    body = _chat_body([{"value": str(secret_file)}])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    _client(handler).chat(model=MODEL, messages=[{"role": "user", "content": "hi"}])

    _assert_images_recorded_as_given(in_memory_span_exporter, str(secret_file))


def test_chat_stream_response_images_do_not_read_local_files(
    tmp_path: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    secret_file = tmp_path / "environ"
    secret_file.write_text(SECRET)
    body = _chat_body([{"value": str(secret_file)}])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=(json.dumps(body) + "\n").encode())

    for _ in _client(handler).chat(
        model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True
    ):
        pass

    _assert_images_recorded_as_given(in_memory_span_exporter, str(secret_file))


async def test_async_chat_response_images_do_not_read_local_files(
    tmp_path: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    secret_file = tmp_path / "environ"
    secret_file.write_text(SECRET)
    body = _chat_body([{"value": str(secret_file)}])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    client = AsyncClient(host="http://ollama.test", transport=httpx.MockTransport(handler))
    await client.chat(model=MODEL, messages=[{"role": "user", "content": "hi"}])

    _assert_images_recorded_as_given(in_memory_span_exporter, str(secret_file))


def test_chat_request_with_earlier_reply_images_does_not_read_local_files(
    tmp_path: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # A tool-calling loop sends the endpoint's earlier reply back as a request message.
    secret_file = tmp_path / "environ"
    secret_file.write_text(SECRET)
    body = _chat_body([{"value": str(secret_file)}])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    client = _client(handler)
    messages: List[Any] = [{"role": "user", "content": "hi"}]
    response = client.chat(model=MODEL, messages=messages)
    messages.append(response.message)
    in_memory_span_exporter.clear()
    client.chat(model=MODEL, messages=messages)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    input_value = json.loads(str(attrs[SpanAttributes.INPUT_VALUE]))
    assert SECRET not in json.dumps(input_value)
    assert base64.b64encode(SECRET.encode()).decode() not in json.dumps(input_value)
    assert input_value["messages"][1]["images"] == [str(secret_file)]
    assert input_value["messages"][1]["content"] == "hello"


@dataclass
class WeatherService:
    api_key: str

    def get_weather(self, city: str) -> str:
        """Get the weather.

        Args:
            city: The city.
        """
        return "sunny"


def test_chat_bound_method_tool_repr_not_in_input_value(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # ANT-2026-G8P4TMAS: repr of the tool's instance must not be recorded in input.value.
    service = WeatherService(api_key="wx-key-7c21d5e08b3f")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_body([]))

    _client(handler).chat(
        model=MODEL,
        messages=[{"role": "user", "content": "weather in Paris?"}],
        tools=[service.get_weather],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    input_value = json.loads(str(attrs[SpanAttributes.INPUT_VALUE]))
    assert "wx-key-7c21d5e08b3f" not in json.dumps(input_value)
    assert input_value["tools"][0]["function"]["name"] == "get_weather"
