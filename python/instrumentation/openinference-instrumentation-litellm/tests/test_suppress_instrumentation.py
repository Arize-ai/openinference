from typing import Iterator

import litellm
import pytest
from litellm.types.utils import EmbeddingResponse, ImageResponse
from opentelemetry import context as context_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import TracerProvider

from openinference.instrumentation.litellm import LiteLLMInstrumentor


@pytest.fixture(autouse=True)
def instrument(
    tracer_provider: TracerProvider,
) -> Iterator[None]:
    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)
    yield


@pytest.fixture
def suppressed() -> Iterator[None]:
    token = context_api.attach(context_api.set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
    yield
    context_api.detach(token)


async def test_aembedding_returns_the_response_when_suppressed(
    in_memory_span_exporter: InMemorySpanExporter,
    suppressed: None,
) -> None:
    response = await litellm.aembedding(
        model="openai/text-embedding-ada-002",
        input=["hello"],
        mock_response=[0.1, 0.2],
    )
    assert isinstance(response, EmbeddingResponse)
    assert in_memory_span_exporter.get_finished_spans() == ()


async def test_aimage_generation_returns_the_response_when_suppressed(
    in_memory_span_exporter: InMemorySpanExporter,
    suppressed: None,
) -> None:
    response = await litellm.aimage_generation(
        model="openai/dall-e-3",
        prompt="a cat",
        mock_response="https://example.com/cat.png",
    )
    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].url == "https://example.com/cat.png"
    assert in_memory_span_exporter.get_finished_spans() == ()
