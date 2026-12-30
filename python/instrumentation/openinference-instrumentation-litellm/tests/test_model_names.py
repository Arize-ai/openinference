from typing import Any, Iterator, Mapping, cast

import litellm
import pytest
from litellm.caching.caching import Cache
from litellm.router import Router
from litellm.types.caching import LiteLLMCacheType
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation.litellm import LiteLLMInstrumentor
from openinference.semconv.trace import SpanAttributes

MESSAGES = [{"role": "user", "content": "What is the refund policy?"}]


@pytest.fixture
def instrument(tracer_provider: TracerProvider) -> Iterator[None]:
    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    litellm.cache = None


def _attributes(exporter: InMemorySpanExporter) -> list[Mapping[str, AttributeValue]]:
    return [dict(s.attributes or {}) for s in exporter.get_finished_spans()]


def test_completion_records_request_and_response_model_names(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    response = litellm.completion(model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days")

    (attributes,) = _attributes(in_memory_span_exporter)
    assert attributes.get(SpanAttributes.LLM_REQUEST_MODEL_NAME) == "gpt-3.5-turbo"
    assert attributes.get(SpanAttributes.LLM_RESPONSE_MODEL_NAME) == response.model
    assert attributes.get(SpanAttributes.LLM_MODEL_NAME) == "gpt-3.5-turbo"


async def test_acompletion_records_response_model_name(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    response = await litellm.acompletion(
        model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days"
    )

    (attributes,) = _attributes(in_memory_span_exporter)
    assert attributes.get(SpanAttributes.LLM_REQUEST_MODEL_NAME) == "gpt-3.5-turbo"
    assert attributes.get(SpanAttributes.LLM_RESPONSE_MODEL_NAME) == response.model


def test_streaming_completion_records_response_model_name(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    stream = litellm.completion(
        model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days", stream=True
    )
    models = {chunk.model for chunk in stream if getattr(chunk, "model", None)}

    (attributes,) = _attributes(in_memory_span_exporter)
    assert attributes.get(SpanAttributes.LLM_REQUEST_MODEL_NAME) == "gpt-3.5-turbo"
    assert attributes.get(SpanAttributes.LLM_RESPONSE_MODEL_NAME) in models


async def test_async_streaming_completion_records_response_model_name(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    stream = await litellm.acompletion(
        model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days", stream=True
    )
    models = {chunk.model async for chunk in stream if getattr(chunk, "model", None)}

    (attributes,) = _attributes(in_memory_span_exporter)
    assert attributes.get(SpanAttributes.LLM_RESPONSE_MODEL_NAME) in models


def test_cache_hit_served_by_another_model_is_visible(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    def deployment(name: str) -> dict[str, Any]:
        return {
            "model_name": name,
            "litellm_params": {
                "model": f"openai/{name}",
                "api_key": "sk-fake",
                "mock_response": f"answer from {name}",
            },
        }

    litellm.cache = Cache(type=LiteLLMCacheType.LOCAL)
    router = Router(
        model_list=[deployment("gpt-4o-mini"), deployment("gpt-4o")],
        caching_groups=[("gpt-4o-mini", "gpt-4o")],
    )
    router.completion(model="gpt-4o-mini", messages=MESSAGES, caching=True)
    hit = router.completion(model="gpt-4o", messages=MESSAGES, caching=True)
    assert hit._hidden_params.get("cache_hit") is True

    first, second = _attributes(in_memory_span_exporter)
    assert second.get(SpanAttributes.LLM_RESPONSE_MODEL_NAME) == hit.model == "gpt-4o-mini"
    requested = cast(str, second.get(SpanAttributes.LLM_REQUEST_MODEL_NAME))
    assert requested.endswith("gpt-4o")
    assert first.get(SpanAttributes.LLM_RESPONSE_MODEL_NAME) == "gpt-4o-mini"
