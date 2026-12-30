import json
from typing import Any, Dict, Iterator, List, Optional, cast

import litellm
import pytest
from litellm.caching.caching import Cache
from litellm.router import Router
from litellm.types.caching import LiteLLMCacheType
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.litellm import LiteLLMInstrumentor
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

MESSAGES = [{"role": "user", "content": "What is the refund policy?"}]


@pytest.fixture
def instrument(tracer_provider: TracerProvider) -> Iterator[None]:
    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    litellm.cache = None


def _attributes(exporter: InMemorySpanExporter) -> List[Dict[str, AttributeValue]]:
    return [dict(s.attributes or {}) for s in exporter.get_finished_spans()]


def _pop_common(
    attributes: Dict[str, AttributeValue],
    *,
    model: str,
    output: str,
    streamed: bool,
) -> None:
    """Pop every attribute these mock completions record, except the model-name attributes and
    the invocation parameters, which each test checks itself."""
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == safe_json_dumps({"messages": MESSAGES})
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
    assert attributes.pop(prefix + MessageAttributes.MESSAGE_ROLE) == "user"
    assert attributes.pop(prefix + MessageAttributes.MESSAGE_CONTENT) == MESSAGES[0]["content"]
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
    assert attributes.pop(prefix + MessageAttributes.MESSAGE_ROLE) == "assistant"
    assert attributes.pop(prefix + MessageAttributes.MESSAGE_CONTENT) == output
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == output
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == model
    if not streamed:
        assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
        assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 20
        assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 30
        assert isinstance(attributes.pop(SpanAttributes.LLM_COST_TOTAL), float)


def _pop_invocation_parameters(attributes: Dict[str, AttributeValue]) -> Dict[str, Any]:
    return cast(
        Dict[str, Any],
        json.loads(cast(str, attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))),
    )


def _check_direct_call(
    attributes: Dict[str, AttributeValue], *, streamed: bool, response_model: Optional[str]
) -> None:
    _pop_common(attributes, model="gpt-3.5-turbo", output="30 days", streamed=streamed)
    expected: Dict[str, Any] = {"model": "gpt-3.5-turbo", "mock_response": "30 days"}
    if streamed:
        expected["stream"] = True
    assert _pop_invocation_parameters(attributes) == expected
    assert attributes.pop(SpanAttributes.LLM_REQUEST_MODEL_NAME) == "gpt-3.5-turbo"
    if response_model is not None:
        assert attributes.pop(SpanAttributes.LLM_RESPONSE_MODEL_NAME) == response_model
    assert attributes == {}


def test_completion_records_request_and_response_model_names(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    response = litellm.completion(model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days")

    (attributes,) = _attributes(in_memory_span_exporter)
    _check_direct_call(attributes, streamed=False, response_model=response.model)


async def test_acompletion_records_request_and_response_model_names(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    response = await litellm.acompletion(
        model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days"
    )

    (attributes,) = _attributes(in_memory_span_exporter)
    _check_direct_call(attributes, streamed=False, response_model=response.model)


def test_streaming_completion_records_request_model_only(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    # litellm's stream wrapper stamps chunks with its own request-derived name, not the
    # provider-reported model, so llm.response.model_name is not recorded on streams.
    stream = litellm.completion(
        model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days", stream=True
    )
    for _ in stream:
        pass

    (attributes,) = _attributes(in_memory_span_exporter)
    _check_direct_call(attributes, streamed=True, response_model=None)


async def test_async_streaming_completion_records_request_model_only(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    stream = await litellm.acompletion(
        model="gpt-3.5-turbo", messages=MESSAGES, mock_response="30 days", stream=True
    )
    async for _ in stream:
        pass

    (attributes,) = _attributes(in_memory_span_exporter)
    _check_direct_call(attributes, streamed=True, response_model=None)


def test_cache_hit_served_by_another_model_is_visible(
    in_memory_span_exporter: InMemorySpanExporter, instrument: Any
) -> None:
    def deployment(name: str) -> Dict[str, Any]:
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
    for attributes, deployment_model in ((first, "openai/gpt-4o-mini"), (second, "openai/gpt-4o")):
        # The cached answer comes from gpt-4o-mini in both spans.
        _pop_common(
            attributes, model=deployment_model, output="answer from gpt-4o-mini", streamed=False
        )
        assert _pop_invocation_parameters(attributes)["model"] == deployment_model
        assert attributes.pop(SpanAttributes.LLM_REQUEST_MODEL_NAME) == deployment_model
        assert attributes.pop(SpanAttributes.LLM_RESPONSE_MODEL_NAME) == "gpt-4o-mini"
        assert attributes == {}
    assert hit.model == "gpt-4o-mini"
