"""Positional arguments must be bound back to parameter names for attribute extraction.

litellm forwards ``*args`` to the original function, so a call such as
``litellm.completion("gpt-4o-mini", messages)`` used to produce a span with no model name and no
input value, because the wrappers only inspected ``kwargs``. See #4529.
"""

import json
from typing import Any, Dict, Iterator, List, Mapping, cast

import litellm
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.litellm import LiteLLMInstrumentor
from openinference.semconv.trace import (
    EmbeddingAttributes,
    MessageAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

_MESSAGES: List[Dict[str, str]] = [{"role": "user", "content": "What's the capital of China?"}]


@pytest.fixture(autouse=True)
def instrument(tracer_provider: TracerProvider) -> Iterator[None]:
    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)
    yield


def _assert_completion_span(span: Any) -> None:
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-3.5-turbo"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert (
        attributes.pop(f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}")
        == "user"
    )
    assert (
        attributes.pop(f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}")
        == "What's the capital of China?"
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == safe_json_dumps({"messages": _MESSAGES})
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert json.loads(str(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "model": "gpt-3.5-turbo",
        "mock_response": "Beijing",
    }
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "Beijing"
    assert (
        attributes.pop(f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}")
        == "assistant"
    )
    assert (
        attributes.pop(
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        )
        == "Beijing"
    )
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 20
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 30
    cost = attributes.pop(SpanAttributes.LLM_COST_TOTAL, None)
    assert cost is None or isinstance(cost, float)
    assert not attributes


def _assert_embedding_span(span: Any) -> None:
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attributes.pop(SpanAttributes.EMBEDDING_MODEL_NAME) == "text-embedding-3-small"
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == "hello"
    assert (
        attributes.pop(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"
        )
        == "hello"
    )
    assert (
        attributes.pop(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
        )
        == "hello"
    )
    assert json.loads(str(attributes.pop(SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS))) == {
        "model": "text-embedding-3-small",
        "mock_response": "hello",
    }
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 0
    cost = attributes.pop(SpanAttributes.LLM_COST_TOTAL, None)
    assert cost is None or isinstance(cost, float)
    assert not attributes


def test_completion_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    litellm.completion("gpt-3.5-turbo", _MESSAGES, mock_response="Beijing")
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_completion_span(span)


@pytest.mark.asyncio
async def test_acompletion_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    await litellm.acompletion("gpt-3.5-turbo", _MESSAGES, mock_response="Beijing")
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_completion_span(span)


def test_embedding_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    litellm.embedding("text-embedding-3-small", "hello", mock_response="hello")
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_embedding_span(span)


@pytest.mark.asyncio
async def test_aembedding_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # aembedding is declared as (*args, **kwargs), so binding falls back to the leading
    # documented parameters (model, input) rather than a signature.
    await litellm.aembedding("text-embedding-3-small", "hello", mock_response="hello")
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_embedding_span(span)
