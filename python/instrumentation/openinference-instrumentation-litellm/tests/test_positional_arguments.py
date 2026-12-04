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
from openinference.semconv.trace import EmbeddingAttributes, SpanAttributes

_MESSAGES: List[Dict[str, str]] = [{"role": "user", "content": "What's the capital of China?"}]


@pytest.fixture(autouse=True)
def instrument(tracer_provider: TracerProvider) -> Iterator[None]:
    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)
    yield


def _attributes(span: Any) -> Dict[str, AttributeValue]:
    return dict(cast(Mapping[str, AttributeValue], span.attributes))


def test_completion_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    litellm.completion("gpt-3.5-turbo", _MESSAGES, mock_response="Beijing")
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert attributes[SpanAttributes.LLM_MODEL_NAME] == "gpt-3.5-turbo"
    assert attributes[SpanAttributes.INPUT_VALUE] == safe_json_dumps({"messages": _MESSAGES})
    assert json.loads(str(attributes[SpanAttributes.LLM_INVOCATION_PARAMETERS])) == {
        "model": "gpt-3.5-turbo",
        "mock_response": "Beijing",
    }
    assert attributes[SpanAttributes.OUTPUT_VALUE] == "Beijing"


@pytest.mark.asyncio
async def test_acompletion_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    await litellm.acompletion("gpt-3.5-turbo", _MESSAGES, mock_response="Beijing")
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert attributes[SpanAttributes.LLM_MODEL_NAME] == "gpt-3.5-turbo"
    assert attributes[SpanAttributes.INPUT_VALUE] == safe_json_dumps({"messages": _MESSAGES})
    assert attributes[SpanAttributes.OUTPUT_VALUE] == "Beijing"


def test_embedding_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    litellm.embedding("text-embedding-3-small", "hello", mock_response="hello")
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert attributes[SpanAttributes.EMBEDDING_MODEL_NAME] == "text-embedding-3-small"
    assert attributes[SpanAttributes.INPUT_VALUE] == "hello"
    assert (
        attributes[f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"]
        == "hello"
    )
    assert json.loads(str(attributes[SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS])) == {
        "model": "text-embedding-3-small",
        "mock_response": "hello",
    }


@pytest.mark.asyncio
async def test_aembedding_positional_arguments(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # aembedding is declared as (*args, **kwargs), so binding falls back to the leading
    # documented parameters (model, input) rather than a signature.
    await litellm.aembedding("text-embedding-3-small", "hello", mock_response="hello")
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert attributes[SpanAttributes.EMBEDDING_MODEL_NAME] == "text-embedding-3-small"
    assert attributes[SpanAttributes.INPUT_VALUE] == "hello"
