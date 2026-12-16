import json
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Sequence, Union
from unittest.mock import MagicMock

import pytest
from haystack import Document
from haystack.components.agents import Agent
from haystack.components.builders.chat_prompt_builder import ChatPromptBuilder
from haystack.components.builders.prompt_builder import PromptBuilder
from haystack.components.embedders.openai_document_embedder import OpenAIDocumentEmbedder
from haystack.components.generators.chat.openai import OpenAIChatGenerator
from haystack.components.retrievers.in_memory.bm25_retriever import InMemoryBM25Retriever
from haystack.core.errors import PipelineRuntimeError
from haystack.core.pipeline.pipeline import Pipeline
from haystack.dataclasses.chat_message import ChatMessage
from haystack.document_stores.in_memory.document_store import InMemoryDocumentStore
from haystack.tools.tool import Tool
from haystack_integrations.components.rankers.cohere import (
    CohereRanker,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util._importlib_metadata import entry_points
from pydantic import BaseModel
from typing_extensions import TypeGuard

from openinference.instrumentation import OITracer, suppress_tracing, using_attributes
from openinference.instrumentation.haystack import HaystackInstrumentor
from openinference.instrumentation.haystack._wrappers import infer_llm_provider_from_class_name
from openinference.semconv.trace import (
    DocumentAttributes,
    EmbeddingAttributes,
    MessageAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    RerankerAttributes,
    SpanAttributes,
    ToolCallAttributes,
)

# haystack-ai < 3.0.0 keeps async pipeline execution in a dedicated `AsyncPipeline` class;
# 3.0.0 removed it and merged the async methods into `Pipeline`. Resolve whichever exists so the
# async tests run on both, and derive the expected pipeline span-name prefix from it (spans are
# named after the runtime class, e.g. `AsyncPipeline.run_async` vs `Pipeline.run_async`).
AsyncPipeline: type[Any] = Pipeline
_HAS_DEDICATED_ASYNC_PIPELINE = False
try:
    from haystack.core.pipeline.async_pipeline import AsyncPipeline as _AsyncPipeline

    AsyncPipeline = _AsyncPipeline
    _HAS_DEDICATED_ASYNC_PIPELINE = True
except ImportError:
    pass

_ASYNC_PIPELINE_NAME = AsyncPipeline.__name__


def _span_attributes(span: Any) -> Dict[str, Any]:
    # opentelemetry-api 1.45 types these values as AnyValue, which mypy will not
    # iterate or compare. Tests only need the runtime mapping.
    return dict(span.attributes or {})


# The non-chat `OpenAIGenerator` was removed from haystack-ai in 3.0.0 (only chat generators
# remain). Guard the import so the pinned env (haystack-ai < 3.0) still exercises these tests
# while the latest env skips the OpenAIGenerator-specific ones.
try:
    from haystack.components.generators.openai import OpenAIGenerator

    _HAS_OPENAI_GENERATOR = True
except ImportError:
    _HAS_OPENAI_GENERATOR = False

skip_if_no_openai_generator = pytest.mark.skipif(
    not _HAS_OPENAI_GENERATOR,
    reason="haystack.components.generators.openai.OpenAIGenerator removed in haystack-ai>=3.0.0",
)

# `SerperDevWebSearch` (and the whole `haystack.components.websearch` package) was removed from
# haystack-ai in 3.0.0. Guard it the same way so the pinned env keeps covering it.
try:
    from haystack.components.websearch.serper_dev import SerperDevWebSearch

    _HAS_SERPERDEV_WEBSEARCH = True
except ImportError:
    _HAS_SERPERDEV_WEBSEARCH = False

skip_if_no_serperdev_websearch = pytest.mark.skipif(
    not _HAS_SERPERDEV_WEBSEARCH,
    reason="haystack.components.websearch.SerperDevWebSearch removed in haystack-ai>=3.0.0",
)


class TestInstrumentor:
    def test_entrypoint_for_opentelemetry_instrument(self) -> None:
        (instrumentor_entrypoint,) = entry_points(
            group="opentelemetry_instrumentor", name="haystack"
        )
        instrumentor = instrumentor_entrypoint.load()()
        assert isinstance(instrumentor, HaystackInstrumentor)

    # Ensure we're using the common OITracer from common openinference-instrumentation pkg
    def test_oitracer(self, setup_haystack_instrumentation: Any) -> None:
        assert isinstance(HaystackInstrumentor()._tracer, OITracer)  # type: ignore[no-untyped-call,unused-ignore]


@pytest.mark.vcr
async def test_async_pipeline_with_chat_prompt_builder_and_chat_generator_produces_expected_spans(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    openai_api_key: str,
) -> None:
    pipe = AsyncPipeline()
    prompt_builder = ChatPromptBuilder()
    llm = OpenAIChatGenerator(model="gpt-4o")
    pipe.add_component("prompt_builder", prompt_builder)
    pipe.add_component("llm", llm)
    pipe.connect("prompt_builder.prompt", "llm.messages")
    location = "Berlin"
    messages = [
        ChatMessage.from_system("Answer concisely in one sentence."),
        ChatMessage.from_user("What country is {{location}} in?"),
    ]
    await pipe.run_async(
        data={
            "prompt_builder": {
                "template_variables": {"location": location},
                "template": messages,
            }
        }
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 4
    span = spans[0]
    assert span.status.is_ok
    assert not span.events
    assert span.name == "ChatPromptBuilder.run"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes

    span = spans[1]
    assert span.status.is_ok
    assert not span.events
    assert span.name == "OpenAIChatGenerator.run_async"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Answer concisely in one sentence."
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "What country is Berlin in?"
    )
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert isinstance(
        output_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"), str
    )
    assert "germany" in output_content.lower()
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 0
    assert not attributes

    span = spans[2]
    assert span.status.is_ok
    assert not span.events
    assert span.name == f"{_ASYNC_PIPELINE_NAME}.run_async_generator"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes
    span = spans[3]
    assert span.status.is_ok
    assert not span.events
    assert span.name == f"{_ASYNC_PIPELINE_NAME}.run_async"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes


@pytest.mark.vcr
def test_pipeline_with_chat_prompt_builder_and_chat_generator_produces_expected_spans(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    openai_api_key: str,
) -> None:
    pipe = Pipeline()
    prompt_builder = ChatPromptBuilder()
    llm = OpenAIChatGenerator(model="gpt-4o")
    pipe.add_component("prompt_builder", prompt_builder)
    pipe.add_component("llm", llm)
    pipe.connect("prompt_builder.prompt", "llm.messages")
    location = "Berlin"
    messages = [
        ChatMessage.from_system("Answer concisely in one sentence."),
        ChatMessage.from_user("What country is {{location}} in?"),
    ]
    pipe.run(
        data={
            "prompt_builder": {
                "template_variables": {"location": location},
                "template": messages,
            }
        }
    )
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 3

    span = spans[0]
    assert span.status.is_ok
    assert not span.events
    assert span.name == "ChatPromptBuilder.run"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes

    span = spans[1]
    assert span.status.is_ok
    assert not span.events
    assert span.name == "OpenAIChatGenerator.run"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Answer concisely in one sentence."
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "What country is Berlin in?"
    )
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert isinstance(
        output_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"), str
    )
    assert "germany" in output_content.lower()
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert not attributes

    span = spans[2]
    assert span.status.is_ok
    assert not span.events
    assert span.name == "Pipeline.run"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes


def test_haystack_instrumentation_filtering(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    documents = [
        Document(
            content="Use pip to install a basic version of Haystack's latest release",
            meta={"version": 1.15, "date": datetime(2023, 3, 30)},
        ),
        Document(
            content="Use pip to install a basic version of Haystack's latest release: pip install",
            meta={"version": 1.22, "date": datetime(2023, 11, 7)},
        ),
        Document(
            content="Use pip to install only the Haystack 2.0 code: pip install haystack-ai",
            meta={"version": 2.0, "date": datetime(2023, 12, 4)},
        ),
    ]
    document_store = InMemoryDocumentStore(bm25_algorithm="BM25Plus")
    document_store.write_documents(documents=documents)

    pipeline = Pipeline()
    pipeline.add_component(
        instance=InMemoryBM25Retriever(document_store=document_store), name="retriever"
    )

    query = "Haystack installation"

    pipeline.run(
        data={
            "retriever": {
                "query": query,
                "filters": {"field": "meta.version", "operator": ">", "value": 1.21},
            }
        }
    )

    spans = in_memory_span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "InMemoryBM25Retriever.run",
        "Pipeline.run",
    ]

    assert [
        span.attributes.get("openinference.span.kind") for span in spans if span and span.attributes
    ] == [
        RETRIEVER,
        CHAIN,
    ]


async def test_haystack_instrumentation_async_pipeline_filtering(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    documents = [
        Document(
            content="Use pip to install a basic version of Haystack's latest release",
            meta={"version": 1.15, "date": datetime(2023, 3, 30)},
        ),
        Document(
            content="Use pip to install a basic version of Haystack's latest release: pip install",
            meta={"version": 1.22, "date": datetime(2023, 11, 7)},
        ),
        Document(
            content="Use pip to install only the Haystack 2.0 code: pip install haystack-ai",
            meta={"version": 2.0, "date": datetime(2023, 12, 4)},
        ),
    ]
    document_store = InMemoryDocumentStore(bm25_algorithm="BM25Plus")
    document_store.write_documents(documents=documents)

    pipeline = AsyncPipeline()
    pipeline.add_component(
        instance=InMemoryBM25Retriever(document_store=document_store), name="retriever"
    )

    query = "Haystack installation"

    await pipeline.run_async(
        data={
            "retriever": {
                "query": query,
                "filters": {"field": "meta.version", "operator": ">", "value": 1.21},
            }
        }
    )

    spans = in_memory_span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "InMemoryBM25Retriever.run_async",
        f"{_ASYNC_PIPELINE_NAME}.run_async_generator",
        f"{_ASYNC_PIPELINE_NAME}.run_async",
    ]

    assert [
        span.attributes.get("openinference.span.kind") for span in spans if span and span.attributes
    ] == [RETRIEVER, CHAIN, CHAIN]


@pytest.mark.vcr
def test_tool_calling_llm_span_has_expected_attributes(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    openai_api_key: str,
) -> None:
    chat_generator = OpenAIChatGenerator(model="gpt-4o")
    pipe = Pipeline()
    pipe.add_component("llm", chat_generator)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        }
                    },
                    "required": ["location"],
                },
            },
        },
    ]
    response = pipe.run(
        {
            "llm": {
                "messages": [
                    ChatMessage.from_user("What is the weather in Berlin"),
                ],
                "generation_kwargs": {"tools": tools},
            }
        }
    )
    chat_message = response["llm"]["replies"][0]
    tool_call = chat_message.tool_calls[0]
    assert tool_call.tool_name == "get_current_weather"

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[0]
    assert span.name == "OpenAIChatGenerator.run"
    assert span.status.is_ok
    assert not span.events
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    assert "What is the weather in Berlin" in input_value
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "What is the weather in Berlin"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}")
        == "get_current_weather"
    )
    assert isinstance(
        tool_call_arguments := attributes.pop(
            f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ),
        str,
    )
    assert isinstance(
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}"), str
    )
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert json.loads(tool_call_arguments) == {"location": "Berlin"}
    assert LLM_INVOCATION_PARAMETERS not in attributes
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert not attributes


@pytest.mark.vcr
def test_async_pipeline_tool_calling_llm_span_has_expected_attributes(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    openai_api_key: str,
) -> None:
    chat_generator = OpenAIChatGenerator(model="gpt-4o")
    pipe = AsyncPipeline()
    pipe.add_component("llm", chat_generator)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        }
                    },
                    "required": ["location"],
                },
            },
        },
    ]
    response = pipe.run(
        {
            "llm": {
                "messages": [
                    ChatMessage.from_user("What is the weather in Berlin"),
                ],
                "generation_kwargs": {"tools": tools},
            }
        }
    )
    chat_message = response["llm"]["replies"][0]
    tool_call = chat_message.tool_calls[0]
    assert tool_call.tool_name == "get_current_weather"

    spans = in_memory_span_exporter.get_finished_spans()
    if _HAS_DEDICATED_ASYNC_PIPELINE:
        # haystack-ai < 3.0.0: AsyncPipeline.run drives the async execution internally, so the
        # sync entrypoint also emits the async pipeline spans and the component's run_async span.
        generator_span_name = "OpenAIChatGenerator.run_async"
        expected_span_names = [
            "OpenAIChatGenerator.run_async",
            f"{_ASYNC_PIPELINE_NAME}.run_async_generator",
            f"{_ASYNC_PIPELINE_NAME}.run_async",
            f"{_ASYNC_PIPELINE_NAME}.run",
        ]
    else:
        # haystack-ai >= 3.0.0: Pipeline.run is a purely synchronous entrypoint.
        generator_span_name = "OpenAIChatGenerator.run"
        expected_span_names = [
            "OpenAIChatGenerator.run",
            f"{_ASYNC_PIPELINE_NAME}.run",
        ]
    assert len(spans) == len(expected_span_names)
    assert [span.name for span in spans] == expected_span_names
    span = spans[0]
    assert span.name == generator_span_name
    assert span.status.is_ok
    assert not span.events
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    assert "What is the weather in Berlin" in input_value
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "What is the weather in Berlin"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}")
        == "get_current_weather"
    )
    assert isinstance(
        tool_call_arguments := attributes.pop(
            f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ),
        str,
    )
    assert isinstance(
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}"), str
    )
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert json.loads(tool_call_arguments) == {"location": "Berlin, Germany"}
    assert LLM_INVOCATION_PARAMETERS not in attributes
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 0
    assert not attributes


def test_instrument_and_uninstrument_methods_wrap_and_unwrap_expected_methods(
    tracer_provider: TracerProvider,
) -> None:
    HaystackInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]

    assert hasattr(Pipeline.run, "__wrapped__")
    assert hasattr(Pipeline._run_component, "__wrapped__")
    assert hasattr(AsyncPipeline.run, "__wrapped__")
    assert hasattr(AsyncPipeline.run_async, "__wrapped__")
    assert hasattr(AsyncPipeline.run_async_generator, "__wrapped__")
    assert hasattr(AsyncPipeline._run_component_async, "__wrapped__")

    HaystackInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]

    assert not hasattr(Pipeline.run, "__wrapped__")
    assert not hasattr(Pipeline._run_component, "__wrapped__")
    assert not hasattr(AsyncPipeline.run, "__wrapped__")
    assert not hasattr(AsyncPipeline.run_async, "__wrapped__")
    assert not hasattr(AsyncPipeline.run_async_generator, "__wrapped__")
    assert not hasattr(AsyncPipeline._run_component_async, "__wrapped__")


@pytest.mark.vcr
def test_openai_chat_generator_llm_span_has_expected_attributes(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    llm = OpenAIChatGenerator(model="gpt-4o")
    pipe.add_component("llm", llm)
    response = pipe.run(
        {
            "llm": {
                "messages": [
                    ChatMessage.from_system("Answer user questions succinctly"),
                    ChatMessage.from_assistant("What can I help you with?"),
                    ChatMessage.from_user("Who won the World Cup in 2022? Answer in one word."),
                ]
            }
        }
    )
    assert "argentina" in response["llm"]["replies"][0].text.lower()
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[0]
    assert span.status.is_ok
    assert not span.events
    assert span.name == "OpenAIChatGenerator.run"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Answer user questions succinctly"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "What can I help you with?"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"

    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2022? Answer in one word."
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_ROLE}") == "user"
    assert isinstance(
        (output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}")),
        str,
    )
    assert "argentina" in output_message_content.lower()
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert not attributes


@pytest.mark.vcr
async def test_async_pipeline_openai_chat_generator_llm_span_has_expected_attributes(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    async_pipe = AsyncPipeline()
    llm = OpenAIChatGenerator(model="gpt-4o")
    async_pipe.add_component("llm", llm)
    responses = [
        item
        async for item in async_pipe.run_async_generator(
            {
                "llm": {
                    "messages": [
                        ChatMessage.from_system("Answer user questions succinctly"),
                        ChatMessage.from_assistant("What can I help you with?"),
                        ChatMessage.from_user("Who won the World Cup in 2022? Answer in one word."),
                    ]
                }
            }
        )
    ]
    assert "argentina" in responses[0]["llm"]["replies"][0].text.lower()
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert [span.name for span in spans] == [
        "OpenAIChatGenerator.run_async",
        f"{_ASYNC_PIPELINE_NAME}.run_async_generator",
    ]
    span = spans[0]
    assert span.status.is_ok
    assert not span.events
    assert span.name == "OpenAIChatGenerator.run_async"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Answer user questions succinctly"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "What can I help you with?"
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"

    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2022? Answer in one word."
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_ROLE}") == "user"
    assert isinstance(
        (output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}")),
        str,
    )
    assert "argentina" in output_message_content.lower()
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 0
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert not attributes


@pytest.mark.parametrize(
    "cache_write_tokens",
    [
        pytest.param(None, id="cache-read"),
        pytest.param(512, id="cache-write"),
    ],
)
@pytest.mark.vcr
def test_openai_chat_generator_llm_span_has_token_count_details(
    cache_write_tokens: Optional[int],
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    pipe.add_component("llm", OpenAIChatGenerator(model="o4-mini"))
    pipe.run({"llm": {"messages": [ChatMessage.from_user("Hi")]}})
    span = next(
        span for span in in_memory_span_exporter.get_finished_spans() if span.name.endswith(".run")
    )
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "Hi"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "Hello"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 2006
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 300
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 2306
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 1920
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 256
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, None) == cache_write_tokens
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert attributes.pop(LLM_MODEL_NAME) == "o4-mini-2025-04-16"
    assert attributes.pop(LLM_PROVIDER) == OpenInferenceLLMProviderValues.OPENAI.value
    assert attributes.pop(LLM_SYSTEM) == OpenInferenceLLMSystemValues.OPENAI.value
    assert not attributes


@skip_if_no_openai_generator
@pytest.mark.vcr
def test_openai_generator_llm_span_has_expected_attributes(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    llm = OpenAIGenerator(model="gpt-4o")
    pipe.add_component("llm", llm)
    response = pipe.run(
        {
            "llm": {
                "prompt": "Who won the World Cup in 2022? Answer in one word.",
            }
        }
    )
    assert "argentina" in response["llm"]["replies"][0].lower()
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[0]
    assert span.name == "OpenAIGenerator.run"
    assert span.status.is_ok
    assert not span.events
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    input_value_data = json.loads(input_value)
    assert input_value_data.get("prompt") == "Who won the World Cup in 2022? Answer in one word."
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Who won the World Cup in 2022? Answer in one word."
    )
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert isinstance(
        (output_message_content := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}")),
        str,
    )
    assert "argentina" in output_message_content.lower()
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
    output_value_data = json.loads(output_value)
    assert len(replies := output_value_data["replies"]) == 1
    assert "argentina" in replies[0].lower()
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert not attributes


@pytest.mark.parametrize(
    "default_template, prompt_builder_inputs",
    [
        pytest.param(
            "Where is {{ city }}?",
            {"template_variables": {"city": "Munich"}},
            id="default-template",
        ),
        pytest.param(
            "What is the weather in {{ city }}?",
            {
                "template": "Where is {{ city }}?",  # overrides default template
                "template_variables": {"city": "Munich"},
            },
            id="input-template-overrides-default-template",
        ),
        pytest.param(
            "Where is {{ city }}?",
            {
                "city": "Munich",
            },
            id="input-kwarg-recorded-as-template-variable",
        ),
        pytest.param(
            "Where is {{ city }}?",
            {
                "template_variables": {"city": "Munich"},  # overrides kwarg
                "city": "Berlin",
            },
            id="input-template-variables-overrides-input-kwarg",
        ),
    ],
)
def test_prompt_builder_llm_span_has_expected_attributes(
    default_template: Optional[str],
    prompt_builder_inputs: Dict[str, Any],
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    # haystack-ai 3.0.0 changed PromptBuilder's `required_variables` default from `None`
    # (all optional) to `"*"` (all required), which would reject inputs supplied only via
    # `template_variables`. Pass an empty list to keep the template variables optional on all
    # supported versions.
    prompt_builder = PromptBuilder(template=default_template or "", required_variables=[])
    pipe = Pipeline()
    pipe.add_component("prompt_builder", prompt_builder)
    output = pipe.run({"prompt_builder": prompt_builder_inputs})
    assert output == {"prompt_builder": {"prompt": "Where is Munich?"}}
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[0]
    assert span.name == "PromptBuilder.run"
    assert span.status.is_ok
    assert not span.events
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(LLM_PROMPT_TEMPLATE) == "Where is {{ city }}?"
    assert isinstance(
        prompt_template_variables_json := attributes.pop(LLM_PROMPT_TEMPLATE_VARIABLES), str
    )
    assert json.loads(prompt_template_variables_json) == {"city": "Munich"}
    assert attributes.pop(OUTPUT_MIME_TYPE) == TEXT
    assert attributes.pop(OUTPUT_VALUE) == "Where is Munich?"
    assert not attributes


@pytest.mark.vcr
def test_cohere_reranker_span_has_expected_attributes(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    cohere_api_key: str,
) -> None:
    ranker = CohereRanker()
    pipe = Pipeline()
    pipe.add_component("ranker", ranker)
    response = pipe.run(
        {
            "ranker": {
                "query": "Who won the World Cup in 2022?",
                "documents": [
                    Document(
                        content="Paul Graham is the founder of Y Combinator.",
                    ),
                    Document(
                        content=(
                            "Lionel Messi, captain of the Argentinian national team, "
                            " won his first World Cup in 2022."
                        ),
                    ),
                    Document(
                        content="France lost the 2022 World Cup.",
                    ),  # Cohere consistently ranks this document last
                ],
                "top_k": 2,
            }
        }
    )
    ranker_response = response["ranker"]
    assert len(response_documents := ranker_response["documents"]) == 2
    assert "Lionel Messi" in response_documents[0].content
    assert "Paul Graham" in response_documents[1].content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[0]
    assert span.name == "CohereRanker.run"
    assert span.status.is_ok
    assert not span.events
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == RERANKER
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert attributes.pop(RERANKER_QUERY) == "Who won the World Cup in 2022?"
    assert attributes.pop(RERANKER_TOP_K) == 2
    assert isinstance(attributes.pop(RERANKER_MODEL_NAME), str)
    assert isinstance(
        in_doc0 := attributes.pop(f"{RERANKER_INPUT_DOCUMENTS}.0.{DOCUMENT_CONTENT}"), str
    )
    assert "Paul Graham" in in_doc0
    assert isinstance(
        in_doc1 := attributes.pop(f"{RERANKER_INPUT_DOCUMENTS}.1.{DOCUMENT_CONTENT}"), str
    )
    assert "Lionel Messi" in in_doc1
    assert isinstance(
        in_doc2 := attributes.pop(f"{RERANKER_INPUT_DOCUMENTS}.2.{DOCUMENT_CONTENT}"), str
    )
    assert "France" in in_doc2
    assert isinstance(attributes.pop(f"{RERANKER_INPUT_DOCUMENTS}.0.{DOCUMENT_ID}"), str)
    assert isinstance(attributes.pop(f"{RERANKER_INPUT_DOCUMENTS}.1.{DOCUMENT_ID}"), str)
    assert isinstance(attributes.pop(f"{RERANKER_INPUT_DOCUMENTS}.2.{DOCUMENT_ID}"), str)
    assert isinstance(
        out_doc0 := attributes.pop(f"{RERANKER_OUTPUT_DOCUMENTS}.0.{DOCUMENT_CONTENT}"), str
    )
    assert "Lionel Messi" in out_doc0
    assert isinstance(
        out_doc1 := attributes.pop(f"{RERANKER_OUTPUT_DOCUMENTS}.1.{DOCUMENT_CONTENT}"), str
    )
    assert "Paul Graham" in out_doc1
    assert isinstance(attributes.pop(f"{RERANKER_OUTPUT_DOCUMENTS}.0.{DOCUMENT_ID}"), str)
    assert isinstance(attributes.pop(f"{RERANKER_OUTPUT_DOCUMENTS}.1.{DOCUMENT_ID}"), str)
    assert isinstance(attributes.pop(f"{RERANKER_OUTPUT_DOCUMENTS}.0.{DOCUMENT_SCORE}"), float)
    assert isinstance(attributes.pop(f"{RERANKER_OUTPUT_DOCUMENTS}.1.{DOCUMENT_SCORE}"), float)
    assert not attributes


@skip_if_no_serperdev_websearch
@pytest.mark.vcr
def test_serperdev_websearch_retriever_span_has_expected_attributes(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    serperdev_api_key: str,
) -> None:
    # To run this test without `vcrpy`, create an account and an API key at
    # https://serper.dev/.
    k = 2
    web_search = SerperDevWebSearch(top_k=k)
    pipe = Pipeline()
    pipe.add_component("websearch", web_search)
    output = pipe.run({"websearch": {"query": "Who won the World Cup in 2022?"}})
    assert "websearch" in output
    assert len(output["websearch"]) == k
    assert (documents := output["websearch"].get("documents")) is not None
    assert len(documents) == k
    assert (links := output["websearch"].get("links")) is not None
    assert len(links) == k

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == k
    span = spans[0]
    assert span.name == "SerperDevWebSearch.run"
    assert span.status.is_ok
    assert not span.events
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == RETRIEVER
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    assert json.loads(input_value) == {"query": "Who won the World Cup in 2022?"}
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
    output_value_data = json.loads(output_value)
    assert len(output_value_data.get("documents")) == k
    assert output_value_data.get("links") == output["websearch"]["links"]
    for document_index in range(k):
        output_document = output["websearch"]["documents"][document_index]
        assert (
            attributes.pop(f"{RETRIEVAL_DOCUMENTS}.{document_index}.{DOCUMENT_CONTENT}")
            == output_document.content
        )
        assert (
            attributes.pop(f"{RETRIEVAL_DOCUMENTS}.{document_index}.{DOCUMENT_ID}")
            == output_document.id
        )
        assert isinstance(
            document_metadata := attributes.pop(
                f"{RETRIEVAL_DOCUMENTS}.{document_index}.{DOCUMENT_METADATA}"
            ),
            str,
        )
        assert json.loads(document_metadata) == output_document.meta
    assert not attributes


@pytest.mark.vcr
def test_openai_document_embedder_embedding_span_has_expected_attributes(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    embedder = OpenAIDocumentEmbedder(model="text-embedding-3-small")
    pipe.add_component("embedder", embedder)
    response = pipe.run(
        {
            "embedder": {
                "documents": [
                    Document(content="Argentina won the World Cup in 2022."),
                    Document(content="France won the World Cup in 2018."),
                ]
            }
        }
    )
    assert (response_documents := response["embedder"].get("documents")) is not None
    assert len(response_documents) == 2
    assert "Argentina won the World Cup in 2022." == response_documents[0].content
    assert response_documents[0].embedding is not None
    assert "France won the World Cup in 2018." == response_documents[1].content
    assert response_documents[1].embedding is not None

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[0]
    assert span.name == "CreateEmbeddings"
    assert span.status.is_ok
    assert not span.events
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "EMBEDDING"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    input_value_data = json.loads(input_value)
    assert len(input_value_data) == 1
    assert (input_documents := input_value_data.get("documents")) is not None
    assert len(input_documents) == 2
    assert "Argentina won the World Cup in 2022." in input_documents[0]
    assert "France won the World Cup in 2018." in input_documents[1]
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
    output_value_data = json.loads(output_value)
    assert len(output_value_data) == 2
    assert (output_documents := output_value_data.get("documents")) is not None
    assert len(output_documents) == 2
    assert "Argentina won the World Cup in 2022." in output_documents[0]
    assert "France won the World Cup in 2018." in output_documents[1]
    assert attributes.pop(EMBEDDING_MODEL_NAME) == "text-embedding-3-small"
    assert (
        attributes.pop(f"{EMBEDDING_EMBEDDINGS}.0.{EMBEDDING_TEXT}")
        == "Argentina won the World Cup in 2022."
    )
    assert _is_vector(attributes.pop(f"{EMBEDDING_EMBEDDINGS}.0.{EMBEDDING_VECTOR}"))
    assert (
        attributes.pop(f"{EMBEDDING_EMBEDDINGS}.1.{EMBEDDING_TEXT}")
        == "France won the World Cup in 2018."
    )
    assert _is_vector(attributes.pop(f"{EMBEDDING_EMBEDDINGS}.1.{EMBEDDING_VECTOR}"))
    invocation_params_raw = attributes.pop(EMBEDDING_INVOCATION_PARAMETERS, None)
    if invocation_params_raw is not None and isinstance(invocation_params_raw, str):
        invocation_params = json.loads(invocation_params_raw)
        assert isinstance(invocation_params, dict)
    assert not attributes


@skip_if_no_openai_generator
@pytest.mark.vcr
def test_pipelines_and_components_produce_no_tracing_with_suppress_tracing(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    llm = OpenAIGenerator(model="gpt-4o")
    pipe.add_component("llm", llm)
    with suppress_tracing():
        response = pipe.run(
            {
                "llm": {
                    "prompt": "Who won the World Cup in 2022? Answer in one word.",
                }
            }
        )
    assert "argentina" in response["llm"]["replies"][0].lower()
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 0


@skip_if_no_openai_generator
@pytest.mark.vcr
def test_error_status_code_and_exception_events_with_invalid_api_key(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    llm = OpenAIGenerator(model="gpt-4o")
    pipe.add_component("llm", llm)
    with pytest.raises(PipelineRuntimeError):
        pipe.run(
            {
                "llm": {
                    "prompt": "Who won the World Cup in 2022? Answer in one word.",
                }
            }
        )
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.status.status_code is StatusCode.ERROR
        assert len(span.events) == 1
        event = span.events[0]
        assert event.name == "exception"
        event_attributes = _span_attributes(event)
        assert isinstance(exception_message := event_attributes["exception.message"], str)
        assert "401" in exception_message
        assert "api key" in exception_message.lower()


@skip_if_no_openai_generator
@pytest.mark.vcr
def test_pipeline_and_component_spans_contain_context_attributes(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    llm = OpenAIGenerator(model="gpt-4o")
    pipe.add_component("llm", llm)
    with using_attributes(
        session_id="session-id",
        user_id="user-id",
        metadata={"metadata-key": "metadata-value"},
        tags=["tag"],
        prompt_template="template with {var_name}",
        prompt_template_version="prompt-template-version",
        prompt_template_variables={"var_name": "var-value"},
    ):
        response = pipe.run(
            {
                "llm": {
                    "prompt": "Who won the World Cup in 2022? Answer in one word.",
                }
            }
        )
    assert "argentina" in response["llm"]["replies"][0].lower()
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        attributes = _span_attributes(span)
        assert attributes.get(SESSION_ID, "session-id")
        assert attributes.get(USER_ID, "user-id")
        assert attributes.get(METADATA, '{"metadata-key": "metadata-value"}')
        assert attributes.get(TAG_TAGS, ["tag"])
        assert attributes.get(LLM_PROMPT_TEMPLATE, "tempate with {var_name}")
        assert attributes.get(LLM_PROMPT_TEMPLATE_VERSION, "prompt-template-version")
        assert attributes.get(LLM_PROMPT_TEMPLATE_VARIABLES, '{"var_name": "var-value"}')


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.vcr
async def test_agent_run_component_spans(
    openai_api_key: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    use_async: bool,
) -> None:
    run_method = "run_async" if use_async else "run"

    def search_documents(query: str, user_context: str) -> Dict[str, Any]:
        """Search documents using query and user context."""
        return {"results": [f"Found results for '{query}' (user: {user_context})"]}

    search_tool = Tool(
        name="search",
        description="Search documents",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}, "user_context": {"type": "string"}},
            "required": ["query"],
        },
        function=search_documents,
        inputs_from_state={"user_name": "user_context"},
    )
    agent = Agent(
        chat_generator=OpenAIChatGenerator(),
        tools=[search_tool],
        state_schema={"user_name": {"type": str}, "search_results": {"type": list}},
    )
    if use_async:
        result = await agent.run_async(
            messages=[ChatMessage.from_user("Search for Python tutorials")], user_name="Alice"
        )
    else:
        result = agent.run(
            messages=[ChatMessage.from_user("Search for Python tutorials")], user_name="Alice"
        )
    last_message = result["last_message"]
    assert last_message.role.name == "ASSISTANT"
    assert last_message.text == (
        'I found some results for "Python tutorials." Would you like'
        " more specific information about them?"
    )
    spans = in_memory_span_exporter.get_finished_spans()
    # haystack-ai < 3.0.0 invokes tools through a `ToolInvoker` component (emitting its own span);
    # 3.0.0 refactored the Agent to call tools via internal helper functions (`_run_tool`), so no
    # `ToolInvoker` span is produced and the remaining spans shift down by one.
    if _HAS_DEDICATED_ASYNC_PIPELINE:
        assert len(spans) == 4
        second_llm_index, agent_index = 2, 3
    else:
        assert len(spans) == 3
        second_llm_index, agent_index = 1, 2
    openai_span = spans[0]
    assert openai_span.name == f"OpenAIChatGenerator.{run_method}"
    assert openai_span.status.is_ok
    attributes = _span_attributes(openai_span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == (
        "Search for Python tutorials"
    )
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    tool_prefix = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    assert attributes.pop(f"{tool_prefix}.{TOOL_CALL_FUNCTION_NAME}") == "search"
    assert isinstance(attributes.pop(f"{tool_prefix}.{TOOL_CALL_ID}"), str)
    assert isinstance(
        tool_call_arguments := attributes.pop(f"{tool_prefix}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"),
        str,
    )
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert json.loads(tool_call_arguments) == {"query": "Python tutorials"}
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 0
    assert not attributes
    if _HAS_DEDICATED_ASYNC_PIPELINE:
        tool_invoker_span = spans[1]
        assert tool_invoker_span.name == f"ToolInvoker.{run_method}"
        assert tool_invoker_span.status.is_ok
        attributes = _span_attributes(tool_invoker_span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "CHAIN"
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(attributes.pop(INPUT_VALUE), str)
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(attributes.pop(OUTPUT_VALUE), str)
        assert not attributes
    openai_span = spans[second_llm_index]
    assert openai_span.name == f"OpenAIChatGenerator.{run_method}"
    assert openai_span.status.is_ok
    attributes = _span_attributes(openai_span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_ROLE}") == "tool"
    input_tool_prefix = f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_TOOL_CALLS}.0"
    assert isinstance(tool_call_id := attributes.pop(f"{input_tool_prefix}.{TOOL_CALL_ID}"), str)
    assert attributes.pop(f"{input_tool_prefix}.{TOOL_CALL_FUNCTION_NAME}") == "search"
    assert isinstance(
        input_tool_arguments := attributes.pop(
            f"{input_tool_prefix}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ),
        str,
    )
    assert json.loads(input_tool_arguments) == {"query": "Python tutorials"}
    assert isinstance(attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_CONTENT}"), str)
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_TOOL_CALL_ID}") == tool_call_id
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == (
        "Search for Python tutorials"
    )
    assert isinstance(llm_model_name := attributes.pop(LLM_MODEL_NAME), str)
    assert "gpt-4o" in llm_model_name
    assert isinstance(llm_provider := attributes.pop(LLM_PROVIDER), str)
    assert OpenInferenceLLMProviderValues.OPENAI.value in llm_provider
    assert isinstance(llm_system := attributes.pop(LLM_SYSTEM), str)
    assert OpenInferenceLLMSystemValues.OPENAI.value in llm_system
    assert isinstance(attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"), str)
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert isinstance(total_tokens := attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
    assert prompt_tokens + completion_tokens == total_tokens
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 0
    assert not attributes
    agent_run_span = spans[agent_index]  # root span
    assert agent_run_span.name == f"Agent.{run_method}"
    assert agent_run_span.status.is_ok
    attributes = _span_attributes(agent_run_span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "CHAIN"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes


@pytest.mark.vcr
def test_individual_component_without_child_components(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    document_store = InMemoryDocumentStore()
    documents = [
        Document(content="There are over 7,000 languages spoken around the world today."),
        Document(
            content="Elephants have been observed to behave in a way that indicates "
            "a high level of self-awareness, such as recognizing themselves "
            "in mirrors."
        ),
        Document(
            content="In certain parts of the world, like the Maldives, Puerto Rico, "
            "and San Diego, you can witness the phenomenon of bioluminescent"
            " waves."
        ),
    ]
    document_store.write_documents(documents=documents)

    retriever = InMemoryBM25Retriever(document_store=document_store)
    results = retriever.run(query="How many languages are spoken around the world today?")
    assert results.get("documents") is not None
    # Haystack >= 3.0 drops documents whose BM25 score is exactly zero (no query term
    # overlap), so the number of retrieved documents depends on the haystack-ai version.
    assert 1 <= len(results["documents"]) <= len(documents)
    written_contents = {document.content for document in documents}
    for document in results["documents"]:
        assert isinstance(document, Document)
        assert document.id is not None
        assert document.content_type == "text"
        assert isinstance(document.content, str)
        assert document.content in written_contents
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    retriever_span = spans[0]
    assert retriever_span.name == "InMemoryBM25Retriever.run"
    assert retriever_span.status.is_ok
    attributes = _span_attributes(retriever_span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "RETRIEVER"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    for i, document in enumerate(results["documents"]):
        prefix = f"{RETRIEVAL_DOCUMENTS}.{i}"
        assert isinstance(content := attributes.pop(f"{prefix}.{DOCUMENT_CONTENT}"), str)
        assert content == document.content
        assert isinstance(doc_id := attributes.pop(f"{prefix}.{DOCUMENT_ID}"), str)
        assert doc_id == document.id
        assert isinstance(score := attributes.pop(f"{prefix}.{DOCUMENT_SCORE}"), float)
        assert score == document.score
        assert isinstance(attributes.pop(f"{prefix}.{DOCUMENT_METADATA}"), str)
    assert not attributes


@pytest.mark.vcr
async def test_individual_component_run_async_without_child_components(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    document_store = InMemoryDocumentStore()
    documents = [
        Document(content="There are over 7,000 languages spoken around the world today."),
        Document(
            content="Elephants have been observed to behave in a way that indicates "
            "a high level of self-awareness, such as recognizing themselves "
            "in mirrors."
        ),
        Document(
            content="In certain parts of the world, like the Maldives, Puerto Rico, "
            "and San Diego, you can witness the phenomenon of bioluminescent"
            " waves."
        ),
    ]
    document_store.write_documents(documents=documents)

    retriever = InMemoryBM25Retriever(document_store=document_store)
    results = await retriever.run_async(
        query="How many languages are spoken around the world today?"
    )
    assert results.get("documents") is not None
    # Haystack >= 3.0 drops documents whose BM25 score is exactly zero (no query term
    # overlap), so the number of retrieved documents depends on the haystack-ai version.
    assert 1 <= len(results["documents"]) <= len(documents)
    written_contents = {document.content for document in documents}
    for document in results["documents"]:
        assert isinstance(document, Document)
        assert document.id is not None
        assert document.content_type == "text"
        assert isinstance(document.content, str)
        assert document.content in written_contents
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    retriever_span = spans[0]
    assert retriever_span.name == "InMemoryBM25Retriever.run_async"
    assert retriever_span.status.is_ok
    attributes = _span_attributes(retriever_span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "RETRIEVER"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    for i, document in enumerate(results["documents"]):
        prefix = f"{RETRIEVAL_DOCUMENTS}.{i}"
        assert isinstance(content := attributes.pop(f"{prefix}.{DOCUMENT_CONTENT}"), str)
        assert content == document.content
        assert isinstance(doc_id := attributes.pop(f"{prefix}.{DOCUMENT_ID}"), str)
        assert doc_id == document.id
        assert isinstance(score := attributes.pop(f"{prefix}.{DOCUMENT_SCORE}"), float)
        assert score == document.score
        assert isinstance(attributes.pop(f"{prefix}.{DOCUMENT_METADATA}"), str)
    assert not attributes


def _is_vector(
    value: Any,
) -> TypeGuard[Sequence[Union[int, float]]]:
    """
    Checks for sequences of numbers.
    """

    is_sequence_of_numbers = isinstance(value, Sequence) and all(
        map(lambda x: isinstance(x, (int, float)), value)
    )
    return is_sequence_of_numbers


class TestInferLLMProviderFromClassName:
    def test_returns_none_when_instance_is_none(self) -> None:
        result = infer_llm_provider_from_class_name(None)
        assert result is None

    @pytest.mark.parametrize(
        "class_name, model_id, expected",
        [
            (
                "HuggingFaceAPIGenerator",
                "anthropic/claude-3-opus",
                OpenInferenceLLMProviderValues.ANTHROPIC,
            ),
            ("HuggingFaceAPIGenerator", "openai/gpt-4", OpenInferenceLLMProviderValues.OPENAI),
            ("HuggingFaceAPIGenerator", "azure/gpt-4", OpenInferenceLLMProviderValues.AZURE),
            ("HuggingFaceAPIGenerator", "cohere/command-r", OpenInferenceLLMProviderValues.COHERE),
            (
                "HuggingFaceAPIChatGenerator",
                "anthropic/claude-3",
                OpenInferenceLLMProviderValues.ANTHROPIC,
            ),
            (
                "HuggingFaceAPIChatGenerator",
                "openai/gpt-3.5",
                OpenInferenceLLMProviderValues.OPENAI,
            ),
        ],
    )
    def test_litellm_models_with_valid_provider_prefix(
        self, class_name: str, model_id: str, expected: OpenInferenceLLMProviderValues
    ) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name
        mock_instance.api_params = {"model": model_id}

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result == expected

    @pytest.mark.parametrize(
        "class_name, model_id",
        [
            ("HuggingFaceAPIGenerator", "invalid_provider/some-model"),
            ("HuggingFaceAPIGenerator", "gpt-4"),
            ("HuggingFaceAPIChatGenerator", "unknown/model"),
        ],
    )
    def test_litellm_models_with_invalid_model_id_returns_none(
        self, class_name: str, model_id: str
    ) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name
        mock_instance.api_params = {"model": model_id}

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None

    @pytest.mark.parametrize(
        "model_id",
        [None, 12345, [], {}],
    )
    def test_litellm_model_with_invalid_model_id_type(self, model_id: Any) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = "HuggingFaceAPIGenerator"
        mock_instance.api_params = {"model": model_id}

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None

    def test_litellm_model_with_missing_model_id_attribute(self) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = "HuggingFaceAPIGenerator"
        del mock_instance.api_params

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None

    @pytest.mark.parametrize(
        "class_name, expected",
        [
            ("OpenAIGenerator", OpenInferenceLLMProviderValues.OPENAI),
            ("DALLEImageGenerator", OpenInferenceLLMProviderValues.OPENAI),
            ("OpenAIChatGenerator", OpenInferenceLLMProviderValues.OPENAI),
            ("AzureOpenAIGenerator", OpenInferenceLLMProviderValues.AZURE),
            ("AzureOpenAIChatGenerator", OpenInferenceLLMProviderValues.AZURE),
        ],
    )
    def test_known_server_models_return_expected_provider(
        self, class_name: str, expected: OpenInferenceLLMProviderValues
    ) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result == expected

    @pytest.mark.parametrize(
        "class_name",
        ["InferenceClientModel", "UnknownModelClass", "CustomModel"],
    )
    def test_unknown_or_special_class_names_return_none(self, class_name: str) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None


CHAIN = OpenInferenceSpanKindValues.CHAIN.value
EMBEDDING = OpenInferenceSpanKindValues.EMBEDDING.value
LLM = OpenInferenceSpanKindValues.LLM.value
RERANKER = OpenInferenceSpanKindValues.RERANKER.value
RETRIEVER = OpenInferenceSpanKindValues.RETRIEVER.value

JSON = OpenInferenceMimeTypeValues.JSON.value
TEXT = OpenInferenceMimeTypeValues.TEXT.value

DOCUMENT_CONTENT = DocumentAttributes.DOCUMENT_CONTENT
DOCUMENT_ID = DocumentAttributes.DOCUMENT_ID
DOCUMENT_METADATA = DocumentAttributes.DOCUMENT_METADATA
DOCUMENT_SCORE = DocumentAttributes.DOCUMENT_SCORE
EMBEDDING_EMBEDDINGS = SpanAttributes.EMBEDDING_EMBEDDINGS
EMBEDDING_INVOCATION_PARAMETERS = SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS
EMBEDDING_MODEL_NAME = SpanAttributes.EMBEDDING_MODEL_NAME
EMBEDDING_TEXT = EmbeddingAttributes.EMBEDDING_TEXT
EMBEDDING_VECTOR = EmbeddingAttributes.EMBEDDING_VECTOR
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROMPTS = SpanAttributes.LLM_PROMPTS
LLM_PROMPT_TEMPLATE = SpanAttributes.LLM_PROMPT_TEMPLATE
LLM_PROMPT_TEMPLATE_VARIABLES = SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES
LLM_PROMPT_TEMPLATE_VERSION = SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING = (
    SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING
)
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE = (
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE
)
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID
METADATA = SpanAttributes.METADATA
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
RERANKER_INPUT_DOCUMENTS = RerankerAttributes.RERANKER_INPUT_DOCUMENTS
RERANKER_MODEL_NAME = RerankerAttributes.RERANKER_MODEL_NAME
RERANKER_OUTPUT_DOCUMENTS = RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS
RERANKER_QUERY = RerankerAttributes.RERANKER_QUERY
RERANKER_TOP_K = RerankerAttributes.RERANKER_TOP_K
RETRIEVAL_DOCUMENTS = SpanAttributes.RETRIEVAL_DOCUMENTS
SESSION_ID = SpanAttributes.SESSION_ID
TAG_TAGS = SpanAttributes.TAG_TAGS
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
LLM_PROMPT_TEMPLATE = SpanAttributes.LLM_PROMPT_TEMPLATE
LLM_PROMPT_TEMPLATE_VARIABLES = SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES
USER_ID = SpanAttributes.USER_ID


from typing import List  # noqa: E402

from haystack import component  # noqa: E402
from haystack.dataclasses import ToolCall  # noqa: E402


@component
class FakeChatGenerator:
    def __init__(self, generation_kwargs: Optional[Dict[str, Any]] = None) -> None:
        self.generation_kwargs = generation_kwargs

    @component.output_types(replies=List[ChatMessage])
    def run(
        self,
        messages: List[ChatMessage],
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # A reply that pairs text with a tool call, and one whose meta carries no
        # finish_reason (haystack's own streaming conversion leaves it None when no
        # chunk reports one).
        tool_reply = ChatMessage.from_assistant(
            text="Let me check that for you.",
            tool_calls=[
                ToolCall(tool_name="get_weather", arguments={"city": "Paris"}, id="call_1")
            ],
            meta={"model": "fake-model", "finish_reason": "tool_calls"},
        )
        plain_reply = ChatMessage.from_assistant(
            text="streamed answer",
            meta={"model": "fake-model"},
        )
        return {"replies": [tool_reply, plain_reply]}


@component
class FakeTextGenerator:
    @component.output_types(replies=List[str])
    def run(self, prompt: str) -> Dict[str, Any]:
        return {"replies": ["answer one", "answer two"]}


def test_output_messages_keep_content_without_finish_reason(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    pipe = Pipeline()
    pipe.add_component(
        "chat_llm",
        FakeChatGenerator(generation_kwargs={"temperature": 0.9, "top_p": 0.5, "max_tokens": 1}),
    )
    pipe.add_component("text_llm", FakeTextGenerator())
    pipe.run(
        {
            "chat_llm": {
                "messages": [ChatMessage.from_user("hi")],
                "generation_kwargs": {"temperature": 0.0, "max_tokens": 50},
            },
            "text_llm": {"prompt": "hi"},
        }
    )

    spans = {span.name: span for span in in_memory_span_exporter.get_finished_spans()}
    chat_attributes = dict(spans["FakeChatGenerator.run"].attributes or {})
    assert chat_attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert chat_attributes.pop(LLM_MODEL_NAME) == "fake-model"
    assert chat_attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(chat_attributes.pop(INPUT_VALUE), str)
    assert chat_attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(chat_attributes.pop(OUTPUT_VALUE), str)
    assert chat_attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hi"
    assert chat_attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert chat_attributes.pop(LLM_INVOCATION_PARAMETERS) == (
        '{"temperature": 0.0, "top_p": 0.5, "max_tokens": 50}'
    )
    assert (
        chat_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}")
        == "Let me check that for you."
    )
    assert (
        chat_attributes.pop(
            f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}"
        )
        == "get_weather"
    )
    assert isinstance(
        tool_call_arguments := chat_attributes.pop(
            f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ),
        str,
    )
    assert json.loads(tool_call_arguments) == {"city": "Paris"}
    assert (
        chat_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}")
        == "call_1"
    )
    assert chat_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert chat_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "streamed answer"
    assert chat_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"
    assert not chat_attributes

    text_attributes = dict(spans["FakeTextGenerator.run"].attributes or {})
    assert text_attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert text_attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(text_attributes.pop(INPUT_VALUE), str)
    assert text_attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(text_attributes.pop(OUTPUT_VALUE), str)
    assert text_attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hi"
    assert text_attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert text_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "answer one"
    assert text_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert text_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "answer two"
    assert text_attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"
    assert not text_attributes


@component
class FakeChatGeneratorWithoutDefaults:
    # No generation_kwargs attribute: only per-run kwargs reach the span.
    @component.output_types(replies=List[ChatMessage])
    def run(
        self,
        messages: List[ChatMessage],
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {"replies": [ChatMessage.from_assistant("ok", meta={"model": "fake-model"})]}


class City(BaseModel):
    name: str


class CityWithCallable(BaseModel):
    # pydantic cannot build a JSON schema for a Callable field.
    name: str
    formatter: Callable[[str], str]


@pytest.mark.parametrize(
    "generation_kwargs, expected",
    [
        pytest.param(
            {"temperature": 0.0, "response_format": City, "tools": [{"type": "function"}]},
            {"temperature": 0.0, "response_format": City.model_json_schema()},
            id="pydantic-response-format-and-tools",
        ),
        pytest.param(
            {"response_format": CityWithCallable},
            {"response_format": "CityWithCallable"},
            id="response-format-without-json-schema",
        ),
    ],
)
def test_llm_invocation_parameters_from_run_kwargs_only(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
    generation_kwargs: Dict[str, Any],
    expected: Dict[str, Any],
) -> None:
    pipe = Pipeline()
    pipe.add_component("chat_llm", FakeChatGeneratorWithoutDefaults())
    pipe.run(
        {
            "chat_llm": {
                "messages": [ChatMessage.from_user("hi")],
                "generation_kwargs": generation_kwargs,
            }
        }
    )

    spans = {span.name: span for span in in_memory_span_exporter.get_finished_spans()}
    attributes = dict(spans["FakeChatGeneratorWithoutDefaults.run"].attributes or {})
    assert isinstance(invocation_parameters := attributes.get(LLM_INVOCATION_PARAMETERS), str)
    assert json.loads(invocation_parameters) == expected


def test_input_messages_include_tool_calls_and_tool_results(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    tool_call = ToolCall(tool_name="get_weather", arguments={"city": "Paris"}, id="call_1")
    pipe = Pipeline()
    pipe.add_component("chat_llm", FakeChatGenerator())
    pipe.run(
        {
            "chat_llm": {
                "messages": [
                    ChatMessage.from_user("weather in Paris?"),
                    ChatMessage.from_assistant(tool_calls=[tool_call]),
                    ChatMessage.from_tool(tool_result="sunny, 22C", origin=tool_call),
                ]
            }
        }
    )

    span = next(
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "FakeChatGenerator.run"
    )
    attributes = dict(span.attributes or {})
    prefix = LLM_INPUT_MESSAGES
    assert attributes.pop(f"{prefix}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{prefix}.0.{MESSAGE_CONTENT}") == "weather in Paris?"
    # the assistant turn has no text, only the tool call it made
    assert attributes.pop(f"{prefix}.1.{MESSAGE_ROLE}") == "assistant"
    tool_call_prefix = f"{prefix}.1.{MESSAGE_TOOL_CALLS}.0"
    assert attributes.pop(f"{tool_call_prefix}.{TOOL_CALL_ID}") == "call_1"
    assert attributes.pop(f"{tool_call_prefix}.{TOOL_CALL_FUNCTION_NAME}") == "get_weather"
    assert isinstance(
        arguments := attributes.pop(f"{tool_call_prefix}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"),
        str,
    )
    assert json.loads(arguments) == {"city": "Paris"}
    # the tool turn carries its output in tool_call_results, linked back by id
    assert attributes.pop(f"{prefix}.2.{MESSAGE_ROLE}") == "tool"
    assert attributes.pop(f"{prefix}.2.{MESSAGE_CONTENT}") == "sunny, 22C"
    assert attributes.pop(f"{prefix}.2.{MESSAGE_TOOL_CALL_ID}") == "call_1"
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert attributes.pop(LLM_MODEL_NAME) == "fake-model"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert (
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "Let me check that for you."
    )
    out_prefix = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    assert attributes.pop(f"{out_prefix}.{TOOL_CALL_ID}") == "call_1"
    assert attributes.pop(f"{out_prefix}.{TOOL_CALL_FUNCTION_NAME}") == "get_weather"
    assert isinstance(attributes.pop(f"{out_prefix}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"), str)
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "streamed answer"
    assert not attributes


def test_input_messages_tool_result_with_content_parts_records_only_text(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_haystack_instrumentation: Any,
) -> None:
    from haystack.dataclasses import ImageContent, TextContent

    base64_image = "iVBORw0KGgo="
    tool_call = ToolCall(tool_name="screenshot", arguments={}, id="call_1")
    result = [
        TextContent(text="see image"),
        ImageContent(base64_image=base64_image, mime_type="image/png"),
        TextContent(text="and this"),
    ]
    pipe = Pipeline()
    pipe.add_component("chat_llm", FakeChatGenerator())
    pipe.run(
        {
            "chat_llm": {
                "messages": [
                    ChatMessage.from_user("take a screenshot"),
                    ChatMessage.from_assistant(tool_calls=[tool_call]),
                    ChatMessage.from_tool(tool_result=result, origin=tool_call),  # type: ignore[arg-type,unused-ignore]
                ]
            }
        }
    )

    span = next(
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "FakeChatGenerator.run"
    )
    attributes = dict(span.attributes or {})
    assert not any(
        isinstance(value, str) and base64_image in value
        for key, value in attributes.items()
        if key.startswith(f"{LLM_INPUT_MESSAGES}.2.")
    )
    prefix = LLM_INPUT_MESSAGES
    assert attributes.pop(f"{prefix}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{prefix}.0.{MESSAGE_CONTENT}") == "take a screenshot"
    assert attributes.pop(f"{prefix}.1.{MESSAGE_ROLE}") == "assistant"
    tool_call_prefix = f"{prefix}.1.{MESSAGE_TOOL_CALLS}.0"
    assert attributes.pop(f"{tool_call_prefix}.{TOOL_CALL_ID}") == "call_1"
    assert attributes.pop(f"{tool_call_prefix}.{TOOL_CALL_FUNCTION_NAME}") == "screenshot"
    assert isinstance(
        arguments := attributes.pop(f"{tool_call_prefix}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"),
        str,
    )
    assert json.loads(arguments) == {}
    # only the text parts of the result are recorded, never the image bytes
    assert attributes.pop(f"{prefix}.2.{MESSAGE_ROLE}") == "tool"
    assert attributes.pop(f"{prefix}.2.{MESSAGE_CONTENT}") == "see image\nand this"
    assert attributes.pop(f"{prefix}.2.{MESSAGE_TOOL_CALL_ID}") == "call_1"
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert attributes.pop(LLM_MODEL_NAME) == "fake-model"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert (
        attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "Let me check that for you."
    )
    out_prefix = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
    assert attributes.pop(f"{out_prefix}.{TOOL_CALL_ID}") == "call_1"
    assert attributes.pop(f"{out_prefix}.{TOOL_CALL_FUNCTION_NAME}") == "get_weather"
    assert isinstance(attributes.pop(f"{out_prefix}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"), str)
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "streamed answer"
    assert not attributes
