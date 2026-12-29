# type: ignore
# ruff: noqa: E501
import asyncio
import base64
import collections.abc
import gc
import json
import os
from typing import Any, Dict
from unittest.mock import patch

import pytest
from google import genai
from google.genai import types
from google.genai.types import (
    Content,
    EmbedContentConfig,
    FunctionCall,
    FunctionDeclaration,
    FunctionResponse,
    GenerateContentConfig,
    Part,
    Tool,
    ToolCodeExecution,
)
from httpx2 import Response
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from openinference.semconv.trace import (
    EmbeddingAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)


class Answer(BaseModel):
    answer: str


def _completion_token_count(usage_metadata: Any) -> int:
    # The instrumentation counts thinking tokens as completion tokens.
    return (usage_metadata.candidates_token_count or 0) + (usage_metadata.thoughts_token_count or 0)


def _signed_text_output_attributes(response: Any) -> Dict[str, Any]:
    # Gemini 3 models sign their text replies. The instrumentation records a signed text
    # part as indexed message contents so the signature is kept with the text.
    (part,) = response.candidates[0].content.parts
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}.0"
    return {
        f"{prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}": "text",
        f"{prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}": part.text,
        f"{prefix}.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}": base64.b64encode(
            part.thought_signature
        ).decode(),
    }


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_embed_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Create content for the request
    content = Content(
        parts=[
            Part.from_text(text="Why is the sky blue?"),
            Part.from_text(text="What is the capital of France?"),
        ],
    )

    # Create config
    config = EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")

    # Make the API call
    response = client.models.embed_content(
        model="gemini-embedding-001", contents=content, config=config
    )
    assert response is not None

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    # Verify expected attributes
    attributes = dict(span.attributes or {})
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "EMBEDDING"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "google"
    assert attributes.pop(SpanAttributes.EMBEDDING_MODEL_NAME) == "gemini-embedding-001"
    assert (
        attributes.pop(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"
        )
        == "Why is the sky blue?\n\nWhat is the capital of France?"
    )
    # Verify embedding vectors are present
    assert (
        f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
        in attributes
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) is not None
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS) == json.dumps(
        {"task_type": "RETRIEVAL_DOCUMENT"}
    )


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_embed_content_multiple_contents(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    """Test embedding multiple Content objects — each should get its own vector."""
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")
    client = genai.Client(api_key=api_key)

    # Pass a list of strings — each becomes a separate Content / embedding
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=["Why is the sky blue?", "What is the capital of France?"],
    )
    assert response is not None

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    attributes = dict(span.attributes or {})
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "EMBEDDING"
    assert attributes.pop(SpanAttributes.EMBEDDING_MODEL_NAME) == "gemini-embedding-001"
    # Two separate EMBEDDING_TEXT entries — one per content string
    assert (
        attributes.pop(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"
        )
        == "Why is the sky blue?"
    )
    assert (
        attributes.pop(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.1.{EmbeddingAttributes.EMBEDDING_TEXT}"
        )
        == "What is the capital of France?"
    )


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
@pytest.mark.asyncio
async def test_async_embed_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the async client
    client = genai.Client(api_key=api_key).aio

    # Create content for the request
    content = Content(
        parts=[
            Part.from_text(text="Why is the sky blue?"),
            Part.from_text(text="What is the capital of France?"),
        ],
    )

    # Create config
    config = EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")

    # Make the API call
    response = await client.models.embed_content(
        model="gemini-embedding-001", contents=content, config=config
    )
    assert response is not None

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    # Verify expected attributes
    attributes = dict(span.attributes or {})
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "EMBEDDING"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "google"
    assert attributes.pop(SpanAttributes.EMBEDDING_MODEL_NAME) == "gemini-embedding-001"
    assert (
        attributes.pop(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"
        )
        == "Why is the sky blue?\n\nWhat is the capital of France?"
    )
    # Verify embedding vectors are present
    assert (
        f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
        in attributes
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) is not None
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS) == json.dumps(
        {"task_type": "RETRIEVAL_DOCUMENT"}
    )


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_generate_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Create content for the request
    contents = [
        Content(
            role="user",
            parts=[
                Part.from_text(text="What's the weather like?"),
            ],
        ),
        Content(
            role="model",
            parts=[
                Part(
                    function_call=FunctionCall(
                        name="get_weather", args={"location": "San Francisco"}, id="call_abc123"
                    ),
                    # Gemini 3 models reject replayed function calls without a thought
                    # signature; this placeholder is the documented way to skip the check
                    # for calls the model did not produce.
                    thought_signature=b"skip_thought_signature_validator",
                ),
            ],
        ),
        Content(
            role="user",
            parts=[
                Part(
                    function_response=FunctionResponse(
                        name="get_weather",
                        response={
                            "location": "San Francisco",
                            "temperature": 65,
                            "unit": "fahrenheit",
                            "condition": "foggy",
                            "humidity": "85%",
                        },
                        id="call_abc123",
                    )
                ),
            ],
        ),
    ]

    # Create config
    config = GenerateContentConfig(
        system_instruction="You are a helpful assistant that can answer questions and help with tasks."
    )

    # Make the API call
    response = client.models.generate_content(
        model="gemini-3.6-flash", contents=contents, config=config
    )

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "You are a helpful assistant that can answer questions and help with tasks.",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": "What's the weather like?",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_weather",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}": json.dumps(
            {"location": "San Francisco"}
        ),
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_ID}": "call_abc123",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.3.{MessageAttributes.MESSAGE_TOOL_CALL_ID}": "call_abc123",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.3.{MessageAttributes.MESSAGE_ROLE}": "tool",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.3.{MessageAttributes.MESSAGE_NAME}": "get_weather",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.3.{MessageAttributes.MESSAGE_CONTENT}": json.dumps(
            {
                "location": "San Francisco",
                "temperature": 65,
                "unit": "fahrenheit",
                "condition": "foggy",
                "humidity": "85%",
            }
        ),
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        **_signed_text_output_attributes(response),
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Check if token counts are available in the response
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response.usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda r: {
        **r,
        "headers": {
            k: v
            for k, v in r["headers"].items()
            if k.lower() in ("content-encoding", "content-type")
        },
    },
)
@pytest.mark.parametrize("streaming", [False, True])
def test_generate_content_describe_image(
    streaming: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    config = GenerateContentConfig(
        system_instruction=(
            "You are a helpful assistant that can answer questions and help with tasks."
        )
    )
    image_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAIAQMAAAD+wSzIAAAABlBMVEX///+/v7+jQ3Y5AAAADklEQVQI12P4AIX8EAgALgAD/aNpbtEAAAAASUVORK5CYII="
    )
    image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/png")
    content = Content(
        role="user",
        parts=[
            Part.from_text(text="Describe Image."),
            image_part,
        ],
    )
    if streaming:
        response = client.models.generate_content_stream(
            model="gemini-3.6-flash",
            contents=content,
            config=config,
        )
        for res in response:
            ...
    else:
        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=content,
            config=config,
        )
        assert response.text

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "You are a helpful assistant that can answer questions and help with tasks.",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}": "Describe Image.",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}": "text",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}": "image",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )
    key = f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}.1.{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
    assert attributes.get(key), "Image Url should be present in span attributes"


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_generate_content_with_config_as_dict(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Create content for the request
    content = Content(
        role="user",
        parts=[Part.from_text(text="Repeat: this is a test")],
    )

    # Create config
    config = {
        "temperature": 0.5,
        "top_p": 0.95,
        "top_k": 40,
        "candidate_count": 1,
        "thinking_config": {"thinking_budget": 100},
    }

    # # Make the API call
    response = client.models.generate_content(
        model="gemini-3.6-flash", contents=content, config=config
    )

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "Repeat: this is a test",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        **_signed_text_output_attributes(response),
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
        SpanAttributes.LLM_INVOCATION_PARAMETERS: json.dumps(
            {
                "temperature": 0.5,
                "top_p": 0.95,
                "top_k": 40.0,
                "candidate_count": 1,
                "thinking_config": {"thinking_budget": 100},
            }
        ),
    }

    # Check if token counts are available in the response
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        completion_token_count = 0
        if candidates := response.usage_metadata.candidates_token_count:
            completion_token_count += candidates
        if thoughts := response.usage_metadata.thoughts_token_count:
            completion_token_count += thoughts

        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: completion_token_count,
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
@pytest.mark.asyncio
async def test_async_generate_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the async client
    client = genai.Client(api_key=api_key).aio

    # Create content for the request
    content = Content(
        role="user",
        parts=[Part.from_text(text="What's the weather like?")],
    )

    # Create config
    config = GenerateContentConfig(
        system_instruction="You are a helpful assistant that can answer questions and help with tasks."
    )

    # Make the API call
    response = await client.models.generate_content(
        model="gemini-3.6-flash", contents=content, config=config
    )

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "You are a helpful assistant that can answer questions and help with tasks.",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": "What's the weather like?",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        **_signed_text_output_attributes(response),
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Check if token counts are available in the response
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response.usage_metadata
                ),
            }
        )
    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_multi_turn_conversation(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Create a chat session
    chat = client.chats.create(model="gemini-2.5-flash-lite")

    # Send first message
    response1 = chat.send_message("What is the capital of France?")

    # Send second message
    response2 = chat.send_message("Why is the sky blue?")

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 2  # We should have two spans, one for each message

    # Check first span
    span1 = spans[0]
    attributes1 = dict(span1.attributes or {})

    expected_attributes1: Dict[str, Any] = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "What is the capital of France?",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-2.5-flash-lite",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": response1.text,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Check if token counts are available in the response
    if hasattr(response1, "usage_metadata") and response1.usage_metadata is not None:
        expected_attributes1.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response1.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response1.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response1.usage_metadata
                ),
            }
        )

    # Verify attributes for first span
    for key, expected_value in expected_attributes1.items():
        assert attributes1.get(key) == expected_value, (
            f"Attribute {key} does not match expected value for first span"
        )

    # Check second span
    span2 = spans[1]
    attributes2 = dict(span2.attributes or {})

    expected_attributes2: Dict[str, Any] = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "What is the capital of France?",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": response1.text,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_CONTENT}": "Why is the sky blue?",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-2.5-flash-lite",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": response2.text,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }
    # Check if token counts are available in the response
    if hasattr(response2, "usage_metadata") and response2.usage_metadata is not None:
        expected_attributes2.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response2.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response2.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response2.usage_metadata
                ),
            }
        )

    # Verify attributes for second span in multi-turn conversation
    for key, expected_value in expected_attributes2.items():
        assert attributes2.get(key) == expected_value, (
            f"Attribute {key} does not match expected value for second span. Expected: {expected_value}, Actual: {attributes2.get(key)} key: {key}"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_streaming_text_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Initialize the client
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "REDACTED"))

    # Make the streaming API call
    stream = client.models.generate_content_stream(
        model="gemini-2.5-flash-lite",
        contents=Content(
            role="user",
            parts=[Part.from_text(text="Tell me a short story about a cat.")],
        ),
    )

    # Collect all chunks from the stream
    full_response = ""
    chunks = []
    for chunk in stream:
        chunks.append(chunk)
        full_response += chunk.text or ""

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "Tell me a short story about a cat.",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-2.5-flash-lite",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": full_response,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Check if token counts are available in the response. Complete usage metadata should be taken from the very last
    # chunk
    if chunks and hasattr(chunks[-1], "usage_metadata") and chunks[-1].usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: chunks[-1].usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: chunks[-1].usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    chunks[-1].usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
@pytest.mark.asyncio
async def test_async_streaming_text_content(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # Initialize the async client
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "REDACTED")).aio

    # Make the streaming API call
    stream = await client.models.generate_content_stream(
        model="gemini-2.5-flash-lite",
        contents=Content(
            role="user",
            parts=[Part.from_text(text="Tell me a short story about a cat within 20 words.")],
        ),
    )

    # Collect all chunks from the stream
    full_response = ""
    chunks = []
    async for chunk in stream:
        chunks.append(chunk)
        full_response += chunk.text or ""

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "Tell me a short story about a cat within 20 words.",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-2.5-flash-lite",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": full_response,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Check if token counts are available in the response. Complete usage metadata should be taken from the very last
    # chunk
    if chunks and hasattr(chunks[-1], "usage_metadata") and chunks[-1].usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: chunks[-1].usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: chunks[-1].usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    chunks[-1].usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_generate_content_with_tool(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # REDACT API Key, Cassette has stored response, delete cassette and replace API Key to edit test
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Define a tool/function for weather information
    weather_tool = Tool(
        function_declarations=[
            FunctionDeclaration(
                name="get_weather",
                description="Get current weather information for a given location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state/country for weather information",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit",
                        },
                    },
                    "required": ["location"],
                },
            ),
        ]
    )

    # Create content for the request
    user_message = "What's the weather like in San Francisco?"
    content = Content(
        role="user",
        parts=[Part.from_text(text=user_message)],
    )

    # Create config with tools
    system_instruction = "You are a helpful assistant that can answer questions and help with tasks. Use the available tools when appropriate."
    config = GenerateContentConfig(system_instruction=system_instruction, tools=[weather_tool])

    # Make the API call
    response = client.models.generate_content(
        model="gemini-3.6-flash", contents=content, config=config
    )

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": system_instruction,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": user_message,
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": response.text
        or None,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Verify flattened tool schema format
    tool_schema_key = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    assert tool_schema_key in attributes, "Tool schema not found in attributes"
    tool_schema_json = attributes.get(tool_schema_key)
    assert isinstance(tool_schema_json, str), "Tool schema should be a JSON string"
    tool_schema = json.loads(tool_schema_json)

    # Verify tool matches flattened format
    expected_tool_schema = {
        "name": "get_weather",
        "description": "Get current weather information for a given location",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "location": {
                    "type": "STRING",
                    "description": "The city and state/country for weather information",
                },
                "unit": {
                    "type": "STRING",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["location"],
        },
    }

    assert tool_schema == expected_tool_schema, (
        f"Tool schema doesn't match expected flattened format.\n"
        f"Expected: {expected_tool_schema}\n"
        f"Got: {tool_schema}"
    )

    # Check if the model decided to call the tool
    tool_call_name_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
    tool_call_args_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"

    if tool_call_name_key in attributes:
        # Model decided to call the tool, verify the tool call details
        assert attributes.get(tool_call_name_key) == "get_weather", (
            "Expected tool call to be 'get_weather'"
        )

        tool_call_args = attributes.get(tool_call_args_key)
        assert isinstance(tool_call_args, str), "Tool call arguments should be a JSON string"

        # Parse and validate tool call arguments
        args = json.loads(tool_call_args)
        assert "location" in args, "Tool call should include 'location' parameter"
        # The location should be something reasonable for San Francisco
        assert "san francisco" in args["location"].lower() or "sf" in args["location"].lower(), (
            "Tool call location should reference San Francisco"
        )

    # Check if token counts are available in the response
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response.usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value\n"
            f"Expected: {expected_value}\n"
            f"Got: {attributes.get(key)}"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_generate_content_with_raw_json_tool(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # REDACT API Key, Cassette has stored response, delete cassette and replace API Key to edit test
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Define a tool/function using raw JSON instead of Pydantic objects
    weather_tool_dict = {
        "function_declarations": [
            {
                "name": "get_weather",
                "description": "Get current weather information for a given location",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "location": {
                            "type": "STRING",
                            "description": "The city and state/country for weather information",
                        },
                        "unit": {
                            "type": "STRING",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit",
                        },
                    },
                    "required": ["location"],
                },
            }
        ]
    }

    # Create content for the request
    user_message = "What's the weather like in San Francisco?"
    content = Content(
        role="user",
        parts=[Part.from_text(text=user_message)],
    )

    # Create config with raw JSON tools
    system_instruction = "You are a helpful assistant that can answer questions and help with tasks. Use the available tools when appropriate."
    config = GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[weather_tool_dict],  # Using raw dict instead of Tool object
    )

    # Make the API call
    response = client.models.generate_content(
        model="gemini-3.6-flash", contents=content, config=config
    )

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": system_instruction,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": user_message,
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": response.text
        or None,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Verify tool schema is recorded
    tool_schema_key = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    assert tool_schema_key in attributes, "Tool schema not found in attributes"
    tool_schema_json = attributes.get(tool_schema_key)
    assert isinstance(tool_schema_json, str), "Tool schema should be a JSON string"

    # Parse and validate the tool schema matches what we provided
    tool_schema = json.loads(tool_schema_json)
    # For raw JSON tools, the expected schema should be flattened
    expected_tool_schema = {
        "name": "get_weather",
        "description": "Get current weather information for a given location",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "location": {
                    "type": "STRING",
                    "description": "The city and state/country for weather information",
                },
                "unit": {
                    "type": "STRING",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["location"],
        },
    }
    assert tool_schema == expected_tool_schema, (
        f"Tool schema does not match expected schema. Expected: {expected_tool_schema}, Got: {tool_schema}"
    )

    # Check if the model decided to call the tool
    tool_call_name_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
    tool_call_args_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"

    if tool_call_name_key in attributes:
        # Model decided to call the tool, verify the tool call details
        assert attributes.get(tool_call_name_key) == "get_weather", (
            "Expected tool call to be 'get_weather'"
        )

        tool_call_args = attributes.get(tool_call_args_key)
        assert isinstance(tool_call_args, str), "Tool call arguments should be a JSON string"

        # Parse and validate tool call arguments
        args = json.loads(tool_call_args)
        assert "location" in args, "Tool call should include 'location' parameter"
        # The location should be something reasonable for San Francisco
        assert "san francisco" in args["location"].lower() or "sf" in args["location"].lower(), (
            "Tool call location should reference San Francisco"
        )

    # Check if token counts are available in the response
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response.usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_streaming_content_with_tool(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # REDACT API Key, Cassette has stored response, delete cassette and replace API Key to edit test
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Define a tool/function for weather information
    weather_tool = Tool(
        function_declarations=[
            FunctionDeclaration(
                name="get_weather",
                description="Get current weather information for a given location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state/country for weather information",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit",
                        },
                    },
                    "required": ["location"],
                },
            )
        ]
    )

    # Create content for the request
    user_message = "What's the weather like in San Francisco?"
    content = Content(
        role="user",
        parts=[Part.from_text(text=user_message)],
    )

    # Create config with tools
    system_instruction = "You are a helpful assistant that can answer questions and help with tasks. Use the available tools when appropriate."
    config = GenerateContentConfig(system_instruction=system_instruction, tools=[weather_tool])

    # Make the streaming API call
    stream = client.models.generate_content_stream(
        model="gemini-3.6-flash", contents=content, config=config
    )

    # Collect all chunks from the stream
    full_response = ""
    chunks = []
    for chunk in stream:
        chunks.append(chunk)
        full_response += chunk.text or ""

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": system_instruction,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": user_message,
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Only add message content if there was actual text (not just tool calls)
    if full_response:
        expected_attributes[
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        ] = full_response

    # Verify tool schema is recorded (same as non-streaming)
    tool_schema_key = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    assert tool_schema_key in attributes, "Tool schema not found in attributes"
    tool_schema_json = attributes.get(tool_schema_key)
    assert isinstance(tool_schema_json, str), "Tool schema should be a JSON string"

    # Parse and validate the tool schema matches what we provided
    tool_schema = json.loads(tool_schema_json)

    # Verify tool matches flattened format
    expected_tool_schema = {
        "name": "get_weather",
        "description": "Get current weather information for a given location",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "location": {
                    "type": "STRING",
                    "description": "The city and state/country for weather information",
                },
                "unit": {
                    "type": "STRING",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["location"],
        },
    }
    assert tool_schema == expected_tool_schema, (
        f"Tool schema does not match expected schema. Expected: {expected_tool_schema}, Got: {tool_schema}"
    )

    # Check if the model decided to call the tool in streaming response
    tool_call_name_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
    tool_call_args_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"

    # For this test, we expect a tool call since we're testing tool calling functionality
    assert tool_call_name_key in attributes, (
        f"Expected a tool call in the streaming response, but none found. Available keys: {list(attributes.keys())}"
    )

    # Model decided to call the tool, verify the tool call details
    assert attributes.get(tool_call_name_key) == "get_weather", (
        "Expected tool call to be 'get_weather'"
    )

    tool_call_args = attributes.get(tool_call_args_key)
    assert isinstance(tool_call_args, str), "Tool call arguments should be a JSON string"

    # Parse and validate tool call arguments
    args = json.loads(tool_call_args)
    assert "location" in args, "Tool call should include 'location' parameter"
    # The location should be something reasonable for San Francisco
    assert "san francisco" in args["location"].lower() or "sf" in args["location"].lower(), (
        "Tool call location should reference San Francisco"
    )

    # Check if token counts are available in the response from the last chunk
    if chunks and hasattr(chunks[-1], "usage_metadata") and chunks[-1].usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: chunks[-1].usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: chunks[-1].usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    chunks[-1].usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
@pytest.mark.parametrize("streaming", [False, True])
def test_response_with_multiple_tool_calls(
    streaming: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Define a tool/function for weather information
    weather_tool = Tool(
        function_declarations=[
            FunctionDeclaration(
                name="get_weather",
                description="Get current weather information for a given location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state/country for weather information",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit",
                        },
                    },
                    "required": ["location"],
                },
            )
        ]
    )

    # Create content for the request
    user_message = "What is the weather like in Boston & new Delhi?"
    content = Content(
        role="user",
        parts=[Part.from_text(text=user_message)],
    )

    # Create config with tools
    system_instruction = "You are a helpful assistant that can answer questions and help with tasks. Use the available tools when appropriate."
    config = GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[weather_tool],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    # Make the streaming API call
    if streaming:
        response = client.models.generate_content_stream(
            model="gemini-3.6-flash", contents=content, config=config
        )
        for rec in response:
            ...
        # Collect all chunks from the stream
        full_response = ""
    else:
        response = client.models.generate_content(
            model="gemini-3.6-flash", contents=content, config=config
        )
        # Collect all chunks from the stream
        full_response = response.text or ""

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": system_instruction,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": user_message,
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Only add message content if there was actual text (not just tool calls)
    if full_response:
        expected_attributes[
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        ] = full_response

    # Verify tool schema is recorded (same as non-streaming)
    tool_schema_key = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    assert tool_schema_key in attributes, "Tool schema not found in attributes"
    tool_schema_json = attributes.get(tool_schema_key)
    assert isinstance(tool_schema_json, str), "Tool schema should be a JSON string"

    # Parse and validate the tool schema matches what we provided
    tool_schema = json.loads(tool_schema_json)

    # Verify tool matches flattened format
    expected_tool_schema = {
        "name": "get_weather",
        "description": "Get current weather information for a given location",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "location": {
                    "type": "STRING",
                    "description": "The city and state/country for weather information",
                },
                "unit": {
                    "type": "STRING",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["location"],
        },
    }
    assert tool_schema == expected_tool_schema, (
        f"Tool schema does not match expected schema. Expected: {expected_tool_schema}, Got: {tool_schema}"
    )

    expected_locations = ["boston", "new delhi"]
    for i in range(2):
        # Check if the model decided to call the tool in streaming response
        tool_call_name_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.{i}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
        tool_call_args_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.{i}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"

        # For this test, we expect a tool call since we're testing tool calling functionality
        assert tool_call_name_key in attributes, (
            f"Expected a tool call in the streaming response, but none found. Available keys: {list(attributes.keys())}"
        )

        # Model decided to call the tool, verify the tool call details
        assert attributes.get(tool_call_name_key) == "get_weather", (
            "Expected tool call to be 'get_weather'"
        )

        tool_call_args = attributes.get(tool_call_args_key)
        assert isinstance(tool_call_args, str), "Tool call arguments should be a JSON string"

        # Parse and validate tool call arguments
        args = json.loads(tool_call_args)
        assert "location" in args, "Tool call should include 'location' parameter"
        # The location should be something reasonable for San Francisco
        assert expected_locations[i] in args["location"].lower(), (
            "Tool call location should reference San Francisco"
        )

    # Check if token counts are available in the response from the last chunk
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response.usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_streaming_reasoning_with_multiple_tool_calls(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    """Streaming on a thinking-capable model that returns reasoning AND two tool calls.

    Exercises the _PartsAccumulator phase handling end to end: thought parts must be
    captured as a single reasoning content block, while the two get_weather tool calls
    must remain separate tool_calls.0 and tool_calls.1 (not merged or dropped).
    Mirrors examples/multiple_tools_response.py.
    """
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "REDACTED"))

    weather_tool = Tool(
        function_declarations=[
            FunctionDeclaration(
                name="get_weather",
                description="Get current weather information for a given location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state/country for weather information",
                        },
                    },
                    "required": ["location"],
                },
            )
        ]
    )

    user_message = "What is the weather like in Boston & new Delhi?"
    content = Content(role="user", parts=[Part.from_text(text=user_message)])
    config = GenerateContentConfig(
        tools=[weather_tool],
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_level=types.ThinkingLevel.LOW,
        ),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    stream = client.models.generate_content_stream(
        model="gemini-3.6-flash", contents=content, config=config
    )
    for _ in stream:
        ...

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    # The two tool calls must be kept separate (the core _PartsAccumulator guarantee).
    expected_locations = ["boston", "new delhi"]
    for i, expected_location in enumerate(expected_locations):
        name_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.{i}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
        args_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.{i}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        assert attributes.get(name_key) == "get_weather", (
            f"Expected tool_calls.{i} to be get_weather. Keys: {list(attributes.keys())}"
        )
        args = json.loads(attributes[args_key])
        assert expected_location in args["location"].lower(), (
            f"Tool call {i} location should reference {expected_location}, got {args}"
        )

    # A third tool call must NOT exist (verifies no over-splitting).
    third_call_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.2.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
    assert third_call_key not in attributes, "Unexpected third tool call (parts over-split)"

    # When the model goes straight to tool calls, reasoning is not surfaced as a
    # visible text block; it manifests as reasoning tokens plus a thought_signature
    # carried on the function_call part (-> tool_call.reasoning_signature).
    assert attributes.get(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING, 0) > 0
    reasoning_sig_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_REASONING_SIGNATURE}"
    assert reasoning_sig_key in attributes, (
        f"Expected reasoning_signature on the first tool call. Keys: {list(attributes.keys())}"
    )
    assert attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_streaming_reasoning(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "REDACTED"))
    stream = client.models.generate_content_stream(
        model="gemini-3.6-flash",
        contents="Tell bed storey for 5 years old boy.",
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(
                include_thoughts=True,
                thinking_budget=512,
                # thinking_level=ThinkingLevel.LOW,
            ),
        ),
    )

    for chunk in stream:
        ...
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    base = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    contents = f"{base}.{MessageAttributes.MESSAGE_CONTENTS}"

    # Gemini streams thought chunks and answer chunks both as parts[0]; the
    # accumulator must split them into a reasoning block then a text block.
    assert (
        attributes.get(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}")
        == "reasoning"
    ), f"contents.0 should be reasoning. Keys: {list(attributes.keys())}"
    assert attributes.get(f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}")

    assert (
        attributes.get(f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}") == "text"
    ), "contents.1 should be the answer text block"
    assert attributes.get(f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}")

    # thought_signature rides the answer (text) part for this model.
    assert attributes.get(f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}")

    # Reasoning and answer must not bleed into a third block.
    assert f"{contents}.2.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}" not in attributes

    # Reasoning text must not leak into the answer block.
    reasoning_text = attributes[f"{contents}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
    answer_text = attributes[f"{contents}.1.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
    assert reasoning_text != answer_text
    assert reasoning_text not in answer_text

    assert attributes.get(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING, 0) > 0
    assert attributes.get(f"{base}.{MessageAttributes.MESSAGE_ROLE}") == "model"
    assert attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_chat_session_with_tool(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    # REDACT API Key, Cassette has stored response, delete cassette and replace API Key to edit test
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Define a tool/function for weather information
    weather_tool = Tool(
        function_declarations=[
            FunctionDeclaration(
                name="get_weather",
                description="Get current weather information for a given location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state/country for weather information",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit",
                        },
                    },
                    "required": ["location"],
                },
            )
        ]
    )

    # Create config with tools for the chat session
    user_message = "What's the weather like in San Francisco?"
    system_instruction = "You are a helpful assistant that can answer questions and help with tasks. Use the available tools when appropriate."

    config = GenerateContentConfig(system_instruction=system_instruction, tools=[weather_tool])

    # Create a chat session with tools
    chat = client.chats.create(model="gemini-3.6-flash", config=config)

    # Send message without tools config (tools are already configured for the chat session)
    response = chat.send_message(user_message)

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Define expected attributes (following Anthropic pattern)
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": system_instruction,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": user_message,
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Only add message content if there was actual text (tool calls might not have text content)
    if response.text:
        expected_attributes[
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        ] = response.text

    # Verify tool schema is recorded
    tool_schema_key = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    assert tool_schema_key in attributes, "Tool schema not found in attributes"
    tool_schema_json = attributes.get(tool_schema_key)
    assert isinstance(tool_schema_json, str), "Tool schema should be a JSON string"

    # Parse and validate the tool schema matches what we provided
    tool_schema = json.loads(tool_schema_json)

    # Verify tool matches flattened format
    expected_tool_schema = {
        "name": "get_weather",
        "description": "Get current weather information for a given location",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "location": {
                    "type": "STRING",
                    "description": "The city and state/country for weather information",
                },
                "unit": {
                    "type": "STRING",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["location"],
        },
    }
    assert tool_schema == expected_tool_schema, (
        f"Tool schema does not match expected schema. Expected: {expected_tool_schema}, Got: {tool_schema}"
    )

    # Check if the model decided to call the tool
    tool_call_name_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
    tool_call_args_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"

    # For chat session tool calling, we expect a tool call since we're testing tool calling functionality
    assert tool_call_name_key in attributes, (
        f"Expected a tool call in the chat session response, but none found. Available keys: {list(attributes.keys())}"
    )

    # Model decided to call the tool, verify the tool call details
    assert attributes.get(tool_call_name_key) == "get_weather", (
        "Expected tool call to be 'get_weather'"
    )

    tool_call_args = attributes.get(tool_call_args_key)
    assert isinstance(tool_call_args, str), "Tool call arguments should be a JSON string"

    # Parse and validate tool call arguments
    args = json.loads(tool_call_args)
    assert "location" in args, "Tool call should include 'location' parameter"
    # The location should be something reasonable for San Francisco
    assert "san francisco" in args["location"].lower() or "sf" in args["location"].lower(), (
        "Tool call location should reference San Francisco"
    )

    # Check if token counts are available in the response
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: _completion_token_count(
                    response.usage_metadata
                ),
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


# This test may be overkill, just want to make sure the logic in the accumulator works as expected. Tried to mock out
# Chunks for client to return, but ultimately could not get that approach to work
def test_streaming_tool_call_aggregation(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    """Test that streaming tool calls are properly aggregated across multiple chunks."""
    # Direct test of the streaming accumulator logic
    from openinference.instrumentation.google_genai._stream import (
        _ResponseAccumulator,
        _ResponseExtractor,
    )
    from openinference.semconv.trace import MessageAttributes, SpanAttributes, ToolCallAttributes

    # Create a response accumulator (this is what processes streaming chunks)
    accumulator = _ResponseAccumulator()

    # Create mock chunks that simulate a tool call arriving in parts
    class MockChunk:
        def __init__(self, data):
            self.data = data

        def model_dump(self, exclude_unset=True, warnings=False):
            return self.data

    # Chunk 1: Function name only
    chunk1 = MockChunk(
        {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"function_call": {"name": "get_weather"}}],
                    },
                }
            ],
            "model_version": "gemini-2.5-flash-lite",
        }
    )

    # Chunk 2: Function arguments only
    chunk2 = MockChunk(
        {
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "args": {"location": "San Francisco", "unit": "fahrenheit"}
                                }
                            }
                        ],
                    },
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 50,
                "candidates_token_count": 10,
                "total_token_count": 60,
            },
        }
    )

    # Process chunks through the accumulator (this tests our aggregation logic)
    accumulator.process_chunk(chunk1)
    accumulator.process_chunk(chunk2)

    extractor = _ResponseExtractor(accumulator)
    attributes = dict(extractor.get_attributes())

    # Verify the aggregated tool call - this is the key test!
    tool_call_name_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
    tool_call_args_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"

    # This tests that both name (from chunk1) and args (from chunk2) are present
    assert attributes.get(tool_call_name_key) == "get_weather", (
        f"Function name not found. Available keys: {list(attributes.keys())}"
    )

    tool_call_args = attributes.get(tool_call_args_key)
    assert tool_call_args is not None, (
        f"Function arguments not found. Available keys: {list(attributes.keys())}"
    )

    # Parse and verify the merged arguments
    args = json.loads(tool_call_args)
    assert args["location"] == "San Francisco", (
        "Location argument missing from aggregated tool call"
    )
    assert args["unit"] == "fahrenheit", "Unit argument missing from aggregated tool call"
    assert (
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.1.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
        not in attributes
    )
    assert (
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.1.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        not in attributes
    )

    # Verify token counts from final chunk
    assert attributes.get(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 60
    assert attributes.get(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 50
    assert attributes.get(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 10


def test_streaming_multimodal_content_aggregation() -> None:
    """Test that streamed text and image parts preserve their original positions."""
    from openinference.instrumentation.google_genai._stream import (
        _ResponseAccumulator,
        _ResponseExtractor,
    )

    class MockChunk:
        def __init__(self, data):
            self.data = data

        def model_dump(self, exclude_unset=True, warnings=False):
            return self.data

    accumulator = _ResponseAccumulator()
    accumulator.process_chunk(
        MockChunk(
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "caption"},
                                {"inline_data": {"mime_type": "image/png", "data": b"img1"}},
                                {"inline_data": {"mime_type": "image/png", "data": b"img2"}},
                            ],
                        },
                    }
                ],
                "model_version": "gemini-2.5-flash-image",
            }
        )
    )

    attributes = dict(_ResponseExtractor(accumulator).get_attributes())
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"

    assert attributes.get(f"{prefix}.{MessageAttributes.MESSAGE_ROLE}") == "model"
    assert f"{prefix}.{MessageAttributes.MESSAGE_CONTENT}" not in attributes
    assert (
        attributes.get(
            f"{prefix}.{MessageAttributes.MESSAGE_CONTENTS}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
        )
        == "caption"
    )
    assert (
        attributes.get(
            f"{prefix}.{MessageAttributes.MESSAGE_CONTENTS}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"
        )
        == "text"
    )
    for index, encoded in ((1, "aW1nMQ=="), (2, "aW1nMg==")):
        image_url_key = (
            f"{prefix}.{MessageAttributes.MESSAGE_CONTENTS}.{index}."
            f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
        )
        type_key = (
            f"{prefix}.{MessageAttributes.MESSAGE_CONTENTS}.{index}."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"
        )
        assert attributes.get(image_url_key) == f"data:image/png;base64,{encoded}"
        assert attributes.get(type_key) == "image"


def test_response_attributes_extract_image_from_file_data() -> None:
    from openinference.instrumentation.google_genai._response_attributes_extractor import (
        _ResponseAttributesExtractor,
    )

    file_uri = "https://example.com/cat.jpg"
    response = types.GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"file_data": {"mime_type": "image/jpeg", "file_uri": file_uri}}],
                    }
                }
            ],
            "model_version": "gemini-test",
        }
    )

    attributes = dict(_ResponseAttributesExtractor().get_attributes(response, {}))
    image_url_key = (
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
        f"{MessageAttributes.MESSAGE_CONTENTS}.0."
        f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
    )
    type_key = (
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
        f"{MessageAttributes.MESSAGE_CONTENTS}.0."
        f"{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"
    )
    assert attributes.get(image_url_key) == file_uri
    assert attributes.get(type_key) == "image"


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_generate_content_with_automatic_tool_calling(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    """Test automatic tool calling where Google GenAI executes the function and returns complete response."""
    # Get API key from environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")

    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Define an executable function for automatic tool calling
    def get_weather(location: str, unit: str = "fahrenheit") -> Dict[str, Any]:
        """
        This function will be automatically executed by Google GenAI.
        It must return a JSON-serializable value.
        """
        # Mock weather data for testing
        mock_weather = {
            "san francisco": {"temperature": 65, "condition": "foggy", "humidity": "85%"},
            "new york": {"temperature": 72, "condition": "sunny", "humidity": "60%"},
            "london": {"temperature": 55, "condition": "rainy", "humidity": "90%"},
        }

        location_lower = location.lower()
        weather = mock_weather.get(
            location_lower, {"temperature": 70, "condition": "unknown", "humidity": "50%"}
        )

        if unit == "celsius":
            weather["temperature"] = round((weather["temperature"] - 32) * 5 / 9, 1)

        return {
            "location": location,
            "temperature": weather["temperature"],
            "unit": unit,
            "condition": weather["condition"],
            "humidity": weather["humidity"],
        }

    # Create content for the request
    user_message = "What's the weather like in San Francisco?"
    content = Content(
        role="user",
        parts=[Part.from_text(text=user_message)],
    )

    # Create config with executable function (automatic tool calling)
    # According to Google GenAI docs, pass the function directly in tools, not wrapped in Tool objects
    system_instruction = "You are a helpful assistant that can answer questions and help with tasks. Use the available tools when appropriate."
    config = GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[get_weather],  # Pass actual function directly for automatic calling!
    )

    # Make the API call
    response = client.models.generate_content(
        model="gemini-3.6-flash", contents=content, config=config
    )

    # For automatic tool calling, we expect a complete text response
    # The model should have automatically called the function and incorporated the results
    assert response is not None, "Response should not be None"
    assert response.text is not None, "Response should have text content for automatic tool calling"
    assert len(response.text.strip()) > 0, "Response text should not be empty"

    # Validate that the response contains weather information
    response_lower = response.text.lower()
    weather_keywords = ["weather", "temperature", "degrees", "san francisco", "condition"]
    assert any(keyword in response_lower for keyword in weather_keywords), (
        f"Response should contain weather-related information. Got: '{response.text}'"
    )

    # Get the spans
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1, f"Expected 1 span, got {len(spans)}"
    span = spans[0]
    attributes = dict(span.attributes or {})

    # The SDK builds this history from the recorded function-call turn
    afc_history = response.automatic_function_calling_history
    assert afc_history is not None
    function_call_part = afc_history[1].parts[0]
    assert function_call_part.function_call is not None
    final_text_part = response.candidates[0].content.parts[0]

    # Define expected attributes
    output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
    output_content = f"{output_message}.{MessageAttributes.MESSAGE_CONTENTS}.0"
    tool_call_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.1"
    tool_call = f"{tool_call_message}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_PROVIDER}": "google",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": system_instruction,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": user_message,
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.LLM_MODEL_NAME: "gemini-3.6-flash",
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        f"{output_message}.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{output_content}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}": "text",
        f"{output_content}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}": response.text,
        f"{output_content}.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}": base64.b64encode(
            final_text_part.thought_signature
        ).decode(),
        # The automatic function call is published as its own output message
        f"{tool_call_message}.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_weather",
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}": json.dumps(
            {"location": "San Francisco"}
        ),
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_ID}": function_call_part.function_call.id,
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_REASONING_SIGNATURE}": base64.b64encode(
            function_call_part.thought_signature
        ).decode(),
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
    }

    # Tool calls must never be emitted without an output message prefix
    assert not any(key.startswith(f"{MessageAttributes.MESSAGE_TOOL_CALLS}.") for key in attributes)

    # For automatic tool calling, the tool schema should still be recorded
    # but it will be auto-generated from the function signature
    tool_schema_key = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    assert tool_schema_key in attributes, "Tool schema not found in attributes"
    tool_schema_json = attributes.pop(tool_schema_key)
    assert isinstance(tool_schema_json, str), "Tool schema should be a JSON string"

    # Parse and validate the tool schema was auto-generated correctly
    tool_schema = json.loads(tool_schema_json)

    # For automatic function calling, the tool should be in flattened format
    assert "name" in tool_schema, "Tool schema should have name"
    assert tool_schema["name"] == "get_weather", "Function name should match"
    assert "parameters" in tool_schema, "Function should have parameters"

    # Verify key parameters are present
    params = tool_schema["parameters"]
    assert "properties" in params, "Parameters should have properties"
    assert "location" in params["properties"], "Should have location parameter"

    # Check if token counts are available in the response
    if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
        completion_token_count = 0
        if candidates := response.usage_metadata.candidates_token_count:
            completion_token_count += candidates
        if thoughts := response.usage_metadata.thoughts_token_count:
            completion_token_count += thoughts

        expected_attributes.update(
            {
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: response.usage_metadata.total_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage_metadata.prompt_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: completion_token_count,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: response.usage_metadata.thoughts_token_count,
            }
        )

    # Verify attributes
    for key, expected_value in expected_attributes.items():
        assert attributes.pop(key, None) == expected_value, (
            f"Attribute {key} does not match expected value"
        )

    assert isinstance(attributes.pop(SpanAttributes.INPUT_VALUE), str)
    assert isinstance(attributes.pop(SpanAttributes.OUTPUT_VALUE), str)
    assert not attributes, f"Unexpected attributes found: {attributes}"


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_validate_token_counts(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "REDACTED"))
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents="What is the sum of the first 50 prime numbers? "
        "Generate and run code for the calculation, and make sure you get all 50.",
        config=GenerateContentConfig(tools=[Tool(code_execution=ToolCodeExecution)]),
    )
    assert response is not None
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1, f"Expected 1 span, got {len(spans)}"
    span = spans[0]
    attributes = dict(span.attributes or {})

    usage_metadata = response.usage_metadata
    assert usage_metadata is not None, "Expected usage metadata to be present"
    prompt_token_count = 0
    if usage_metadata.prompt_token_count:
        prompt_token_count += usage_metadata.prompt_token_count
    if usage_metadata.tool_use_prompt_token_count:
        prompt_token_count += usage_metadata.tool_use_prompt_token_count
    completion_token_count = 0
    if usage_metadata.candidates_token_count:
        completion_token_count += usage_metadata.candidates_token_count
    if usage_metadata.thoughts_token_count:
        completion_token_count += usage_metadata.thoughts_token_count
    expected_attributes = {}
    if usage_metadata.total_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] = usage_metadata.total_token_count
    if prompt_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] = prompt_token_count
    if completion_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] = completion_token_count
    if usage_metadata.thoughts_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] = (
            usage_metadata.thoughts_token_count
        )
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value: got {attributes.get(key)}"
        )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
@pytest.mark.parametrize("streaming", [False, True])
def test_generate_content_with_file_uri_image(
    streaming: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    """Test that file_data (URI-based images) are captured as span attributes.

    Uses Part.from_uri which sends fileData in the request body instead of
    inlineData bytes, allowing the model to fetch the image from the given URI.
    Delete the cassette and set GEMINI_API_KEY to re-record.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "REDACTED")
    client = genai.Client(api_key=api_key)

    file_uri = "https://fastly.picsum.photos/id/237/200/300.jpg?hmac=TmmQSbShHz9CdQm0NkEjx1Dyh_Y984R9LpNrpvH2D_U"
    content = Content(
        role="user",
        parts=[
            Part.from_text(text="Describe this image in one sentence."),
            Part.from_uri(file_uri=file_uri, mime_type="image/jpeg"),
        ],
    )
    model_name = "gemini-3.6-flash"
    config = GenerateContentConfig(
        system_instruction="You are a helpful assistant that can describe images."
    )

    if streaming:
        response = client.models.generate_content_stream(
            model=model_name,
            contents=content,
            config=config,
        )
        for _ in response:
            ...
    else:
        response = client.models.generate_content(
            model=model_name,
            contents=content,
            config=config,
        )
        assert response.text

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attributes = dict(span.attributes or {})

    # Verify core span attributes
    expected_attributes: Dict[str, Any] = {
        SpanAttributes.LLM_PROVIDER: "google",
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
        SpanAttributes.LLM_MODEL_NAME: model_name,
        SpanAttributes.LLM_FINISH_REASON: "STOP",
        SpanAttributes.INPUT_MIME_TYPE: "application/json",
        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "system",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "You are a helpful assistant that can describe images.",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}": "text",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}": "Describe this image in one sentence.",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}": "image",
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
    }

    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute '{key}' does not match. Expected: {expected_value!r}, Got: {attributes.get(key)!r}"
        )

    # Verify the image URL is the file URI passed in
    image_url_key = (
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1."
        f"{MessageAttributes.MESSAGE_CONTENTS}.1."
        f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
    )
    assert attributes.get(image_url_key) == file_uri, (
        f"Expected image URL to be the file URI '{file_uri}', got: {attributes.get(image_url_key)!r}"
    )


@pytest.mark.vcr(
    decode_compressed_response=True,
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: {**_, "headers": {}},
)
def test_validate_token_counts_stream(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
) -> None:
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "REDACTED"))
    response = client.models.generate_content_stream(
        model="gemini-3.6-flash",
        contents="What is the sum of the first 50 prime numbers? "
        "Generate and run code for the calculation, and make sure you get all 50.",
        config=GenerateContentConfig(tools=[Tool(code_execution=ToolCodeExecution)]),
    )
    chunks = []
    for chunk in response:
        chunks.append(chunk)
    assert response is not None
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1, f"Expected 1 span, got {len(spans)}"
    span = spans[0]
    attributes = dict(span.attributes or {})

    assert chunks and hasattr(chunks[-1], "usage_metadata"), "Expected usage metadata"
    usage_metadata = chunks[-1].usage_metadata
    assert usage_metadata is not None, "Expected usage metadata to be present"
    prompt_token_count = 0
    if usage_metadata.prompt_token_count:
        prompt_token_count += usage_metadata.prompt_token_count
    if usage_metadata.tool_use_prompt_token_count:
        prompt_token_count += usage_metadata.tool_use_prompt_token_count
    completion_token_count = 0
    if usage_metadata.candidates_token_count:
        completion_token_count += usage_metadata.candidates_token_count
    if usage_metadata.thoughts_token_count:
        completion_token_count += usage_metadata.thoughts_token_count
    expected_attributes = {}
    if usage_metadata.total_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] = usage_metadata.total_token_count
    if prompt_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] = prompt_token_count
    if completion_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] = completion_token_count
    if usage_metadata.thoughts_token_count:
        expected_attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] = (
            usage_metadata.thoughts_token_count
        )
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value: got {attributes.get(key)}"
        )


@pytest.mark.parametrize(
    "finish_reason",
    ["STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "OTHER"],
)
def test_finish_reason_values(
    finish_reason: str,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    api_key = "fake-key"
    client = genai.Client(api_key=api_key)

    mock_response = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "hi there"}],
                    "role": "model",
                },
                "finishReason": finish_reason,
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 3,
            "totalTokenCount": 8,
        },
        "modelVersion": "gemini-2.5-flash-lite",
    }

    mock_gemini_api.post(
        r"/v1/models/gemini-2\.5-flash-lite:generateContent.*", Response(200, json=mock_response)
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=Content(role="user", parts=[Part.from_text(text="hello")]),
    )
    assert response is not None

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert attributes.get(SpanAttributes.LLM_FINISH_REASON) == finish_reason


def _stream_with_candidates(
    mock_gemini_api: Any, candidate_chunks: list[list[Dict[str, Any]]], is_async: bool
) -> None:
    """Stream one response through the real SDK, sync or async."""
    chunks = [
        {"candidates": candidates, "modelVersion": "gemini-2.5-flash-lite"}
        for candidates in candidate_chunks
    ]
    chunks[-1]["usageMetadata"] = {
        "promptTokenCount": 2,
        "candidatesTokenCount": 4,
        "totalTokenCount": 6,
    }
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    mock_gemini_api.post(
        r"/v1/models/gemini-2\.5-flash-lite:streamGenerateContent.*",
        Response(200, text=body, headers={"content-type": "text/event-stream"}),
    )
    client = genai.Client(api_key="fake-key")
    config = types.GenerateContentConfig(candidate_count=len(candidate_chunks[0]))

    async def consume_async() -> None:
        stream = await client.aio.models.generate_content_stream(
            model="gemini-2.5-flash-lite", contents="hi", config=config
        )
        async for _ in stream:
            pass

    if is_async:
        asyncio.run(consume_async())
    else:
        for _ in client.models.generate_content_stream(
            model="gemini-2.5-flash-lite", contents="hi", config=config
        ):
            pass


def _pop_stream_span_attributes(
    in_memory_span_exporter: InMemorySpanExporter, outputs: list[str]
) -> Dict[str, Any]:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE))["contents"] == [
        {"parts": [{"text": "hi"}], "role": "user"}
    ]
    input_message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{input_message}.{MessageAttributes.MESSAGE_CONTENT}") == "hi"
    assert attributes.pop(f"{input_message}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert json.loads(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)) == {
        "candidate_count": len(outputs)
    }
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gemini-2.5-flash-lite"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "google"
    for index, text in enumerate(outputs):
        output_message = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}"
        assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_CONTENT}") == text
        assert attributes.pop(f"{output_message}.{MessageAttributes.MESSAGE_ROLE}") == "model"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 4
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 2
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 6
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    output_value = json.loads(attributes.pop(SpanAttributes.OUTPUT_VALUE))
    assert [c["content"]["parts"][0]["text"] for c in output_value["candidates"]] == outputs
    return attributes


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("finish_reason", ["STOP", "MAX_TOKENS", "SAFETY"])
def test_stream_finish_reason_is_a_plain_string(
    finish_reason: str,
    is_async: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    _stream_with_candidates(
        mock_gemini_api,
        [
            [{"content": {"role": "model", "parts": [{"text": "Hello"}]}, "index": 0}],
            [
                {
                    "content": {"role": "model", "parts": [{"text": " there"}]},
                    "finishReason": finish_reason,
                    "index": 0,
                }
            ],
        ],
        is_async,
    )
    attributes = _pop_stream_span_attributes(in_memory_span_exporter, ["Hello there"])
    recorded = attributes.pop(SpanAttributes.LLM_FINISH_REASON)
    # Same as generate_content: the plain string, not a google.genai FinishReason member,
    # whose str() is "FinishReason.STOP".
    assert type(recorded) is str
    assert recorded == finish_reason
    assert attributes == {}


@pytest.mark.parametrize("is_async", [False, True])
def test_stream_finish_reason_comes_from_the_first_candidate(
    is_async: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    _stream_with_candidates(
        mock_gemini_api,
        [
            [
                {"content": {"role": "model", "parts": [{"text": "Hello"}]}, "index": 0},
                {"content": {"role": "model", "parts": [{"text": "Other"}]}, "index": 1},
            ],
            [
                {
                    "content": {"role": "model", "parts": [{"text": " there"}]},
                    "finishReason": "STOP",
                    "index": 0,
                },
                {
                    "content": {"role": "model", "parts": [{"text": " reply"}]},
                    "finishReason": "MAX_TOKENS",
                    "index": 1,
                },
            ],
        ],
        is_async,
    )
    attributes = _pop_stream_span_attributes(
        in_memory_span_exporter, ["Hello there", "Other reply"]
    )
    # generate_content records the first candidate's finish_reason; the stream must too.
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "STOP"
    assert attributes == {}


def test_generate_content_with_parallel_function_responses(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    # The reply to parallel function calls arrives as one content with several
    # function_response parts (the shape AFC writes into chat history). Each
    # part must become its own tool message so every id survives.
    client = genai.Client(api_key="fake-key")

    contents = [
        Content(
            role="model",
            parts=[
                Part(
                    function_call=FunctionCall(name="get_weather", args={"city": "SF"}, id="fc-1")
                ),
                Part(function_call=FunctionCall(name="get_time", args={"city": "NYC"}, id="fc-2")),
            ],
        ),
        Content(
            role="user",
            parts=[
                Part(
                    function_response=FunctionResponse(
                        name="get_weather", response={"result": "72F sunny"}, id="fc-1"
                    )
                ),
                Part(
                    function_response=FunctionResponse(
                        name="get_time", response={"result": "12:00 EDT"}, id="fc-2"
                    )
                ),
            ],
        ),
    ]

    mock_response = {
        "candidates": [
            {
                "content": {"parts": [{"text": "72F and noon."}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 10,
            "totalTokenCount": 60,
        },
        "modelVersion": "gemini-2.5-flash",
    }

    mock_gemini_api.post(
        r"/v1/models/gemini-2\.5-flash:generateContent.*", Response(200, json=mock_response)
    )
    response = client.models.generate_content(model="gemini-2.5-flash", contents=contents)
    assert response is not None

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "model",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_weather",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0.{ToolCallAttributes.TOOL_CALL_ID}": "fc-1",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.1.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_time",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.1.{ToolCallAttributes.TOOL_CALL_ID}": "fc-2",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "tool",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_NAME}": "get_weather",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": json.dumps(
            {"result": "72F sunny"}
        ),
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_TOOL_CALL_ID}": "fc-1",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_ROLE}": "tool",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_NAME}": "get_time",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_CONTENT}": json.dumps(
            {"result": "12:00 EDT"}
        ),
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.2.{MessageAttributes.MESSAGE_TOOL_CALL_ID}": "fc-2",
    }
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )
    # No merged user-role message carrying tool results.
    roles = {
        key: value
        for key, value in attributes.items()
        if key.startswith(f"{SpanAttributes.LLM_INPUT_MESSAGES}.")
        and key.endswith(MessageAttributes.MESSAGE_ROLE)
    }
    assert "user" not in roles.values()


def test_generate_content_with_mixed_text_and_function_response(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    # A content mixing text and a function_response keeps its own message for
    # the text, and the response becomes a separate tool message after it.
    client = genai.Client(api_key="fake-key")

    contents = [
        Content(
            role="user",
            parts=[
                Part.from_text(text="Here are the results:"),
                Part(
                    function_response=FunctionResponse(
                        name="get_weather", response={"result": "72F sunny"}, id="fc-1"
                    )
                ),
            ],
        ),
    ]

    mock_response = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Thanks!"}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 5,
            "totalTokenCount": 25,
        },
        "modelVersion": "gemini-2.5-flash",
    }

    mock_gemini_api.post(
        r"/v1/models/gemini-2\.5-flash:generateContent.*", Response(200, json=mock_response)
    )
    response = client.models.generate_content(model="gemini-2.5-flash", contents=contents)
    assert response is not None

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    expected_attributes: Dict[str, Any] = {
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}": "Here are the results:",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}": "tool",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_NAME}": "get_weather",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}": json.dumps(
            {"result": "72F sunny"}
        ),
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_TOOL_CALL_ID}": "fc-1",
    }
    for key, expected_value in expected_attributes.items():
        assert attributes.get(key) == expected_value, (
            f"Attribute {key} does not match expected value"
        )


@pytest.mark.parametrize("use_stream", [False, True])
def test_response_function_calls_keep_their_ids(
    use_stream: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    calls = [
        {"id": "call-paris", "name": "get_weather", "args": {"city": "Paris"}},
        {"id": "call-rome", "name": "get_weather", "args": {"city": "Rome"}},
    ]
    if use_stream:
        chunks = [
            {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": call}]}}]}
            for call in calls
        ]
        chunks[-1]["candidates"][0]["finishReason"] = "STOP"
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        mock_gemini_api.post(
            r"/v1/models/gemini-2\.5-flash:streamGenerateContent.*",
            Response(200, text=body, headers={"content-type": "text/event-stream"}),
        )
    else:
        mock_response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"functionCall": call} for call in calls],
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        mock_gemini_api.post(
            r"/v1/models/gemini-2\.5-flash:generateContent.*", Response(200, json=mock_response)
        )

    client = genai.Client(api_key="fake-key")
    contents = "What's the weather in Paris and in Rome?"
    if use_stream:
        for _ in client.models.generate_content_stream(model="gemini-2.5-flash", contents=contents):
            pass
    else:
        client.models.generate_content(model="gemini-2.5-flash", contents=contents)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    tool_calls = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}"
    for index, call in enumerate(calls):
        prefix = f"{tool_calls}.{index}"
        assert attributes.get(f"{prefix}.{ToolCallAttributes.TOOL_CALL_ID}") == call["id"]
        assert (
            attributes.get(f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}") == call["name"]
        )
        assert attributes.get(
            f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
        ) == json.dumps(call["args"])


def test_cancelled_generate_content_ends_span(
    setup_google_genai_instrumentation: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = genai.Client(api_key="test")
    with patch("httpx2.Client.send", side_effect=KeyboardInterrupt), pytest.raises(
        KeyboardInterrupt
    ):
        client.models.generate_content(model="gemini-2.5-flash-lite", contents="hello")

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == trace_api.StatusCode.ERROR


def _mock_stream_generate_content(mock_gemini_api: Any) -> None:
    chunks = [
        {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}
        for text in ("one ", "two ", "three")
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    mock_gemini_api.post(
        r"/v1/models/gemini-2\.5-flash-lite:streamGenerateContent.*",
        Response(200, text=body, headers={"content-type": "text/event-stream"}),
    )


def _assert_stream_span_ended_with_partial_output(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    attributes = dict(span.attributes or {})
    assert (
        attributes.get(
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        )
        == "one "
    )


@pytest.mark.parametrize("abandon", ["break", "close", "drop"])
def test_stream_left_early_ends_span(
    abandon: str,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key")
    _mock_stream_generate_content(mock_gemini_api)
    stream = client.models.generate_content_stream(model="gemini-2.5-flash-lite", contents="hi")
    if abandon == "break":
        for _ in stream:
            break
    else:
        iterator = iter(stream)
        next(iterator)
        if abandon == "close":
            iterator.close()
        else:
            del iterator
            gc.collect()

    _assert_stream_span_ended_with_partial_output(in_memory_span_exporter)


@pytest.mark.parametrize("abandon", ["break", "aclose"])
async def test_async_stream_left_early_ends_span(
    abandon: str,
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key").aio
    _mock_stream_generate_content(mock_gemini_api)
    stream = await client.models.generate_content_stream(
        model="gemini-2.5-flash-lite", contents="hi"
    )
    if abandon == "break":
        async for _ in stream:
            break
        gc.collect()
        for _ in range(3):
            await asyncio.sleep(0)
    else:
        iterator = stream.__aiter__()
        await iterator.__anext__()
        await iterator.aclose()

    _assert_stream_span_ended_with_partial_output(in_memory_span_exporter)


def test_stream_read_with_next_is_traced(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key")
    _mock_stream_generate_content(mock_gemini_api)
    stream = client.models.generate_content_stream(model="gemini-2.5-flash-lite", contents="hi")
    first = next(stream)  # peek, then hand the rest to a loop
    texts = [first.text] + [chunk.text for chunk in stream]
    assert texts == ["one ", "two ", "three"]

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK
    attributes = dict(span.attributes or {})
    assert (
        attributes.get(
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        )
        == "one two three"
    )


def test_stream_closed_after_next_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key")
    _mock_stream_generate_content(mock_gemini_api)
    stream = client.models.generate_content_stream(model="gemini-2.5-flash-lite", contents="hi")
    next(stream)
    stream.close()

    _assert_stream_span_ended_with_partial_output(in_memory_span_exporter)


async def test_async_stream_read_with_anext_is_traced(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key").aio
    _mock_stream_generate_content(mock_gemini_api)
    stream = await client.models.generate_content_stream(
        model="gemini-2.5-flash-lite", contents="hi"
    )
    first = await stream.__anext__()
    texts = [first.text] + [chunk.text async for chunk in stream]
    assert texts == ["one ", "two ", "three"]

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK
    attributes = dict(span.attributes or {})
    assert (
        attributes.get(
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        )
        == "one two three"
    )


async def test_async_stream_closed_after_anext_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key").aio
    _mock_stream_generate_content(mock_gemini_api)
    stream = await client.models.generate_content_stream(
        model="gemini-2.5-flash-lite", contents="hi"
    )
    await stream.__anext__()
    await stream.aclose()

    _assert_stream_span_ended_with_partial_output(in_memory_span_exporter)


def test_stream_closed_before_reading_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key")
    _mock_stream_generate_content(mock_gemini_api)
    stream = client.models.generate_content_stream(model="gemini-2.5-flash-lite", contents="hi")
    stream.close()

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET


async def test_async_stream_closed_before_reading_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key").aio
    _mock_stream_generate_content(mock_gemini_api)
    stream = await client.models.generate_content_stream(
        model="gemini-2.5-flash-lite", contents="hi"
    )
    await stream.aclose()

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET


async def test_streams_keep_their_own_kind(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    _mock_stream_generate_content(mock_gemini_api)
    sync_stream = genai.Client(api_key="fake-key").models.generate_content_stream(
        model="gemini-2.5-flash-lite", contents="hi"
    )
    async_stream = await genai.Client(api_key="fake-key").aio.models.generate_content_stream(
        model="gemini-2.5-flash-lite", contents="hi"
    )

    assert isinstance(sync_stream, collections.abc.Iterator)
    assert not isinstance(sync_stream, collections.abc.AsyncIterator)
    assert not hasattr(sync_stream, "aclose")
    assert isinstance(async_stream, collections.abc.AsyncIterator)
    assert not isinstance(async_stream, collections.abc.Iterator)
    assert not hasattr(async_stream, "close")
    sync_stream.close()
    await async_stream.aclose()


async def test_async_stream_cancelled_ends_span_with_error(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    client = genai.Client(api_key="fake-key").aio
    _mock_stream_generate_content(mock_gemini_api)
    stream = await client.models.generate_content_stream(
        model="gemini-2.5-flash-lite", contents="hi"
    )
    iterator = stream.__aiter__()
    await iterator.__anext__()
    with pytest.raises(asyncio.CancelledError):
        await iterator.athrow(asyncio.CancelledError())

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert [event.name for event in span.events] == ["exception"]
