# type: ignore
# ruff: noqa: E501
"""Tests for request-side redaction gaps in the Google GenAI instrumentor.

Each test is named after, and commented with, the scanner finding id it reproduces
(see https://github.com/Arize-ai/openinference/issues/4754). Every test drives the real
google-genai client through the instrumentor; `mock_gemini_api` answers the HTTP calls
below the SDK, so no cassette is needed. A few tests call a pure helper directly.
"""

import base64
import json
import time
from collections import deque
from typing import Any, Callable, Iterator, Optional

import httpx2
import pytest
from google import genai
from google.genai import types
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import TraceConfig, using_trace_config
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
from openinference.instrumentation.google_genai._context import _camel_to_snake
from openinference.instrumentation.google_genai._image_utils import (
    redact_images_from_request_parameters,
)
from openinference.semconv.trace import SpanAttributes

INPUT_VALUE = SpanAttributes.INPUT_VALUE

_IMAGE_BYTES = b"\x89PNG-secret-image-bytes-" * 8
_IMAGE_B64 = base64.b64encode(_IMAGE_BYTES).decode()

_GENERATE_RESPONSE = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "reply"}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3},
}
_DECISION_RESPONSE = {
    "answers": {"is_cat": {"type": "noul", "noul": 0.9, "confidence": 0.9}},
    "usage": {"total_input_tokens": 5, "total_output_tokens": 0, "total_tokens": 5},
    "prompt_feedback": None,
}
_CACHE_RESPONSE = {
    "name": "cachedContents/abc123",
    "model": "models/gemini-2.5-flash",
    "usageMetadata": {"totalTokenCount": 5},
}
_INTERACTION_RESPONSE = {
    "id": "v1_abc",
    "status": "completed",
    "object": "interaction",
    "model": "gemini-2.5-flash",
    "usage": {"total_tokens": 3, "total_input_tokens": 2, "total_output_tokens": 1},
    "steps": [{"type": "model_output", "content": [{"type": "text", "text": "ok"}]}],
}
_QUESTIONS = {"is_cat": {"type": "noul", "instructions": "Is it a cat?"}}


@pytest.fixture
def instrument(tracer_provider: TracerProvider) -> Iterator[Callable[..., None]]:
    """Instruments with a caller-chosen TraceConfig (default config when omitted)."""
    instrumentor = GoogleGenAIInstrumentor()

    def _instrument(config: Optional[TraceConfig] = None) -> None:
        instrumentor.instrument(tracer_provider=tracer_provider, config=config)

    yield _instrument
    instrumentor.uninstrument()


@pytest.fixture
def client(mock_gemini_api: Any) -> genai.Client:
    mock_gemini_api.post(r":generateContent$", httpx2.Response(200, json=_GENERATE_RESPONSE))
    mock_gemini_api.post(r"/decisions", httpx2.Response(200, json=_DECISION_RESPONSE))
    mock_gemini_api.post(r"/cachedContents", httpx2.Response(200, json=_CACHE_RESPONSE))
    mock_gemini_api.post(r"/interactions", httpx2.Response(200, json=_INTERACTION_RESPONSE))
    return genai.Client(api_key="test-key", http_options={"api_version": "v1beta"})


def _only_span_attributes(exporter: InMemorySpanExporter) -> dict[str, Any]:
    (span,) = exporter.get_finished_spans()
    return dict(span.attributes or {})


def _generate_with_image_part(client: genai.Client, mime_type: str) -> None:
    client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text="describe"),
                    types.Part.from_bytes(data=_IMAGE_BYTES, mime_type=mime_type),
                ],
            )
        ],
    )


# ANT-2026-2BBL402S
# caches.create puts the whole bound `config`, including per-call http_options (auth headers),
# into input.value.
def test_caches_create_does_not_record_http_options_credentials(
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument()
    client.caches.create(
        model="gemini-2.5-flash",
        config=types.CreateCachedContentConfig(
            display_name="cache",
            contents=[types.Content(role="user", parts=[types.Part(text="cache me")])],
            ttl="300s",
            http_options=types.HttpOptions(
                headers={
                    "Authorization": "Bearer secret-bearer-token",
                    "x-goog-api-key": "secret-api-key",
                }
            ),
        ),
    )
    input_value = _only_span_attributes(in_memory_span_exporter)[INPUT_VALUE]
    assert "cache me" in input_value
    assert "secret-bearer-token" not in input_value
    assert "secret-api-key" not in input_value


# ANT-2026-2BBL402S (client_args carry proxy credentials; a real proxy cannot be used
# below the patched transport, so the attribute builder is called directly.)
def test_caches_create_request_attributes_do_not_record_client_args() -> None:
    from openinference.instrumentation.google_genai.cache_attributes import (
        get_attributes_from_request,
    )

    config = types.CreateCachedContentConfig(
        ttl="300s",
        http_options=types.HttpOptions(client_args={"proxy": "http://user:proxy-password@proxy"}),
    )
    attributes = dict(
        get_attributes_from_request({"model": "gemini-2.5-flash", "config": config}, TraceConfig())
    )
    assert "proxy-password" not in attributes[INPUT_VALUE]


# ANT-2026-NQ695UJ9
# Decisions wrappers use the config captured at instrument() time instead of the
# using_trace_config scope, so a scoped hide_input_images does not redact input.value.
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_decisions_scoped_hide_input_images_redacts_input_value(
    asynchronous: bool,
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument()
    image = {"type": "image", "mime_type": "image/png", "data": _IMAGE_B64}
    kwargs: Any = dict(
        model="gemini-decision-1",
        input=[{"type": "text", "text": "Is this a cat?"}, image],
        questions=_QUESTIONS,
    )

    with using_trace_config(hide_input_images=True):
        if asynchronous:
            await client.aio.decisions.create(**kwargs)
        else:
            client.decisions.create(**kwargs)

    input_value = _only_span_attributes(in_memory_span_exporter)[INPUT_VALUE]
    assert "Is this a cat?" in input_value
    assert _IMAGE_B64 not in input_value


# ANT-2026-1QJTV4LO
# MIME types are case-insensitive, but _is_image_container tests startswith("image/").
@pytest.mark.parametrize("mime_type", ["image/jpeg", "Image/JPEG", "IMAGE/PNG"])
def test_hide_input_images_matches_mime_type_case_insensitively(
    mime_type: str,
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument(TraceConfig(hide_input_images=True))
    _generate_with_image_part(client, mime_type)

    input_value = _only_span_attributes(in_memory_span_exporter)[INPUT_VALUE]
    assert "describe" in input_value
    assert _IMAGE_B64 not in input_value


# ANT-2026-1QJTV4LO (the base64_image_max_length check shares the same test)
def test_base64_image_max_length_matches_mime_type_case_insensitively(
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument(TraceConfig(base64_image_max_length=10))
    _generate_with_image_part(client, "Image/JPEG")

    input_value = _only_span_attributes(in_memory_span_exporter)[INPUT_VALUE]
    assert _IMAGE_B64 not in input_value


# ANT-2026-R2JDV7BQ
# A type:"image" block whose mime_type is not image/* is treated as an image by
# hide_input_images but skipped by base64_image_max_length.
@pytest.mark.parametrize("mime_type", ["image/png", "application/octet-stream", "", "IMAGE/PNG"])
def test_decisions_base64_image_max_length_applies_to_image_blocks_with_any_mime_type(
    mime_type: str,
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument(TraceConfig(base64_image_max_length=0))
    client.decisions.create(
        model="gemini-decision-1",
        input=[{"type": "image", "mime_type": mime_type, "data": _IMAGE_B64}],
        questions=_QUESTIONS,
    )

    input_value = _only_span_attributes(in_memory_span_exporter)[INPUT_VALUE]
    assert _IMAGE_B64 not in input_value


# ANT-2026-D7XJPQNV
# Decisions input given as a dict values view is stringified by _to_builtins, so the
# image inside it is never walked by the redaction.
def test_decisions_redacts_images_in_dict_values_view_input(
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument(TraceConfig(hide_input_images=True))
    photos = {"a": {"type": "image", "mime_type": "image/png", "data": _IMAGE_B64}}
    client.decisions.create(
        model="gemini-decision-1",
        input=photos.values(),
        questions=_QUESTIONS,
    )

    input_value = _only_span_attributes(in_memory_span_exporter)[INPUT_VALUE]
    assert _IMAGE_B64 not in input_value


# ANT-2026-D7XJPQNV (the shared walk used by interactions.create and caches.create)
@pytest.mark.parametrize(
    "as_container",
    [lambda items: deque(items), lambda items: {"k": items[0]}.values()],
    ids=["deque", "dict_values"],
)
def test_shared_redaction_walk_descends_into_deque_and_dict_values(
    as_container: Callable[[list[Any]], Any],
) -> None:
    image = {"type": "image", "mime_type": "image/png", "data": _IMAGE_B64}
    redacted = redact_images_from_request_parameters(
        {"input": as_container([image])},
        hide_input_images=True,
        base64_image_max_length=32_000,
    )
    assert _IMAGE_B64 not in json.dumps(redacted, default=str)


# ANT-2026-KYRUCD8R
# A FunctionResponse.response holding an image is dumped whole into
# llm.input_messages.*.message.content, which hide_input_images does not cover.
def test_hide_input_images_redacts_images_in_function_response_messages(
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument(TraceConfig(hide_input_images=True))
    client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[
            types.Content(role="user", parts=[types.Part.from_text(text="take a screenshot")]),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id="call-1", name="take_screenshot", args={}
                        )
                    )
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="call-1",
                            name="take_screenshot",
                            response={"output": {"mime_type": "image/png", "data": _IMAGE_B64}},
                        )
                    )
                ],
            ),
        ],
    )

    attributes = _only_span_attributes(in_memory_span_exporter)
    # input.value is already redacted; the structured messages must be too.
    assert _IMAGE_B64 not in attributes[INPUT_VALUE]
    leaks = {k: v for k, v in attributes.items() if _IMAGE_B64 in str(v)}
    assert not leaks, f"image leaked into: {sorted(leaks)}"


# ANT-2026-KYRUCD8R (interactions: function_result whose result is a list of image blocks)
def test_hide_input_images_redacts_images_in_interactions_function_result(
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument(TraceConfig(hide_input_images=True))
    client.interactions.create(
        model="gemini-2.5-flash",
        input=[
            {
                "type": "function_result",
                "call_id": "call-1",
                "name": "take_screenshot",
                "result": [{"type": "image", "mime_type": "image/png", "data": _IMAGE_B64}],
            }
        ],
    )

    attributes = _only_span_attributes(in_memory_span_exporter)
    assert _IMAGE_B64 not in attributes[INPUT_VALUE]
    leaks = {k: v for k, v in attributes.items() if _IMAGE_B64 in str(v)}
    assert not leaks, f"image leaked into: {sorted(leaks)}"


# ANT-2026-IXWI4BIR
# _CAMEL_TO_SNAKE_RE1 backtracks quadratically on a long run of capitals, and the request
# capture applies it to every dict key of the outgoing request, including keys inside a
# tool result. 30,000 capitals take ~7 s on the buggy regex versus well under 10 ms for a
# linear conversion, so the 0.25 s bound leaves a wide margin either way.
_ALL_CAPS_KEY = "A" * 30_000
_STALL_BOUND_SECONDS = 0.25


def test_generate_content_with_all_caps_tool_result_key_does_not_stall(
    client: genai.Client,
    instrument: Callable[..., None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    instrument()
    contents = [
        types.Content(role="user", parts=[types.Part.from_text(text="lookup")]),
        types.Content(
            role="model",
            parts=[
                types.Part(function_call=types.FunctionCall(id="call-1", name="lookup", args={}))
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="call-1", name="lookup", response={_ALL_CAPS_KEY: 1}
                    )
                )
            ],
        ),
    ]

    started = time.perf_counter()
    client.models.generate_content(model="gemini-2.0-flash", contents=contents)
    elapsed = time.perf_counter() - started

    assert len(in_memory_span_exporter.get_finished_spans()) == 1
    assert elapsed < _STALL_BOUND_SECONDS, f"request capture stalled for {elapsed:.1f}s"


# ANT-2026-IXWI4BIR (the conversion itself)
def test_camel_to_snake_is_linear_on_all_caps_key() -> None:
    started = time.perf_counter()
    result = _camel_to_snake(_ALL_CAPS_KEY)
    elapsed = time.perf_counter() - started

    assert result == _ALL_CAPS_KEY.lower()
    assert elapsed < _STALL_BOUND_SECONDS, f"_camel_to_snake took {elapsed:.1f}s"
