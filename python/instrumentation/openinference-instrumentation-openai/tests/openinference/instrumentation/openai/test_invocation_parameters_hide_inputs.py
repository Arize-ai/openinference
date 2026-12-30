"""`hide_inputs` must keep user content out of every attribute, incl. `llm.invocation_parameters`.

The request is serialized into `llm.invocation_parameters` for the endpoints that the instrumentor
doesn't model (and for Images) as it is, and the modeled ones only drop the fields they know hold
the prompt, so a prompt, a document or a moderated text stays readable in the span next to a
redacted `input.value`.
"""

import json
from typing import Any, Callable, Dict, Iterator, List, Tuple

import httpx
import openai
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import TracerProvider

from openinference.instrumentation import REDACTED_VALUE, TraceConfig
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes

_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"
_SECRET = "SECRET-USER-CONTENT-4f9a2c"

_CHAT_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
}
_COMPLETION = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 1,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
}
_RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-4o-mini",
    "status": "completed",
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}
_IMAGES = {"created": 1, "data": [{"b64_json": "AAAA"}]}
_MODERATION = {"id": "modr-1", "model": "omni-moderation-latest", "results": []}
_VECTOR_STORE_SEARCH = {
    "object": "vector_store.search_results.page",
    "search_query": [],
    "data": [],
    "has_more": False,
    "next_page": None,
}


def _client(body: Dict[str, Any], content_type: str = "application/json") -> openai.OpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=json.dumps(body).encode(), headers={"content-type": content_type}
        )

    return openai.OpenAI(
        api_key="sk-",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]  # httpx2 on openai>=3
    )


def _speech_client() -> openai.OpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"ID3audio", headers={"content-type": "audio/mpeg"})

    return openai.OpenAI(
        api_key="sk-",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]  # httpx2 on openai>=3
    )


def _images_generate() -> None:
    _client(_IMAGES).images.generate(model="gpt-image-1", prompt=_SECRET)


def _moderations_create() -> None:
    _client(_MODERATION).moderations.create(model="omni-moderation-latest", input=_SECRET)


def _speech_create() -> None:
    _speech_client().audio.speech.create(model="tts-1", voice="alloy", input=_SECRET)


def _vector_stores_search() -> None:
    _client(_VECTOR_STORE_SEARCH).vector_stores.search("vs_1", query=_SECRET)


def _chat_prediction() -> None:
    _client(_CHAT_COMPLETION).chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        prediction={"type": "content", "content": _SECRET},
    )


def _completion_suffix() -> None:
    _client(_COMPLETION).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", suffix=_SECRET
    )


def _responses_prompt_variables() -> None:
    _client(_RESPONSE).responses.create(
        model="gpt-4o-mini",
        input="hi",
        prompt={"id": "pmpt_1", "variables": {"x": _SECRET}},
    )


_CASES: List[Tuple[str, Callable[[], None]]] = [
    ("images.generate prompt", _images_generate),
    ("moderations.create input", _moderations_create),
    ("audio.speech.create input", _speech_create),
    ("vector_stores.search query", _vector_stores_search),
    ("chat.completions.create prediction", _chat_prediction),
    ("completions.create suffix", _completion_suffix),
    ("responses.create prompt variables", _responses_prompt_variables),
]


@pytest.fixture
def hide_inputs(
    tracer_provider: TracerProvider, in_memory_span_exporter: InMemorySpanExporter
) -> Iterator[None]:
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    OpenAIInstrumentor().instrument(  # type: ignore[no-untyped-call]
        config=TraceConfig(hide_inputs=True), tracer_provider=tracer_provider
    )
    yield
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    in_memory_span_exporter.clear()


def _openai_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    ]
    assert len(spans) == 1
    return spans[0]


@pytest.mark.parametrize("call", [c for _, c in _CASES], ids=[i for i, _ in _CASES])
def test_hide_inputs_keeps_content_out_of_every_attribute(
    call: Callable[[], None],
    hide_inputs: None,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    call()
    attributes = dict(_openai_span(in_memory_span_exporter).attributes or {})
    assert attributes.get(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    leaked = {key: value for key, value in attributes.items() if _SECRET in str(value)}
    assert not leaked


@pytest.mark.parametrize(
    "call, expected",
    [
        (_images_generate, {"model": "gpt-image-1"}),
        (_moderations_create, {"model": "omni-moderation-latest"}),
        (_speech_create, {"model": "tts-1", "voice": "alloy"}),
    ],
    ids=["images.generate", "moderations.create", "audio.speech.create"],
)
def test_hide_inputs_keeps_settings_in_invocation_parameters(
    call: Callable[[], None],
    expected: Dict[str, str],
    hide_inputs: None,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    call()
    attributes = dict(_openai_span(in_memory_span_exporter).attributes or {})
    invocation_parameters = attributes.get(SpanAttributes.LLM_INVOCATION_PARAMETERS)
    assert isinstance(invocation_parameters, str)
    parameters = json.loads(invocation_parameters)
    assert {key: parameters.get(key) for key in expected} == expected
