"""Iterable streams on the Instructor v2 create path."""

import gc
import json
import weakref
from typing import Any, Dict, Generator, List

import httpx
import instructor
import openai
import pytest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from openinference.instrumentation.instructor import InstructorInstrumentor, _wrappers
from openinference.semconv.trace import MessageAttributes, SpanAttributes

pytest.importorskip("instructor.v2.core.patch")

TOTAL_ITEMS = 40


class Person(BaseModel):
    name: str


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> TracerProvider:
    tracer_provider = TracerProvider(resource=Resource(attributes={}))
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


@pytest.fixture()
def setup_instructor_instrumentation(
    tracer_provider: TracerProvider,
) -> Generator[None, None, None]:
    InstructorInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    InstructorInstrumentor().uninstrument()


def _assert_iterable_span(span: Any, output: List[Dict[str, Any]]) -> None:
    attributes = dict(span.attributes or {})
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "CHAIN"
    assert json.loads(str(attributes.pop(SpanAttributes.INPUT_VALUE))) == [
        {"role": "user", "content": "List some people"}
    ]
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    message_prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message_prefix}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert (
        attributes.pop(f"{message_prefix}.{MessageAttributes.MESSAGE_CONTENT}")
        == "List some people"
    )
    assert attributes.pop("instructor.response_model") == "Iterable"
    assert json.loads(str(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "max_retries": 3,
        "model": "gpt-4o-mini",
        "stream": True,
    }
    assert json.loads(str(attributes.pop(SpanAttributes.OUTPUT_VALUE))) == output
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert not attributes
    assert span.status.status_code == StatusCode.OK


def _chunk(delta: Dict[str, Any], finish_reason: Any = None) -> str:
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def _iterable_tool_call_stream(names: List[str]) -> bytes:
    """An OpenAI chat-completions SSE stream whose tool call arguments hold the items."""
    arguments = json.dumps({"tasks": [{"name": name} for name in names]})
    pieces = [arguments[i : i + 8] for i in range(0, len(arguments), 8)]
    body = _chunk({"role": "assistant", "content": None})
    for index, piece in enumerate(pieces):
        tool_call: Dict[str, Any] = {"index": 0, "function": {"arguments": piece}}
        if index == 0:
            tool_call.update({"id": "call_1", "type": "function"})
            tool_call["function"]["name"] = "IterablePerson"
        body += _chunk({"tool_calls": [tool_call]})
    body += _chunk({}, finish_reason="tool_calls")
    body += "data: [DONE]\n\n"
    return body.encode()


def test_create_iterable_does_not_retain_yielded_items_mid_stream(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
) -> None:
    body = _iterable_tool_call_stream([f"person-{i}" for i in range(TOTAL_ITEMS)])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    http_client: Any = httpx.Client(transport=httpx.MockTransport(handler))
    client = instructor.from_openai(openai.OpenAI(api_key="fake_key", http_client=http_client))
    stream = client.chat.completions.create_iterable(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "List some people"}],
        response_model=Person,
    )

    refs: List["weakref.ReferenceType[Person]"] = []
    alive_midway = None
    for count, person in enumerate(stream, start=1):
        refs.append(weakref.ref(person))
        del person
        if count == TOTAL_ITEMS // 2:
            gc.collect()
            alive_midway = sum(ref() is not None for ref in refs)
    assert len(refs) == TOTAL_ITEMS
    # A caller that drops each item as it goes should not see the proxy keep them all alive.
    assert alive_midway is not None
    assert alive_midway <= 2, f"{alive_midway} of {TOTAL_ITEMS // 2} yielded items still alive"
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_iterable_span(span, [{"name": f"person-{i}"} for i in range(TOTAL_ITEMS)])


def test_create_iterable_output_is_capped(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item_length = len(json.dumps({"name": "person-00"}))
    monkeypatch.setattr(_wrappers, "_MAX_ITERABLE_OUTPUT_LENGTH", 3 * item_length)
    body = _iterable_tool_call_stream([f"person-{i:02}" for i in range(TOTAL_ITEMS)])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    http_client: Any = httpx.Client(transport=httpx.MockTransport(handler))
    client = instructor.from_openai(openai.OpenAI(api_key="fake_key", http_client=http_client))
    people = list(
        client.chat.completions.create_iterable(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "List some people"}],
            response_model=Person,
        )
    )
    # The caller still receives every result; only the span's copy is cut short.
    assert len(people) == TOTAL_ITEMS
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_iterable_span(span, [{"name": f"person-{i:02}"} for i in range(3)])
