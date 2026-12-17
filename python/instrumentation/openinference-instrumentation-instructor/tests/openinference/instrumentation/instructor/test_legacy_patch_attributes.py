"""Span attributes on the legacy instructor.patch path (instructor before v2)."""

import datetime
import json
from importlib import import_module
from typing import Any, Dict, Generator, List, Optional

import httpx
import instructor
import openai
import pytest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.instructor import InstructorInstrumentor
from openinference.semconv.trace import MessageAttributes, SpanAttributes

try:
    import_module("instructor.v2.core.patch")
except ModuleNotFoundError:
    _USES_V2_CREATE = False
else:
    _USES_V2_CREATE = True

pytestmark = pytest.mark.skipif(
    _USES_V2_CREATE, reason="legacy instructor.patch path is only used before instructor v2"
)

SECRET = "my-secret-ssn-123-45-6789"


class Person(BaseModel):
    name: str


class Invoice(BaseModel):
    vendor: str
    due_date: datetime.date


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> TracerProvider:
    tracer_provider = TracerProvider(resource=Resource(attributes={}))
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


def _completion(message: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }


def _tool_call_completion(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    return _completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        }
    )


def _openai_client(payload: Dict[str, Any]) -> openai.OpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    http_client: Any = httpx.Client(transport=httpx.MockTransport(handler))
    return openai.OpenAI(api_key="fake_key", http_client=http_client)


def _instrument(
    tracer_provider: TracerProvider, config: Optional[TraceConfig] = None
) -> Generator[None, None, None]:
    InstructorInstrumentor().instrument(tracer_provider=tracer_provider, config=config)
    yield
    InstructorInstrumentor().uninstrument()


@pytest.fixture()
def instrument_hide_inputs(tracer_provider: TracerProvider) -> Generator[None, None, None]:
    yield from _instrument(tracer_provider, TraceConfig(hide_inputs=True))


@pytest.fixture()
def instrument_default(tracer_provider: TracerProvider) -> Generator[None, None, None]:
    yield from _instrument(tracer_provider)


def _leaks(in_memory_span_exporter: InMemorySpanExporter, needle: str) -> List[str]:
    leaks = []
    for span in in_memory_span_exporter.get_finished_spans():
        for key, value in (span.attributes or {}).items():
            if needle in str(value):
                leaks.append(f"{span.name}: {key}={str(value)[:80]!r}")
    return leaks


def test_hide_inputs_masks_messages_on_structured_call(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_hide_inputs: Any,
) -> None:
    client = instructor.from_openai(
        _openai_client(_tool_call_completion("Person", {"name": "Jane"}))
    )
    client.chat.completions.create(
        model="gpt-4o-mini",
        response_model=Person,
        messages=[{"role": "user", "content": SECRET}],
    )
    assert in_memory_span_exporter.get_finished_spans()
    assert _leaks(in_memory_span_exporter, SECRET) == []


def test_hide_inputs_masks_messages_on_plain_completion(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_hide_inputs: Any,
) -> None:
    client = instructor.from_openai(
        _openai_client(_completion({"role": "assistant", "content": "hello"}))
    )
    client.chat.completions.create(
        model="gpt-4o-mini",
        response_model=None,
        messages=[{"role": "user", "content": SECRET}],
    )
    assert in_memory_span_exporter.get_finished_spans()
    # includes handle_response_model's output.value, which echoes the request kwargs
    assert _leaks(in_memory_span_exporter, SECRET) == []


def test_messages_are_recorded_under_maskable_keys(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_default: Any,
) -> None:
    client = instructor.from_openai(
        _openai_client(_tool_call_completion("Person", {"name": "Jane"}))
    )
    client.chat.completions.create(
        model="gpt-4o-mini",
        response_model=Person,
        messages=[{"role": "user", "content": SECRET}],
    )
    (span,) = [
        s for s in in_memory_span_exporter.get_finished_spans() if s.name == "instructor.patch"
    ]
    attributes = dict(span.attributes or {})
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "TOOL"
    assert json.loads(str(attributes.pop(SpanAttributes.INPUT_VALUE))) == [
        {"role": "user", "content": SECRET}
    ]
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    message_prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message_prefix}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{message_prefix}.{MessageAttributes.MESSAGE_CONTENT}") == SECRET
    assert json.loads(str(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "model": "gpt-4o-mini",
        "response_model": "Person",
        "max_retries": 3,
        "strict": True,
        "validation_context": None,
    }
    assert json.loads(str(attributes.pop(SpanAttributes.OUTPUT_VALUE))) == {"name": "Jane"}
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert not attributes


def test_nested_message_content_does_not_multiply_into_attribute_keys(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_default: Any,
) -> None:
    # Attribute keys must not grow with how deeply message content is nested.
    nested: Dict[str, Any] = {f"leaf{i}": "x" for i in range(300)}
    for _ in range(300):
        nested = {"n": nested}
    client = instructor.from_openai(
        _openai_client(_completion({"role": "assistant", "content": "hello"}))
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        response_model=None,
        messages=[{"role": "user", "content": nested}],  # type: ignore[list-item,misc]
    )
    assert response.choices[0].message.content == "hello"
    spans = in_memory_span_exporter.get_finished_spans()
    assert spans
    for span in spans:
        assert sum(len(key) for key in (span.attributes or {})) < 2_000, span.name


def test_create_returns_model_with_date_field(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_default: Any,
) -> None:
    client = instructor.from_openai(
        _openai_client(
            _tool_call_completion("Invoice", {"vendor": "ACME", "due_date": "2026-01-31"})
        )
    )
    invoice = client.chat.completions.create(
        model="gpt-4o-mini",
        response_model=Invoice,
        messages=[{"role": "user", "content": "Invoice from ACME due 2026-01-31"}],
    )
    assert (invoice.vendor, invoice.due_date) == ("ACME", datetime.date(2026, 1, 31))


async def test_async_create_returns_model_with_date_field(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_default: Any,
) -> None:
    payload = _tool_call_completion("Invoice", {"vendor": "ACME", "due_date": "2026-01-31"})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    http_client: Any = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = instructor.from_openai(openai.AsyncOpenAI(api_key="fake_key", http_client=http_client))
    invoice = await client.chat.completions.create(
        model="gpt-4o-mini",
        response_model=Invoice,
        messages=[{"role": "user", "content": "Invoice from ACME due 2026-01-31"}],
    )
    assert (invoice.vendor, invoice.due_date) == ("ACME", datetime.date(2026, 1, 31))
    (span,) = [
        s
        for s in in_memory_span_exporter.get_finished_spans()
        if s.name == "instructor.async_patch"
    ]
    attributes = dict(span.attributes or {})
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "TOOL"
    assert attributes.pop(SpanAttributes.INPUT_VALUE)
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    message_prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
    assert attributes.pop(f"{message_prefix}.{MessageAttributes.MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{message_prefix}.{MessageAttributes.MESSAGE_CONTENT}")
    assert attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)
    assert json.loads(str(attributes.pop(SpanAttributes.OUTPUT_VALUE))) == {
        "vendor": "ACME",
        "due_date": "2026-01-31",
    }
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert not attributes
