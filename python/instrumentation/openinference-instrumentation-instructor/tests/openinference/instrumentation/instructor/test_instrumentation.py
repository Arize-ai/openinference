import asyncio
import json
import logging
import os
import types
from datetime import date
from enum import Enum
from importlib import import_module
from typing import Any, Generator, Optional
from unittest import mock

import instructor
import openai
import pytest
import vcr  # type: ignore
from openai.types.chat import ChatCompletion
from opentelemetry import trace as trace_api
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._importlib_metadata import entry_points
from pydantic import BaseModel

from openinference.instrumentation import REDACTED_VALUE, OITracer, TraceConfig
from openinference.instrumentation.instructor import InstructorInstrumentor
from openinference.instrumentation.instructor._wrappers import _PatchWrapper
from openinference.semconv.trace import (
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
)


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> TracerProvider:
    resource = Resource(attributes={})
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


@pytest.fixture()
def setup_instructor_instrumentation(
    tracer_provider: TracerProvider,
) -> Generator[None, None, None]:
    InstructorInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    InstructorInstrumentor().uninstrument()


test_vcr = vcr.VCR(
    serializer="yaml",
    cassette_library_dir="tests/openinference/instrumentation/instructor/fixtures/",
    record_mode="none",
    match_on=["uri", "method"],
)

try:
    import_module("instructor.v2.core.patch")
except ModuleNotFoundError:
    _USES_V2_CREATE = False
else:
    _USES_V2_CREATE = True

# The span that carries the request attributes is named after the call path instructor took.
_REQUEST_SPAN_NAMES = (
    {"instructor.create", "instructor.async_create"}
    if _USES_V2_CREATE
    else {"instructor.patch", "instructor.async_patch"}
)
_EXPECTED_SPAN_KIND = "CHAIN" if _USES_V2_CREATE else "TOOL"


def _assert_request_attributes(spans: Any, model_name: str) -> None:
    """Every version must report the model, provider, and system on its request span."""
    request_spans = [span for span in spans if span.name in _REQUEST_SPAN_NAMES]
    assert request_spans, f"no span named one of {_REQUEST_SPAN_NAMES} in {[s.name for s in spans]}"
    for span in request_spans:
        attributes = dict(span.attributes or dict())
        assert attributes.get("llm.model_name") == model_name
        assert attributes.get("llm.provider") == OpenInferenceLLMProviderValues.OPENAI.value
        assert attributes.get("llm.system") == OpenInferenceLLMSystemValues.OPENAI.value


class UserInfo(BaseModel):
    name: Optional[str] = None
    age: Optional[int] = None


async def extract() -> UserInfo:
    client = instructor.from_openai(openai.AsyncOpenAI())
    user_info: UserInfo = await client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "user", "content": "Create a user"},
        ],
        response_model=UserInfo,
    )
    return user_info


class TestInstrumentor:
    def test_entrypoint_for_opentelemetry_instrument(self) -> None:
        (instrumentor_entrypoint,) = entry_points(
            group="opentelemetry_instrumentor", name="instructor"
        )
        instrumentor = instrumentor_entrypoint.load()()
        assert isinstance(instrumentor, InstructorInstrumentor)

    # Ensure we're using the common OITracer from common openinference-instrumentation pkg
    def test_oitracer(self, setup_instructor_instrumentation: Any) -> None:
        assert isinstance(InstructorInstrumentor()._tracer, OITracer)

    def test_instrument_does_not_raise_across_instructor_versions(
        self, tracer_provider: TracerProvider
    ) -> None:
        instrumentor = InstructorInstrumentor()
        try:
            instrumentor.instrument(tracer_provider=tracer_provider)
            if instrumentor._patch_module is not None:
                module = import_module(instrumentor._patch_module)
                assert hasattr(module, "handle_response_model")
        finally:
            instrumentor.uninstrument()

    def test_instrument_degrades_gracefully_when_symbol_missing(
        self,
        tracer_provider: TracerProvider,
        caplog: Any,
    ) -> None:
        candidates = {
            "instructor.core.patch",
            "instructor.patch",
            "instructor.processing.response",
            "instructor.processing",
        }

        def fake_import_module(name: str) -> Any:
            if name in candidates:
                return types.ModuleType(name)
            return import_module(name)

        instrumentor = InstructorInstrumentor()
        instrumentor.uninstrument()
        with mock.patch(
            "openinference.instrumentation.instructor.import_module",
            side_effect=fake_import_module,
        ):
            try:
                with caplog.at_level(logging.WARNING):
                    instrumentor.instrument(tracer_provider=tracer_provider)
                assert instrumentor._patch_module is None
                assert instrumentor._original_handle_response_model is None
                assert "Could not locate `handle_response_model`" in caplog.text
            finally:
                instrumentor.uninstrument()


@pytest.mark.asyncio
async def test_async_instrumentation(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
) -> None:
    os.environ["OPENAI_API_KEY"] = "fake_key"
    with test_vcr.use_cassette(
        "async_instructor_instrumentation.yaml", filter_headers=["authorization"]
    ):
        user_info = await extract()
        assert user_info.name == "John Doe"
        assert user_info.age == 30

        spans = in_memory_span_exporter.get_finished_spans()

        assert len(spans) == (1 if _USES_V2_CREATE else 2)
        _assert_request_attributes(spans, "gpt-4-turbo-preview")
        for span in spans:
            attributes = dict(span.attributes or dict())
            assert attributes.get("openinference.span.kind") == _EXPECTED_SPAN_KIND
            assert span.status.status_code == trace_api.StatusCode.OK


@pytest.mark.asyncio
async def test_streaming_instrumentation(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
) -> None:
    os.environ["OPENAI_API_KEY"] = "fake_key"

    def run_test() -> Any:
        with test_vcr.use_cassette("streaming.yaml", filter_headers=["authorization"]):
            client = instructor.from_openai(openai.OpenAI())
            user_stream = client.chat.completions.create_partial(
                model="gpt-4-turbo-preview",
                messages=[
                    {"role": "user", "content": "Create a user"},
                ],
                response_model=UserInfo,
            )
            return user_stream

    user_stream = await asyncio.to_thread(run_test)

    final_user: Optional[UserInfo] = None
    for user in user_stream:
        final_user = user
    assert final_user is not None
    assert final_user.name == "John Doe"
    assert final_user.age == 30

    spans = in_memory_span_exporter.get_finished_spans()

    assert len(spans) == (1 if _USES_V2_CREATE else 2)
    _assert_request_attributes(spans, "gpt-4-turbo-preview")
    for span in spans:
        attributes = dict(span.attributes or dict())
        assert attributes.get("openinference.span.kind") == _EXPECTED_SPAN_KIND
        assert span.status.status_code == trace_api.StatusCode.OK


def test_instructor_instrumentation(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
) -> None:
    os.environ["OPENAI_API_KEY"] = "fake_key"
    with test_vcr.use_cassette("instructor_instrumentation.yaml", filter_headers=["authorization"]):
        client = instructor.from_openai(openai.OpenAI())
        user_info = client.chat.completions.create(
            model="gpt-3.5-turbo",
            response_model=UserInfo,
            messages=[{"role": "user", "content": "John Doe is 30 years old."}],
            max_retries=1,
        )
        assert user_info.name == "John Doe"
        assert user_info.age == 30

        spans = in_memory_span_exporter.get_finished_spans()

        assert len(spans) == (1 if _USES_V2_CREATE else 2)
        _assert_request_attributes(spans, "gpt-3.5-turbo")
        for span in spans:
            attributes = dict(span.attributes or dict())
            assert attributes.get("openinference.span.kind") == _EXPECTED_SPAN_KIND
            assert span.status.status_code == trace_api.StatusCode.OK

            # Validate invocation parameters handling
            invocation_params = attributes.get("llm.invocation_parameters")
            if isinstance(invocation_params, dict):
                # Ensure max_retries key exists
                assert "max_retries" in invocation_params
                # Ensure max_retries is JSON-serializable
                json.dumps(invocation_params)


def test_patch_with_positional_create(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
) -> None:
    def create(**kwargs: Any) -> str:
        return "raw response"

    patched_create = instructor.patch(None, create)  # type: ignore[call-overload,unused-ignore]
    response = patched_create(
        response_model=None,
        messages=[{"role": "user", "content": "Create a user"}],
    )

    assert response == "raw response"
    span_names = [span.name for span in in_memory_span_exporter.get_finished_spans()]
    assert ("instructor.create" if _USES_V2_CREATE else "instructor.patch") in span_names


class Priority(Enum):
    HIGH = "high"


class Meeting(BaseModel):
    topic: str
    day: date
    priority: Priority


def _create_meeting(**kwargs: Any) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "Meeting",
                                    "arguments": json.dumps(
                                        {"topic": "launch", "day": "2024-05-01", "priority": "high"}
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


def _request_span(in_memory_span_exporter: InMemorySpanExporter) -> Any:
    (span,) = [
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name in _REQUEST_SPAN_NAMES
    ]
    return span


def test_response_with_non_json_fields_is_returned(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
) -> None:
    patched_create = instructor.patch(None, _create_meeting)  # type: ignore[call-overload,unused-ignore]
    meeting = patched_create(
        model="gpt-4o",
        response_model=Meeting,
        messages=[{"role": "user", "content": "Schedule the launch"}],
    )

    assert meeting.day == date(2024, 5, 1)
    assert meeting.priority is Priority.HIGH
    span = _request_span(in_memory_span_exporter)
    assert span.status.status_code == trace_api.StatusCode.OK
    assert not span.events
    output = json.loads(span.attributes["output.value"])
    assert output["topic"] == "launch"
    assert output["day"] == "2024-05-01"


@pytest.mark.parametrize(
    "request_kwargs",
    [
        pytest.param({"extra_body": {"cutoff": date(2024, 5, 1)}}, id="extra_body"),
        pytest.param({"validation_context": {"database": object()}}, id="validation_context"),
    ],
)
def test_request_that_is_not_json_serializable_is_sent(
    request_kwargs: Any,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_instructor_instrumentation: Any,
) -> None:
    patched_create = instructor.patch(None, _create_meeting)  # type: ignore[call-overload,unused-ignore]
    meeting = patched_create(
        **{
            "model": "gpt-4o",
            "response_model": Meeting,
            "messages": [{"role": "user", "content": "Schedule the launch"}],
            **request_kwargs,
        }
    )

    assert meeting.topic == "launch"
    span = _request_span(in_memory_span_exporter)
    assert span.status.status_code == trace_api.StatusCode.OK
    assert not span.events


def test_input_messages_tolerate_a_message_without_content() -> None:
    messages = [
        {"role": "user", "content": "Schedule the launch"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "free"},
    ]

    attributes = _PatchWrapper._get_messages({"model": "gpt-4o", "messages": messages})

    assert attributes["llm.input_messages.0.message.content"] == "Schedule the launch"
    assert attributes["llm.input_messages.1.message.role"] == "assistant"
    assert "llm.input_messages.1.message.content" not in attributes
    assert attributes["llm.input_messages.2.message.content"] == "free"


def test_input_value_is_json_and_hidden_with_hide_inputs(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    messages = [{"role": "user", "content": "Schedule the launch"}]
    for config in (TraceConfig(), TraceConfig(hide_inputs=True)):
        in_memory_span_exporter.clear()
        InstructorInstrumentor().instrument(tracer_provider=tracer_provider, config=config)
        try:
            patched_create = instructor.patch(None, _create_meeting)  # type: ignore[call-overload,unused-ignore]
            patched_create(model="gpt-4o", response_model=Meeting, messages=messages)
        finally:
            InstructorInstrumentor().uninstrument()
        attributes = dict(_request_span(in_memory_span_exporter).attributes or {})
        assert not [key for key in attributes if key.startswith("input.value.")]
        if config.hide_inputs:
            assert attributes["input.value"] == REDACTED_VALUE
            assert not [key for key, value in attributes.items() if "Schedule" in str(value)]
        else:
            assert json.loads(attributes["input.value"]) == messages
