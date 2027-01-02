"""Tests that masking settings also apply to the values an instrumentor derives from a response.

The SDK's HTTP calls are answered by the "mock_gemini_api" fixture's transports with
hand-written responses in the documented Gemini API shapes (no cassette is recorded).
"""

import asyncio
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterator

import httpx2
import pytest
from google import genai
from google.genai import errors
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import TraceConfig, using_trace_config
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
from openinference.instrumentation.google_genai.interactions_attributes import (
    get_attributes_from_response,
)
from openinference.semconv.trace import SpanAttributes

SECRET = "card 4111-1111-1111-1111 belongs to Dana Whitfield"
IMAGE_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAIAQMAAAD+wSzIAAAABlBMVEX///+/v7+jQ3Y5AAAADklEQVQI12P4AIX8EAgALgAD/aNpbtEAAAAASUVORK5CYII="  # noqa: E501
REDACTED = "__REDACTED__"

Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture
def serve(mock_gemini_api: Any, monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], None]:
    """Replace the mock Gemini API's routing with a handler that sees every request."""

    def install(handler: Handler) -> None:
        monkeypatch.setattr(mock_gemini_api, "handle", handler)

    return install


@pytest.fixture
def instrument(tracer_provider: TracerProvider) -> Iterator[Callable[[TraceConfig], None]]:
    instrumentor = GoogleGenAIInstrumentor()

    def instrument_with(config: TraceConfig) -> None:
        instrumentor.instrument(tracer_provider=tracer_provider, config=config)

    yield instrument_with
    instrumentor.uninstrument()


def _json(body: Any, request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json=body, request=request)


def _sse(*chunks: dict[str, Any], request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        200,
        text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks),
        headers={"content-type": "text/event-stream"},
        request=request,
    )


def _candidate(*parts: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": list(parts)}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3},
    }


def _attributes(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def _leaks(attributes: dict[str, Any], secret: str) -> list[str]:
    return [key for key, value in attributes.items() if secret in str(value)]


# ANT-2026-THCFJ1BV
# With automatic function calling the SDK copies the request contents into the response's
# automatic_function_calling_history, which the instrumentor writes to output.value.
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("streaming", [False, True], ids=["non_streaming", "streaming"])
async def test_hide_inputs_keeps_prompt_out_of_output_value_with_automatic_function_calling(
    asynchronous: bool,
    streaming: bool,
    serve: Callable[[Handler], None],
    instrument: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    calls: list[str] = []
    tool_calls: list[str] = []

    def lookup_order(order_id: str) -> dict[str, str]:
        """Look up an order."""
        tool_calls.append(order_id)
        return {"status": "shipped"}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        body = (
            _candidate({"functionCall": {"name": "lookup_order", "args": {"order_id": "A1"}}})
            if len(calls) == 1
            else _candidate({"text": "Your order shipped."})
        )
        if streaming:
            return _sse(body, request=request)
        return _json(body, request)

    serve(handler)
    instrument(TraceConfig(hide_inputs=True))
    client = genai.Client(api_key="test-key")
    kwargs: Any = dict(
        model="gemini-2.0-flash",
        contents=f"Where is my order? {SECRET}",
        config=genai.types.GenerateContentConfig(tools=[lookup_order]),
    )

    if asynchronous and streaming:
        async for _ in await client.aio.models.generate_content_stream(**kwargs):
            pass
    elif asynchronous:
        await client.aio.models.generate_content(**kwargs)
    elif streaming:
        for _ in client.models.generate_content_stream(**kwargs):
            pass
    else:
        client.models.generate_content(**kwargs)

    assert tool_calls == ["A1"], "the SDK did not run the tool, so no AFC history was produced"
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert attributes[SpanAttributes.OUTPUT_VALUE]
    assert _leaks(attributes, SECRET) == []


# ANT-2026-THCFJ1BV
# hide_input_images also covers the request images the SDK copies into the AFC history.
@pytest.mark.parametrize("streaming", [False, True], ids=["non_streaming", "streaming"])
def test_hide_input_images_redacts_images_in_automatic_function_calling_history(
    streaming: bool,
    serve: Callable[[Handler], None],
    instrument: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    calls: list[str] = []

    def lookup_order(order_id: str) -> dict[str, str]:
        """Look up an order."""
        return {"status": "shipped"}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        body = (
            _candidate({"functionCall": {"name": "lookup_order", "args": {"order_id": "A1"}}})
            if len(calls) == 1
            else _candidate({"text": "Your order shipped."})
        )
        return _sse(body, request=request) if streaming else _json(body, request)

    serve(handler)
    instrument(TraceConfig(hide_input_images=True, base64_image_max_length=1_000_000))
    client = genai.Client(api_key="test-key")
    kwargs: Any = dict(
        model="gemini-2.0-flash",
        contents=[
            genai.types.Part.from_text(text="Where is my order?"),
            genai.types.Part.from_bytes(data=base64.b64decode(IMAGE_B64), mime_type="image/png"),
        ],
        config=genai.types.GenerateContentConfig(tools=[lookup_order]),
    )
    if streaming:
        for _ in client.models.generate_content_stream(**kwargs):
            pass
    else:
        client.models.generate_content(**kwargs)

    (span,) = in_memory_span_exporter.get_finished_spans()
    output_value = json.loads(str(_attributes(span)[SpanAttributes.OUTPUT_VALUE]))
    history = output_value["automatic_function_calling_history"]
    assert history[0]["parts"][1]["inline_data"]["data"] == REDACTED
    assert "Where is my order?" in json.dumps(history)


def _interaction(*steps: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {
        "id": "interaction-1",
        "status": "completed",
        "object": "interaction",
        "model": "gemini-3.1-flash-lite",
        "created": "2026-12-09T00:00:00Z",
        "updated": "2026-12-09T00:00:01Z",
        "steps": list(steps),
        **fields,
    }


# ANT-2026-6IJAL65J
# interactions.get(include_input=True) echoes the user's input as a user_input step, which
# the instrumentor writes to output.value even though hide_inputs is set.
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_hide_inputs_keeps_echoed_user_input_out_of_interactions_get_output(
    asynchronous: bool,
    serve: Callable[[Handler], None],
    instrument: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return _json(
            _interaction(
                {"type": "user_input", "content": [{"type": "text", "text": SECRET}]},
                {"type": "model_output", "content": [{"type": "text", "text": "Noted."}]},
            ),
            request,
        )

    serve(handler)
    instrument(TraceConfig(hide_inputs=True))
    client = genai.Client(api_key="test-key")

    if asynchronous:
        await client.aio.interactions.get("interaction-1", include_input=True)
    else:
        client.interactions.get("interaction-1", include_input=True)

    assert requests[0].method == "GET"
    assert "include_input=true" in str(requests[0].url).lower()
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert "Noted." in str(attributes[SpanAttributes.OUTPUT_VALUE])
    assert _leaks(attributes, SECRET) == []


# ANT-2026-6IJAL65J
# Agent interactions serialize the whole Interaction, and function results sent as input
# come back as steps that would be recorded as tool messages.
@pytest.mark.parametrize("agent", [False, True], ids=["model", "agent"])
def test_hide_inputs_keeps_echoed_interaction_input_out_of_output(
    agent: bool,
    serve: Callable[[Handler], None],
    instrument: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    fields: dict[str, Any] = {}
    if agent:
        fields = {
            "agent": "deep-research-pro-preview",
            "model": None,
            "input": SECRET,
            "system_instruction": SECRET,
        }
    serve(
        lambda request: _json(
            _interaction(
                {"type": "user_input", "content": [{"type": "text", "text": SECRET}]},
                {"type": "function_result", "call_id": "call-1", "result": SECRET},
                {"type": "model_output", "content": [{"type": "text", "text": "Noted."}]},
                **fields,
            ),
            request,
        )
    )
    instrument(TraceConfig(hide_inputs=True))
    client = genai.Client(api_key="test-key")

    client.interactions.get("interaction-1", include_input=True)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert "Noted." in str(attributes[SpanAttributes.OUTPUT_VALUE])
    assert _leaks(attributes, SECRET) == []


# ANT-2026-6IJAL65J
# hide_input_images also covers the input images an interaction echoes back.
@pytest.mark.parametrize("agent", [False, True], ids=["model", "agent"])
def test_hide_input_images_redacts_echoed_interaction_input_images(
    agent: bool,
    serve: Callable[[Handler], None],
    instrument: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    image = {"type": "image", "data": IMAGE_B64, "mime_type": "image/png"}
    fields: dict[str, Any] = {}
    if agent:
        fields = {"agent": "deep-research-pro-preview", "model": None, "input": [image]}
    serve(
        lambda request: _json(
            _interaction(
                {"type": "user_input", "content": [image]},
                {"type": "function_result", "call_id": "call-1", "result": [image]},
                {"type": "model_output", "content": [{"type": "text", "text": "Noted."}]},
                **fields,
            ),
            request,
        )
    )
    instrument(TraceConfig(hide_input_images=True, base64_image_max_length=1_000_000))
    client = genai.Client(api_key="test-key")

    client.interactions.get("interaction-1", include_input=True)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert "Noted." in str(attributes[SpanAttributes.OUTPUT_VALUE])
    assert _leaks(attributes, IMAGE_B64) == []


# ANT-2026-MJWT2343
# A function result echoed as an interaction step becomes a tool output message, which
# base64_image_max_length must cap like output.value.
def test_base64_image_max_length_applies_to_echoed_function_result_messages() -> None:
    image = {"type": "image", "data": IMAGE_B64, "mime_type": "image/png"}
    response = _interaction(
        {"type": "function_result", "call_id": "call-1", "result": [image]},
        {"type": "model_output", "content": [{"type": "text", "text": "Noted."}]},
    )

    attributes = get_attributes_from_response({}, response, TraceConfig(base64_image_max_length=0))

    assert "Noted." in str(attributes[SpanAttributes.OUTPUT_VALUE])
    assert _leaks(dict(attributes), IMAGE_B64) == []


# ANT-2026-MJWT2343
# A streamed interaction accumulates its image deltas, which output.value must redact too.
def test_base64_image_max_length_applies_to_streamed_interactions_output_value(
    serve: Callable[[Handler], None],
    instrument: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    interaction = {
        "id": "interaction-1",
        "status": "in_progress",
        "object": "interaction",
        "model": "gemini-3.1-flash-lite",
        "created": "2026-12-09T00:00:00Z",
        "updated": "2026-12-09T00:00:00Z",
    }
    events: list[dict[str, Any]] = [
        {"event_type": "interaction.created", "interaction": interaction},
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "image", "data": IMAGE_B64, "mime_type": "image/png"},
        },
        {"event_type": "step.stop", "index": 0},
        {
            "event_type": "interaction.completed",
            "interaction": {**interaction, "status": "completed"},
        },
    ]
    serve(lambda request: _sse(*events, request=request))
    instrument(TraceConfig(base64_image_max_length=0))
    client = genai.Client(api_key="test-key")

    for _ in client.interactions.create(model="gemini-3.1-flash-lite", input="draw", stream=True):
        pass

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert "image/png" in str(attributes[SpanAttributes.OUTPUT_VALUE])
    assert _leaks(attributes, IMAGE_B64) == []


# ANT-2026-MJWT2343
# base64_image_max_length redacts the generated image in llm.output_messages but not in
# the output.value of an interactions span.
@pytest.mark.parametrize("operation", ["create", "get", "create_async", "create_agent"])
async def test_base64_image_max_length_applies_to_interactions_output_value(
    operation: str,
    serve: Callable[[Handler], None],
    instrument: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    image_step = {
        "type": "model_output",
        "content": [{"type": "image", "data": IMAGE_B64, "mime_type": "image/png"}],
    }
    fields: dict[str, Any] = {}
    if operation == "create_agent":
        fields = {"agent": "deep-research-pro-preview", "model": None}
    serve(lambda request: _json(_interaction(image_step, **fields), request))
    instrument(TraceConfig(base64_image_max_length=0))
    client = genai.Client(api_key="test-key")

    if operation == "create":
        client.interactions.create(model="gemini-3.1-flash-lite", input="draw")
    elif operation == "create_async":
        await client.aio.interactions.create(model="gemini-3.1-flash-lite", input="draw")
    elif operation == "create_agent":
        client.interactions.create(agent="deep-research-pro-preview", input="draw")
    else:
        client.interactions.get("interaction-1")

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    if operation != "create_agent":
        # the image is already redacted where the limit is applied
        image_urls = [key for key in attributes if key.endswith("image.url")]
        assert image_urls and all(attributes[key] == REDACTED for key in image_urls)
    assert _leaks(attributes, IMAGE_B64) == []


def _stream_handler(failing: str, failure: str) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if failing in request.content.decode():
            if failure == "http_error":
                return httpx2.Response(
                    400,
                    json={"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}},
                    request=request,
                )
            return httpx2.Response(
                200,
                content=b"",
                headers={"content-type": "text/event-stream"},
                request=request,
            )
        return _sse(_candidate({"text": "hello Bob"}), request=request)

    return handler


# ANT-2026-QNJW853I
# A masked generate_content_stream that fails (or yields no chunk) leaves its captured
# request in the _captured_request ContextVar, and the next stream publishes it as input.value.
@pytest.mark.parametrize("failure", ["http_error", "no_chunks"])
def test_failed_masked_stream_does_not_leak_its_request_onto_another_span(
    failure: str,
    serve: Callable[[Handler], None],
    setup_google_genai_instrumentation: None,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    serve(_stream_handler(SECRET, failure))
    client = genai.Client(api_key="test-key")

    with using_trace_config(hide_inputs=True):
        alice = client.models.generate_content_stream(
            model="gemini-2.0-flash", contents=f"Alice says {SECRET}"
        )
    bob = client.models.generate_content_stream(model="gemini-2.0-flash", contents="Bob says hello")
    if failure == "http_error":
        with pytest.raises(errors.ClientError):
            list(alice)
    else:
        assert list(alice) == []
    assert len(list(bob)) == 1

    alice_span, bob_span = in_memory_span_exporter.get_finished_spans()
    assert _leaks(_attributes(bob_span), SECRET) == []
    assert _leaks(_attributes(alice_span), SECRET) == []
    assert "Bob says hello" in str(_attributes(bob_span)[SpanAttributes.INPUT_VALUE])


# ANT-2026-QNJW853I
# The stream's request scope is entered in the caller's context, so a stream whose first
# chunk is read in another thread raises ValueError instead of yielding the response.
def test_stream_first_read_in_another_thread_still_yields_chunks(
    serve: Callable[[Handler], None],
    setup_google_genai_instrumentation: None,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    serve(lambda request: _sse(_candidate({"text": "hello"}), request=request))
    client = genai.Client(api_key="test-key")
    stream = client.models.generate_content_stream(model="gemini-2.0-flash", contents="hi")

    with ThreadPoolExecutor(max_workers=1) as pool:
        chunks = pool.submit(lambda: list(stream)).result()

    assert len(chunks) == 1
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code.name != "ERROR"


# ANT-2026-QNJW853I
# Same as above for an async stream first read in a different task.
async def test_async_stream_first_read_in_another_task_still_yields_chunks(
    serve: Callable[[Handler], None],
    setup_google_genai_instrumentation: None,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    serve(lambda request: _sse(_candidate({"text": "hello"}), request=request))
    client = genai.Client(api_key="test-key")
    stream = await client.aio.models.generate_content_stream(
        model="gemini-2.0-flash", contents="hi"
    )

    async def read() -> list[Any]:
        return [chunk async for chunk in stream]

    chunks = await asyncio.create_task(read())

    assert len(chunks) == 1
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code.name != "ERROR"
