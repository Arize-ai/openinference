import base64
import json
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping, cast
from urllib.parse import urljoin

import anyio
import pytest
from httpx import Response
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from opentelemetry.util.types import AttributeValue
from respx import MockRouter

from openinference.instrumentation import REDACTED_VALUE, TraceConfig
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.instrumentation.openai._attributes._responses_api import _ResponsesApiAttributes
from openinference.instrumentation.openai._image_utils import get_attributes_from_image_files
from openinference.instrumentation.openai._response_attributes_extractor import (
    _ResponseAttributesExtractor,
)
from openinference.semconv.trace import (
    ImageAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

_OPENAI_BASE_URL = "https://api.openai.com/v1/"
_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"

# Leading bytes matter: the media type is sniffed from them when the caller
# doesn't say what the file is.
_PNG_BYTES = b"\x89PNG\r\n\x1a\nimage"
_JPEG_BYTES = b"\xff\xd8\xffimage"
_WEBP_BYTES = b"RIFF\x00\x00\x00\x00WEBPimage"

_IMAGE_USAGE = {
    "input_tokens": 50,
    "output_tokens": 4160,
    "total_tokens": 4210,
    "input_tokens_details": {"text_tokens": 40, "image_tokens": 10},
}


def _client(is_async: bool) -> Any:
    openai = import_module("openai")
    if is_async:
        return openai.AsyncOpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)
    return openai.OpenAI(api_key="sk-", base_url=_OPENAI_BASE_URL)


def _data_url(media_type: str, data: bytes) -> str:
    return f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"


def _input_image(index: int = 0) -> str:
    return f"{SpanAttributes.INPUT_IMAGES}.{index}.{ImageAttributes.IMAGE_URL}"


def _output_image(index: int = 0) -> str:
    return f"{SpanAttributes.OUTPUT_IMAGES}.{index}.{ImageAttributes.IMAGE_URL}"


def _openinference_span(
    exporter: InMemorySpanExporter, name: str = "ImagesResponse"
) -> ReadableSpan:
    spans = tuple(
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    )
    assert len(spans) == 1
    span = spans[0]
    assert span.name == name
    return span


def _image_span_attributes(
    exporter: InMemorySpanExporter,
    expected_input: Mapping[str, Any],
) -> dict[str, AttributeValue]:
    """Pop the attributes every Images API span carries and return the rest."""
    span = _openinference_span(exporter)
    assert span.status.is_ok
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == (
        OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.pop(SERVER_ADDRESS) == "api.openai.com"
    assert attributes.pop(SERVER_PORT) == 443
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert json.loads(cast(str, attributes.pop(SpanAttributes.INPUT_VALUE))) == expected_input
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    expected_invocation_params = {k: v for k, v in expected_input.items() if k != "prompt"}
    assert (
        json.loads(cast(str, attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS)))
        == expected_invocation_params
    )
    assert isinstance(attributes.pop(SpanAttributes.OUTPUT_VALUE), str)
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    return attributes


@pytest.fixture
def instrument_with_config(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Iterator[Callable[[TraceConfig], None]]:
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]

    def _instrument(config: TraceConfig) -> None:
        OpenAIInstrumentor().instrument(tracer_provider=tracer_provider, config=config)  # type: ignore[no-untyped-call]

    yield _instrument

    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    in_memory_span_exporter.clear()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("response_image", "response_format", "request_format", "expected_url"),
    [
        pytest.param(
            {"url": "https://example.com/generated.png"},
            None,
            None,
            "https://example.com/generated.png",
            id="hosted-url",
        ),
        pytest.param(
            {"b64_json": "aW1hZ2U="},
            "webp",
            None,
            "data:image/webp;base64,aW1hZ2U=",
            id="format-from-response",
        ),
        pytest.param(
            {"b64_json": "aW1hZ2U="},
            None,
            "jpeg",
            "data:image/jpeg;base64,aW1hZ2U=",
            id="format-from-request",
        ),
    ],
)
async def test_image_generation_records_the_generated_image(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
    response_image: Mapping[str, str],
    response_format: str | None,
    request_format: str | None,
    expected_url: str,
) -> None:
    # dall-e models return no usage, and these requests name no model.
    response_json: dict[str, Any] = {"created": 1, "data": [response_image], "usage": None}
    if response_format:
        response_json["output_format"] = response_format
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/generations")).mock(
        return_value=Response(status_code=200, json=response_json)
    )
    request: dict[str, Any] = {"prompt": "a lighthouse in a storm"}
    if request_format:
        request["output_format"] = request_format

    if is_async:
        await _client(is_async).images.generate(**request)
    else:
        _client(is_async).images.generate(**request)

    attributes = _image_span_attributes(in_memory_span_exporter, request)
    assert attributes.pop(_output_image()) == expected_url
    assert attributes == {}


def _pop_image_token_counts(attributes: dict[str, AttributeValue]) -> None:
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 50
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 4160
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 4210


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("data", "expected_url"),
    [
        pytest.param([{"b64_json": "aW1hZ2U="}], "data:image/png;base64,aW1hZ2U=", id="with-data"),
        pytest.param([], None, id="empty-data"),
    ],
)
async def test_image_generation_records_the_model_and_token_counts(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
    data: list[Mapping[str, str]],
    expected_url: str | None,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/generations")).mock(
        return_value=Response(
            status_code=200,
            json={"created": 1, "data": data, "usage": _IMAGE_USAGE},
        )
    )
    request = {"prompt": "a lighthouse in a storm", "model": "gpt-image-1"}

    if is_async:
        await _client(is_async).images.generate(**request)
    else:
        _client(is_async).images.generate(**request)

    attributes = _image_span_attributes(in_memory_span_exporter, request)
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-image-1"
    _pop_image_token_counts(attributes)
    if expected_url:
        assert attributes.pop(_output_image()) == expected_url
    assert attributes == {}


@pytest.mark.parametrize("is_async", [False, True])
async def test_image_edit_records_the_source_the_mask_and_every_result(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/edits")).mock(
        return_value=Response(
            status_code=200,
            json={
                "created": 1,
                "data": [
                    {"url": "https://example.com/edited-0.png"},
                    {"url": "https://example.com/edited-1.png"},
                ],
            },
        )
    )

    call = _client(is_async).images.edit(
        image=("source.webp", _WEBP_BYTES, "image/webp"),
        mask=("mask.png", _PNG_BYTES, "image/png"),
        prompt="remove the background",
    )
    if is_async:
        await call

    attributes = _image_span_attributes(
        in_memory_span_exporter,
        {"prompt": "remove the background"},
    )
    assert attributes.pop(_input_image(0)) == _data_url("image/webp", _WEBP_BYTES)
    assert attributes.pop(_input_image(1)) == _data_url("image/png", _PNG_BYTES)
    assert attributes.pop(_output_image(0)) == "https://example.com/edited-0.png"
    assert attributes.pop(_output_image(1)) == "https://example.com/edited-1.png"
    assert attributes == {}


def test_image_edit_records_every_image_in_an_array(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/edits")).mock(
        return_value=Response(
            status_code=200,
            json={"created": 1, "data": [{"url": "https://example.com/edited.png"}]},
        )
    )

    _client(False).images.edit(
        image=[("first.png", _PNG_BYTES), ("second.jpg", _JPEG_BYTES)],
        prompt="combine these",
    )

    attributes = _image_span_attributes(in_memory_span_exporter, {"prompt": "combine these"})
    assert attributes.pop(_input_image(0)) == _data_url("image/png", _PNG_BYTES)
    assert attributes.pop(_input_image(1)) == _data_url("image/jpeg", _JPEG_BYTES)
    assert attributes.pop(_output_image()) == "https://example.com/edited.png"
    assert attributes == {}


def test_image_edit_reads_an_image_given_as_a_path(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    tmp_path: Path,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/edits")).mock(
        return_value=Response(
            status_code=200,
            json={"created": 1, "data": [{"url": "https://example.com/edited.webp"}]},
        )
    )
    source_path = tmp_path / "source.webp"
    source_path.write_bytes(_WEBP_BYTES)

    _client(False).images.edit(image=source_path, prompt="remove the background")

    attributes = _image_span_attributes(
        in_memory_span_exporter,
        {"prompt": "remove the background"},
    )
    assert attributes.pop(_input_image()) == _data_url("image/webp", _WEBP_BYTES)
    assert attributes.pop(_output_image()) == "https://example.com/edited.webp"
    assert attributes == {}


def test_image_variation_records_raw_bytes_input_and_base64_output(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/variations")).mock(
        return_value=Response(
            status_code=200,
            json={"created": 1, "data": [{"b64_json": "dmFyaWF0aW9u"}]},
        )
    )

    _client(False).images.create_variation(image=_PNG_BYTES, response_format="b64_json")

    attributes = _image_span_attributes(in_memory_span_exporter, {"response_format": "b64_json"})
    assert attributes.pop(_input_image()) == _data_url("image/png", _PNG_BYTES)
    assert attributes.pop(_output_image()) == "data:image/png;base64,dmFyaWF0aW9u"
    assert attributes == {}


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("endpoint", "event", "call", "expected_request", "expected_input_url"),
    [
        pytest.param(
            "images/generations",
            {
                "type": "image_generation.completed",
                "b64_json": "c3RyZWFtZWQ=",
                "output_format": "webp",
            },
            lambda client: client.images.generate(prompt="a lighthouse", stream=True),
            {"prompt": "a lighthouse", "stream": True},
            None,
            id="generation",
        ),
        pytest.param(
            "images/edits",
            {"type": "image_edit.completed", "b64_json": "ZWRpdGVk", "output_format": "jpeg"},
            lambda client: client.images.edit(image=_PNG_BYTES, prompt="edit this", stream=True),
            {"prompt": "edit this", "stream": True},
            _data_url("image/png", _PNG_BYTES),
            id="edit",
        ),
    ],
)
async def test_streaming_records_the_completed_image(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
    endpoint: str,
    event: Mapping[str, str],
    call: Callable[[Any], Any],
    expected_request: Mapping[str, Any],
    expected_input_url: str | None,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, endpoint)).mock(
        return_value=Response(
            status_code=200,
            text=f"data: {json.dumps(event)}\n\n",
            headers={"content-type": "text/event-stream"},
        )
    )

    stream = call(_client(is_async))
    if is_async:
        async for _ in await stream:
            pass
    else:
        for _ in stream:
            pass

    attributes = _image_span_attributes(in_memory_span_exporter, expected_request)
    assert attributes.pop(_output_image()) == (
        f"data:image/{event['output_format']};base64,{event['b64_json']}"
    )
    if expected_input_url:
        assert attributes.pop(_input_image()) == expected_input_url
    assert attributes == {}


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("endpoint", "event_type", "call", "expected_request", "expected_input_url"),
    [
        pytest.param(
            "images/generations",
            "image_generation.completed",
            lambda client: client.images.generate(
                prompt="a lighthouse", model="gpt-image-1", stream=True
            ),
            {"prompt": "a lighthouse", "model": "gpt-image-1", "stream": True},
            None,
            id="generation",
        ),
        pytest.param(
            "images/edits",
            "image_edit.completed",
            lambda client: client.images.edit(
                image=_PNG_BYTES, prompt="edit this", model="gpt-image-1", stream=True
            ),
            {"prompt": "edit this", "model": "gpt-image-1", "stream": True},
            _data_url("image/png", _PNG_BYTES),
            id="edit",
        ),
    ],
)
async def test_streaming_records_the_completed_event_token_counts(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
    endpoint: str,
    event_type: str,
    call: Callable[[Any], Any],
    expected_request: Mapping[str, Any],
    expected_input_url: str | None,
) -> None:
    event = {
        "type": event_type,
        "b64_json": "c3RyZWFtZWQ=",
        "output_format": "png",
        "usage": _IMAGE_USAGE,
    }
    respx_mock.post(urljoin(_OPENAI_BASE_URL, endpoint)).mock(
        return_value=Response(
            status_code=200,
            text=f"data: {json.dumps(event)}\n\n",
            headers={"content-type": "text/event-stream"},
        )
    )

    stream = call(_client(is_async))
    if is_async:
        async for _ in await stream:
            pass
    else:
        for _ in stream:
            pass

    attributes = _image_span_attributes(in_memory_span_exporter, expected_request)
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-image-1"
    _pop_image_token_counts(attributes)
    assert attributes.pop(_output_image()) == "data:image/png;base64,c3RyZWFtZWQ="
    if expected_input_url:
        assert attributes.pop(_input_image()) == expected_input_url
    assert attributes == {}


@pytest.mark.parametrize(
    ("config", "expected_input_image", "expected_output_image"),
    [
        pytest.param(
            TraceConfig(hide_inputs=True),
            None,
            "data:image/png;base64,b3V0cHV0",
            id="hide-inputs",
        ),
        pytest.param(
            TraceConfig(hide_input_images=True),
            None,
            "data:image/png;base64,b3V0cHV0",
            id="hide-input-images",
        ),
        pytest.param(
            TraceConfig(hide_outputs=True),
            _data_url("image/png", _PNG_BYTES),
            None,
            id="hide-outputs",
        ),
        pytest.param(
            TraceConfig(base64_image_max_length=1),
            REDACTED_VALUE,
            REDACTED_VALUE,
            id="base64-limit",
        ),
    ],
)
def test_image_attributes_respect_trace_config(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with_config: Callable[[TraceConfig], None],
    config: TraceConfig,
    expected_input_image: str | None,
    expected_output_image: str | None,
) -> None:
    instrument_with_config(config)
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/edits")).mock(
        return_value=Response(
            status_code=200,
            json={"created": 1, "data": [{"b64_json": "b3V0cHV0"}]},
        )
    )

    _client(False).images.edit(
        image=_PNG_BYTES,
        prompt="edit this",
        response_format="b64_json",
    )

    span = _openinference_span(in_memory_span_exporter)
    assert span.status.is_ok
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.get(_input_image()) == expected_input_image
    assert attributes.get(_output_image()) == expected_output_image


def test_responses_image_generation_records_completed_results_only(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "responses")).mock(
        return_value=Response(
            status_code=200,
            json={
                "id": "resp_123",
                "status": "completed",
                "object": "response",
                "model": "gpt-image-1",
                "usage": None,
                "output": [
                    {"id": "ig_1", "type": "image_generation_call", "status": "failed"},
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Generated two images.",
                                "annotations": [],
                            }
                        ],
                    },
                    {
                        "id": "ig_2",
                        "type": "image_generation_call",
                        "status": "completed",
                        "result": "c2Vjb25k",
                    },
                    {
                        "id": "ig_3",
                        "type": "image_generation_call",
                        "status": "completed",
                        "result": "dGhpcmQ=",
                    },
                ],
            },
        )
    )
    image_tool = {"type": "image_generation", "output_format": "webp"}
    request = {
        "input": "Draw two lighthouses",
        "model": "gpt-image-1",
        "tools": [image_tool],
    }

    _client(False).responses.create(**request)

    span = _openinference_span(in_memory_span_exporter, "Response")
    assert span.status.is_ok
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == (
        OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert attributes.pop(SERVER_ADDRESS) == "api.openai.com"
    assert attributes.pop(SERVER_PORT) == 443
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert json.loads(cast(str, attributes.pop(SpanAttributes.INPUT_VALUE))) == request
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert json.loads(cast(str, attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "model": "gpt-image-1"
    }
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-image-1"
    assert attributes.pop("llm.input_messages.1.message.role") == "user"
    assert attributes.pop("llm.input_messages.1.message.content") == "Draw two lighthouses"
    assert attributes.pop("llm.output_messages.1.message.role") == "assistant"
    assert attributes.pop("llm.output_messages.1.message.contents.0.message_content.type") == "text"
    assert attributes.pop("llm.output_messages.1.message.contents.0.message_content.text") == (
        "Generated two images."
    )
    assert json.loads(cast(str, attributes.pop("llm.tools.0.tool.json_schema"))) == image_tool
    # The images are only recorded on output.images.*, where base64_image_max_length applies
    output_value = json.loads(cast(str, attributes.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_value["id"] == "resp_123"
    assert [item for item in output_value["output"] if item["type"] != "message"] == [
        {"id": "ig_1", "type": "image_generation_call", "status": "failed"},
        {"id": "ig_2", "type": "image_generation_call", "status": "completed"},
        {"id": "ig_3", "type": "image_generation_call", "status": "completed"},
    ]
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    # The failed call is skipped, and the two results that came back are numbered
    # from zero rather than by their position in the output list.
    assert attributes.pop(_output_image(0)) == "data:image/webp;base64,c2Vjb25k"
    assert attributes.pop(_output_image(1)) == "data:image/webp;base64,dGhpcmQ="
    assert attributes == {}


_IMAGE_RESPONSE = {
    "id": "resp_456",
    "status": "completed",
    "object": "response",
    "model": "gpt-image-1",
    "usage": None,
    "output": [
        {
            "id": "ig_1",
            "type": "image_generation_call",
            "status": "completed",
            "result": "aW1hZ2U=",
            "output_format": "png",
        },
        {"id": "ig_2", "type": "image_generation_call", "status": "failed", "result": None},
    ],
}


@pytest.mark.parametrize("is_async", [False, True])
async def test_streamed_responses_image_generation_leaves_results_out_of_output_value(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
) -> None:
    event = {"type": "response.completed", "sequence_number": 0, "response": _IMAGE_RESPONSE}
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "responses")).mock(
        return_value=Response(
            status_code=200,
            text=f"event: response.completed\ndata: {json.dumps(event)}\n\n",
            headers={"content-type": "text/event-stream"},
        )
    )

    stream = _client(is_async).responses.create(
        input="Draw a lighthouse",
        model="gpt-image-1",
        tools=[{"type": "image_generation"}],
        stream=True,
    )
    if is_async:
        async for _ in await stream:
            pass
    else:
        for _ in stream:
            pass

    span = _openinference_span(in_memory_span_exporter, "Response")
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    output_value = json.loads(cast(str, attributes[SpanAttributes.OUTPUT_VALUE]))
    assert output_value["output"] == [
        {
            "id": "ig_1",
            "type": "image_generation_call",
            "status": "completed",
            "output_format": "png",
        },
        {"id": "ig_2", "type": "image_generation_call", "status": "failed"},
    ]
    assert attributes[_output_image()] == "data:image/png;base64,aW1hZ2U="


def test_responses_replayed_image_generation_results_are_left_out_of_input_value(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "responses")).mock(
        return_value=Response(status_code=200, json={**_IMAGE_RESPONSE, "output": []})
    )
    replayed_image = {
        "id": "ig_1",
        "type": "image_generation_call",
        "status": "completed",
        "result": "aW1hZ2U=",
    }
    request = {
        "input": [
            {"role": "user", "content": "Draw a lighthouse"},
            replayed_image,
            {"role": "user", "content": "Make it darker"},
        ],
        "model": "gpt-image-1",
        "tools": [{"type": "image_generation"}],
    }

    _client(False).responses.create(**request)

    span = _openinference_span(in_memory_span_exporter, "Response")
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert json.loads(cast(str, attributes[SpanAttributes.INPUT_VALUE])) == {
        **request,
        "input": [
            {"role": "user", "content": "Draw a lighthouse"},
            {"id": "ig_1", "type": "image_generation_call", "status": "completed"},
            {"role": "user", "content": "Make it darker"},
        ],
    }
    # The request sent to OpenAI keeps the image
    sent = json.loads(respx_mock.calls.last.request.content)
    assert sent["input"][1]["result"] == "aW1hZ2U="
    assert replayed_image["result"] == "aW1hZ2U="


def test_responses_item_format_wins_over_the_requested_tool_format() -> None:
    image_call = SimpleNamespace(
        type="image_generation_call",
        result="aW1hZ2U=",
        output_format="jpeg",
    )

    attributes = dict(
        _ResponsesApiAttributes._get_attributes_from_response_output_item(
            image_call,
            image_format="webp",
        )
    )

    assert attributes == {_output_image(): "data:image/jpeg;base64,aW1hZ2U="}


def test_paginated_responses_are_not_mistaken_for_images(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.get(urljoin(_OPENAI_BASE_URL, "models")).mock(
        return_value=Response(
            status_code=200,
            json={
                "object": "list",
                "data": [{"id": "gpt-4o", "object": "model", "created": 1, "owned_by": "openai"}],
            },
        )
    )

    _client(False).models.list()

    span = _openinference_span(in_memory_span_exporter, "SyncPage[Model]")
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert not [key for key in attributes if key.startswith(SpanAttributes.OUTPUT_IMAGES)]


def test_images_response_from_another_module_keeps_compatibility() -> None:
    class ImagesResponse:
        data = [{"b64_json": "aW1hZ2U="}]
        output_format = "jpeg"

    openai = import_module("openai")
    attributes = dict(
        _ResponseAttributesExtractor(openai).get_attributes_from_response(ImagesResponse(), {})
    )

    assert attributes == {_output_image(): "data:image/jpeg;base64,aW1hZ2U="}


@pytest.mark.parametrize("position", [0, 8, len(_PNG_BYTES)])
def test_image_files_leave_the_stream_where_they_found_it(position: int) -> None:
    source = BytesIO(_PNG_BYTES)
    source.seek(position)

    attributes = dict(get_attributes_from_image_files([("image", source)]))

    assert source.tell() == position
    assert attributes == {_input_image(): _data_url("image/png", _PNG_BYTES)}


@pytest.mark.parametrize("position", [0, 8, len(_PNG_BYTES)])
def test_image_files_rewind_the_stream_when_reading_fails(position: int) -> None:
    class FailingRead(BytesIO):
        def read(self, *args: Any, **kwargs: Any) -> bytes:
            super().read(1)
            raise OSError("read failed")

    source = FailingRead(_PNG_BYTES)
    source.seek(position)

    attributes = dict(get_attributes_from_image_files([("image", source)]))

    assert source.tell() == position
    assert attributes == {}


def test_image_files_that_cannot_be_read_leave_no_gap_in_the_indexes() -> None:
    class NonSeekable:
        def seekable(self) -> bool:
            return False

        def read(self) -> bytes:
            raise AssertionError("non-seekable input should not be read")

    attributes = dict(
        get_attributes_from_image_files([("image[]", NonSeekable()), ("image[]", _PNG_BYTES)])
    )

    assert attributes == {_input_image(): _data_url("image/png", _PNG_BYTES)}


@pytest.mark.parametrize("operation", ["generate", "edit"])
def test_async_images_support_trio(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    operation: str,
) -> None:
    endpoint = "generations" if operation == "generate" else "edits"
    respx_mock.post(urljoin(_OPENAI_BASE_URL, f"images/{endpoint}")).mock(
        return_value=Response(200, json={"created": 1, "data": [{"b64_json": "aW1hZ2U="}]}),
    )

    async def call() -> None:
        async with _client(True) as client:
            if operation == "generate":
                result = await client.images.generate(prompt="a lighthouse")
            else:
                result = await client.images.edit(image=_PNG_BYTES, prompt="a lighthouse")
            assert result.data[0].b64_json == "aW1hZ2U="

    anyio.run(call, backend="trio")

    attributes = _image_span_attributes(in_memory_span_exporter, {"prompt": "a lighthouse"})
    assert attributes.pop(_output_image()) == "data:image/png;base64,aW1hZ2U="
    if operation == "edit":
        assert attributes.pop(_input_image()) == _data_url("image/png", _PNG_BYTES)
    assert attributes == {}


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("position", [8, len(_PNG_BYTES)])
async def test_image_edit_records_the_complete_upload_from_a_seeked_stream(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
    position: int,
) -> None:
    route = respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/edits")).mock(
        return_value=Response(200, json={"created": 1, "data": [{"b64_json": "aW1hZ2U="}]}),
    )
    source = BytesIO(_PNG_BYTES)
    source.seek(position)
    call = _client(is_async).images.edit(image=("image.png", source), prompt="edit this")
    if is_async:
        await call

    assert _PNG_BYTES in route.calls.last.request.content
    attributes = _image_span_attributes(in_memory_span_exporter, {"prompt": "edit this"})
    assert attributes.pop(_input_image()) == _data_url("image/png", _PNG_BYTES)
    assert attributes.pop(_output_image()) == "data:image/png;base64,aW1hZ2U="
    assert attributes == {}


async def test_async_image_extraction_failure_does_not_fail_the_request(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_extraction(files: Any) -> Iterator[tuple[str, AttributeValue]]:
        raise RuntimeError("image extraction failed")

    monkeypatch.setattr(
        "openinference.instrumentation.openai._request.get_attributes_from_image_files",
        fail_extraction,
    )
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/edits")).mock(
        return_value=Response(200, json={"created": 1, "data": [{"b64_json": "aW1hZ2U="}]}),
    )

    async with _client(True) as client:
        result = await client.images.edit(image=_PNG_BYTES, prompt="edit this")

    assert result.data[0].b64_json == "aW1hZ2U="
    attributes = _image_span_attributes(in_memory_span_exporter, {"prompt": "edit this"})
    assert attributes.pop(_output_image()) == "data:image/png;base64,aW1hZ2U="
    assert attributes == {}


def test_hide_inputs_excludes_prompt_and_input_from_invocation_parameters(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with_config: Callable[[TraceConfig], None],
) -> None:
    """hide_inputs=True must not leak prompt/input through llm.invocation_parameters (#4556)."""
    instrument_with_config(TraceConfig(hide_inputs=True))
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "images/generations")).mock(
        return_value=Response(200, json={"created": 0, "data": [{"url": "http://example.com/a.png"}]}),
    )
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "moderations")).mock(
        return_value=Response(
            200,
            json={"id": "m", "model": "omni", "results": [{"flagged": False, "categories": {}, "category_scores": {}}]},
        ),
    )
    respx_mock.post(urljoin(_OPENAI_BASE_URL, "audio/speech")).mock(
        return_value=Response(200, content=b"abc", headers={"content-type": "audio/mpeg"}),
    )

    client = _client(False)
    client.images.generate(model="dall-e-3", prompt="my private prompt")
    client.moderations.create(input="my private prompt")
    client.audio.speech.create(model="tts-1", voice="alloy", input="my private prompt")

    llm_spans = [
        s
        for s in in_memory_span_exporter.get_finished_spans()
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    ]
    assert len(llm_spans) == 3
    for span in llm_spans:
        attrs = dict(span.attributes or {})
        assert attrs.get(SpanAttributes.INPUT_VALUE) == "__REDACTED__"
        inv_params = json.loads(cast(str, attrs.get(SpanAttributes.LLM_INVOCATION_PARAMETERS)))
        assert "prompt" not in inv_params
        assert "input" not in inv_params
        assert "my private prompt" not in json.dumps(inv_params)
