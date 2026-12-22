"""Regression tests for GitHub issue #4766 (Anthropic OSS Scanner findings for openai-agents).

One group of tests per finding, so each fix can be checked on its own:

* ANT-2026-YUI4W1YP: `hide_input_images` leaves image data URLs in `input.value` and in tool
  `message.content`.
* ANT-2026-0KG0B7QU: the realtime endpoint's `session.created` id becomes `session.id`.
* ANT-2026-RKQBL6GZ: realtime audio buffers grow without a cap and are filled even when hidden.
* ANT-2026-J00A20Y1: pydantic serializer warnings quote model output on the app's stderr.
"""

from __future__ import annotations

import base64
import json
import warnings
from typing import Any, Optional, cast

import pytest
from agents.tracing.span_data import GenerationSpanData, ResponseSpanData
from openai._models import construct_type_unchecked
from openai.types.responses import (
    Response,
    ResponseComputerToolCallOutputScreenshot,
)
from opentelemetry import trace as trace_api
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.openai_agents._processor import OpenInferenceTracingProcessor
from openinference.instrumentation.openai_agents._realtime import (
    _AUDIO_KIND,
    _USER_KIND,
    _dispatch_raw,
    _RealtimeSessionState,
)
from openinference.semconv.trace import SpanAttributes

_TRACE_ID = "trace_4766"
_STARTED_AT = "2020-01-01T00:00:00+00:00"
_ENDED_AT = "2020-01-01T00:00:01+00:00"


class _FakeTrace:
    def __init__(self) -> None:
        self.trace_id = _TRACE_ID
        self.name = "Agent workflow"


class _FakeSpan:
    def __init__(self, span_id: str, span_data: Any) -> None:
        self.span_id = span_id
        self.parent_id = None
        self.span_data = span_data
        self.trace_id = _TRACE_ID
        self.started_at = _STARTED_AT
        self.ended_at = _ENDED_AT
        self.error: Optional[dict[str, Any]] = None


def _make_processor(
    config: Optional[TraceConfig] = None,
) -> tuple[OpenInferenceTracingProcessor, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = trace_sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = OITracer(provider.get_tracer(__name__), config=config or TraceConfig())
    return OpenInferenceTracingProcessor(tracer), exporter  # type: ignore[arg-type]


def _export_span_data(span_data: Any, config: Optional[TraceConfig] = None) -> list[ReadableSpan]:
    """Run one SDK span data object through the processor and return the finished spans."""
    processor, exporter = _make_processor(config)
    trace = _FakeTrace()
    span = _FakeSpan("span-1", span_data)
    processor.on_trace_start(trace)  # type: ignore[arg-type]
    processor.on_span_start(span)  # type: ignore[arg-type]
    processor.on_span_end(span)  # type: ignore[arg-type]
    processor.on_trace_end(trace)  # type: ignore[arg-type]
    return list(exporter.get_finished_spans())


def _llm_attributes(spans: list[ReadableSpan]) -> dict[str, Any]:
    llm_spans = [
        s
        for s in spans
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    ]
    assert len(llm_spans) == 1
    return dict(llm_spans[0].attributes or {})


def _text_response(text: str = "ok") -> Response:
    return Response.model_validate(
        {
            "id": "resp-1",
            "created_at": 0.0,
            "model": "gpt-4o-mini",
            "object": "response",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "id": "m1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
        }
    )


# --- ANT-2026-YUI4W1YP: hide_input_images ----------------------------------------------

_IMAGE_PAYLOAD = base64.b64encode(b"secret-photo-bytes-4766").decode()
_IMAGE_URL = f"data:image/png;base64,{_IMAGE_PAYLOAD}"


def _assert_image_hidden_only_when_configured(span_data_factory: Any) -> None:
    # Control: with default masking the image is exported, so the payload is really
    # reaching the span attributes and the hidden case below is a meaningful check.
    default_attrs = _llm_attributes(_export_span_data(span_data_factory()))
    assert _IMAGE_PAYLOAD in json.dumps(default_attrs)

    hidden_attrs = _llm_attributes(
        _export_span_data(span_data_factory(), TraceConfig(hide_input_images=True))
    )
    leaking = {k: v for k, v in hidden_attrs.items() if _IMAGE_PAYLOAD in json.dumps(v)}
    assert not leaking, f"hide_input_images=True still exported the image under: {sorted(leaking)}"


def test_hide_input_images_covers_user_message_image_in_response_input_value() -> None:
    def span_data() -> ResponseSpanData:
        return ResponseSpanData(
            input=cast(
                Any,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "What is in this photo?"},
                            {"type": "input_image", "image_url": _IMAGE_URL, "detail": "auto"},
                        ],
                    }
                ],
            ),
            response=_text_response(),
        )

    _assert_image_hidden_only_when_configured(span_data)


@pytest.mark.parametrize("output_type", ["function_call_output", "custom_tool_call_output"])
def test_hide_input_images_covers_tool_image_output(output_type: str) -> None:
    def span_data() -> ResponseSpanData:
        return ResponseSpanData(
            input=cast(
                Any,
                [
                    {"role": "user", "content": "Take a screenshot."},
                    {
                        "type": output_type,
                        "call_id": "call-1",
                        "output": [{"type": "input_image", "image_url": _IMAGE_URL}],
                    },
                ],
            ),
            response=_text_response(),
        )

    _assert_image_hidden_only_when_configured(span_data)


def test_hide_input_images_covers_chat_completions_image_url_part() -> None:
    def span_data() -> GenerationSpanData:
        return GenerationSpanData(
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this photo?"},
                        {"type": "image_url", "image_url": {"url": _IMAGE_URL}},
                    ],
                }
            ],
            output=[{"role": "assistant", "content": "A cat."}],
            model="gpt-4o-mini",
        )

    _assert_image_hidden_only_when_configured(span_data)


def test_tool_image_output_is_recorded_as_structured_image_content() -> None:
    span_data = ResponseSpanData(
        input=cast(
            Any,
            [
                {"role": "user", "content": "Take a screenshot."},
                {
                    "type": "function_call_output",
                    "call_id": "call-1",
                    "output": [
                        {"type": "input_text", "text": "Here it is"},
                        {"type": "input_image", "image_url": _IMAGE_URL, "detail": "auto"},
                    ],
                },
            ],
        ),
    )
    attributes = _llm_attributes(_export_span_data(span_data))
    assert attributes.pop("llm.input_messages.1.message.role") == "user"
    assert attributes.pop("llm.input_messages.1.message.content") == "Take a screenshot."
    assert attributes.pop("llm.input_messages.2.message.role") == "tool"
    assert attributes.pop("llm.input_messages.2.message.tool_call_id") == "call-1"
    assert attributes.pop("llm.input_messages.2.message.contents.1.message_content.type") == "image"
    assert (
        attributes.pop("llm.input_messages.2.message.contents.1.message_content.image.image.url")
        == _IMAGE_URL
    )
    stripped_output = [
        {"type": "input_text", "text": "Here it is"},
        {"type": "input_image", "detail": "auto"},
    ]
    assert json.loads(attributes.pop("llm.input_messages.2.message.content")) == stripped_output
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == [
        {"role": "user", "content": "Take a screenshot."},
        {"type": "function_call_output", "call_id": "call-1", "output": stripped_output},
    ]
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert not attributes


def test_chat_completions_image_url_part_is_recorded_as_structured_image_content() -> None:
    span_data = GenerationSpanData(
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this photo?"},
                    {"type": "image_url", "image_url": {"url": _IMAGE_URL, "detail": "auto"}},
                ],
            }
        ],
    )
    attributes = _llm_attributes(_export_span_data(span_data))
    assert attributes.pop("llm.input_messages.0.message.role") == "user"
    assert attributes.pop("llm.input_messages.0.message.contents.0.message_content.type") == "text"
    assert (
        attributes.pop("llm.input_messages.0.message.contents.0.message_content.text")
        == "What is in this photo?"
    )
    assert attributes.pop("llm.input_messages.0.message.contents.1.message_content.type") == "image"
    assert (
        attributes.pop("llm.input_messages.0.message.contents.1.message_content.image.image.url")
        == _IMAGE_URL
    )
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this photo?"},
                {"type": "image_url", "image_url": {"detail": "auto"}},
            ],
        }
    ]
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "openai"
    assert not attributes


# --- ANT-2026-0KG0B7QU: session.id taken from the realtime endpoint --------------------


def _realtime_state(
    tracer_provider: trace_api.TracerProvider, config: Optional[TraceConfig] = None
) -> _RealtimeSessionState:
    cfg = config or TraceConfig()
    tracer = OITracer(
        trace_api.get_tracer(__name__, tracer_provider=tracer_provider),
        config=cfg,
    )
    return _RealtimeSessionState(tracer, cfg)


def _raw_event(raw: dict[str, Any]) -> Any:
    class _Inner:
        data = raw

    class _Event:
        data = _Inner()

    return _Event()


def test_realtime_endpoint_session_id_is_not_used_as_session_id(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    state = _realtime_state(tracer_provider)
    _dispatch_raw(
        state,
        _raw_event({"type": "session.created", "session": {"id": "customer-1842"}}),
    )
    state.on_speech_started("item-1")
    state.on_user_transcript_completed("item-1", "Hello.")
    state.on_response_created("response-1", None)
    state.on_asst_transcript_done("response-1", "Hi.")
    state.on_response_done("response-1", None, None)
    state.on_session_close()

    spans = in_memory_span_exporter.get_finished_spans()
    assert {(s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) for s in spans} >= {
        _AUDIO_KIND,
        _USER_KIND,
        "LLM",
    }
    session_ids = {s.name: (s.attributes or {}).get(SpanAttributes.SESSION_ID) for s in spans}
    assert all(v is None for v in session_ids.values()), (
        f"session.id came from the endpoint's session.created: {session_ids}"
    )


# --- ANT-2026-RKQBL6GZ: unbounded realtime audio buffering -----------------------------

_CHUNK = b"\x01\x02" * 32 * 1024  # 64 KiB of PCM16
_CHUNKS = 160  # 10 MiB in one speech segment
# What can be exported is OPENINFERENCE_BASE64_AUDIO_MAX_LENGTH (32000) base64 chars,
# about 24 KB of audio. Allow generous headroom: the buffer must stay in that ballpark.
_BUFFER_BOUND_BYTES = 64 * 1024


def _user_audio_buf(state: _RealtimeSessionState) -> bytearray:
    turn = state._latest_turn
    assert turn is not None and turn.active_user is not None
    return turn.active_user.user_audio_buf


def _asst_audio_buf(state: _RealtimeSessionState, response_id: str) -> bytearray:
    response = state._response(response_id)
    assert response is not None
    return response.asst_audio_buf


@pytest.mark.parametrize("via", ["send_audio", "input_audio_buffer.append"])
def test_user_audio_buffer_is_bounded_within_one_speech_segment(
    via: str,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    state = _realtime_state(tracer_provider)
    state.on_speech_started("item-1")
    chunk_b64 = base64.b64encode(_CHUNK).decode()
    for _ in range(_CHUNKS):
        if via == "send_audio":
            state.on_send_audio(_CHUNK)
        else:
            _dispatch_raw(state, _raw_event({"type": via, "audio": chunk_b64}))

    held = len(_user_audio_buf(state))
    assert held <= _BUFFER_BOUND_BYTES, f"held {held} bytes of user audio in memory"

    # The exported audio is unaffected by the cap.
    state.on_user_audio_committed("item-1")
    state.on_session_close()
    (user_span,) = [
        s
        for s in in_memory_span_exporter.get_finished_spans()
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == _USER_KIND
    ]
    uri = (user_span.attributes or {})["input.audio.url"]
    assert isinstance(uri, str) and len(uri.split(";base64,", 1)[1]) == 32000


def test_assistant_audio_buffer_is_bounded_within_one_response(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    state = _realtime_state(tracer_provider)
    state.on_speech_started("item-1")
    state.on_response_created("response-1", "gpt-realtime")
    for _ in range(_CHUNKS):
        state.on_audio_delta("response-1", _CHUNK)

    held = len(_asst_audio_buf(state, "response-1"))
    assert held <= _BUFFER_BOUND_BYTES, f"held {held} bytes of model audio in memory"

    state.on_response_done("response-1", None, "gpt-realtime")
    state.on_session_close()
    (llm_span,) = [
        s
        for s in in_memory_span_exporter.get_finished_spans()
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    ]
    uri = (llm_span.attributes or {})["output.audio.url"]
    assert isinstance(uri, str) and len(uri.split(";base64,", 1)[1]) == 32000


def test_assistant_audio_buffer_is_released_after_the_response_finishes(
    tracer_provider: trace_api.TracerProvider,
) -> None:
    state = _realtime_state(tracer_provider)
    state.on_speech_started("item-1")
    state.on_response_created("response-1", "gpt-realtime")
    state.on_audio_delta("response-1", _CHUNK)
    response = state._response("response-1")
    assert response is not None
    state.on_response_done("response-1", None, "gpt-realtime")
    assert response.closed
    assert len(response.asst_audio_buf) == 0


@pytest.mark.parametrize("via", ["send_audio", "input_audio_buffer.append"])
@pytest.mark.parametrize("hide", ["config", "env"])
def test_hidden_user_audio_is_not_buffered(
    via: str,
    hide: str,
    tracer_provider: trace_api.TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = None
    if hide == "config":
        config = TraceConfig(hide_inputs=True)
    else:
        monkeypatch.setenv("OPENINFERENCE_HIDE_INPUT_AUDIO", "true")
    state = _realtime_state(tracer_provider, config)
    state.on_speech_started("item-1")
    chunk_b64 = base64.b64encode(_CHUNK).decode()
    for _ in range(8):
        if via == "send_audio":
            state.on_send_audio(_CHUNK)
        else:
            _dispatch_raw(state, _raw_event({"type": via, "audio": chunk_b64}))

    assert len(_user_audio_buf(state)) == 0


@pytest.mark.parametrize("hide", ["config", "env"])
def test_hidden_assistant_audio_is_not_buffered(
    hide: str,
    tracer_provider: trace_api.TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = None
    if hide == "config":
        config = TraceConfig(hide_outputs=True)
    else:
        monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUT_AUDIO", "true")
    state = _realtime_state(tracer_provider, config)
    state.on_speech_started("item-1")
    state.on_response_created("response-1", "gpt-realtime")
    for _ in range(8):
        state.on_audio_delta("response-1", _CHUNK)

    assert len(_asst_audio_buf(state, "response-1")) == 0


# --- ANT-2026-J00A20Y1: pydantic serializer warnings ------------------------------------

_SECRET = "account 9004, PIN 4417"


def _sdk_response(**overrides: Any) -> Response:
    """Build a Response the way the openai SDK does for a reply: without validation."""
    data: dict[str, Any] = {
        "id": "resp-1",
        "created_at": 0.0,
        "model": "gpt-4o-mini",
        "object": "response",
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "id": "m1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
    }
    data.update(overrides)
    response = construct_type_unchecked(value=data, type_=Response)
    assert isinstance(response, Response)
    return response


def _serializer_warnings(span_data: Any, config: TraceConfig) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _export_span_data(span_data, config)
    return [str(w.message) for w in caught if "Pydantic serializer warnings" in str(w.message)]


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            _sdk_response(
                output=[{"type": "brand_new_item_type", "id": "x1", "text": _SECRET}],
            ),
            id="output-item-newer-than-installed-openai",
        ),
        pytest.param(
            _sdk_response(temperature=_SECRET),
            id="invocation-parameter-with-mismatched-type",
        ),
    ],
)
def test_response_span_does_not_emit_pydantic_serializer_warnings(response: Response) -> None:
    config = TraceConfig(hide_outputs=True)
    emitted = _serializer_warnings(ResponseSpanData(response=response), config)
    assert not emitted, f"pydantic warned on the application's stderr: {emitted[0][:300]}"


def test_replayed_computer_screenshot_does_not_emit_pydantic_serializer_warnings() -> None:
    screenshot = ResponseComputerToolCallOutputScreenshot.model_construct(
        type="computer_screenshot",
        image_url={"unexpected": _SECRET},
    )
    span_data = ResponseSpanData(
        input=cast(
            Any,
            [{"type": "computer_call_output", "call_id": "call-1", "output": screenshot}],
        ),
        response=_sdk_response(),
    )
    emitted = _serializer_warnings(span_data, TraceConfig(hide_inputs=True))
    assert not emitted, f"pydantic warned on the application's stderr: {emitted[0][:300]}"
