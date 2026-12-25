"""Regression tests for the OSS scanner findings in GitHub issue #4760.

Provider traffic is answered below litellm: embeddings and images through litellm's own
`mock_response`, chat completions and `litellm.anthropic.messages` (served by litellm's native
extension, which bypasses httpx and so VCR cassettes) through a local HTTP stub passed as
`api_base`.
"""

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple, cast

import litellm
import litellm.anthropic_interface as litellm_anthropic
import pytest
from litellm.types.utils import EmbeddingResponse, ImageResponse
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import (
    TraceConfig,
    get_attributes_from_context,
    suppress_tracing,
    using_attributes,
)
from openinference.instrumentation.litellm import LiteLLMInstrumentor
from openinference.semconv.trace import SpanAttributes

ANTHROPIC_MODEL = "anthropic/claude-3-haiku-20240307"
_MESSAGES = [{"role": "user", "content": "What is the answer?"}]


@pytest.fixture
def instrument(tracer_provider: TracerProvider) -> None:
    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)


@pytest.fixture
def instrument_hiding_images(tracer_provider: TracerProvider) -> None:
    LiteLLMInstrumentor().instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_input_images=True)
    )


def _attributes(span: ReadableSpan) -> Dict[str, AttributeValue]:
    return dict(cast(Mapping[str, AttributeValue], span.attributes))


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, [span.name for span in spans]
    return spans[0]


# --- Stub providers ---------------------------------------------------------------------------


@dataclass
class ProviderStub:
    """A local provider endpoint that answers every POST with whatever the test sets."""

    base_url: str = ""
    body: bytes = b""
    content_type: str = "application/json"
    requests: List[bytes] = field(default_factory=list)

    def reply_json(self, payload: Mapping[str, Any]) -> None:
        self.body = json.dumps(payload).encode()
        self.content_type = "application/json"

    def reply_sse(self, body: str) -> None:
        self.body = body.encode()
        self.content_type = "text/event-stream"

    def reply_events(self, events: Sequence[Mapping[str, Any]]) -> None:
        self.body = "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        ).encode()
        self.content_type = "text/event-stream"


@pytest.fixture
def provider_stub() -> Iterator[ProviderStub]:
    stub = ProviderStub()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            stub.requests.append(self.rfile.read(int(self.headers.get("content-length", 0))))
            self.send_response(200)
            self.send_header("content-type", stub.content_type)
            self.send_header("content-length", str(len(stub.body)))
            self.end_headers()
            self.wfile.write(stub.body)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    stub.base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield stub
    server.shutdown()
    server.server_close()
    thread.join()


def _anthropic_message(usage: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-haiku-20241022",
        "content": [{"type": "text", "text": "The answer is 42."}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": dict(usage),
    }


def _anthropic_events(message_start_usage: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "type": "message_start",
            "message": {
                **_anthropic_message(message_start_usage),
                "content": [],
                "stop_reason": None,
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "The answer"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": " is 42."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]


async def _acreate(stub: ProviderStub, **kwargs: Any) -> Any:
    kwargs.setdefault("messages", _MESSAGES)
    return await litellm_anthropic.messages.acreate(
        model=ANTHROPIC_MODEL,
        max_tokens=64,
        api_key="sk-ant-test",
        api_base=stub.base_url,
        **kwargs,
    )


def _openai_stream_events(reasoning_content: Any) -> str:
    # `reasoning_content` is a string in litellm's types, but a provider can send anything.
    deltas: List[Dict[str, Any]] = [
        {"role": "assistant", "content": "The"},
        {"reasoning_content": reasoning_content},
        {"content": " answer"},
        {},
    ]
    chunks = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": "stop" if index == len(deltas) - 1 else None,
                }
            ],
        }
        for index, delta in enumerate(deltas)
    ]
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


# --- ANT-2026-U5Z6ADU8: aembedding / aimage_generation under suppress_tracing -----------------


async def test_aembedding_under_suppress_tracing_returns_the_response(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
) -> None:
    with suppress_tracing():
        response = await litellm.aembedding(
            model="openai/text-embedding-ada-002",
            input=["hello"],
            mock_response=[0.1, 0.2, 0.3],
        )
    assert isinstance(response, EmbeddingResponse)
    assert in_memory_span_exporter.get_finished_spans() == ()


async def test_aimage_generation_under_suppress_tracing_returns_the_response(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
) -> None:
    with suppress_tracing():
        response = await litellm.aimage_generation(
            model="openai/dall-e-3",
            prompt="a cat",
            mock_response="https://example.com/cat.png",
        )
    assert isinstance(response, ImageResponse)
    assert in_memory_span_exporter.get_finished_spans() == ()


# --- ANT-2026-Y3MYI3NC: wrongly typed provider data must not escape into the caller -----------


def test_completion_stream_with_list_reasoning_content_yields_every_chunk(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
) -> None:
    provider_stub.reply_sse(_openai_stream_events(["step", "one"]))

    stream = litellm.completion(
        model="openai/gpt-4o-mini",
        messages=_MESSAGES,
        stream=True,
        api_key="sk-test",
        api_base=provider_stub.base_url,
    )
    content = "".join(chunk.choices[0].delta.content or "" for chunk in stream)

    assert content == "The answer"
    span = _only_span(in_memory_span_exporter)
    assert span.name == "completion"
    assert span.status.status_code is StatusCode.OK
    assert _attributes(span)[SpanAttributes.OUTPUT_VALUE] == "The answer"


async def test_acompletion_stream_with_list_reasoning_content_yields_every_chunk(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
) -> None:
    provider_stub.reply_sse(_openai_stream_events(["step", "one"]))

    stream = await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=_MESSAGES,
        stream=True,
        api_key="sk-test",
        api_base=provider_stub.base_url,
    )
    content = ""
    async for chunk in stream:
        content += chunk.choices[0].delta.content or ""

    assert content == "The answer"
    span = _only_span(in_memory_span_exporter)
    assert span.name == "acompletion"
    assert span.status.status_code is StatusCode.OK
    assert _attributes(span)[SpanAttributes.OUTPUT_VALUE] == "The answer"


async def test_anthropic_messages_with_string_token_counts_returns_the_response(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
) -> None:
    provider_stub.reply_json(_anthropic_message({"input_tokens": "10", "output_tokens": "5"}))

    response = await _acreate(provider_stub)

    assert response["content"][0]["text"] == "The answer is 42."
    assert _only_span(in_memory_span_exporter).name == "messages.create"


async def test_anthropic_messages_stream_with_string_token_counts_yields_every_event(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
) -> None:
    provider_stub.reply_events(_anthropic_events({"input_tokens": "8", "output_tokens": "1"}))

    stream = await _acreate(provider_stub, stream=True)
    events = [event async for event in stream]

    assert b"message_stop" in events[-1]
    assert _only_span(in_memory_span_exporter).name == "messages.create"


# --- ANT-2026-5MA1D4ER: the anthropic.messages stream must not leave its span current --------


async def test_anthropic_messages_stream_span_is_not_current_between_chunks(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
) -> None:
    provider_stub.reply_events(_anthropic_events({"input_tokens": 8, "output_tokens": 1}))

    stream = await _acreate(provider_stub, stream=True)
    await stream.__anext__()

    assert not trace_api.get_current_span().get_span_context().is_valid
    async for _ in stream:
        pass


async def test_anthropic_messages_stream_finished_after_the_attribute_block_does_not_leak_it(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
) -> None:
    provider_stub.reply_events(_anthropic_events({"input_tokens": 8, "output_tokens": 1}))

    with using_attributes(session_id="session-of-alice", user_id="alice"):
        stream = await _acreate(provider_stub, stream=True)
        await stream.__anext__()
    async for _ in stream:
        pass

    # Whatever runs next on this task, like the next request a worker serves, must start clean.
    assert not trace_api.get_current_span().get_span_context().is_valid
    assert dict(get_attributes_from_context()) == {}
    assert context_api.get_value("openinference.session.id") is None


# --- ANT-2026-52AR6WQ2: hide_input_images must cover images inside tool results --------------

_DIRECT_IMAGE = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "DIRECTIMAGEBASE64"},
}
_TOOL_IMAGE = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "TOOLIMAGEBASE64"},
}


def _tool_result_conversation(*, mixed: bool) -> List[Dict[str, Any]]:
    tool_result: Dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": "toolu_01",
        "content": [{"type": "text", "text": "screenshot"}, _TOOL_IMAGE],
    }
    result_blocks = (
        [tool_result, {"type": "text", "text": "Describe it."}] if mixed else [tool_result]
    )
    return [
        {"role": "user", "content": [{"type": "text", "text": "Look."}, _DIRECT_IMAGE]},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_01", "name": "screenshot", "input": {}},
            ],
        },
        {"role": "user", "content": result_blocks},
    ]


@pytest.mark.parametrize("mixed", [False, True], ids=["only_tool_result", "tool_result_and_text"])
async def test_anthropic_messages_tool_result_image_is_hidden_with_hide_input_images(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_hiding_images: None,
    provider_stub: ProviderStub,
    mixed: bool,
) -> None:
    provider_stub.reply_json(_anthropic_message({"input_tokens": 10, "output_tokens": 5}))

    await _acreate(provider_stub, messages=_tool_result_conversation(mixed=mixed))

    attributes = {
        key: str(value) for key, value in _attributes(_only_span(in_memory_span_exporter)).items()
    }
    assert any(key.startswith(f"{SpanAttributes.LLM_INPUT_MESSAGES}.") for key in attributes)
    assert SpanAttributes.INPUT_VALUE in attributes
    # The image the user attached directly is hidden ...
    assert not [key for key, value in attributes.items() if "DIRECTIMAGEBASE64" in value]
    # ... and so must be the one a tool returned, in every attribute.
    assert not [key for key, value in attributes.items() if "TOOLIMAGEBASE64" in value]


def _responses_payload() -> Dict[str, Any]:
    return {
        "id": "resp_01",
        "object": "response",
        "created_at": 1772012628,
        "status": "completed",
        "model": "gpt-4.1-2025-04-14",
        "output": [
            {
                "id": "msg_01",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Done.", "annotations": [], "logprobs": []}
                ],
            }
        ],
        "parallel_tool_calls": True,
        "tools": [],
        "usage": {
            "input_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 2,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 7,
        },
    }


def test_responses_replayed_image_generation_call_is_hidden_with_hide_input_images(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_hiding_images: None,
    provider_stub: ProviderStub,
) -> None:
    provider_stub.reply_json(_responses_payload())

    litellm.responses(
        model="openai/gpt-4.1",
        api_key="sk-test",
        api_base=provider_stub.base_url,
        input=[
            {"role": "user", "content": "Draw a cat."},
            {
                "type": "image_generation_call",
                "id": "ig_01",
                "status": "completed",
                "result": "GENERATEDIMAGEBASE64",
            },
            {"role": "user", "content": "Make it bigger."},
        ],
    )

    attributes = {
        key: str(value) for key, value in _attributes(_only_span(in_memory_span_exporter)).items()
    }
    assert any(key.startswith(f"{SpanAttributes.LLM_INPUT_MESSAGES}.") for key in attributes)
    assert SpanAttributes.INPUT_VALUE in attributes
    assert not [key for key, value in attributes.items() if "GENERATEDIMAGEBASE64" in value]


# --- ANT-2026-HS45NQDL: credentials under other names and nested ones stay out of the spans ---

_MCP_TOOL = {
    "type": "mcp",
    "server_label": "docs",
    "server_url": "https://mcp.example.com/sse",
    "headers": {"Authorization": "Bearer mcp-header-secret"},
    "authorization": "mcp-authorization-secret",
}

_CREDENTIAL_ARGUMENTS: Dict[str, Tuple[Dict[str, Any], str]] = {
    "fallbacks": (
        {"fallbacks": [{"model": "gpt-4o", "api_key": "sk-fallback-secret"}]},
        "sk-fallback-secret",
    ),
    "token": ({"token": "watsonx-token-secret"}, "watsonx-token-secret"),
    "azure_password": ({"azure_password": "azure-password-secret"}, "azure-password-secret"),
    "secret_fields": (
        {"secret_fields": {"raw_headers": {"authorization": "Bearer sk-proxy-caller"}}},
        "sk-proxy-caller",
    ),
    "langfuse_secret_key": ({"langfuse_secret_key": "lf-sk-secret"}, "lf-sk-secret"),
}


def _assert_no_secret_in_any_attribute(exporter: InMemorySpanExporter, secret: str) -> None:
    spans = exporter.get_finished_spans()
    assert spans, "no span was exported"
    leaking = {
        f"{span.name}: {key}": str(value)[:120]
        for span in spans
        for key, value in _attributes(span).items()
        if secret in str(value)
    }
    assert not leaking


@pytest.mark.parametrize("argument", list(_CREDENTIAL_ARGUMENTS))
def test_completion_does_not_record_credentials_under_other_names(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    argument: str,
) -> None:
    arguments, secret = _CREDENTIAL_ARGUMENTS[argument]

    litellm.completion(
        model="openai/gpt-4o-mini", messages=_MESSAGES, mock_response="The answer", **arguments
    )

    _assert_no_secret_in_any_attribute(in_memory_span_exporter, secret)


@pytest.mark.parametrize("argument", list(_CREDENTIAL_ARGUMENTS))
def test_embedding_does_not_record_credentials_under_other_names(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    argument: str,
) -> None:
    arguments, secret = _CREDENTIAL_ARGUMENTS[argument]

    litellm.embedding(
        model="openai/text-embedding-ada-002",
        input=["hello"],
        mock_response=[0.1, 0.2, 0.3],
        **arguments,
    )

    _assert_no_secret_in_any_attribute(in_memory_span_exporter, secret)


@pytest.mark.parametrize("argument", list(_CREDENTIAL_ARGUMENTS))
async def test_anthropic_messages_does_not_record_credentials_under_other_names(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
    argument: str,
) -> None:
    arguments, secret = _CREDENTIAL_ARGUMENTS[argument]
    provider_stub.reply_json(_anthropic_message({"input_tokens": 10, "output_tokens": 5}))

    await _acreate(provider_stub, **arguments)

    _assert_no_secret_in_any_attribute(in_memory_span_exporter, secret)


@pytest.mark.parametrize("secret", ["mcp-header-secret", "mcp-authorization-secret"])
def test_completion_does_not_record_credentials_in_tool_definitions(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    secret: str,
) -> None:
    litellm.completion(
        model="openai/gpt-4o-mini",
        messages=_MESSAGES,
        mock_response="The answer",
        tools=[_MCP_TOOL],
    )

    _assert_no_secret_in_any_attribute(in_memory_span_exporter, secret)


@pytest.mark.parametrize("secret", ["mcp-header-secret", "mcp-authorization-secret"])
async def test_anthropic_messages_does_not_record_credentials_in_tool_definitions(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
    provider_stub: ProviderStub,
    secret: str,
) -> None:
    provider_stub.reply_json(_anthropic_message({"input_tokens": 10, "output_tokens": 5}))

    await _acreate(provider_stub, tools=[_MCP_TOOL])

    _assert_no_secret_in_any_attribute(in_memory_span_exporter, secret)


def test_completion_keeps_parameters_that_are_not_credentials(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: None,
) -> None:
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "login",
            "schema": {
                "type": "object",
                "properties": {"password": {"type": "string"}, "api_key": {"type": "string"}},
            },
        },
    }

    litellm.completion(
        model="openai/gpt-4o-mini",
        messages=_MESSAGES,
        mock_response="The answer",
        max_tokens=64,
        input_cost_per_token=0.5,
        response_format=response_format,
    )

    invocation_parameters = json.loads(
        cast(
            str,
            _attributes(_only_span(in_memory_span_exporter))[
                SpanAttributes.LLM_INVOCATION_PARAMETERS
            ],
        )
    )
    assert invocation_parameters["max_tokens"] == 64
    assert invocation_parameters["input_cost_per_token"] == 0.5
    assert invocation_parameters["response_format"] == response_format
