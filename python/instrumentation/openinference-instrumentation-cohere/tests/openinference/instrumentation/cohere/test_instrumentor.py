import asyncio
import base64
import gc
import json
import struct
import threading
import time
import warnings
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Sequence, cast

import cohere
import pytest
from cohere.core.request_options import RequestOptions
from cohere.types import (
    ApiMeta,
    ApiMetaBilledUnits,
    ApiMetaTokens,
    AssistantMessageResponse,
    EmbedByTypeResponse,
    EmbedByTypeResponseEmbeddings,
    EmbedInput,
    Image,
    TextAssistantMessageResponseContentItem,
    TextEmbedContent,
    ToolCallV2,
    ToolCallV2Function,
    ToolV2,
    ToolV2Function,
    Usage,
    UsageTokens,
)
from cohere.v2.raw_client import AsyncRawV2Client, RawV2Client
from cohere.v2.types import (
    V2ChatResponse,
    V2RerankResponse,
    V2RerankResponseResultsItem,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util._importlib_metadata import entry_points

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    using_attributes,
    using_trace_config,
)
from openinference.instrumentation.cohere import CohereInstrumentor
from openinference.semconv.trace import (
    DocumentAttributes,
    EmbeddingAttributes,
    MessageAttributes,
    OpenInferenceSpanKindValues,
    RerankerAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)


def _text_response() -> V2ChatResponse:
    return V2ChatResponse(
        id="c-0",
        finish_reason="COMPLETE",
        message=AssistantMessageResponse(
            role="assistant",
            content=[
                TextAssistantMessageResponseContentItem(
                    type="text", text="The sky is blue because of Rayleigh scattering."
                )
            ],
        ),
        usage=Usage(tokens=UsageTokens(input_tokens=26, output_tokens=12)),
    )


def _tool_response() -> V2ChatResponse:
    return V2ChatResponse(
        id="c-1",
        finish_reason="TOOL_CALL",
        message=AssistantMessageResponse(
            role="assistant",
            content=[],
            tool_calls=[
                ToolCallV2(
                    id="call-1",
                    type="function",
                    function=ToolCallV2Function(
                        name="get_current_weather",
                        arguments=json.dumps({"city": "Paris"}),
                    ),
                )
            ],
        ),
        usage=Usage(tokens=UsageTokens(input_tokens=40, output_tokens=8)),
    )


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> TracerProvider:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


@pytest.fixture(autouse=True)
def instrument(tracer_provider: TracerProvider) -> Iterator[None]:
    CohereInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]
    yield
    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]


def _client() -> "cohere.ClientV2":
    return cohere.ClientV2(api_key="fake-key")


def _user_message(content: str) -> Any:
    # A plain dict, typed as Any so mypy accepts it where the SDK expects
    # typed message objects; the extractor must handle both forms.
    return {"role": "user", "content": content}


def _vector(value: Any) -> List[float]:
    assert isinstance(value, Sequence)
    return [float(component) for component in value]


def _rerank_response() -> V2RerankResponse:
    return V2RerankResponse(
        id="rerank-1",
        results=[
            V2RerankResponseResultsItem(index=1, relevance_score=0.95),
            V2RerankResponseResultsItem(index=0, relevance_score=0.4),
        ],
    )


def _raw_stream(events: "List[Any]") -> Any:
    """Build a stand-in for ``RawV2Client.chat_stream``.

    The raw client returns a context manager whose ``data`` is the event iterator;
    ``V2Client.chat_stream`` consumes it as ``with ... as r: yield from r.data``.
    """

    @contextmanager
    def _chat_stream(self: Any, **kwargs: Any) -> Iterator[Any]:
        yield SimpleNamespace(data=iter(events))

    return _chat_stream


def _raw_async_stream(events: "List[Any]") -> Any:
    """Async counterpart of :func:`_raw_stream`."""

    @asynccontextmanager
    async def _chat_stream(self: Any, **kwargs: Any) -> Any:
        async def _data() -> Any:
            for event in events:
                yield event

        yield SimpleNamespace(data=_data())

    return _chat_stream


def test_oitracer() -> None:
    assert isinstance(CohereInstrumentor()._tracer, OITracer)  # type: ignore[no-untyped-call,unused-ignore]


def test_entrypoint_for_opentelemetry_instrument() -> None:
    (entrypoint,) = entry_points(group="opentelemetry_instrumentor", name="cohere")
    assert isinstance(entrypoint.load()(), CohereInstrumentor)


def test_chat(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )

    response = _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
        temperature=0.1,
    )
    assert response.message.content

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    # Only parameters the caller actually set appear in the invocation parameters;
    # cohere's OMIT sentinel defaults must not leak in.
    assert json.loads(str(attrs[SpanAttributes.LLM_INVOCATION_PARAMETERS])) == {"temperature": 0.1}
    assert (
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"] == "user"
    )
    assert (
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "Why is the sky blue?"
    )
    assert "Rayleigh" in str(
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
    )
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 26
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 12
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 38
    assert SpanAttributes.INPUT_VALUE in attrs
    assert SpanAttributes.OUTPUT_VALUE in attrs


def test_chat_with_tool_call(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_tool_response())
    )

    tools: Any = [{"type": "function", "function": {"name": "get_current_weather"}}]
    _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("What is the weather in Paris?")],
        tools=tools,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "TOOL_CALL"
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    assert attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_ID}"] == "call-1"
    assert attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] == "get_current_weather"
    raw_args = str(attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"])
    assert json.loads(raw_args) == {"city": "Paris"}
    assert attrs["llm.tools.0.tool.json_schema"]


def test_chat_records_tool_result_message(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool result message links back to the call that produced it."""
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )

    messages: Any = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "tool", "tool_call_id": "call-1", "content": '{"temperature_c": 18}'},
    ]
    _client().chat(model="command-a-03-2025", messages=messages)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.1"
    assert attrs[f"{prefix}.{MessageAttributes.MESSAGE_ROLE}"] == "tool"
    assert attrs[f"{prefix}.{MessageAttributes.MESSAGE_TOOL_CALL_ID}"] == "call-1"


def test_chat_error_span_keeps_model_name(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed calls still carry the request attributes, including the model."""

    def _raise(self: Any, **k: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(RawV2Client, "chat", _raise)

    with pytest.raises(RuntimeError):
        _client().chat(
            model="command-a-03-2025",
            messages=[_user_message("Why is the sky blue?")],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert span.status.status_code == StatusCode.ERROR


async def test_async_chat(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _mock_chat(self: Any, **k: Any) -> Any:
        return SimpleNamespace(data=_text_response())

    monkeypatch.setattr(AsyncRawV2Client, "chat", _mock_chat)

    await cohere.AsyncClientV2(api_key="fake-key").chat(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 38


async def test_async_chat_cancellation_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _mock_chat(self: Any, **k: Any) -> Any:
        raise asyncio.CancelledError()

    monkeypatch.setattr(AsyncRawV2Client, "chat", _mock_chat)

    with pytest.raises(asyncio.CancelledError):
        await cohere.AsyncClientV2(api_key="fake-key").chat(
            model="command-a-03-2025",
            messages=[_user_message("Why is the sky blue?")],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert span.status.status_code == StatusCode.ERROR


def test_suppress_tracing(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openinference.instrumentation import suppress_tracing

    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )
    with suppress_tracing():
        _client().chat(
            model="command-a-03-2025",
            messages=[_user_message("Why is the sky blue?")],
        )
    assert len(in_memory_span_exporter.get_finished_spans()) == 0


def test_context_attributes_propagation(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )
    with using_attributes(
        session_id="my-session",
        user_id="my-user",
        metadata={"env": "test"},
        tags=["tag-1", "tag-2"],
    ):
        _client().chat(
            model="command-a-03-2025",
            messages=[_user_message("Why is the sky blue?")],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    assert attrs[SpanAttributes.SESSION_ID] == "my-session"
    assert attrs[SpanAttributes.USER_ID] == "my-user"
    assert json.loads(str(attrs[SpanAttributes.METADATA])) == {"env": "test"}
    assert list(cast(Sequence[str], attrs[SpanAttributes.TAG_TAGS])) == ["tag-1", "tag-2"]


def test_trace_config_masking(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )
    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_inputs=True, hide_outputs=True),
    )

    _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("This input is sensitive.")],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert not any("sensitive" in str(value) for value in attrs.values())


def test_rerank_trace_config_masking(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RawV2Client,
        "rerank",
        lambda self, **kwargs: SimpleNamespace(data=_rerank_response()),
    )
    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_inputs=True, hide_outputs=True),
    )

    _client().rerank(
        model="rerank-v3.5",
        query="sensitive query",
        documents=["sensitive first document", "sensitive second document"],
        top_n=2,
    )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert attrs[RerankerAttributes.RERANKER_QUERY] == REDACTED_VALUE
    assert attrs[RerankerAttributes.RERANKER_MODEL_NAME] == "rerank-v3.5"
    assert attrs[RerankerAttributes.RERANKER_TOP_K] == 2
    assert not any(
        key.startswith(RerankerAttributes.RERANKER_INPUT_DOCUMENTS)
        or key.startswith(RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS)
        for key in attrs
    )
    assert not any("sensitive" in str(value) for value in attrs.values())


def test_request_options_are_not_recorded(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`request_options` carries transport config, including credentials."""
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )

    _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
        request_options={"additional_headers": {"Authorization": "Bearer super-secret-token"}},
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    assert "request_options" not in str(attrs[SpanAttributes.LLM_INVOCATION_PARAMETERS])
    assert not any("super-secret-token" in str(value) for value in attrs.values())


def test_generator_messages_are_not_consumed(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extraction must not drain a one-shot iterator before the SDK reads it."""
    seen: List[Any] = []

    def _capture(self: Any, **kwargs: Any) -> Any:
        seen.extend(kwargs["messages"])
        return SimpleNamespace(data=_text_response())

    monkeypatch.setattr(RawV2Client, "chat", _capture)

    # Typed as Any because the SDK annotates `messages` as a list; the point of
    # the test is that a caller passing a generator is not broken by tracing.
    message_generator: Any = (m for m in [_user_message("Why is the sky blue?")])
    _client().chat(model="command-a-03-2025", messages=message_generator)

    # The SDK still received the message; the span simply omits input messages.
    assert len(seen) == 1
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"


def test_unserializable_argument_still_produces_a_span(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single unencodable argument must not drop the whole span."""
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )
    circular: Dict[str, Any] = {}
    circular["self"] = circular
    documents: Any = [circular]

    _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
        documents=documents,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"


def test_typed_tool_is_recorded_as_json(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pydantic tool objects must serialize as JSON, not as their repr."""
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )

    _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("What is the weather?")],
        tools=[
            ToolV2(
                type="function",
                function=ToolV2Function(
                    name="get_weather",
                    description="Get the weather",
                    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
                ),
            )
        ],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    schema = json.loads(
        str(attrs[f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"])
    )
    assert schema["function"]["name"] == "get_weather"


def test_non_text_content_blocks_are_recorded(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool-result blocks without a `text` field must not vanish."""
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )

    tool_message: Any = {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": [{"type": "document", "document": {"data": {"temperature_c": 18}}}],
    }
    _client().chat(model="command-a-03-2025", messages=[tool_message])

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    content = str(
        attrs[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
    )
    assert "temperature_c" in content


def _stream_events() -> "list[Any]":
    """The event sequence cohere emits for a streamed text response."""
    return [
        SimpleNamespace(type="message-start", delta=None, index=None),
        SimpleNamespace(type="content-start", delta=None, index=0),
        SimpleNamespace(
            type="content-delta",
            index=0,
            delta=SimpleNamespace(
                message=SimpleNamespace(content=SimpleNamespace(text="The sky is blue "))
            ),
        ),
        SimpleNamespace(
            type="content-delta",
            index=0,
            delta=SimpleNamespace(
                message=SimpleNamespace(
                    content=SimpleNamespace(text="because of Rayleigh scattering.")
                )
            ),
        ),
        SimpleNamespace(type="content-end", delta=None, index=0),
        SimpleNamespace(
            type="message-end",
            delta=SimpleNamespace(
                finish_reason="COMPLETE",
                usage=Usage(tokens=UsageTokens(input_tokens=26, output_tokens=12)),
            ),
        ),
    ]


def test_chat_stream(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(_stream_events()))

    events = list(
        _client().chat_stream(
            model="command-a-03-2025",
            messages=[_user_message("Why is the sky blue?")],
        )
    )
    assert len(events) == 6

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat_stream"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    assert attrs[SpanAttributes.OUTPUT_VALUE] == ("The sky is blue because of Rayleigh scattering.")
    assert (
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        == "The sky is blue because of Rayleigh scattering."
    )
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 26
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 12
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 38


def _cached_usage() -> Usage:
    # cohere reports prompt tokens served from its inference cache as a float.
    return Usage(tokens=UsageTokens(input_tokens=26, output_tokens=12), cached_tokens=16.0)


def test_chat_records_cached_prompt_tokens(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _text_response()
    response.usage = _cached_usage()
    monkeypatch.setattr(RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=response))

    _client().chat(model="command-a-03-2025", messages=[_user_message("Why is the sky blue?")])

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 26
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 16
    assert isinstance(attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ], int)


def test_chat_stream_records_cached_prompt_tokens(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _stream_events()
    events[-1].delta.usage = _cached_usage()
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(events))

    list(
        _client().chat_stream(
            model="command-a-03-2025", messages=[_user_message("Why is the sky blue?")]
        )
    )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 26
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 16


def test_chat_stream_span_is_open_until_consumed(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The span must not finish while the response is still streaming."""
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(_stream_events()))

    stream = _client().chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    next(iter(stream))
    assert in_memory_span_exporter.get_finished_spans() == ()

    list(stream)
    assert len(in_memory_span_exporter.get_finished_spans()) == 1


def test_chat_stream_abandoned_before_iteration(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(_stream_events()))

    stream = _client().chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    del stream
    gc.collect()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat_stream"
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.OUTPUT_VALUE] == '{"role": "assistant"}'


def test_chat_stream_abandoned_after_partial_iteration(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(_stream_events()))

    stream = _client().chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    next(iter(stream))
    del stream
    gc.collect()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat_stream"
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.OUTPUT_VALUE] == '{"role": "assistant"}'


def test_chat_stream_explicit_close(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(_stream_events()))

    stream = _client().chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    stream_iterator = iter(stream)
    # Consume message-start, content-start, and first content-delta
    for _ in range(3):
        next(stream_iterator)
    stream.close()  # type: ignore[attr-defined]

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat_stream"
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OUTPUT_VALUE] == "The sky is blue "


async def test_async_chat_stream_explicit_aclose(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AsyncRawV2Client, "chat_stream", _raw_async_stream(_stream_events()))

    client = cohere.AsyncClientV2(api_key="fake-key")
    stream = client.chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    await stream.aclose()  # type: ignore[attr-defined]

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncClientV2.chat_stream"
    assert span.status.status_code == StatusCode.UNSET
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.OUTPUT_VALUE] == '{"role": "assistant"}'


def test_chat_stream_with_tool_calls(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [
        SimpleNamespace(
            type="tool-call-start",
            index=0,
            delta=SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=SimpleNamespace(
                        id="call-1",
                        function=SimpleNamespace(name="get_current_weather", arguments=""),
                    )
                )
            ),
        ),
        SimpleNamespace(
            type="tool-call-delta",
            index=0,
            delta=SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=SimpleNamespace(
                        id=None, function=SimpleNamespace(name=None, arguments='{"city":')
                    )
                )
            ),
        ),
        SimpleNamespace(
            type="tool-call-delta",
            index=0,
            delta=SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=SimpleNamespace(
                        id=None, function=SimpleNamespace(name=None, arguments=' "Paris"}')
                    )
                )
            ),
        ),
        SimpleNamespace(type="tool-call-end", index=0, delta=None),
        SimpleNamespace(
            type="message-end",
            delta=SimpleNamespace(
                finish_reason="TOOL_CALL",
                usage=Usage(tokens=UsageTokens(input_tokens=40, output_tokens=8)),
            ),
        ),
    ]
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(events))

    list(
        _client().chat_stream(
            model="command-a-03-2025",
            messages=[_user_message("What is the weather in Paris?")],
        )
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat_stream"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "TOOL_CALL"
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    assert attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_ID}"] == "call-1"
    assert attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] == "get_current_weather"
    raw_args = str(attrs[f"{prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"])
    assert json.loads(raw_args) == {"city": "Paris"}


def test_chat_stream_error_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error mid-stream must still close the span with an error status."""

    @contextmanager
    def _failing_stream(self: Any, **kwargs: Any) -> Iterator[Any]:
        def _data() -> Iterator[Any]:
            yield _stream_events()[2]
            raise RuntimeError("stream broke")

        yield SimpleNamespace(data=_data())

    monkeypatch.setattr(RawV2Client, "chat_stream", _failing_stream)

    stream = _client().chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    with pytest.raises(RuntimeError):
        list(stream)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat_stream"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert span.status.status_code == StatusCode.ERROR


def test_chat_stream_keyboard_interrupt_ends_span_error(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation and Ctrl-C are BaseException, not Exception."""

    @contextmanager
    def _interrupting_stream(self: Any, **kwargs: Any) -> Iterator[Any]:
        def _data() -> Iterator[Any]:
            yield _stream_events()[0]
            raise KeyboardInterrupt()

        yield SimpleNamespace(data=_data())

    monkeypatch.setattr(RawV2Client, "chat_stream", _interrupting_stream)

    stream = _client().chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    with pytest.raises(KeyboardInterrupt):
        list(stream)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is not None
    assert span.status.description.startswith("KeyboardInterrupt")
    assert any(
        event.name == "exception"
        and (event.attributes or {}).get("exception.type") == "KeyboardInterrupt"
        for event in span.events
    )


async def test_async_chat_stream_cancellation_ends_span_error(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def _cancelling_stream(self: Any, **kwargs: Any) -> Any:
        async def _data() -> Any:
            yield _stream_events()[0]
            raise asyncio.CancelledError()

        yield SimpleNamespace(data=_data())

    monkeypatch.setattr(AsyncRawV2Client, "chat_stream", _cancelling_stream)

    client = cohere.AsyncClientV2(api_key="fake-key")
    stream = client.chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    with pytest.raises(asyncio.CancelledError):
        await stream.__anext__()
        await stream.__anext__()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is not None
    assert span.status.description.startswith("CancelledError")
    assert any(
        event.name == "exception"
        and (event.attributes or {}).get("exception.type") == "asyncio.exceptions.CancelledError"
        for event in span.events
    )


async def test_async_chat_stream(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AsyncRawV2Client, "chat_stream", _raw_async_stream(_stream_events()))

    client = cohere.AsyncClientV2(api_key="fake-key")
    # `chat_stream` is an async generator function, so it is not awaited.
    stream = client.chat_stream(
        model="command-a-03-2025",
        messages=[_user_message("Why is the sky blue?")],
    )
    collected = [event async for event in stream]
    assert len(collected) == 6

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "AsyncClientV2.chat_stream"
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_PROVIDER] == "cohere"
    assert attrs[SpanAttributes.LLM_SYSTEM] == "cohere"
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.LLM_FINISH_REASON] == "COMPLETE"
    assert attrs[SpanAttributes.OUTPUT_VALUE] == ("The sky is blue because of Rayleigh scattering.")
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 38


def test_chat_stream_suppressed(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openinference.instrumentation import suppress_tracing

    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(_stream_events()))

    with suppress_tracing():
        list(
            _client().chat_stream(
                model="command-a-03-2025",
                messages=[_user_message("Why is the sky blue?")],
            )
        )

    assert in_memory_span_exporter.get_finished_spans() == ()


def test_embed(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_response = EmbedByTypeResponse(
        id="emb-0",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        texts=["Hello world", "Goodbye world"],
        meta=ApiMeta(tokens=ApiMetaTokens(input_tokens=5), cached_tokens=3.0),
    )

    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))

    _client().embed(
        model="embed-v4.0",
        texts=["Hello world", "Goodbye world"],
        input_type="search_document",
        embedding_types=["float"],
        output_dimension=256,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "CreateEmbeddings"
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs.pop(SpanAttributes.EMBEDDING_MODEL_NAME) == "embed-v4.0"
    assert json.loads(str(attrs.pop(SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS))) == {
        "model": "embed-v4.0",
        "input_type": "search_document",
        "output_dimension": 256,
        "embedding_types": ["float"],
    }
    input_value = json.loads(str(attrs.pop(SpanAttributes.INPUT_VALUE)))
    assert input_value["texts"] == ["Hello world", "Goodbye world"]
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    output_value = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_value["embeddings"]["float"][0] == [0.1, 0.2, 0.3]
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert (
        attrs.pop(f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}")
        == "Hello world"
    )
    assert (
        attrs.pop(f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.1.{EmbeddingAttributes.EMBEDDING_TEXT}")
        == "Goodbye world"
    )
    assert _vector(
        attrs.pop(f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}")
    ) == [0.1, 0.2, 0.3]
    assert _vector(
        attrs.pop(f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.1.{EmbeddingAttributes.EMBEDDING_VECTOR}")
    ) == [0.4, 0.5, 0.6]
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 5
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 5
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 3
    assert not attrs


def test_embed_records_token_counts_from_billed_units(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The Embed API reports its token count under meta.billed_units, with no meta.tokens.
    fake_response = EmbedByTypeResponse(
        id="emb-billed",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2]]),
        texts=["Hello world"],
        meta=ApiMeta(billed_units=ApiMetaBilledUnits(input_tokens=2.0)),
    )
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))

    _client().embed(
        model="embed-v4.0",
        texts=["Hello world"],
        input_type="search_document",
        embedding_types=["float"],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 2
    assert attrs.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 2
    assert not [key for key in attrs if key.startswith("llm.token_count")]


def test_embed_extracts_text_from_structured_inputs(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_response = EmbedByTypeResponse(
        id="emb-structured",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2]]),
    )
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))

    _client().embed(
        model="embed-v4.0",
        inputs=[
            EmbedInput(
                content=[
                    TextEmbedContent(type="text", text="Hello "),
                    TextEmbedContent(type="text", text="world"),
                ]
            )
        ],
        input_type="search_document",
        embedding_types=["float"],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "CreateEmbeddings"
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs[SpanAttributes.EMBEDDING_MODEL_NAME] == "embed-v4.0"
    assert (
        attrs[f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"]
        == "Hello world"
    )
    invocation_parameters = json.loads(str(attrs[SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS]))
    assert "inputs" not in invocation_parameters


def test_embed_decodes_base64_vectors(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded_vector = base64.b64encode(struct.pack("<2f", 1.5, 2.0)).decode()
    fake_response = EmbedByTypeResponse(
        id="emb-base64",
        embeddings=EmbedByTypeResponseEmbeddings(base64=[encoded_vector]),
    )
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))

    _client().embed(
        model="embed-v4.0",
        texts=["Hello world"],
        input_type="search_document",
        embedding_types=["base64"],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "CreateEmbeddings"
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs[SpanAttributes.EMBEDDING_MODEL_NAME] == "embed-v4.0"
    vector = attrs[
        f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
    ]
    assert _vector(vector) == [1.5, 2.0]


async def test_async_embed(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_response = EmbedByTypeResponse(
        id="emb-async",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2, 0.3]]),
    )

    async def _mock_embed(self: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(data=fake_response)

    monkeypatch.setattr(AsyncRawV2Client, "embed", _mock_embed)

    await cohere.AsyncClientV2(api_key="fake-key").embed(
        model="embed-v4.0",
        texts=["Hello world"],
        input_type="search_document",
        embedding_types=["float"],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "CreateEmbeddings"
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs[SpanAttributes.EMBEDDING_MODEL_NAME] == "embed-v4.0"
    assert _vector(
        attrs[f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"]
    ) == [0.1, 0.2, 0.3]


def test_embed_trace_config_masks_text_and_vectors(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_response = EmbedByTypeResponse(
        id="emb-masked",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2, 0.3]]),
    )
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))
    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_embeddings_vectors=True, hide_embeddings_text=True),
    )

    _client().embed(
        model="embed-v4.0",
        texts=["Sensitive text"],
        input_type="search_document",
        embedding_types=["float"],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "CreateEmbeddings"
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs[SpanAttributes.EMBEDDING_MODEL_NAME] == "embed-v4.0"
    assert (
        attrs[f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"]
        == REDACTED_VALUE
    )
    assert (
        attrs[f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"]
        == REDACTED_VALUE
    )


def test_embed_error_span_keeps_model_name(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise(self: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(RawV2Client, "embed", _raise)

    with pytest.raises(RuntimeError):
        _client().embed(
            model="embed-v4.0",
            texts=["Hello world"],
            input_type="search_document",
            embedding_types=["float"],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert span.name == "CreateEmbeddings"
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs[SpanAttributes.EMBEDDING_MODEL_NAME] == "embed-v4.0"
    assert (
        attrs[f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"]
        == "Hello world"
    )
    assert SpanAttributes.LLM_PROVIDER not in attrs
    assert SpanAttributes.LLM_SYSTEM not in attrs
    assert span.status.status_code == StatusCode.ERROR


def test_embed_suppressed(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openinference.instrumentation import suppress_tracing

    fake_response = EmbedByTypeResponse(
        id="emb-suppressed",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2, 0.3]]),
    )
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))

    with suppress_tracing():
        _client().embed(
            model="embed-v4.0",
            texts=["Hello world"],
            input_type="search_document",
            embedding_types=["float"],
        )

    assert in_memory_span_exporter.get_finished_spans() == ()


def test_rerank(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: Dict[str, Any] = {}

    def _mock_rerank(self: Any, **kwargs: Any) -> Any:
        received.update(kwargs)
        return SimpleNamespace(data=_rerank_response())

    monkeypatch.setattr(RawV2Client, "rerank", _mock_rerank)
    documents: Any = [
        "The first document",
        {"id": "doc-2", "title": "Second", "text": "The second document"},
    ]
    request_options: RequestOptions = {"additional_headers": {"x-test-secret": "not-recorded"}}

    with using_attributes(
        session_id="rerank-session",
        user_id="rerank-user",
        metadata={"env": "test"},
        tags=["rerank"],
    ):
        response = _client().rerank(
            model="rerank-v3.5",
            query="Which document is second?",
            documents=documents,
            top_n=2,
            max_tokens_per_doc=512,
            priority=1,
            request_options=request_options,
        )

    assert response.results[0].index == 1
    assert received["documents"] is documents
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.name == "ClientV2.rerank"
    assert span.status.status_code is StatusCode.OK
    attrs = dict(span.attributes or {})
    assert "not-recorded" not in json.dumps(attrs, default=str)
    assert (
        attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.RERANKER.value
    )
    assert attrs.pop(RerankerAttributes.RERANKER_QUERY) == "Which document is second?"
    assert attrs.pop(RerankerAttributes.RERANKER_MODEL_NAME) == "rerank-v3.5"
    assert attrs.pop(RerankerAttributes.RERANKER_TOP_K) == 2

    input_prefix = RerankerAttributes.RERANKER_INPUT_DOCUMENTS
    output_prefix = RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS
    assert (
        attrs.pop(f"{input_prefix}.0.{DocumentAttributes.DOCUMENT_CONTENT}") == "The first document"
    )
    structured_input = json.loads(
        str(attrs.pop(f"{input_prefix}.1.{DocumentAttributes.DOCUMENT_CONTENT}"))
    )
    assert structured_input == {
        "id": "doc-2",
        "title": "Second",
        "text": "The second document",
    }
    assert attrs.pop(f"{input_prefix}.1.{DocumentAttributes.DOCUMENT_ID}") == "doc-2"
    structured_output = json.loads(
        str(attrs.pop(f"{output_prefix}.0.{DocumentAttributes.DOCUMENT_CONTENT}"))
    )
    assert structured_output == structured_input
    assert attrs.pop(f"{output_prefix}.0.{DocumentAttributes.DOCUMENT_ID}") == "doc-2"
    assert attrs.pop(f"{output_prefix}.0.{DocumentAttributes.DOCUMENT_SCORE}") == 0.95
    assert (
        attrs.pop(f"{output_prefix}.1.{DocumentAttributes.DOCUMENT_CONTENT}")
        == "The first document"
    )
    assert attrs.pop(f"{output_prefix}.1.{DocumentAttributes.DOCUMENT_SCORE}") == 0.4

    input_value = json.loads(str(attrs.pop(SpanAttributes.INPUT_VALUE)))
    assert input_value["documents"] == documents
    assert input_value["max_tokens_per_doc"] == 512
    assert input_value["priority"] == 1
    assert "request_options" not in input_value
    assert attrs.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    output_value = json.loads(str(attrs.pop(SpanAttributes.OUTPUT_VALUE)))
    assert output_value["results"][0] == {"index": 1, "relevance_score": 0.95}
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert attrs.pop(SpanAttributes.SESSION_ID) == "rerank-session"
    assert attrs.pop(SpanAttributes.USER_ID) == "rerank-user"
    assert json.loads(str(attrs.pop(SpanAttributes.METADATA))) == {"env": "test"}
    assert list(cast(Sequence[str], attrs.pop(SpanAttributes.TAG_TAGS))) == ["rerank"]
    assert not attrs


async def test_async_rerank(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _mock_rerank(self: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(data=_rerank_response())

    monkeypatch.setattr(AsyncRawV2Client, "rerank", _mock_rerank)

    await cohere.AsyncClientV2(api_key="fake-key").rerank(
        model="rerank-v3.5",
        query="Which document is second?",
        documents=["The first document", "The second document"],
        top_n=2,
    )

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.name == "AsyncClientV2.rerank"
    assert span.status.status_code is StatusCode.OK
    attrs = dict(span.attributes or {})
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.RERANKER.value
    )
    assert (
        attrs[
            f"{RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS}.0."
            f"{DocumentAttributes.DOCUMENT_CONTENT}"
        ]
        == "The second document"
    )


def test_rerank_does_not_drain_generator_documents(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received_documents: List[str] = []

    def _mock_rerank(self: Any, **kwargs: Any) -> Any:
        received_documents.extend(kwargs["documents"])
        return SimpleNamespace(data=_rerank_response())

    monkeypatch.setattr(RawV2Client, "rerank", _mock_rerank)
    documents: Any = (document for document in ["The first document", "The second document"])

    _client().rerank(
        model="rerank-v3.5",
        query="Which document is second?",
        documents=documents,
        top_n=2,
    )

    assert received_documents == ["The first document", "The second document"]
    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert not any(
        key.startswith(RerankerAttributes.RERANKER_INPUT_DOCUMENTS)
        or key.startswith(RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS)
        for key in attrs
    )


def test_rerank_ignores_out_of_range_result_indices(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = V2RerankResponse(
        id="rerank-invalid-index",
        results=[V2RerankResponseResultsItem(index=3, relevance_score=0.8)],
    )
    monkeypatch.setattr(
        RawV2Client,
        "rerank",
        lambda self, **kwargs: SimpleNamespace(data=response),
    )

    result = _client().rerank(
        model="rerank-v3.5",
        query="Which document is second?",
        documents=["The only document"],
        top_n=1,
    )

    assert result is response
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.OK
    attrs = dict(span.attributes or {})
    assert not any(key.startswith(RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS) for key in attrs)


def test_rerank_keeps_core_attributes_when_documents_exceed_span_limit(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [f"Document {index}" for index in range(150)]
    response = V2RerankResponse(
        id="rerank-many-documents",
        results=[
            V2RerankResponseResultsItem(index=index, relevance_score=index / len(documents))
            for index in reversed(range(len(documents)))
        ],
    )
    monkeypatch.setattr(
        RawV2Client,
        "rerank",
        lambda self, **kwargs: SimpleNamespace(data=response),
    )

    with using_attributes(session_id="rerank-many-documents"):
        _client().rerank(
            model="rerank-v3.5",
            query="Which document ranks highest?",
            documents=documents,
            top_n=len(documents),
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.RERANKER.value
    )
    assert attrs[RerankerAttributes.RERANKER_QUERY] == "Which document ranks highest?"
    assert attrs[RerankerAttributes.RERANKER_MODEL_NAME] == "rerank-v3.5"
    assert attrs[RerankerAttributes.RERANKER_TOP_K] == len(documents)
    assert attrs[SpanAttributes.SESSION_ID] == "rerank-many-documents"
    # Nothing was left to the SDK to drop; what gave way is the documents, lowest-ranked first.
    assert span.dropped_attributes == 0
    output_document = f"{RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS}.0"
    assert attrs[f"{output_document}.{DocumentAttributes.DOCUMENT_CONTENT}"] == "Document 149"
    assert (
        f"{RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS}.149.{DocumentAttributes.DOCUMENT_CONTENT}"
        not in attrs
    )


def test_chat_keeps_core_attributes_when_messages_exceed_span_limit(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each message flattens to a role and a content attribute, so 100 messages
    # alone exceed the default span attribute limit of 128.
    message_count = 100
    messages = [_user_message(f"Message {index}") for index in range(message_count)]
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )

    with using_attributes(session_id="chat-many-messages"):
        _client().chat(model="command-a-03-2025", messages=messages)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.SESSION_ID] == "chat-many-messages"
    assert "Rayleigh" in str(
        attrs[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
    )
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 38
    # Nothing was left to the SDK to drop; what gave way is input messages.
    assert span.dropped_attributes == 0
    kept_messages = [
        key for key in attrs if key.startswith(f"{SpanAttributes.LLM_INPUT_MESSAGES}.")
    ]
    assert len(kept_messages) < 2 * message_count
    # The latest messages are kept and the oldest ones left out.
    last_message = f"{SpanAttributes.LLM_INPUT_MESSAGES}.{message_count - 1}"
    assert attrs[f"{last_message}.{MessageAttributes.MESSAGE_CONTENT}"] == "Message 99"
    assert f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}" not in attrs


def test_chat_keeps_core_attributes_with_genai_semconv_when_messages_exceed_span_limit(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The GenAI bridge adds its gen_ai.* keys in OpenInferenceSpan.end(), after the
    # span is full of input messages. They must not push out the core attributes
    # (oldest-first eviction) nor be dropped themselves (newest-dropped policy).
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )
    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider,
        config=TraceConfig(enable_genai_semconv=True),
    )
    messages = [_user_message(f"Message {index}") for index in range(100)]

    with using_attributes(session_id="chat-many-messages"):
        _client().chat(model="command-a-03-2025", messages=messages)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert span.dropped_attributes == 0
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert attrs[SpanAttributes.SESSION_ID] == "chat-many-messages"
    assert SpanAttributes.INPUT_VALUE in attrs
    assert SpanAttributes.OUTPUT_VALUE in attrs
    assert attrs["gen_ai.request.model"] == "command-a-03-2025"


def test_chat_keeps_invocation_parameters_when_tools_exceed_span_limit(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each tool flattens to one attribute, so 150 tools alone exceed the default
    # span attribute limit of 128.
    tool_count = 150
    tools = [
        ToolV2(
            type="function",
            function=ToolV2Function(
                name=f"tool_{index}",
                description=f"Tool number {index}",
                parameters={"type": "object", "properties": {}},
            ),
        )
        for index in range(tool_count)
    ]
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )

    _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("Which tool should I use?")],
        tools=tools,
        temperature=0.5,
    )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert attrs[SpanAttributes.LLM_MODEL_NAME] == "command-a-03-2025"
    assert json.loads(str(attrs[SpanAttributes.LLM_INVOCATION_PARAMETERS])) == {"temperature": 0.5}
    # Nothing was left to the SDK to drop; what gave way is the tool schemas.
    assert span.dropped_attributes == 0
    kept_tools = [key for key in attrs if key.startswith(f"{SpanAttributes.LLM_TOOLS}.")]
    assert 0 < len(kept_tools) < tool_count


def _many_texts_embed_response(texts: List[str]) -> EmbedByTypeResponse:
    return EmbedByTypeResponse(
        id="emb-many-texts",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2] for _ in texts]),
        texts=texts,
        meta=ApiMeta(tokens=ApiMetaTokens(input_tokens=5)),
    )


def test_embed_keeps_core_attributes_when_texts_exceed_span_limit(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each text flattens to a text and a vector attribute, so 150 texts alone
    # exceed the default span attribute limit of 128.
    texts = [f"Text {index}" for index in range(150)]
    response = _many_texts_embed_response(texts)
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=response))

    with using_attributes(session_id="embed-many-texts"):
        _client().embed(
            model="embed-v4.0",
            texts=texts,
            input_type="search_document",
            embedding_types=["float"],
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs[SpanAttributes.EMBEDDING_MODEL_NAME] == "embed-v4.0"
    assert SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS in attrs
    assert SpanAttributes.INPUT_VALUE in attrs
    assert SpanAttributes.OUTPUT_VALUE in attrs
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 5
    assert attrs[SpanAttributes.SESSION_ID] == "embed-many-texts"
    # Nothing was left to the SDK to drop; what gave way is the per-text attributes.
    assert span.dropped_attributes == 0


@pytest.mark.parametrize(
    "session_id, user_id",
    [
        pytest.param("", "", id="no-context"),
        pytest.param("s", "", id="session"),
        pytest.param("s", "u", id="session-and-user"),
    ],
)
def test_embed_keeps_text_and_vector_pairs_when_texts_exceed_span_limit(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    session_id: str,
    user_id: str,
) -> None:
    # 96 texts is the most a single Cohere embed call accepts. Their 192 per-text
    # attributes cannot all fit, so some must give way, and whatever is kept
    # should be whole text and vector pairs from index 0 up. The context
    # attributes vary the room left for the pairs, so that both an even and an odd
    # number of free slots are covered.
    texts = [f"Text {index}" for index in range(96)]
    response = _many_texts_embed_response(texts)
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=response))

    with using_attributes(session_id=session_id, user_id=user_id):
        _client().embed(
            model="embed-v4.0",
            texts=texts,
            input_type="search_document",
            embedding_types=["float"],
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    prefix = f"{SpanAttributes.EMBEDDING_EMBEDDINGS}."
    text_suffix = f".{EmbeddingAttributes.EMBEDDING_TEXT}"
    vector_suffix = f".{EmbeddingAttributes.EMBEDDING_VECTOR}"
    kept_texts = sorted(
        int(key[len(prefix) : -len(text_suffix)])
        for key in attrs
        if key.startswith(prefix) and key.endswith(text_suffix)
    )
    kept_vectors = sorted(
        int(key[len(prefix) : -len(vector_suffix)])
        for key in attrs
        if key.startswith(prefix) and key.endswith(vector_suffix)
    )
    assert kept_texts, "no embedding was kept"
    assert kept_texts == kept_vectors
    assert kept_texts == list(range(len(kept_texts)))
    assert span.dropped_attributes == 0


def test_embed_keeps_core_attributes_with_genai_semconv_when_texts_exceed_span_limit(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts = [f"Text {index}" for index in range(150)]
    response = _many_texts_embed_response(texts)
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=response))
    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider,
        config=TraceConfig(enable_genai_semconv=True),
    )

    with using_attributes(session_id="embed-many-texts"):
        _client().embed(
            model="embed-v4.0",
            texts=texts,
            input_type="search_document",
            embedding_types=["float"],
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert span.dropped_attributes == 0
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.EMBEDDING.value
    )
    assert attrs[SpanAttributes.EMBEDDING_MODEL_NAME] == "embed-v4.0"
    assert attrs[SpanAttributes.SESSION_ID] == "embed-many-texts"
    assert SpanAttributes.INPUT_VALUE in attrs
    assert SpanAttributes.OUTPUT_VALUE in attrs
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 5
    assert attrs["gen_ai.request.model"] == "embed-v4.0"


def test_rerank_error_span_keeps_request_attributes(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise(self: Any, **kwargs: Any) -> Any:
        raise RuntimeError("rerank failed")

    monkeypatch.setattr(RawV2Client, "rerank", _raise)

    with pytest.raises(RuntimeError, match="rerank failed"):
        _client().rerank(
            model="rerank-v3.5",
            query="Which document is second?",
            documents=["The first document", "The second document"],
            top_n=2,
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    attrs = dict(span.attributes or {})
    assert (
        attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.RERANKER.value
    )
    assert attrs[RerankerAttributes.RERANKER_QUERY] == "Which document is second?"
    assert attrs[RerankerAttributes.RERANKER_MODEL_NAME] == "rerank-v3.5"
    assert attrs[RerankerAttributes.RERANKER_TOP_K] == 2


def test_rerank_suppressed(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openinference.instrumentation import suppress_tracing

    monkeypatch.setattr(
        RawV2Client,
        "rerank",
        lambda self, **kwargs: SimpleNamespace(data=_rerank_response()),
    )

    with suppress_tracing():
        _client().rerank(
            model="rerank-v3.5",
            query="Which document is second?",
            documents=["The first document", "The second document"],
            top_n=2,
        )

    assert in_memory_span_exporter.get_finished_spans() == ()


@pytest.mark.parametrize(
    "finish_reason",
    [
        "COMPLETE",
        "STOP_SEQUENCE",
        "MAX_TOKENS",
        "TOOL_CALL",
        "ERROR",
        "ERROR_TOXIC",
        "ERROR_LIMIT",
        "USER_CANCEL",
    ],
)
def test_finish_reason_values(
    finish_reason: str,
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = V2ChatResponse(
        id="c-finish-reason-test",
        finish_reason=finish_reason,
        message=AssistantMessageResponse(
            role="assistant",
            content=[TextAssistantMessageResponseContentItem(type="text", text="hi")],
        ),
        usage=Usage(tokens=UsageTokens(input_tokens=5, output_tokens=2)),
    )
    monkeypatch.setattr(RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=response))

    _client().chat(
        model="command-a-03-2025",
        messages=[_user_message("hi")],
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs.get(SpanAttributes.LLM_FINISH_REASON) == finish_reason


def _embed_response_echoing_inputs() -> EmbedByTypeResponse:
    return EmbedByTypeResponse(
        id="emb-echo",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.123456, 0.654321]]),
        texts=["patient SSN 078-05-1120"],
        images=[Image(width=8, height=8, format="image/png", bit_depth=24)],
        meta=ApiMeta(tokens=ApiMetaTokens(input_tokens=5)),
    )


def _embed(client: "cohere.ClientV2") -> None:
    client.embed(
        model="embed-v4.0",
        texts=["patient SSN 078-05-1120"],
        input_type="search_document",
        embedding_types=["float"],
    )


@pytest.mark.parametrize(
    "config, expected_keys",
    [
        pytest.param(
            TraceConfig(hide_embeddings_vectors=True),
            {"id", "texts", "images", "meta"},
            id="hide_embeddings_vectors",
        ),
        pytest.param(
            TraceConfig(hide_embedding_vectors=True),
            {"id", "texts", "images", "meta"},
            id="deprecated_hide_embedding_vectors",
        ),
        pytest.param(
            TraceConfig(hide_embeddings_text=True),
            {"id", "embeddings", "images", "meta"},
            id="hide_embeddings_text",
        ),
        pytest.param(
            TraceConfig(hide_input_images=True),
            {"id", "embeddings", "texts", "meta"},
            id="hide_input_images",
        ),
        pytest.param(
            TraceConfig(hide_inputs=True),
            {"id", "embeddings", "meta"},
            id="hide_inputs",
        ),
        pytest.param(
            TraceConfig(hide_inputs=True, hide_embeddings_text=True, hide_embeddings_vectors=True),
            {"id", "meta"},
            id="hide_inputs_text_and_vectors",
        ),
    ],
)
def test_embed_output_value_leaves_out_hidden_response_fields(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
    config: TraceConfig,
    expected_keys: Any,
) -> None:
    """The embed response repeats the vectors and the request's texts and images, so
    output.value must leave out whatever the trace config hides elsewhere on the span."""
    fake_response = _embed_response_echoing_inputs()
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))
    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider, config=config
    )

    _embed(_client())

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    output_value = json.loads(str(attrs[SpanAttributes.OUTPUT_VALUE]))
    assert set(output_value) == expected_keys
    assert output_value["id"] == "emb-echo"
    assert output_value["meta"] == {"tokens": {"input_tokens": 5.0}}
    if "embeddings" in expected_keys:
        assert output_value["embeddings"] == {"float": [[0.123456, 0.654321]]}
    if "texts" in expected_keys:
        assert output_value["texts"] == ["patient SSN 078-05-1120"]
    assert attrs[SpanAttributes.OUTPUT_MIME_TYPE] == "application/json"
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 5


def test_embed_output_value_respects_using_trace_config(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_response = _embed_response_echoing_inputs()
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))

    with using_trace_config(hide_embeddings_text=True, hide_embeddings_vectors=True):
        _embed(_client())

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    output_value = json.loads(str(attrs[SpanAttributes.OUTPUT_VALUE]))
    assert set(output_value) == {"id", "images", "meta"}
    text_key = f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}"
    vector_key = f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
    assert attrs[text_key] == REDACTED_VALUE
    assert attrs[vector_key] == REDACTED_VALUE


@pytest.mark.parametrize("scoped", [False, True], ids=["instrumentor_config", "scoped"])
def test_rerank_output_documents_keep_only_scores_when_inputs_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
    scoped: bool,
) -> None:
    """Cohere returns only an index and a score per result, so the output documents'
    content, id and metadata are copies of the request's and hidden with the inputs."""
    monkeypatch.setattr(
        RawV2Client, "rerank", lambda self, **k: SimpleNamespace(data=_rerank_response())
    )
    if not scoped:
        CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
        CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
            tracer_provider=tracer_provider, config=TraceConfig(hide_inputs=True)
        )
    documents: Any = [
        "secret patient note one",
        {"id": "secret-doc-id", "text": "secret patient note two", "metadata": "secret-meta"},
    ]

    with using_trace_config(hide_inputs=True) if scoped else using_attributes():
        _client().rerank(model="rerank-v3.5", query="secret query", documents=documents, top_n=2)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[RerankerAttributes.RERANKER_QUERY] == REDACTED_VALUE
    output_prefix = RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS
    assert {key: value for key, value in attrs.items() if key.startswith(output_prefix)} == {
        f"{output_prefix}.0.{DocumentAttributes.DOCUMENT_SCORE}": 0.95,
        f"{output_prefix}.1.{DocumentAttributes.DOCUMENT_SCORE}": 0.4,
    }
    output_value = json.loads(str(attrs[SpanAttributes.OUTPUT_VALUE]))
    assert output_value["results"][0] == {"index": 1, "relevance_score": 0.95}
    assert "secret" not in json.dumps(attrs, default=str)


def test_existing_client_chat_is_not_traced_after_uninstrument(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK's Client.__init__ copies chat and chat_stream onto each instance, so a
    client keeps the wrapper it was created with after the class is unwrapped."""
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )
    client = _client()  # created while instrumented

    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    client.chat(model="command-a-03-2025", messages=[_user_message("SSN 078-05-1120")])

    assert in_memory_span_exporter.get_finished_spans() == ()


def test_existing_client_chat_stream_is_not_traced_after_uninstrument(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RawV2Client, "chat_stream", _raw_stream(_stream_events()))
    client = _client()

    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    list(client.chat_stream(model="command-a-03-2025", messages=[_user_message("SSN 078-05-1120")]))

    assert in_memory_span_exporter.get_finished_spans() == ()


async def test_existing_async_client_chat_is_not_traced_after_uninstrument(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _mock_chat(self: Any, **k: Any) -> Any:
        return SimpleNamespace(data=_text_response())

    monkeypatch.setattr(AsyncRawV2Client, "chat", _mock_chat)
    client = cohere.AsyncClientV2(api_key="fake-key")

    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    await client.chat(model="command-a-03-2025", messages=[_user_message("SSN 078-05-1120")])

    assert in_memory_span_exporter.get_finished_spans() == ()


def test_existing_client_chat_uses_trace_config_of_later_instrument(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RawV2Client, "chat", lambda self, **k: SimpleNamespace(data=_text_response())
    )
    client = _client()  # created before masking is configured

    CohereInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    CohereInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_inputs=True, hide_outputs=True),
    )
    client.chat(model="command-a-03-2025", messages=[_user_message("SSN 078-05-1120")])

    (span,) = in_memory_span_exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert span.name == "ClientV2.chat"
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert "078-05-1120" not in json.dumps(attrs, default=str)


class _FilterObservingEmbedResponse(EmbedByTypeResponse):
    """A real embed response that records the warnings filters in force while it is
    serialized."""

    observed_filters: Any = None

    def dict(self, **kwargs: Any) -> Dict[str, Any]:
        type(self).observed_filters.append(list(warnings.filters))
        return super().dict(**kwargs)


def test_response_serialization_leaves_warnings_filters_alone_and_emits_no_warnings(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serializing a response must not swap the process-wide warnings filters, which is
    not thread-safe, and must still keep Pydantic's serializer warnings for a response
    whose shape does not match the SDK's types away from the caller."""
    _FilterObservingEmbedResponse.observed_filters = []
    mismatched = _FilterObservingEmbedResponse.model_construct(
        id="emb-mismatch", embeddings={"float": "not-a-list"}, texts=["hello"]
    )
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=mismatched))
    # Built first: creating a client can import modules that add their own filters.
    client = _client()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        baseline = list(warnings.filters)
        _embed(client)

    assert _FilterObservingEmbedResponse.observed_filters == [baseline]
    assert [str(w.message) for w in caught if "serializ" in str(w.message).lower()] == []
    (span,) = in_memory_span_exporter.get_finished_spans()
    output_value = json.loads(str((span.attributes or {})[SpanAttributes.OUTPUT_VALUE]))
    assert output_value["id"] == "emb-mismatch"


class _OverlappingEmbedResponse(EmbedByTypeResponse):
    """A real embed response whose serialization holds two threads inside it together.

    Thread A serializes first and waits until thread B has started serializing; B then
    waits until the process-wide warnings filters are back to their baseline. If
    serialization swaps the global filter list, as warnings.catch_warnings() does, A
    leaves first and B restores A's temporary list, leaving it in place.
    """

    _timeout = 5.0
    _state: Any = None

    def dict(self, **kwargs: Any) -> Dict[str, Any]:
        state: Dict[str, Any] = type(self)._state
        value = super().dict(**kwargs)
        if threading.current_thread().name == "thread-a":
            state["a_inside"].set()
            state["b_inside"].wait(self._timeout)
        else:
            state["b_inside"].set()
            deadline = time.monotonic() + self._timeout
            while warnings.filters != state["baseline"] and time.monotonic() < deadline:
                time.sleep(0.001)
        return value


def test_concurrent_embed_calls_leave_warnings_filters_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Built before the baseline is taken: creating a client can import modules that
    # add their own filters.
    client = _client()
    state: Dict[str, Any] = {
        "a_inside": threading.Event(),
        "b_inside": threading.Event(),
        "baseline": list(warnings.filters),
    }
    _OverlappingEmbedResponse._state = state
    fake_response = _OverlappingEmbedResponse(
        id="emb-race",
        embeddings=EmbedByTypeResponseEmbeddings(float_=[[0.1, 0.2]]),
        meta=ApiMeta(tokens=ApiMetaTokens(input_tokens=1)),
    )
    monkeypatch.setattr(RawV2Client, "embed", lambda self, **k: SimpleNamespace(data=fake_response))

    thread_a = threading.Thread(target=_embed, args=(client,), name="thread-a")
    thread_b = threading.Thread(target=_embed, args=(client,), name="thread-b")
    original_filters = warnings.filters
    try:
        thread_a.start()
        assert state["a_inside"].wait(5.0)
        thread_b.start()
        thread_a.join(10)
        thread_b.join(10)
        filters_after = list(warnings.filters)
    finally:
        setattr(warnings, "filters", original_filters)  # keep a leak out of later tests

    assert filters_after == state["baseline"]
