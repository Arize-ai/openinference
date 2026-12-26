from __future__ import annotations

from typing import Any, Mapping, Optional, cast

import pytest
from agents.tracing.span_data import ResponseSpanData, SpanData
from openai.types.responses import (
    EasyInputMessageParam,
    Response,
    ResponseInputItemParam,
    ResponseOutputMessage,
    ResponseOutputText,
)
from openai.types.responses.response_input_item_param import McpCall as ResponseMcpCallParam
from openai.types.responses.response_output_item import McpCall as ResponseMcpCall
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from openinference.instrumentation import OITracer, TraceConfig, safe_json_dumps
from openinference.instrumentation.config import REDACTED_VALUE
from openinference.instrumentation.openai_agents._processor import (
    OpenInferenceTracingProcessor,
    _get_attributes_from_input,
    _get_attributes_from_response_output,
)

_TRACE_ID = "trace_mcp_1726"
_STARTED_AT = "2020-01-01T00:00:00+00:00"
_ENDED_AT = "2020-01-01T00:00:01+00:00"


class _FakeTrace:
    def __init__(self, trace_id: str = _TRACE_ID, name: str = "Agent workflow") -> None:
        self.trace_id = trace_id
        self.name = name


class _FakeSpan:
    def __init__(
        self,
        span_id: str,
        parent_id: Optional[str],
        span_data: SpanData,
        trace_id: str = _TRACE_ID,
    ) -> None:
        self.span_id = span_id
        self.parent_id = parent_id
        self.span_data = span_data
        self.trace_id = trace_id
        self.started_at = _STARTED_AT
        self.ended_at = _ENDED_AT
        self.error: Optional[dict[str, Any]] = None


class _StructuredMcpError(BaseModel):
    type: str
    code: int
    message: str


def _make_processor(
    config: Optional[TraceConfig] = None,
) -> tuple[OpenInferenceTracingProcessor, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = trace_sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = OITracer(provider.get_tracer(__name__), config=config or TraceConfig())
    return OpenInferenceTracingProcessor(tracer), exporter  # type: ignore[arg-type]


def _run_spans(
    processor: OpenInferenceTracingProcessor,
    spans: list[_FakeSpan],
) -> None:
    trace = _FakeTrace()
    processor.on_trace_start(trace)  # type: ignore[arg-type]
    for span in spans:
        processor.on_span_start(span)  # type: ignore[arg-type]
    for span in reversed(spans):
        processor.on_span_end(span)  # type: ignore[arg-type]
    processor.on_trace_end(trace)  # type: ignore[arg-type]


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def _text_response(text: str) -> Response:
    return Response(
        id="resp-text",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseOutputMessage(
                id="m-text",
                type="message",
                role="assistant",
                status="completed",
                content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
            )
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


def test_response_output_mcp_call_with_output_and_following_message() -> None:
    mcp_item = ResponseMcpCall(
        id="mcp_123",
        type="mcp_call",
        server_label="deepwiki",
        name="ask_question",
        arguments='{"repoName": "Arize-ai/openinference", "question": "What is OITracer?"}',
        output="OITracer wraps an OpenTelemetry tracer with TraceConfig masking.",
        status="completed",
    )
    reply = ResponseOutputMessage(
        id="msg_1",
        type="message",
        role="assistant",
        status="completed",
        content=[
            ResponseOutputText(type="output_text", text="OITracer masks spans.", annotations=[])
        ],
    )

    attrs = dict(_get_attributes_from_response_output([mcp_item, reply]))

    assert attrs == {
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "mcp_123",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "ask_question",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": (
            '{"repoName": "Arize-ai/openinference", "question": "What is OITracer?"}'
        ),
        "llm.output_messages.1.message.role": "tool",
        "llm.output_messages.1.message.tool_call_id": "mcp_123",
        "llm.output_messages.1.message.content": (
            "OITracer wraps an OpenTelemetry tracer with TraceConfig masking."
        ),
        "llm.output_messages.2.message.role": "assistant",
        "llm.output_messages.2.message.contents.0.message_content.type": "text",
        "llm.output_messages.2.message.contents.0.message_content.text": "OITracer masks spans.",
        "llm.output_messages.2.message.content": "OITracer masks spans.",
    }


def test_response_output_consecutive_mcp_calls_keep_indices_contiguous() -> None:
    first = ResponseMcpCall(
        id="mcp_first",
        type="mcp_call",
        server_label="docs",
        name="search",
        arguments='{"q": "a"}',
        output="res-a",
        status="completed",
    )
    second = ResponseMcpCall(
        id="mcp_second",
        type="mcp_call",
        server_label="docs",
        name="fetch",
        arguments='{"id": "res-a"}',
        output="body-a",
        status="completed",
    )
    reply = ResponseOutputMessage(
        id="msg_final",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text="Summary.", annotations=[])],
    )

    attrs = dict(_get_attributes_from_response_output([first, second, reply]))

    assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == "mcp_first"
    assert attrs["llm.output_messages.1.message.role"] == "tool"
    assert attrs["llm.output_messages.1.message.tool_call_id"] == "mcp_first"
    assert attrs["llm.output_messages.1.message.content"] == "res-a"
    assert attrs["llm.output_messages.2.message.tool_calls.0.tool_call.id"] == "mcp_second"
    assert attrs["llm.output_messages.3.message.role"] == "tool"
    assert attrs["llm.output_messages.3.message.tool_call_id"] == "mcp_second"
    assert attrs["llm.output_messages.3.message.content"] == "body-a"
    assert attrs["llm.output_messages.4.message.role"] == "assistant"
    assert attrs["llm.output_messages.4.message.content"] == "Summary."


def test_response_output_mcp_call_without_output_and_empty_args() -> None:
    first = ResponseMcpCall(
        id="mcp_1",
        type="mcp_call",
        server_label="github",
        name="list_repos",
        arguments="{}",
        status="in_progress",
    )
    second = ResponseMcpCall(
        id="mcp_2",
        type="mcp_call",
        server_label="github",
        name="get_issue",
        arguments='{"number": 1726}',
        status="in_progress",
    )

    attrs = dict(_get_attributes_from_response_output([first, second]))

    assert attrs == {
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "mcp_1",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "list_repos",
        "llm.output_messages.0.message.tool_calls.1.tool_call.id": "mcp_2",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.name": "get_issue",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments": (
            '{"number": 1726}'
        ),
    }


@pytest.mark.parametrize(
    ("error_value", "expected_content"),
    [
        pytest.param("connection timed out", "connection timed out", id="string_error"),
        pytest.param(
            _StructuredMcpError(
                type="mcp_protocol_error",
                code=-32000,
                message="connection timed out",
            ),
            safe_json_dumps(
                {
                    "type": "mcp_protocol_error",
                    "code": -32000,
                    "message": "connection timed out",
                }
            ),
            id="pydantic_error",
        ),
    ],
)
def test_response_output_mcp_call_with_error(
    error_value: Any,
    expected_content: str,
) -> None:
    # openai 2.x types McpCall.error as Optional[str] while openai 3.x uses a structured
    # Pydantic union; model_construct exercises both shapes across supported SDK versions.
    mcp_item = ResponseMcpCall.model_construct(
        id="mcp_err_1",
        type="mcp_call",
        server_label="internal-db",
        name="query_rows",
        arguments='{"table": "orders"}',
        error=error_value,
        output=None,
        status="failed",
    )

    attrs = dict(_get_attributes_from_response_output([mcp_item]))

    assert attrs["llm.output_messages.0.message.role"] == "assistant"
    assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == "mcp_err_1"
    assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"] == (
        "query_rows"
    )
    assert attrs["llm.output_messages.1.message.role"] == "tool"
    assert attrs["llm.output_messages.1.message.tool_call_id"] == "mcp_err_1"
    assert attrs["llm.output_messages.1.message.content"] == expected_content


def test_response_output_mcp_call_with_empty_string_output() -> None:
    mcp_item = ResponseMcpCall(
        id="mcp_empty",
        type="mcp_call",
        server_label="notes",
        name="clear_draft",
        arguments="{}",
        output="",
        status="completed",
    )

    attrs = dict(_get_attributes_from_response_output([mcp_item]))

    assert attrs["llm.output_messages.1.message.role"] == "tool"
    assert attrs["llm.output_messages.1.message.tool_call_id"] == "mcp_empty"
    assert attrs["llm.output_messages.1.message.content"] == ""


@pytest.mark.parametrize(
    ("mcp_param", "expected_id", "expected_tool_content"),
    [
        pytest.param(
            ResponseMcpCallParam(
                id="mcp_in_1",
                type="mcp_call",
                server_label="docs",
                name="search_docs",
                arguments='{"query": "mcp"}',
                output="Matched 2 docs.",
            ),
            "mcp_in_1",
            "Matched 2 docs.",
            id="output_string",
        ),
        pytest.param(
            cast(
                ResponseInputItemParam,
                {
                    "id": "mcp_in_str_err",
                    "type": "mcp_call",
                    "server_label": "docs",
                    "name": "search_docs",
                    "arguments": '{"query": "mcp"}',
                    "error": "service unavailable",
                },
            ),
            "mcp_in_str_err",
            "service unavailable",
            id="error_string",
        ),
        pytest.param(
            cast(
                ResponseInputItemParam,
                {
                    "id": "mcp_in_err",
                    "type": "mcp_call",
                    "server_label": "docs",
                    "name": "search_docs",
                    "arguments": '{"query": "mcp"}',
                    "error": {
                        "type": "http_error",
                        "code": 503,
                        "message": "service unavailable",
                    },
                },
            ),
            "mcp_in_err",
            safe_json_dumps({"type": "http_error", "code": 503, "message": "service unavailable"}),
            id="error_mapping",
        ),
        pytest.param(
            cast(
                ResponseInputItemParam,
                {
                    "id": "mcp_in_both",
                    "type": "mcp_call",
                    "server_label": "docs",
                    "name": "search_docs",
                    "arguments": '{"query": "mcp"}',
                    "output": "partial",
                    "error": {"type": "http_error", "code": 504, "message": "timeout"},
                },
            ),
            "mcp_in_both",
            safe_json_dumps(
                {
                    "output": "partial",
                    "error": {"type": "http_error", "code": 504, "message": "timeout"},
                }
            ),
            id="output_and_error",
        ),
    ],
)
def test_input_replayed_mcp_call_keeps_indices_contiguous(
    mcp_param: ResponseInputItemParam,
    expected_id: str,
    expected_tool_content: str,
) -> None:
    items: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="Look up mcp."),
        mcp_param,
        EasyInputMessageParam(role="assistant", content="Done."),
        EasyInputMessageParam(role="user", content="Follow-up."),
    ]

    attrs: Mapping[str, Any] = dict(_get_attributes_from_input(items))

    assert attrs["llm.input_messages.1.message.role"] == "user"
    assert attrs["llm.input_messages.2.message.role"] == "assistant"
    assert attrs["llm.input_messages.2.message.tool_calls.0.tool_call.id"] == expected_id
    assert (
        attrs["llm.input_messages.2.message.tool_calls.0.tool_call.function.name"] == "search_docs"
    )
    assert (
        attrs["llm.input_messages.2.message.tool_calls.0.tool_call.function.arguments"]
        == '{"query": "mcp"}'
    )
    assert attrs["llm.input_messages.3.message.role"] == "tool"
    assert attrs["llm.input_messages.3.message.tool_call_id"] == expected_id
    assert attrs["llm.input_messages.3.message.content"] == expected_tool_content
    assert attrs["llm.input_messages.4.message.role"] == "assistant"
    assert attrs["llm.input_messages.4.message.content"] == "Done."
    assert attrs["llm.input_messages.5.message.role"] == "user"
    assert attrs["llm.input_messages.5.message.content"] == "Follow-up."


def test_input_replayed_mcp_call_without_result_does_not_shift_indices() -> None:
    items: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="List tools."),
        ResponseMcpCallParam(
            id="mcp_no_res",
            type="mcp_call",
            server_label="docs",
            name="ping",
            arguments="{}",
        ),
        EasyInputMessageParam(role="user", content="Next turn."),
    ]

    attrs = dict(_get_attributes_from_input(items))

    assert attrs["llm.input_messages.2.message.role"] == "assistant"
    assert attrs["llm.input_messages.2.message.tool_calls.0.tool_call.id"] == "mcp_no_res"
    assert attrs["llm.input_messages.2.message.tool_calls.0.tool_call.function.name"] == "ping"
    assert "llm.input_messages.2.message.tool_calls.0.tool_call.function.arguments" not in attrs
    assert attrs["llm.input_messages.3.message.role"] == "user"
    assert attrs["llm.input_messages.3.message.content"] == "Next turn."


def test_processor_round_trip_mcp_call_output_and_replayed_input() -> None:
    processor, exporter = _make_processor()
    mcp_id = "mcp_roundtrip_1"
    args_json = '{"city": "Tokyo"}'
    result_text = '{"temp_c": 22, "condition": "clear"}'

    first_response = Response(
        id="resp-mcp-1",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseMcpCall(
                id=mcp_id,
                type="mcp_call",
                server_label="weather-mcp",
                name="get_weather",
                arguments=args_json,
                output=result_text,
                status="completed",
            ),
            ResponseOutputMessage(
                id="msg-mcp-1",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(
                        type="output_text", text="Tokyo is 22C and clear.", annotations=[]
                    )
                ],
            ),
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    follow_up_input: list[ResponseInputItemParam] = [
        EasyInputMessageParam(role="user", content="Weather in Tokyo?"),
        ResponseMcpCallParam(
            id=mcp_id,
            type="mcp_call",
            server_label="weather-mcp",
            name="get_weather",
            arguments=args_json,
            output=result_text,
            status="completed",
        ),
        EasyInputMessageParam(role="assistant", content="Tokyo is 22C and clear."),
        EasyInputMessageParam(role="user", content="Thanks!"),
    ]

    _run_spans(
        processor,
        [
            _FakeSpan(
                "first-response",
                None,
                ResponseSpanData(response=first_response, input=follow_up_input[:1]),
            ),
            _FakeSpan(
                "follow-up-response",
                None,
                ResponseSpanData(response=_text_response("Anytime!"), input=follow_up_input),
            ),
        ],
    )

    llm_spans = [
        _attrs(span)
        for span in exporter.get_finished_spans()
        if _attrs(span).get("openinference.span.kind") == "LLM"
    ]
    first_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.output_messages.0.message.tool_calls.0.tool_call.id") == mcp_id
    )
    follow_up_attrs = next(
        attrs
        for attrs in llm_spans
        if attrs.get("llm.input_messages.2.message.tool_calls.0.tool_call.id") == mcp_id
    )

    first_output_msgs = {
        k: v for k, v in first_attrs.items() if k.startswith("llm.output_messages.")
    }
    assert first_output_msgs == {
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": mcp_id,
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "get_weather",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": args_json,
        "llm.output_messages.1.message.role": "tool",
        "llm.output_messages.1.message.tool_call_id": mcp_id,
        "llm.output_messages.1.message.content": result_text,
        "llm.output_messages.2.message.role": "assistant",
        "llm.output_messages.2.message.contents.0.message_content.type": "text",
        "llm.output_messages.2.message.contents.0.message_content.text": "Tokyo is 22C and clear.",
        "llm.output_messages.2.message.content": "Tokyo is 22C and clear.",
    }

    follow_up_input_msgs = {
        k: v for k, v in follow_up_attrs.items() if k.startswith("llm.input_messages.")
    }
    assert follow_up_input_msgs == {
        "llm.input_messages.1.message.role": "user",
        "llm.input_messages.1.message.content": "Weather in Tokyo?",
        "llm.input_messages.2.message.role": "assistant",
        "llm.input_messages.2.message.tool_calls.0.tool_call.id": mcp_id,
        "llm.input_messages.2.message.tool_calls.0.tool_call.function.name": "get_weather",
        "llm.input_messages.2.message.tool_calls.0.tool_call.function.arguments": args_json,
        "llm.input_messages.3.message.role": "tool",
        "llm.input_messages.3.message.tool_call_id": mcp_id,
        "llm.input_messages.3.message.content": result_text,
        "llm.input_messages.4.message.role": "assistant",
        "llm.input_messages.4.message.content": "Tokyo is 22C and clear.",
        "llm.input_messages.5.message.role": "user",
        "llm.input_messages.5.message.content": "Thanks!",
    }


@pytest.mark.parametrize(
    ("config", "expected_output_msgs", "expect_raw_redacted"),
    [
        pytest.param(
            TraceConfig(hide_output_text=True),
            {
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.tool_calls.0.tool_call.id": "mcp_secret",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": (
                    "read_secret"
                ),
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": (
                    '{"key": "api_token"}'
                ),
                "llm.output_messages.1.message.role": "tool",
                "llm.output_messages.1.message.tool_call_id": "mcp_secret",
                "llm.output_messages.1.message.content": REDACTED_VALUE,
            },
            False,
            id="hide_text",
        ),
        pytest.param(TraceConfig(hide_output_messages=True), {}, False, id="hide_messages"),
        pytest.param(TraceConfig(hide_outputs=True), {}, True, id="hide_outputs"),
    ],
)
def test_mcp_call_output_respects_trace_config_masking(
    config: TraceConfig,
    expected_output_msgs: dict[str, Any],
    expect_raw_redacted: bool,
) -> None:
    secret = "super-secret-mcp-result"
    response = Response(
        id="resp-mask",
        created_at=0.0,
        model="gpt-4o-mini",
        object="response",
        output=[
            ResponseMcpCall(
                id="mcp_secret",
                type="mcp_call",
                server_label="vault",
                name="read_secret",
                arguments='{"key": "api_token"}',
                output=secret,
                status="completed",
            )
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )

    # Positive control: unmasked processor actually emits the MCP tool message containing secret.
    unmasked_processor, unmasked_exporter = _make_processor()
    _run_spans(
        unmasked_processor,
        [_FakeSpan("s-baseline", None, ResponseSpanData(response=response, input=None))],
    )
    [baseline_attrs] = [
        _attrs(s)
        for s in unmasked_exporter.get_finished_spans()
        if _attrs(s).get("openinference.span.kind") == "LLM"
    ]
    assert baseline_attrs["llm.output_messages.1.message.content"] == secret

    processor, exporter = _make_processor(config=config)
    _run_spans(processor, [_FakeSpan("s1", None, ResponseSpanData(response=response, input=None))])

    [llm_attrs] = [
        _attrs(s)
        for s in exporter.get_finished_spans()
        if _attrs(s).get("openinference.span.kind") == "LLM"
    ]
    output_message_attrs = {
        k: v for k, v in llm_attrs.items() if k.startswith("llm.output_messages.")
    }
    assert output_message_attrs == expected_output_msgs
    assert secret not in str(output_message_attrs)
    if expect_raw_redacted:
        assert llm_attrs["output.value"] == REDACTED_VALUE
        assert secret not in str(llm_attrs)


@pytest.mark.parametrize(
    ("config", "expected_input_msgs", "expect_raw_redacted"),
    [
        pytest.param(
            TraceConfig(hide_input_text=True),
            {
                "llm.input_messages.1.message.role": "assistant",
                "llm.input_messages.1.message.tool_calls.0.tool_call.id": "mcp_in_secret",
                "llm.input_messages.1.message.tool_calls.0.tool_call.function.name": (
                    "read_secret"
                ),
                "llm.input_messages.1.message.tool_calls.0.tool_call.function.arguments": (
                    '{"key": "api_token"}'
                ),
                "llm.input_messages.2.message.role": "tool",
                "llm.input_messages.2.message.tool_call_id": "mcp_in_secret",
                "llm.input_messages.2.message.content": REDACTED_VALUE,
            },
            False,
            id="hide_text",
        ),
        pytest.param(TraceConfig(hide_input_messages=True), {}, False, id="hide_messages"),
        pytest.param(TraceConfig(hide_inputs=True), {}, True, id="hide_inputs"),
    ],
)
def test_mcp_call_replayed_input_respects_trace_config_masking(
    config: TraceConfig,
    expected_input_msgs: dict[str, Any],
    expect_raw_redacted: bool,
) -> None:
    secret = "super-secret-replayed-mcp-result"
    replayed_input: list[ResponseInputItemParam] = [
        ResponseMcpCallParam(
            id="mcp_in_secret",
            type="mcp_call",
            server_label="vault",
            name="read_secret",
            arguments='{"key": "api_token"}',
            output=secret,
            status="completed",
        )
    ]

    # Positive control: unmasked processor actually emits the replayed MCP tool message.
    unmasked_processor, unmasked_exporter = _make_processor()
    _run_spans(
        unmasked_processor,
        [
            _FakeSpan(
                "s-baseline",
                None,
                ResponseSpanData(response=_text_response("ok"), input=replayed_input),
            )
        ],
    )
    [baseline_attrs] = [
        _attrs(s)
        for s in unmasked_exporter.get_finished_spans()
        if _attrs(s).get("openinference.span.kind") == "LLM"
    ]
    assert baseline_attrs["llm.input_messages.2.message.content"] == secret

    processor, exporter = _make_processor(config=config)
    _run_spans(
        processor,
        [
            _FakeSpan(
                "s1",
                None,
                ResponseSpanData(response=_text_response("ok"), input=replayed_input),
            )
        ],
    )

    [llm_attrs] = [
        _attrs(s)
        for s in exporter.get_finished_spans()
        if _attrs(s).get("openinference.span.kind") == "LLM"
    ]
    input_message_attrs = {
        k: v for k, v in llm_attrs.items() if k.startswith("llm.input_messages.")
    }
    assert input_message_attrs == expected_input_msgs
    assert secret not in str(input_message_attrs)
    if expect_raw_redacted:
        assert llm_attrs["input.value"] == REDACTED_VALUE
        assert secret not in str(llm_attrs)
