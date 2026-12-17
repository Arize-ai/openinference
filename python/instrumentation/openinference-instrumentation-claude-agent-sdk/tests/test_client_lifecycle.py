"""Lifecycle tests for the tracing hooks the instrumentor injects into the SDK.

These drive the real `claude_agent_sdk` `query()` / `ClaudeSDKClient` over in-memory
transports that speak the CLI's stream-json protocol.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from claude_agent_sdk._internal.transport import Transport
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import suppress_tracing, using_trace_config
from openinference.semconv.trace import SpanAttributes

from .conftest import ReplayTransport


def _initialize_response() -> dict[str, Any]:
    # The request_id is substituted by ReplayTransport / _CliLikeTransport.
    return {
        "type": "control_response",
        "response": {"subtype": "success", "request_id": "req_1", "response": {"commands": []}},
    }


def _turn(text: str, session_id: str = "sess-1") -> list[dict[str, Any]]:
    """Messages the CLI emits for one answered turn: an assistant message and a result."""
    return [
        {
            "type": "assistant",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            "parent_tool_use_id": None,
            "session_id": session_id,
        },
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "duration_ms": 1,
            "duration_api_ms": 1,
            "num_turns": 1,
            "result": text,
            "session_id": session_id,
            "total_cost_usd": 0.0,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    ]


class _CliLikeTransport(Transport):
    """Behaves like the real CLI subprocess for an idle session.

    It answers the SDK's `initialize` control request, then keeps its output stream open
    (the process stays alive) until the SDK closes stdin via `end_input()`, as the CLI does
    when no prompt is ever sent.
    """

    def __init__(self) -> None:
        self._out: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.stdin_closed = False

    async def connect(self) -> None:
        pass

    async def write(self, data: str) -> None:
        msg = json.loads(data)
        if msg.get("type") == "control_request" and msg["request"]["subtype"] == "initialize":
            response = _initialize_response()
            response["response"]["request_id"] = msg["request_id"]
            await self._out.put(response)

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        return self._gen()

    async def _gen(self) -> AsyncIterator[dict[str, Any]]:
        while (msg := await self._out.get()) is not None:
            yield msg

    async def close(self) -> None:
        await self._out.put(None)

    async def end_input(self) -> None:
        self.stdin_closed = True
        await self._out.put(None)

    def is_ready(self) -> bool:
        return True


async def _empty_prompt() -> AsyncIterator[dict[str, Any]]:
    return
    yield {}  # pragma: no cover


async def _drain_query_with_empty_prompt() -> None:
    from claude_agent_sdk import ClaudeAgentOptions, query

    async for _ in query(
        prompt=_empty_prompt(), options=ClaudeAgentOptions(), transport=_CliLikeTransport()
    ):
        pass


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_query_without_tracing_completes_on_empty_prompt_stream() -> None:
    """Control: the bare SDK closes stdin for an empty prompt stream, so query() returns."""
    await asyncio.wait_for(_drain_query_with_empty_prompt(), timeout=5)


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_query_with_tracing_completes_on_empty_prompt_stream(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Tracing hooks must not keep stdin open when the app configured no hooks."""
    await asyncio.wait_for(_drain_query_with_empty_prompt(), timeout=5)


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_client_reconnect_uses_options_mutated_between_sessions(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """The SDK reads `client.options` on every connect(); tracing must not freeze a copy."""
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

    async def allow_all(*_: Any, **__: Any) -> Any:
        raise AssertionError("never invoked")

    options = ClaudeAgentOptions()
    client = ClaudeSDKClient(options=options, transport=ReplayTransport([_initialize_response()]))
    await client.connect()
    await client.disconnect()

    options.can_use_tool = allow_all
    client._custom_transport = ReplayTransport([_initialize_response()])
    await client.connect()
    try:
        assert client._query is not None
        assert client._query.can_use_tool is allow_all
    finally:
        await client.disconnect()


async def _read_turn(client: Any) -> None:
    async for _ in client.receive_response():
        pass


def _exported_attribute_values(in_memory_span_exporter: InMemorySpanExporter) -> list[str]:
    return [
        str(value)
        for span in in_memory_span_exporter.get_finished_spans()
        for value in (span.attributes or {}).values()
    ]


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_client_follow_up_turn_does_not_record_hidden_prompt(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A prompt sent under hide_inputs must not surface on a later receive_response() span."""
    from claude_agent_sdk import ClaudeSDKClient

    transport = ReplayTransport([_initialize_response(), *_turn("one"), *_turn("two")])
    async with ClaudeSDKClient(transport=transport) as client:
        with using_trace_config(hide_inputs=True):
            await client.query("SECRET-PROMPT")
            await _read_turn(client)
        # The agent's follow-up turn is read outside the hide_inputs scope.
        await _read_turn(client)

    assert not any(
        "SECRET-PROMPT" in v for v in _exported_attribute_values(in_memory_span_exporter)
    )


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_client_response_span_does_not_record_later_hidden_prompt(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A later hidden prompt must not overwrite the input of an earlier turn's span."""
    from claude_agent_sdk import ClaudeSDKClient

    transport = ReplayTransport([_initialize_response(), *_turn("one"), *_turn("two")])
    async with ClaudeSDKClient(transport=transport) as client:
        await client.query("ALICE-Q")
        with using_trace_config(hide_inputs=True):
            await client.query("BOB-Q")
        await _read_turn(client)
        await _read_turn(client)

    assert not any("BOB-Q" in v for v in _exported_attribute_values(in_memory_span_exporter))


class _RecordingReplayTransport(ReplayTransport):
    """ReplayTransport that keeps the hooks the SDK registers with the CLI at initialize."""

    def __init__(self, messages: list[dict[str, Any]]) -> None:
        super().__init__(messages)
        self.initialize_hooks: Any = "not sent"

    async def write(self, data: str) -> None:
        msg = json.loads(data.strip())
        request = msg.get("request") or {}
        if msg.get("type") == "control_request" and request.get("subtype") == "initialize":
            self.initialize_hooks = request.get("hooks")
        await super().write(data)


async def _noop_hook(input_data: Any, tool_use_id: str | None, context: Any) -> Any:
    return {}


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_query_without_app_hooks_registers_no_hooks(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from claude_agent_sdk import ClaudeAgentOptions, query

    transport = _RecordingReplayTransport([_initialize_response(), *_turn("one")])
    async for _ in query(prompt="hi", options=ClaudeAgentOptions(), transport=transport):
        pass
    assert transport.initialize_hooks is None


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_query_with_app_hooks_also_registers_tracing_hooks(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from claude_agent_sdk import ClaudeAgentOptions, HookMatcher, query

    options = ClaudeAgentOptions(hooks={"Stop": [HookMatcher(hooks=[_noop_hook])]})
    transport = _RecordingReplayTransport([_initialize_response(), *_turn("one")])
    async for _ in query(prompt="hi", options=options, transport=transport):
        pass
    assert set(transport.initialize_hooks) == {
        "Stop",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
    }


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_client_connect_registers_tracing_hooks_unless_prompt_is_a_stream(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from claude_agent_sdk import ClaudeSDKClient

    transport = _RecordingReplayTransport([_initialize_response()])
    client = ClaudeSDKClient(transport=transport)
    await client.connect()
    await client.disconnect()
    assert set(transport.initialize_hooks) == {"PreToolUse", "PostToolUse", "PostToolUseFailure"}

    stream_transport = _RecordingReplayTransport([_initialize_response()])
    client = ClaudeSDKClient(transport=stream_transport)
    await client.connect(prompt=_empty_prompt())
    await client.disconnect()
    assert stream_transport.initialize_hooks is None


def _receive_response_inputs(in_memory_span_exporter: InMemorySpanExporter) -> list[Any]:
    return [
        (span.attributes or {}).get(SpanAttributes.INPUT_VALUE)
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name == "ClaudeAgentSDK.ClaudeSDKClient.receive_response"
    ]


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_client_prompts_sent_before_a_response_are_recorded_once(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from claude_agent_sdk import ClaudeSDKClient

    transport = ReplayTransport([_initialize_response(), *_turn("one"), *_turn("two")])
    async with ClaudeSDKClient(transport=transport) as client:
        await client.query("FIRST")
        await client.query("SECOND")
        await _read_turn(client)
        await _read_turn(client)

    assert _receive_response_inputs(in_memory_span_exporter) == ['["FIRST", "SECOND"]', None]


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_client_suppressed_prompt_is_not_recorded_on_next_turn(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from claude_agent_sdk import ClaudeSDKClient

    transport = ReplayTransport([_initialize_response(), *_turn("one"), *_turn("two")])
    async with ClaudeSDKClient(transport=transport) as client:
        with suppress_tracing():
            await client.query("SUPPRESSED")
            await _read_turn(client)
        await client.query("TRACED")
        await _read_turn(client)

    assert _receive_response_inputs(in_memory_span_exporter) == ["TRACED"]


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_client_reconnect_drops_prompts_from_the_previous_connection(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from claude_agent_sdk import ClaudeSDKClient

    client = ClaudeSDKClient(transport=ReplayTransport([_initialize_response()]))
    await client.connect()
    await client.query("UNANSWERED")
    await client.disconnect()

    client._custom_transport = ReplayTransport([_initialize_response(), *_turn("one")])
    await client.connect()
    try:
        await client.query("NEW")
        await _read_turn(client)
    finally:
        await client.disconnect()

    assert _receive_response_inputs(in_memory_span_exporter) == ["NEW"]
