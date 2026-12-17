"""Tests for spans emitted while a query() message stream is being consumed.

The SDK's real message parser and the instrumentor's real wrappers run against a
ReplayTransport fed hand-written (or cassette-recorded) CLI stream-json messages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

import pytest
import yaml
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.claude_agent_sdk import ClaudeAgentSDKInstrumentor

from .conftest import ReplayTransport

_SESSION_ID = "11111111-2222-3333-4444-555555555555"
_CASSETTE_DIR = Path(__file__).parent / "cassettes" / "test_instrumentor"

_INIT_RESPONSE: dict[str, Any] = {
    "type": "control_response",
    "response": {"subtype": "success", "request_id": "placeholder", "response": {}},
}


def _assistant(
    content: list[dict[str, Any]], parent_tool_use_id: str | None = None
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "message": {
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": content,
            "stop_reason": None,
            "usage": {"input_tokens": 3, "output_tokens": 5},
        },
        "parent_tool_use_id": parent_tool_use_id,
        "session_id": _SESSION_ID,
    }


def _user(content: list[dict[str, Any]], parent_tool_use_id: str | None = None) -> dict[str, Any]:
    return {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": parent_tool_use_id,
        "session_id": _SESSION_ID,
    }


_RESULT: dict[str, Any] = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "duration_ms": 10,
    "duration_api_ms": 8,
    "num_turns": 1,
    "session_id": _SESSION_ID,
    "result": "done",
    "usage": {"input_tokens": 3, "output_tokens": 5},
}


def _has_text(message: Any, prefix: str) -> bool:
    blocks = getattr(message, "content", None)
    return isinstance(blocks, list) and any(
        getattr(b, "text", "").startswith(prefix) for b in blocks
    )


def _finished(exporter: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.name == name]


@pytest.fixture
def hide_inputs_instrument(
    in_memory_span_exporter: InMemorySpanExporter,
) -> Any:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    ClaudeAgentSDKInstrumentor().instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_inputs=True)
    )
    yield
    ClaudeAgentSDKInstrumentor().uninstrument()


async def _stream(messages: list[dict[str, Any]]) -> AsyncIterator[Any]:
    from claude_agent_sdk import ClaudeAgentOptions, query

    options = ClaudeAgentOptions(permission_mode="bypassPermissions")
    transport = ReplayTransport([_INIT_RESPONSE, *messages])
    async for message in query(prompt="hello", options=options, transport=transport):
        yield message


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_user_message_text_is_not_exported_as_output_when_inputs_hidden(
    hide_inputs_instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A streamed user message (e.g. a skill expansion) is model input, not llm.output_messages."""
    canary = "SKILL-EXPANSION-CANARY-7f3a"
    reply = "The assistant reply"
    messages = [
        _user([{"type": "text", "text": canary}]),
        _assistant([{"type": "text", "text": reply}]),
        _RESULT,
    ]
    async for _ in _stream(messages):
        pass

    (span,) = _finished(in_memory_span_exporter, "ClaudeAgentSDK.query")
    attrs = dict(span.attributes or {})
    leaked = {k: v for k, v in attrs.items() if canary in str(v)}
    assert not leaked, f"user message text exported despite hide_inputs: {leaked}"
    output_text = [v for k, v in attrs.items() if str(k).startswith("llm.output_messages")]
    assert reply in output_text


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_server_tool_use_span_ends_before_query_finishes(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A server tool (web_search) has no result block, so its TOOL span must not stay open."""
    messages = [
        _assistant(
            [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_01",
                    "name": "web_search",
                    "input": {"query": "openinference"},
                }
            ]
        ),
        _assistant([{"type": "text", "text": "Here is what I found."}]),
        _RESULT,
    ]
    # Snapshot taken once the final assistant text message is consumed (query() still running).
    snapshot: dict[str, list[ReadableSpan]] = {}
    async for message in _stream(messages):
        if _has_text(message, "Here is what"):
            snapshot["web_search"] = _finished(in_memory_span_exporter, "web_search")
            snapshot["query"] = _finished(in_memory_span_exporter, "ClaudeAgentSDK.query")
    assert snapshot and not snapshot["query"]
    assert snapshot["web_search"], "web_search TOOL span is still open after later messages arrived"


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_server_tool_use_span_is_not_abandoned(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    messages = [
        _assistant(
            [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_01",
                    "name": "web_search",
                    "input": {"query": "openinference"},
                }
            ]
        ),
        _assistant([{"type": "text", "text": "Here is what I found."}]),
        _RESULT,
    ]
    async for _ in _stream(messages):
        pass
    (span,) = _finished(in_memory_span_exporter, "web_search")
    assert span.status.status_code != StatusCode.ERROR, span.status.description


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_foreground_subagent_span_ends_when_agent_tool_result_arrives(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """The root-level tool_result for the Agent tool_use completes the subagent span."""
    from claude_agent_sdk import ClaudeAgentOptions, query

    data = yaml.safe_load((_CASSETTE_DIR / "test_query_task_subagent_spans.yaml").read_text())
    options = ClaudeAgentOptions(permission_mode="bypassPermissions")
    transport = ReplayTransport(data["messages"])

    agent_result_seen = False
    snapshot: dict[str, list[ReadableSpan]] = {}
    async for message in query(prompt="go", options=options, transport=transport):
        if agent_result_seen and not snapshot:
            # First message after the Agent tool_result; query() is still running.
            snapshot["agent"] = _finished(in_memory_span_exporter, "ClaudeAgentSDK.Agent")
            snapshot["query"] = _finished(in_memory_span_exporter, "ClaudeAgentSDK.query")
        content = getattr(message, "content", None)
        if (
            getattr(message, "parent_tool_use_id", None) is None
            and isinstance(content, list)
            and any(type(b).__name__ == "ToolResultBlock" for b in content)
        ):
            agent_result_seen = True
    assert snapshot and not snapshot["query"]
    assert snapshot["agent"], "subagent AGENT span still open after Agent tool_result"


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_background_subagent_span_ends_on_task_notification(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A task_notification with a terminal status completes the subagent span."""
    tool_use_id = "toolu_bg01"
    messages = [
        _assistant(
            [
                {
                    "type": "tool_use",
                    "id": tool_use_id,
                    "name": "Agent",
                    "input": {"prompt": "do it", "run_in_background": True},
                }
            ]
        ),
        {
            "type": "system",
            "subtype": "task_started",
            "task_id": "task_1",
            "description": "do it",
            "tool_use_id": tool_use_id,
            "session_id": _SESSION_ID,
            "uuid": "u-1",
        },
        _assistant([{"type": "text", "text": "working"}], parent_tool_use_id=tool_use_id),
        {
            "type": "system",
            "subtype": "task_notification",
            "task_id": "task_1",
            "status": "completed",
            "output_file": "/tmp/out",
            "summary": "done",
            "tool_use_id": tool_use_id,
            "session_id": _SESSION_ID,
            "uuid": "u-2",
        },
        _assistant([{"type": "text", "text": "The background agent finished."}]),
        _RESULT,
    ]
    snapshot: dict[str, list[ReadableSpan]] = {}
    async for message in _stream(messages):
        if _has_text(message, "The background"):
            snapshot["agent"] = _finished(in_memory_span_exporter, "ClaudeAgentSDK.Agent")
            snapshot["query"] = _finished(in_memory_span_exporter, "ClaudeAgentSDK.query")
    assert snapshot and not snapshot["query"]
    assert snapshot["agent"], "subagent AGENT span still open after task_notification"


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_background_subagent_span_stays_open_after_launch_tool_result(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A tool_result reporting a still-running task does not end the subagent span."""
    tool_use_id = "toolu_bg02"
    messages = [
        _assistant([{"type": "tool_use", "id": tool_use_id, "name": "Agent", "input": {}}]),
        _user([{"type": "text", "text": "subagent prompt"}], parent_tool_use_id=tool_use_id),
        {
            **_user([{"type": "tool_result", "tool_use_id": tool_use_id, "content": "launched"}]),
            "tool_use_result": {"status": "async_launched"},
        },
        _assistant([{"type": "text", "text": "Still running."}], parent_tool_use_id=tool_use_id),
        _RESULT,
    ]
    snapshot: list[ReadableSpan] | None = None
    async for message in _stream(messages):
        if _has_text(message, "Still running."):
            snapshot = _finished(in_memory_span_exporter, "ClaudeAgentSDK.Agent")
    assert snapshot == [], "subagent span ended by the tool_result of a background launch"
    assert len(_finished(in_memory_span_exporter, "ClaudeAgentSDK.Agent")) == 1


@pytest.mark.timeout(30)
@pytest.mark.asyncio
async def test_background_subagent_span_ends_on_terminal_task_updated(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """task_updated carries only the task id, mapped to the tool use by task_started."""
    tool_use_id = "toolu_bg03"

    def task_updated(status: str) -> dict[str, Any]:
        return {
            "type": "system",
            "subtype": "task_updated",
            "task_id": "task_3",
            "patch": {"status": status},
            "session_id": _SESSION_ID,
            "uuid": f"u-{status}",
        }

    messages = [
        _assistant([{"type": "tool_use", "id": tool_use_id, "name": "Agent", "input": {}}]),
        {
            "type": "system",
            "subtype": "task_started",
            "task_id": "task_3",
            "description": "do it",
            "tool_use_id": tool_use_id,
            "session_id": _SESSION_ID,
            "uuid": "u-start",
        },
        _assistant([{"type": "text", "text": "working"}], parent_tool_use_id=tool_use_id),
        task_updated("running"),
        _assistant([{"type": "text", "text": "Still working."}]),
        task_updated("killed"),
        _assistant([{"type": "text", "text": "The background agent stopped."}]),
        _RESULT,
    ]
    snapshots: dict[str, list[ReadableSpan]] = {}
    async for message in _stream(messages):
        for prefix in ("Still working.", "The background"):
            if _has_text(message, prefix):
                snapshots[prefix] = _finished(in_memory_span_exporter, "ClaudeAgentSDK.Agent")
    assert snapshots["Still working."] == [], "subagent span ended by a non-terminal status"
    assert snapshots["The background"], "subagent span still open after terminal task_updated"
