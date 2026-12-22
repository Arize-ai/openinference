import gc
import weakref
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.claude_agent_sdk._wrappers import _TurnUsageAccumulator
from openinference.semconv.trace import SpanAttributes

from .conftest import ReplayTransport

_SESSION_ID = "turn-usage-retention-session"


def _replay_messages(assistant_count: int, cli_version: str) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {
            "type": "control_response",
            "response": {"subtype": "success", "request_id": "req_1", "response": {}},
        },
        {
            "type": "system",
            "subtype": "init",
            "session_id": _SESSION_ID,
            "claude_code_version": cli_version,
            "model": "claude-sonnet-4-6",
            "tools": [],
            "mcp_servers": [],
        },
    ]
    for i in range(assistant_count):
        messages.append(
            {
                "type": "assistant",
                "parent_tool_use_id": None,
                "session_id": _SESSION_ID,
                "message": {
                    "id": f"msg_{i}",
                    "model": "claude-sonnet-4-6",
                    "role": "assistant",
                    "type": "message",
                    "content": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            }
        )
    messages.append(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "duration_ms": 1,
            "duration_api_ms": 1,
            "num_turns": assistant_count,
            "session_id": _SESSION_ID,
            "result": "done",
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 1, "output_tokens": 2 * assistant_count},
        }
    )
    return messages


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_query_usage_work_is_linear_in_assistant_message_count(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming N assistant messages must not re-sum all earlier usage on each message."""
    from claude_agent_sdk import ClaudeAgentOptions, query

    count = 200
    sums = 0
    original = _TurnUsageAccumulator.attributes

    def counting_attributes(self: _TurnUsageAccumulator) -> dict[str, int]:
        nonlocal sums
        sums += 1
        return original(self)

    # Each sum walks every message seen so far, so summing per message is quadratic.
    monkeypatch.setattr(_TurnUsageAccumulator, "attributes", counting_attributes)

    transport = ReplayTransport(_replay_messages(count, cli_version="2.1.277"))
    async for _ in query(
        prompt="hi",
        options=ClaudeAgentOptions(permission_mode="bypassPermissions"),
        transport=transport,
    ):
        pass

    spans = in_memory_span_exporter.get_finished_spans()
    (agent_span,) = [s for s in spans if s.name == "ClaudeAgentSDK.query"]
    attrs = dict(agent_span.attributes or {})
    # Usage is still reported correctly: summed prompt tokens, result output tokens.
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == count
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 2 * count
    assert attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 3 * count
    # The sum is only read for the result message, so it is taken once.
    assert sums == 1, f"turn usage summed {sums} times for {count} assistant messages"


class _WeakDict(dict):  # type: ignore[type-arg]
    """A dict subclass that can be weakly referenced, standing in for a padded usage payload."""

    __slots__ = ("__weakref__",)


def test_turn_usage_accumulator_does_not_retain_provider_usage_mapping() -> None:
    """Only the token counts needed for totals may be kept, not the whole usage mapping."""
    accumulator = _TurnUsageAccumulator()
    accumulator.add({"subtype": "init", "claude_code_version": "2.1.277"})
    usage = _WeakDict({"input_tokens": 3, "output_tokens": 4, "padding": [[] for _ in range(1000)]})
    usage_ref = weakref.ref(usage)
    accumulator.add({"message_id": "msg_1", "usage": usage, "parent_tool_use_id": None})
    del usage
    gc.collect()

    assert accumulator.attributes()[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 3
    assert usage_ref() is None, "accumulator retains the provider's full usage mapping"
