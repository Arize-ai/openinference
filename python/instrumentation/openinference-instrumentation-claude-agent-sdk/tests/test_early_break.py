import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


async def _query(transport: Any) -> None:
    from claude_agent_sdk import ResultMessage, query

    async for message in query(prompt="hi", transport=transport):
        if isinstance(message, ResultMessage):
            break


async def _client(transport: Any) -> None:
    from claude_agent_sdk import ClaudeSDKClient, ResultMessage

    async with ClaudeSDKClient(transport=transport) as client:
        await client.query("hi")
        async for message in client.receive_response():
            if isinstance(message, ResultMessage):
                break


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(_query, marks=pytest.mark.cassette("test_query_real_agent_span"), id="query"),
        pytest.param(
            _client, marks=pytest.mark.cassette("test_client_real_agent_span"), id="client"
        ),
    ],
)
async def test_break_on_result_does_not_leak_span_into_caller(
    run: Any,
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
    cassette_transport: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    messages = cassette_transport._messages
    for _ in range(2):
        await run(type(cassette_transport)(messages=messages))
        assert not trace_api.get_current_span().get_span_context().is_valid
        for _ in range(10):
            await asyncio.sleep(0)
    first, second = in_memory_span_exporter.get_finished_spans()
    assert first.context is not None and second.context is not None
    assert second.parent is None
    assert second.context.trace_id != first.context.trace_id
    assert "Failed to detach context" not in caplog.text


@pytest.mark.cassette("test_query_real_agent_span")
async def test_sdk_code_runs_under_the_agent_span(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
    cassette_transport: Any,
) -> None:
    """The SDK sends the current span to the CLI as TRACEPARENT when it connects."""
    from claude_agent_sdk import query

    seen: list[int] = []

    class Transport(type(cassette_transport)):  # type: ignore[misc]
        async def connect(self) -> None:
            seen.append(trace_api.get_current_span().get_span_context().span_id)
            await super().connect()

        async def close(self) -> None:
            seen.append(trace_api.get_current_span().get_span_context().span_id)
            await super().close()

    async for _ in query(prompt="hi", transport=Transport(cassette_transport._messages)):
        assert not trace_api.get_current_span().get_span_context().is_valid
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.context is not None
    assert seen == [span.context.span_id] * 2


async def test_error_raised_before_the_first_message_is_recorded(
    instrument: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from claude_agent_sdk import query

    with pytest.raises(TypeError):
        async for _ in query(prompt="hi", bogus=1):  # type: ignore[call-arg]
            pass
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code is trace_api.StatusCode.ERROR
    assert not trace_api.get_current_span().get_span_context().is_valid


@pytest.mark.parametrize("wrapper_name", ["_QueryWrapper", "_ClientReceiveResponseWrapper"])
async def test_error_while_closing_the_sdk_generator_is_recorded(
    wrapper_name: str,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from openinference.instrumentation.claude_agent_sdk import _wrappers

    async def sdk_generator(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        try:
            yield object()
        finally:
            raise RuntimeError("cleanup failed")

    wrapper = getattr(_wrappers, wrapper_name)(tracer_provider.get_tracer(__name__))
    messages = wrapper(sdk_generator, SimpleNamespace(), (), {})
    await messages.__anext__()
    with pytest.raises(RuntimeError, match="cleanup failed"):
        await messages.aclose()
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code is trace_api.StatusCode.ERROR
    assert [event.name for event in span.events] == ["exception"]
