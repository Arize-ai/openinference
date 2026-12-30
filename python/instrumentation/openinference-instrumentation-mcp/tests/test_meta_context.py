import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import TextContent

from openinference.instrumentation.config import REDACTED_VALUE
from openinference.semconv.trace import SpanAttributes
from tests.collector import OTLPServer, Telemetry


def _server_spans(telemetry: Telemetry, name: str) -> List[Dict[str, Any]]:
    """Attributes of every span named `name` exported by the test server's tracer."""
    return [
        {kv.key: kv.value.string_value for kv in span.attributes}
        for resource_spans in telemetry.traces
        for scope_spans in resource_spans.scope_spans
        if scope_spans.scope.name == "mcp-test-server"
        for span in scope_spans.spans
        if span.name == name
    ]


async def _call_work(
    otlp_collector: OTLPServer, suppress_tracing: bool = False, **call_kwargs: Any
) -> Any:
    server_script = str(Path(__file__).parent / "mcpserver_context.py")
    env = {
        "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://localhost:{otlp_collector.server_port}/",
        "PYTHONPATH": str(Path(__file__).parent.parent),
    }
    if suppress_tracing:
        env["MCP_SUPPRESS_TRACING"] = "1"
    async with stdio_client(
        StdioServerParameters(command=sys.executable, args=[server_script], env=env)
    ) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        return await client.call_tool("work", **call_kwargs)


async def _on_progress(progress: float, total: Optional[float], message: Optional[str]) -> None:
    pass


def _assert_app_scopes_applied(telemetry: Telemetry) -> None:
    spans = _server_spans(telemetry, "work")
    assert len(spans) == 1
    attributes = spans[0]
    assert attributes.pop(SpanAttributes.SESSION_ID) == "app-session"
    assert attributes.pop(SpanAttributes.USER_ID) == "app-user"
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert not attributes


async def test_server_scope_applies_to_request_without_meta(
    telemetry: Telemetry, otlp_collector: OTLPServer
) -> None:
    await _call_work(otlp_collector)
    _assert_app_scopes_applied(telemetry)


async def test_server_scope_applies_to_request_with_progress_token_meta(
    telemetry: Telemetry, otlp_collector: OTLPServer
) -> None:
    """A progressToken makes params._meta non-empty; the app's context scopes must still apply."""
    await _call_work(otlp_collector, progress_callback=_on_progress)
    _assert_app_scopes_applied(telemetry)


async def test_server_suppress_tracing_applies_to_request_with_progress_token_meta(
    telemetry: Telemetry, otlp_collector: OTLPServer
) -> None:
    result = await _call_work(otlp_collector, suppress_tracing=True, progress_callback=_on_progress)
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "done"
    assert _server_spans(telemetry, "work") == []
