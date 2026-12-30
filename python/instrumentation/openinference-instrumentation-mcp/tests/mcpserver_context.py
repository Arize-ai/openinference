"""Stdio MCP server that runs inside an application-level OpenInference context scope.

The `using_attributes` and `using_trace_config` scopes enclose the whole server (not the
tool handler), as they would for a per-request middleware or a scope around `server.run`.
With MCP_SUPPRESS_TRACING set, a `suppress_tracing` scope encloses the server as well.
"""

import os
from contextlib import ExitStack
from importlib import import_module
from typing import Any

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from openinference.instrumentation import (
    OITracer,
    TraceConfig,
    suppress_tracing,
    using_attributes,
    using_trace_config,
)
from openinference.instrumentation.mcp import MCPInstrumentor
from openinference.semconv.trace import SpanAttributes

otlp_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
tracer_provider = trace_sdk.TracerProvider()
tracer_provider.add_span_processor(
    SimpleSpanProcessor(OTLPSpanExporter(f"{otlp_endpoint}/v1/traces"))
)

# OITracer copies the context attributes active when a span starts onto the span.
tracer = OITracer(tracer_provider.get_tracer("mcp-test-server"), TraceConfig())

MCPInstrumentor().instrument(tracer_provider=tracer_provider)

# MCP 2.0 renamed FastMCP to MCPServer and moved its module.
try:
    server: Any = import_module("mcp.server.fastmcp").FastMCP()
except ModuleNotFoundError:
    server = import_module("mcp.server.mcpserver").MCPServer()


def work() -> str:
    with tracer.start_as_current_span("work") as span:
        span.set_attribute(SpanAttributes.INPUT_VALUE, "card 4111 1111 1111 1111")
        return "done"


server.tool()(work)


try:
    with ExitStack() as scopes:
        scopes.enter_context(using_attributes(session_id="app-session", user_id="app-user"))
        scopes.enter_context(using_trace_config(hide_inputs=True))
        if os.environ.get("MCP_SUPPRESS_TRACING"):
            scopes.enter_context(suppress_tracing())
        server.run(transport="stdio")
finally:
    tracer_provider.shutdown()
