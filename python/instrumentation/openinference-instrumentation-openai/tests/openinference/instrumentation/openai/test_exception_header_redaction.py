"""A rejected API key must not be exported in the exception recorded on the span.

An API key that ends in a newline (a secret read from a file, say) makes h11 refuse the
`Authorization` header: `LocalProtocolError: Illegal header value b'Bearer sk-...\\n'`. The SDK
turns that into a bare `APIConnectionError: Connection error.`, but its `__cause__` chain still
quotes the key, and OpenTelemetry formats that chain into `exception.stacktrace`.

The header is only validated by a real httpcore connection, so the client talks to a local socket.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import httpx
import openai
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_API_KEY = "sk-proj-0123456789abcdefghijklmnopqrstuvwxyz"
_INSTRUMENTATION_SCOPE = "openinference.instrumentation.openai"


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.block_network(allowed_hosts=["127.0.0.1"])
def test_api_key_with_trailing_newline_is_not_exported_in_the_exception(
    server_url: str,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = openai.OpenAI(api_key=_API_KEY + "\n", base_url=server_url, max_retries=0)
    with pytest.raises(openai.APIConnectionError) as exc_info:
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
        )
    # The caller sees nothing sensitive, so the leak is only in what the span exports.
    assert _API_KEY not in str(exc_info.value)
    # h11 rejected the header on a real connection; the span must not quote what it rejected.
    assert type(exc_info.value.__cause__).__name__ == "LocalProtocolError"

    spans = [
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.instrumentation_scope and span.instrumentation_scope.name == _INSTRUMENTATION_SCOPE
    ]
    assert len(spans) == 1
    span = spans[0]
    exported = [span.status.description or ""]
    for event in span.events:
        exported.extend(str(value) for value in (event.attributes or {}).values())
    # An exception event was recorded, so the check below is not vacuous.
    assert any(event.name == "exception" for event in span.events)
    for text in exported:
        assert _API_KEY not in text


def test_error_text_from_the_endpoint_is_redacted_without_backtracking(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # The endpoint's error body is quoted in the stacktrace too, so it can hold an unterminated
    # value followed by many backslashes, which makes a pattern that matches the quoted value
    # exactly backtrack for an exponential time.
    message = "Illegal header value b'" + "\\" * 5000
    transport = httpx.MockTransport(
        lambda request: httpx.Response(400, json={"error": {"message": message}})
    )
    client = openai.OpenAI(
        api_key="sk-test",
        http_client=httpx.Client(transport=transport),  # type: ignore[arg-type]  # httpx2 on openai>=3
        max_retries=0,
    )
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
        )

    spans = [
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.instrumentation_scope and span.instrumentation_scope.name == _INSTRUMENTATION_SCOPE
    ]
    assert len(spans) == 1
    (event,) = [event for event in spans[0].events if event.name == "exception"]
    stacktrace = str((event.attributes or {})["exception.stacktrace"])
    assert json.dumps(message)[1:-1] not in stacktrace
    assert "Illegal header value __REDACTED__" in stacktrace
