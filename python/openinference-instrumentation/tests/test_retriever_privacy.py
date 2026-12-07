import runpy
from pathlib import Path

import pytest
from openinference.semconv.trace import DocumentAttributes, SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import OITracer

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "manual_retriever.py"
SOURCE = "https://docs.example.test/guide"
QUERY, PARAM, FRAGMENT, BODY = (
    "private query",
    "private-param",
    "private-fragment",
    "private body",
)


def assert_private(span: ReadableSpan) -> None:
    serialized = span.to_json()
    for marker in (QUERY, PARAM, FRAGMENT, BODY):
        assert marker not in serialized, f"Exported marker: {marker}"


@pytest.mark.parametrize("has_results", [True, False], ids=["one-document", "empty"])
def test_manual_retriever_span(
    has_results: bool, tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    hits = [{"url": f"{SOURCE}?q={PARAM}#{FRAGMENT}", "body": BODY}] if has_results else []

    def search(query: str) -> list[dict[str, str]]:
        assert query == QUERY
        return hits

    traced_search = runpy.run_path(str(EXAMPLE))["traced_search"]
    assert traced_search(tracer, search, QUERY, backend="offline") == hits
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert_private(span)
    attrs = span.attributes or {}
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "RETRIEVER"
    assert attrs["app.retrieval.backend"] == "offline"
    prefix = SpanAttributes.RETRIEVAL_DOCUMENTS + "."
    documents = {key: value for key, value in attrs.items() if key.startswith(prefix)}
    assert documents == ({prefix + "0." + DocumentAttributes.DOCUMENT_ID: SOURCE} if hits else {})


def test_privacy_check_detects_event_content(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with tracer.start_as_current_span("control") as span:
        span.add_event("debug", {"response.body": BODY})
    (finished,) = in_memory_span_exporter.get_finished_spans()
    with pytest.raises(AssertionError, match="Exported marker: private body"):
        assert_private(finished)
