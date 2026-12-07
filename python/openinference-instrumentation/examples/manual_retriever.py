"""Record source IDs from a retriever whose public documentation paths are stable."""

from collections.abc import Callable, Sequence
from typing import TypedDict
from urllib.parse import urlsplit

from openinference.instrumentation import Document, OITracer, get_retriever_attributes


class Hit(TypedDict):
    url: str
    body: str


def traced_search(
    tracer: OITracer, search: Callable[[str], Sequence[Hit]], query: str, *, backend: str
) -> Sequence[Hit]:
    with tracer.start_as_current_span("search", openinference_span_kind="retriever") as span:
        hits = search(query)
        # Only use URLs with known public origins and paths as document IDs.
        documents: list[Document] = [
            {"id": urlsplit(hit["url"])._replace(query="", fragment="").geturl()} for hit in hits
        ]
        span.set_attributes(get_retriever_attributes(documents=documents))
        span.set_attribute("app.retrieval.backend", backend)
        return hits
