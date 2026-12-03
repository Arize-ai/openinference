import asyncio
import sys
import warnings
from typing import Any, Callable, Coroutine

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import OITracer
from openinference.semconv.trace import SpanAttributes

DECORATORS = ["chain", "agent", "tool", "llm"]


@pytest.mark.parametrize("decorator", DECORATORS)
def test_decorating_a_coroutine_function_emits_no_deprecation_warning(
    tracer: OITracer,
    decorator: str,
) -> None:
    async def lookup(city: str) -> str:
        return city

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        getattr(tracer, decorator)(lookup)
        getattr(tracer, decorator)()(lookup)


@pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason="asyncio's legacy coroutine marker is only honored before Python 3.14",
)
@pytest.mark.parametrize("decorator", DECORATORS)
async def test_function_with_legacy_coroutine_marker_is_traced_as_async(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer: OITracer,
    decorator: str,
) -> None:
    # asgiref's sync_to_async and markcoroutinefunction mark functions this way before 3.12.
    async def run(city: str) -> str:
        return city

    def lookup(city: str) -> Coroutine[Any, Any, str]:
        return run(city)

    lookup._is_coroutine = asyncio.coroutines._is_coroutine  # type: ignore[attr-defined]
    decorated: Callable[[str], Coroutine[Any, Any, str]] = getattr(tracer, decorator)(lookup)

    assert await decorated("Vienna") == "Vienna"

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (spans[0].attributes or {}).get(SpanAttributes.OUTPUT_VALUE) == "Vienna"
