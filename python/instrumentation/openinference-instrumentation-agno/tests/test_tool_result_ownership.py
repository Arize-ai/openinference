"""A tool's result iterator belongs to the application, not to the instrumentor.

Generators are closed when iteration stops early (see test_generator_tool_span_parent.py), but
an iterator that is not a generator, such as a shared file or cursor, must be left open.
"""

from typing import Any, AsyncIterator, Generator, Iterator, List

import pytest
from agno.tools.function import Function, FunctionCall
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.agno import AgnoInstrumentor


@pytest.fixture()
def instrument() -> Generator[None, None, None]:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
    AgnoInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    AgnoInstrumentor().uninstrument()


class _SharedRows:
    """Like a shared cursor: iterable, owned by the application, closed by its owner."""

    def __init__(self) -> None:
        self.closed = False
        self._rows: List[str] = []

    def reset(self) -> None:
        self._rows = ["row"]

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        if not self._rows:
            raise StopIteration
        return self._rows.pop()

    def close(self) -> None:
        self.closed = True


class _SharedAsyncRows:
    def __init__(self) -> None:
        self.closed = False
        self._rows = ["row"]

    def __aiter__(self) -> AsyncIterator[str]:
        return self

    async def __anext__(self) -> str:
        if not self._rows:
            raise StopAsyncIteration
        return self._rows.pop()

    async def aclose(self) -> None:
        self.closed = True


def test_sync_tool_result_iterator_that_is_not_a_generator_is_left_open(
    instrument: Any,
) -> None:
    rows = _SharedRows()

    def read_rows() -> _SharedRows:
        rows.reset()
        return rows

    for _ in range(2):
        call = FunctionCall(function=Function.from_callable(read_rows), arguments={})
        call.execute()
        assert list(call.result) == ["row"]  # type: ignore[arg-type]

    assert not rows.closed, "the instrumentor closed an iterator the application owns"


async def test_async_tool_result_iterator_that_is_not_a_generator_is_left_open(
    instrument: Any,
) -> None:
    rows = _SharedAsyncRows()

    async def read_rows() -> _SharedAsyncRows:
        return rows

    call = FunctionCall(function=Function.from_callable(read_rows), arguments={})
    await call.aexecute()
    assert [row async for row in call.result] == ["row"]  # type: ignore[union-attr]

    assert not rows.closed, "the instrumentor closed an iterator the application owns"
