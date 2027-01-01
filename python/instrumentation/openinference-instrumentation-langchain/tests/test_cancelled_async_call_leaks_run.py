"""A cancelled async call must not leave its run and span behind in the tracer.

`OpenInferenceTracer` is process-wide and releases a run only from `on_*_end` /
`on_*_error`. When an async chat-model call is cancelled, langchain_core sends neither, so
the `Run` (with its inputs) stays in `run_map`, the span stays in `_spans_by_run`, and the
span is never ended or exported.

Finding ANT-2026-IW0THV6C, https://github.com/Arize-ai/openinference/issues/4759
"""

import asyncio
import logging
from typing import Any, List

import httpx
import pytest
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from respx import MockRouter

from openinference.instrumentation.langchain import LangChainInstrumentor


def _assert_released_and_ended_as_cancelled(
    exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    tracer = LangChainInstrumentor()._tracer
    assert tracer is not None
    assert not tracer.run_map, (
        f"runs left in the tracer: {[r.name for r in tracer.run_map.values()]}"
    )
    assert not tracer._spans_by_run, "unfinished spans left in the tracer"
    spans = exporter.get_finished_spans()
    assert [span.name for span in spans] == [name]
    span: ReadableSpan = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert [event.name for event in span.events] == ["exception"]
    assert (span.events[0].attributes or {})["exception.type"] == "CancelledError"
    # The run is ended once: no callback finds it already gone.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("cancel", ["wait_for", "task_cancel"])
async def test_cancelled_chat_model_call_releases_run_and_ends_span(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    cancel: str,
) -> None:
    request_received = asyncio.Event()

    async def slow_response(request: httpx.Request) -> httpx.Response:
        request_received.set()
        await asyncio.sleep(60)
        raise AssertionError("the call should have been cancelled")

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=slow_response)
    model = ChatOpenAI(model="gpt-4o-mini", max_retries=0)

    if cancel == "wait_for":
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(model.ainvoke("hi"), timeout=0.2)
    else:
        task: "asyncio.Task[Any]" = asyncio.create_task(model.ainvoke("hi"))
        await asyncio.wait_for(request_received.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    _assert_released_and_ended_as_cancelled(in_memory_span_exporter, caplog, "ChatOpenAI")


class _SlowRetriever(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        raise NotImplementedError

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> List[Document]:
        await asyncio.sleep(60)
        return []


@tool
async def slow_tool(query: str) -> str:
    """Answers slowly."""
    await asyncio.sleep(60)
    return query


@pytest.mark.parametrize("runnable", [slow_tool, _SlowRetriever()], ids=["tool", "retriever"])
async def test_cancelled_tool_or_retriever_call_releases_run_and_ends_span(
    in_memory_span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    runnable: Any,
) -> None:
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(runnable.ainvoke("hi"), timeout=0.2)

    _assert_released_and_ended_as_cancelled(in_memory_span_exporter, caplog, runnable.get_name())
