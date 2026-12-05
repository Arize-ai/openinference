import asyncio
from typing import Any, AsyncIterator, Iterator, List

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableGenerator
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openinference.semconv.trace import SpanAttributes


def _chain() -> Any:
    prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
    return prompt | FakeListChatModel(responses=["one two three four"])


_SPAN_NAMES = {"RunnableSequence", "ChatPromptTemplate", "FakeListChatModel"}


def _assert_left_early(spans: List[ReadableSpan]) -> None:
    by_name = {span.name: span for span in spans}
    assert set(by_name) == _SPAN_NAMES
    for span in spans:
        assert span.status.status_code is not StatusCode.ERROR
        assert span.status.description is None
        assert not span.events
    llm_span = by_name["FakeListChatModel"]
    assert llm_span.status.status_code is StatusCode.UNSET
    llm_attributes = dict(llm_span.attributes or {})
    assert llm_attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "LLM"
    assert f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.content" in llm_attributes


def test_stream_left_early_is_not_an_error(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    stream = _chain().stream({"topic": "lighthouses"})
    assert next(stream).content
    stream.close()

    _assert_left_early(list(in_memory_span_exporter.get_finished_spans()))


async def test_async_stream_left_early_is_not_an_error(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    stream = _chain().astream({"topic": "lighthouses"})
    assert (await stream.__anext__()).content
    await stream.aclose()
    for _ in range(100):
        if len(in_memory_span_exporter.get_finished_spans()) == len(_SPAN_NAMES):
            break
        await asyncio.sleep(0.01)

    _assert_left_early(list(in_memory_span_exporter.get_finished_spans()))


def test_stream_that_fails_is_still_an_error(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    def fail(chunks: Iterator[Any]) -> Iterator[str]:
        yield "one"
        raise ValueError("stream failed")

    stream = RunnableGenerator(fail).stream("lighthouses")
    assert next(stream) == "one"
    with pytest.raises(ValueError, match="stream failed"):
        next(stream)

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert [event.name for event in span.events] == ["exception"]


async def test_async_stream_that_fails_is_still_an_error(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    async def fail(chunks: AsyncIterator[Any]) -> AsyncIterator[str]:
        yield "one"
        raise ValueError("stream failed")

    stream = RunnableGenerator(fail).astream("lighthouses")
    assert await stream.__anext__() == "one"
    with pytest.raises(ValueError, match="stream failed"):
        await stream.__anext__()

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert [event.name for event in span.events] == ["exception"]
