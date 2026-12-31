"""
LangChain composed with two real instrumentors around a real model client.

`ChatOpenAI` is driven through the OpenAI SDK with only the HTTP exchange mocked, while the
OpenInference OpenAI instrumentor and the OpenTelemetry httpx instrumentor are both active.
Each layer must nest under the one that called it:

    ChatOpenAI          (LangChain)
    └── ChatCompletion  (OpenAI SDK)
        └── POST        (httpx)

The OpenAI SDK sends through the legacy `httpx` client here (see
`force_legacy_httpx_openai_client` in `conftest.py`). From `openai` 3 its default transport
is `httpx2`, which neither `respx` nor the httpx instrumentor patches.

https://github.com/Arize-ai/openinference/issues/4226
"""

import json
import sys
from typing import Any, Dict, Iterator, List, Tuple

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.instrumentation.openai import OpenAIInstrumentor

COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
WEATHER_URL = "http://weather.test/"

# Before Python 3.11 a coroutine cannot be run in a chosen `contextvars.Context`, so the span
# does not reach the coroutines that LangGraph schedules as tasks.
requires_task_context = pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="asyncio tasks cannot be given a context before Python 3.11",
)


@pytest.fixture(autouse=True)
def other_instrumentors(tracer_provider: TracerProvider) -> Iterator[None]:
    OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]
    HTTPXClientInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]
    yield
    HTTPXClientInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]


@pytest.fixture(autouse=True)
def no_leaked_context() -> Iterator[None]:
    yield
    assert trace_api.get_current_span() is trace_api.INVALID_SPAN


def _completion(message: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", **message},
                "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _sse(*tokens: str) -> bytes:
    chunks: List[Dict[str, Any]] = [
        {"delta": {"role": "assistant", "content": token}, "finish_reason": None}
        for token in tokens
    ]
    chunks.append({"delta": {}, "finish_reason": "stop"})
    events = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, **chunk}],
        }
        for chunk in chunks
    ]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode() + (
        b"data: [DONE]\n\n"
    )


def _stream_response() -> httpx.Response:
    return httpx.Response(
        200, content=_sse("a", "b"), headers={"content-type": "text/event-stream"}
    )


def _paths(spans: List[ReadableSpan]) -> List[Tuple[str, ...]]:
    """The names from each span up to its root."""
    by_id = {span.context.span_id: span for span in spans}
    paths = []
    for span in spans:
        path = [span.name]
        while span.parent is not None:
            span = by_id[span.parent.span_id]
            path.append(span.name)
        paths.append(tuple(path))
    return paths


def _assert_chain(spans: List[ReadableSpan], *names: str) -> None:
    paths = _paths(spans)
    assert names in paths, f"{' < '.join(names)} not in {paths}"


def _spans(exporter: InMemorySpanExporter) -> List[ReadableSpan]:
    spans = list(exporter.get_finished_spans())
    assert len({span.context.trace_id for span in spans}) == 1, [span.name for span in spans]
    return spans


def test_invoke(respx_mock: MockRouter, in_memory_span_exporter: InMemorySpanExporter) -> None:
    respx_mock.post(COMPLETIONS_URL).respond(json=_completion({"content": "ok"}))

    assert ChatOpenAI(model="gpt-4o-mini").invoke("hi").content == "ok"

    spans = _spans(in_memory_span_exporter)
    assert sorted(span.name for span in spans) == ["ChatCompletion", "ChatOpenAI", "POST"]
    _assert_chain(spans, "POST", "ChatCompletion", "ChatOpenAI")


async def test_ainvoke(
    respx_mock: MockRouter, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    respx_mock.post(COMPLETIONS_URL).respond(json=_completion({"content": "ok"}))

    assert (await ChatOpenAI(model="gpt-4o-mini").ainvoke("hi")).content == "ok"

    spans = _spans(in_memory_span_exporter)
    assert sorted(span.name for span in spans) == ["ChatCompletion", "ChatOpenAI", "POST"]
    _assert_chain(spans, "POST", "ChatCompletion", "ChatOpenAI")


def test_stream(respx_mock: MockRouter, in_memory_span_exporter: InMemorySpanExporter) -> None:
    respx_mock.post(COMPLETIONS_URL).mock(return_value=_stream_response())

    chunks = list(ChatOpenAI(model="gpt-4o-mini").stream("hi"))
    assert "".join(str(chunk.content) for chunk in chunks) == "ab"

    spans = _spans(in_memory_span_exporter)
    assert sorted(span.name for span in spans) == ["ChatCompletion", "ChatOpenAI", "POST"]
    _assert_chain(spans, "POST", "ChatCompletion", "ChatOpenAI")


async def test_astream(
    respx_mock: MockRouter, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    respx_mock.post(COMPLETIONS_URL).mock(return_value=_stream_response())

    chunks = [chunk async for chunk in ChatOpenAI(model="gpt-4o-mini").astream("hi")]
    assert "".join(str(chunk.content) for chunk in chunks) == "ab"

    spans = _spans(in_memory_span_exporter)
    assert sorted(span.name for span in spans) == ["ChatCompletion", "ChatOpenAI", "POST"]
    _assert_chain(spans, "POST", "ChatCompletion", "ChatOpenAI")


def test_chain(respx_mock: MockRouter, in_memory_span_exporter: InMemorySpanExporter) -> None:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    respx_mock.post(COMPLETIONS_URL).respond(json=_completion({"content": "ok"}))
    model = ChatOpenAI(model="gpt-4o-mini")
    chain = ChatPromptTemplate.from_template("{x}") | model | StrOutputParser()

    assert chain.invoke({"x": "hi"}) == "ok"

    _assert_chain(
        _spans(in_memory_span_exporter),
        "POST",
        "ChatCompletion",
        "ChatOpenAI",
        "RunnableSequence",
    )


@tool
def get_weather(city: str) -> str:
    """Look up the weather in a city."""
    return httpx.get(WEATHER_URL, params={"city": city}).text


@tool
async def aget_weather(city: str) -> str:
    """Look up the weather in a city."""
    async with httpx.AsyncClient() as client:
        return (await client.get(WEATHER_URL, params={"city": city})).text


def _mock_agent_exchange(respx_mock: MockRouter, tool_name: str) -> None:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": tool_name, "arguments": json.dumps({"city": "Paris"})},
    }
    respx_mock.post(COMPLETIONS_URL).mock(
        side_effect=[
            httpx.Response(200, json=_completion({"content": None, "tool_calls": [call]})),
            httpx.Response(200, json=_completion({"content": "sunny in Paris"})),
        ]
    )
    respx_mock.get(WEATHER_URL).respond(text="sunny")


def _assert_agent_trace(spans: List[ReadableSpan], tool_name: str) -> None:
    names = [span.name for span in spans]
    assert names.count("ChatOpenAI") == names.count("ChatCompletion") == names.count("POST") == 2
    assert names.count(tool_name) == names.count("GET") == 1
    paths = _paths(spans)
    assert paths.count(("POST", "ChatCompletion", "ChatOpenAI", "model", "LangGraph")) == 2
    assert paths.count(("GET", tool_name, "tools", "LangGraph")) == 1
    roots = [span.name for span in spans if span.parent is None]
    assert roots == ["LangGraph"]


def test_agent(respx_mock: MockRouter, in_memory_span_exporter: InMemorySpanExporter) -> None:
    create_agent = pytest.importorskip("langchain.agents").create_agent
    _mock_agent_exchange(respx_mock, "get_weather")
    agent = create_agent(ChatOpenAI(model="gpt-4o-mini"), tools=[get_weather])

    result = agent.invoke({"messages": [("user", "weather in Paris?")]})

    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == "sunny in Paris"
    _assert_agent_trace(_spans(in_memory_span_exporter), "get_weather")


@requires_task_context
async def test_async_agent(
    respx_mock: MockRouter, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    create_agent = pytest.importorskip("langchain.agents").create_agent
    _mock_agent_exchange(respx_mock, "aget_weather")
    agent = create_agent(ChatOpenAI(model="gpt-4o-mini"), tools=[aget_weather])

    result = await agent.ainvoke({"messages": [("user", "weather in Paris?")]})

    assert result["messages"][-1].content == "sunny in Paris"
    _assert_agent_trace(_spans(in_memory_span_exporter), "aget_weather")
