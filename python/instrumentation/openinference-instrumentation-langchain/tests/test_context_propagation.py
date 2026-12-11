"""
Spans created inside a LangChain run by something other than this instrumentor (here the
OpenTelemetry httpx instrumentor) must be children of the span of that run.

https://github.com/Arize-ai/openinference/issues/4226
"""

import asyncio
import sys
from importlib import import_module
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, TypedDict

import httpx
import pytest
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    BaseCallbackHandler,
    CallbackManagerForLLMRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.llms import LLM
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda, RunnableParallel
from langchain_core.runnables import config as runnables_config
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import suppress_tracing
from openinference.instrumentation.langchain import LangChainInstrumentor

try:
    from langchain_classic.base_memory import BaseMemory
    from langchain_classic.chains.base import Chain
except ImportError:
    from langchain.chains.base import Chain  # type: ignore[no-redef]
    from langchain.schema import BaseMemory  # type: ignore[no-redef]

# Before Python 3.11 a coroutine cannot be run in a chosen `contextvars.Context`, so neither
# LangChain's config nor the span reaches coroutines that LangChain schedules as tasks.
requires_task_context = pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="asyncio tasks cannot be given a context before Python 3.11",
)

# Older versions of LangChain copy the context of a child without `set_config_context`, which
# leaves no place to make the span current for a child that has no boundary of its own.
requires_set_config_context = pytest.mark.skipif(
    not hasattr(runnables_config, "set_config_context"),
    reason="this version of LangChain has no set_config_context",
)

URL = "http://example.test/"


def _respond(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="ok")


@pytest.fixture
def client(tracer_provider: TracerProvider) -> Iterator[httpx.Client]:
    with httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        HTTPXClientInstrumentor.instrument_client(client, tracer_provider=tracer_provider)
        yield client
        HTTPXClientInstrumentor.uninstrument_client(client)


@pytest.fixture
async def async_client(tracer_provider: TracerProvider) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(_respond)) as client:
        HTTPXClientInstrumentor.instrument_client(client, tracer_provider=tracer_provider)
        yield client
        HTTPXClientInstrumentor.uninstrument_client(client)


@pytest.fixture(autouse=True)
def no_leaked_context() -> Iterator[None]:
    before = context_api.get_current()
    yield
    assert context_api.get_current() == before
    assert trace_api.get_current_span() is trace_api.INVALID_SPAN


def _by_name(exporter: InMemorySpanExporter) -> Dict[str, ReadableSpan]:
    spans = exporter.get_finished_spans()
    by_name = {span.name: span for span in spans}
    assert len(by_name) == len(spans), [span.name for span in spans]
    return by_name


def _assert_child(child: ReadableSpan, parent: ReadableSpan) -> None:
    assert child.parent is not None, f"{child.name} is a root span"
    assert child.parent.span_id == parent.context.span_id, (
        f"{child.name} is not a child of {parent.name}"
    )
    assert child.context.trace_id == parent.context.trace_id


class _ChatModel(BaseChatModel):
    client: Any = None
    async_client: Any = None

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self.client.get(URL).text
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = (await self.async_client.get(URL)).text
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class _StreamingChatModel(_ChatModel):
    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(message=AIMessageChunk(content="a"))
        # Requested between chunks, i.e. on a later advancement of the generator.
        text = self.client.get(URL).text
        yield ChatGenerationChunk(message=AIMessageChunk(content=text))

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(message=AIMessageChunk(content="a"))
        text = (await self.async_client.get(URL)).text
        yield ChatGenerationChunk(message=AIMessageChunk(content=text))


class _LLM(LLM):
    client: Any = None

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        return str(self.client.get(URL).text)


class _Retriever(BaseRetriever):
    client: Any = None
    async_client: Any = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return [Document(page_content=self.client.get(URL).text)]

    async def _aget_relevant_documents(self, query: str, **kwargs: Any) -> List[Document]:
        return [Document(page_content=(await self.async_client.get(URL)).text)]


def _fetcher(client: httpx.Client) -> Callable[[str], str]:
    def fetch(url: str) -> str:
        return client.get(url).text

    return fetch


class _Plain(Runnable[str, str]):
    """Overrides `invoke` without starting a run, so it has no boundary of its own."""

    def __init__(self, client: httpx.Client) -> None:
        self.client = client

    def invoke(self, input: str, config: Optional[RunnableConfig] = None, **kwargs: Any) -> str:
        return self.client.get(input).text


class _Chain(Chain):
    client: Any = None
    async_client: Any = None

    @property
    def input_keys(self) -> List[str]:
        return ["url"]

    @property
    def output_keys(self) -> List[str]:
        return ["text"]

    def _call(self, inputs: Dict[str, Any], run_manager: Any = None) -> Dict[str, Any]:
        return {"text": self.client.get(inputs["url"]).text}

    async def _acall(self, inputs: Dict[str, Any], run_manager: Any = None) -> Dict[str, Any]:
        return {"text": (await self.async_client.get(inputs["url"])).text}


class _Memory(BaseMemory):
    """Starts runs of its own while the chain is preparing its inputs."""

    @property
    def memory_variables(self) -> List[str]:
        return ["history"]

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        recall = RunnableLambda(_identity, name="first") | RunnableLambda(_identity, name="second")
        return {"history": recall.with_config(run_name="recall").invoke("")}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, str]) -> None:
        pass

    def clear(self) -> None:
        pass


def _identity(value: str) -> str:
    return value


class _State(TypedDict, total=False):
    value: str


def test_tool(client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter) -> None:
    @tool
    def fetch(url: str) -> str:
        """Fetch a URL."""
        return client.get(url).text

    assert fetch.invoke({"url": URL}) == "ok"
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fetch"])


async def test_async_tool(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tool
    async def fetch(url: str) -> str:
        """Fetch a URL."""
        return (await async_client.get(url)).text

    assert await fetch.ainvoke({"url": URL}) == "ok"
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fetch"])


async def test_sync_tool_invoked_asynchronously(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tool
    def fetch(url: str) -> str:
        """Fetch a URL."""
        return client.get(url).text  # runs in an executor thread

    assert await fetch.ainvoke({"url": URL}) == "ok"
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fetch"])


def test_chat_model(client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter) -> None:
    _ChatModel(client=client).invoke("hi")
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_ChatModel"])


async def test_async_chat_model(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    await _ChatModel(async_client=async_client).ainvoke("hi")
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_ChatModel"])


def test_chat_model_stream(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    for _ in _StreamingChatModel(client=client).stream("hi"):
        # The model's span is current only while the model itself is running.
        assert trace_api.get_current_span() is trace_api.INVALID_SPAN
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_StreamingChatModel"])


async def test_async_chat_model_stream(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    async for _ in _StreamingChatModel(async_client=async_client).astream("hi"):
        assert trace_api.get_current_span() is trace_api.INVALID_SPAN
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_StreamingChatModel"])


def test_abandoned_stream(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    stream = _StreamingChatModel(client=client).stream("hi")
    next(stream)
    assert trace_api.get_current_span() is trace_api.INVALID_SPAN
    stream.close()  # type: ignore[attr-defined]
    assert trace_api.get_current_span() is trace_api.INVALID_SPAN


def test_stream_advanced_in_another_context(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    import contextvars

    stream = _StreamingChatModel(client=client).stream("hi")
    for _ in range(2):
        contextvars.copy_context().run(next, stream)
    list(stream)
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_StreamingChatModel"])


def test_exception_thrown_into_stream_reaches_the_model(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    stream = _StreamingChatModel(client=client).stream("hi")
    next(stream)
    with pytest.raises(ValueError):
        stream.throw(ValueError("boom"))  # type: ignore[attr-defined]
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert [event.attributes["exception.type"] for event in span.events if event.attributes] == [
        "ValueError"
    ]


async def test_exception_thrown_into_async_stream_reaches_the_model(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    stream = _StreamingChatModel(async_client=async_client).astream("hi")
    await stream.__anext__()
    with pytest.raises(ValueError):
        await stream.athrow(ValueError("boom"))  # type: ignore[attr-defined]
    (span,) = in_memory_span_exporter.get_finished_spans()
    assert [event.attributes["exception.type"] for event in span.events if event.attributes] == [
        "ValueError"
    ]


def test_llm(client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter) -> None:
    _LLM(client=client).invoke("hi")
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_LLM"])


async def test_async_llm_without_native_async(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter, caplog: Any
) -> None:
    # `BaseLLM.agenerate` starts its runs in tasks, i.e. not in the context of its caller.
    async for _ in _LLM(client=client).astream("hi"):
        pass
    await _LLM(client=client).ainvoke("hi")
    assert not caplog.records
    spans = in_memory_span_exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    requests = [span for span in spans if span.name == "GET"]
    assert len(requests) == 2
    assert [by_id[span.parent.span_id].name for span in requests if span.parent] == ["_LLM"] * 2


def test_retriever(client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter) -> None:
    _Retriever(client=client).invoke("hi")
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_Retriever"])


async def test_async_retriever(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    await _Retriever(async_client=async_client).ainvoke("hi")
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_Retriever"])


def test_lambda(client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter) -> None:
    RunnableLambda(_fetcher(client), name="fetch").invoke(URL)
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fetch"])


async def test_async_lambda(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    async def fetch(url: str) -> str:
        return (await async_client.get(url)).text

    await RunnableLambda(fetch).ainvoke(URL)
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fetch"])


def test_sequence_with_manual_spans(
    client: httpx.Client,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)

    def first(url: str) -> str:
        with tracer.start_as_current_span("manual"):
            return client.get(url).text

    def second(text: str) -> str:
        return text

    chain = RunnableLambda(first) | RunnableLambda(second) | _ChatModel(client=client)
    with tracer.start_as_current_span("root") as root:
        chain.invoke(URL)
        assert trace_api.get_current_span() is root
    spans = in_memory_span_exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}

    def path(span: ReadableSpan) -> List[str]:
        names = [span.name]
        while span.parent is not None:
            span = by_id[span.parent.span_id]
            names.append(span.name)
        return names[::-1]

    assert sorted(path(span) for span in spans) == [
        ["root"],
        ["root", "RunnableSequence"],
        ["root", "RunnableSequence", "_ChatModel"],
        ["root", "RunnableSequence", "_ChatModel", "GET"],
        ["root", "RunnableSequence", "first"],
        ["root", "RunnableSequence", "first", "manual"],
        ["root", "RunnableSequence", "first", "manual", "GET"],
        ["root", "RunnableSequence", "second"],
    ]


@requires_set_config_context
def test_step_without_a_run_of_its_own(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    (RunnableLambda(_identity) | _Plain(client)).invoke(URL)
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["RunnableSequence"])


@requires_set_config_context
def test_fallback_without_a_run_of_its_own(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    _Plain(client).with_fallbacks([RunnableLambda(_identity)]).invoke(URL)
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["RunnableWithFallbacks"])


def test_legacy_chain(client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter) -> None:
    assert _Chain(client=client).invoke({"url": URL})["text"] == "ok"
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_Chain"])


async def test_async_legacy_chain(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    assert (await _Chain(async_client=async_client).ainvoke({"url": URL}))["text"] == "ok"
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_Chain"])


def test_legacy_chain_whose_memory_starts_runs(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    # The memory is loaded before the chain starts its run, and its runs are not the chain's.
    _Chain(client=client, memory=_Memory()).invoke({"url": URL})
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["_Chain"])
    assert spans["_Chain"].parent is None
    assert spans["recall"].parent is None


def test_run_started_by_a_callback_handler(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    class Handler(BaseCallbackHandler):
        def on_tool_start(self, *args: Any, **kwargs: Any) -> None:
            (RunnableLambda(_identity, name="first") | RunnableLambda(_identity)).invoke("")

    @tool
    def fetch(url: str) -> str:
        """Fetch a URL."""
        return client.get(url).text

    fetch.invoke({"url": URL}, config={"callbacks": [Handler()]})
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fetch"])


def test_parallel_branches(
    client: httpx.Client,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)

    def branch(name: str) -> RunnableLambda[str, str]:
        def run(url: str) -> str:
            with tracer.start_as_current_span(f"inside-{name}"):
                return client.get(url).text

        return RunnableLambda(run, name=name)

    RunnableParallel(a=branch("a"), b=branch("b")).invoke(URL)
    spans = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    for name in ("a", "b"):
        _assert_child(spans[f"inside-{name}"], spans[name])


def test_langgraph_node_and_tool(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tool
    def fetch(url: str) -> str:
        """Fetch a URL."""
        return client.get(url).text

    def node(state: _State) -> _State:
        return {"value": fetch.invoke({"url": URL})}

    graph = StateGraph(_State)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    compiled: Any = graph.compile()
    assert compiled.invoke({"value": ""}) == {"value": "ok"}
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fetch"])
    _assert_child(spans["fetch"], spans["node"])
    _assert_child(spans["node"], spans["LangGraph"])


@requires_task_context
async def test_async_langgraph_node(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    async def node(state: _State) -> _State:
        return {"value": (await async_client.get(URL)).text}

    graph = StateGraph(_State)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    compiled: Any = graph.compile()
    assert await compiled.ainvoke({"value": ""}) == {"value": "ok"}
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["node"])
    _assert_child(spans["node"], spans["LangGraph"])


async def test_concurrent_runs_do_not_share_context(
    async_client: httpx.AsyncClient, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    def make(name: str) -> Any:
        @tool(name)
        async def fetch(url: str) -> str:
            """Fetch a URL."""
            await asyncio.sleep(0.01)
            return (await async_client.get(url, headers={"x-tool": name})).text

        return fetch

    names = [f"tool-{i}" for i in range(5)]
    await asyncio.gather(*(make(name).ainvoke({"url": URL}) for name in names))
    spans = in_memory_span_exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    requests = [span for span in spans if span.name == "GET"]
    assert len(requests) == len(names)
    assert sorted(by_id[span.parent.span_id].name for span in requests if span.parent) == names


def test_context_is_restored_after_error(
    client: httpx.Client,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    @tool
    def fail(url: str) -> str:
        """Fetch a URL and fail."""
        client.get(url)
        raise ValueError("boom")

    with tracer_provider.get_tracer(__name__).start_as_current_span("root") as root:
        with pytest.raises(ValueError):
            fail.invoke({"url": URL})
        assert trace_api.get_current_span() is root
    spans = _by_name(in_memory_span_exporter)
    _assert_child(spans["GET"], spans["fail"])
    _assert_child(spans["fail"], spans["root"])


def test_suppress_tracing(
    client: httpx.Client,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    @tool
    def fetch(url: str) -> str:
        """Fetch a URL."""
        with tracer_provider.get_tracer(__name__).start_as_current_span("manual"):
            return "ok"

    with tracer_provider.get_tracer(__name__).start_as_current_span("root"):
        with suppress_tracing():
            fetch.invoke({"url": URL})
    spans = _by_name(in_memory_span_exporter)
    assert set(spans) == {"root", "manual"}
    _assert_child(spans["manual"], spans["root"])


def test_uninstrument_removes_patches(
    client: httpx.Client, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    from langchain_core.callbacks.manager import CallbackManager
    from langchain_core.tools.base import BaseTool

    assert hasattr(BaseTool.arun, "__wrapped__")
    LangChainInstrumentor().uninstrument()
    original = getattr(import_module("langchain_core.runnables.config"), "set_config_context", None)
    for module in ("langchain_core.runnables.base", "langchain_core.runnables.fallbacks"):
        assert getattr(import_module(module), "set_config_context", None) is original
    assert not hasattr(BaseTool.arun, "__wrapped__")
    assert not hasattr(BaseChatModel.stream, "__wrapped__")
    assert not hasattr(CallbackManager.on_chain_start, "__wrapped__")

    RunnableLambda(_fetcher(client), name="fetch").invoke(URL)
    assert set(_by_name(in_memory_span_exporter)) == {"GET"}
