import asyncio
import contextvars
import inspect
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncGenerator, Dict, Generator

import pytest
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    get_attributes_from_context,
    get_current_trace_config,
    suppress_tracing,
    using_session,
    using_trace_config,
    using_user,
)
from openinference.semconv.trace import SpanAttributes

HIDE_ALL = dict(hide_inputs=True, hide_outputs=True)
BASE = TraceConfig()


def _emit(tracer: OITracer, name: str = "span") -> None:
    with tracer.start_as_current_span(name, openinference_span_kind="chain") as span:
        span.set_input("secret-in")
        span.set_output("secret-out")


def _attrs(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    return dict(spans[0].attributes or {})


def test_default_config_used_without_override(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    assert get_current_trace_config(BASE) is BASE
    _emit(tracer)
    attrs = _attrs(in_memory_span_exporter)
    assert attrs[SpanAttributes.INPUT_VALUE] == "secret-in"
    assert attrs[SpanAttributes.OUTPUT_VALUE] == "secret-out"


def test_override_applies_inside_block_only(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with using_trace_config(**HIDE_ALL):
        assert get_current_trace_config(BASE).hide_inputs
        _emit(tracer)
    attrs = _attrs(in_memory_span_exporter)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE

    in_memory_span_exporter.clear()
    assert get_current_trace_config(BASE) is BASE
    _emit(tracer)
    assert _attrs(in_memory_span_exporter)[SpanAttributes.INPUT_VALUE] == "secret-in"


def test_nesting_restores_outer_config(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with using_trace_config(hide_inputs=True):
        with using_trace_config(hide_outputs=True):
            _emit(tracer, "inner")
        _emit(tracer, "outer")
    spans = {s.name: dict(s.attributes or {}) for s in in_memory_span_exporter.get_finished_spans()}
    # The inner block adds its hidden fields to the outer ones.
    assert spans["inner"][SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert spans["inner"][SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert spans["outer"][SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert spans["outer"][SpanAttributes.OUTPUT_VALUE] == "secret-out"


def test_decorator_sync(tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter) -> None:
    @using_trace_config(**HIDE_ALL)
    def fn() -> None:
        _emit(tracer)

    fn()
    assert _attrs(in_memory_span_exporter)[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert get_current_trace_config(BASE) is BASE


async def test_async_context_manager_and_decorator(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    async with using_trace_config(**HIDE_ALL):
        await asyncio.sleep(0)
        _emit(tracer, "cm")

    @using_trace_config(**HIDE_ALL)
    async def fn() -> None:
        await asyncio.sleep(0)
        _emit(tracer, "deco")

    await fn()
    spans = {s.name: dict(s.attributes or {}) for s in in_memory_span_exporter.get_finished_spans()}
    for name in ("cm", "deco"):
        assert spans[name][SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
        assert spans[name][SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert get_current_trace_config(BASE) is BASE


async def test_concurrent_tasks_are_isolated(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    async def hidden() -> None:
        with using_trace_config(**HIDE_ALL):
            await asyncio.sleep(0)
            _emit(tracer, "hidden")

    async def visible() -> None:
        await asyncio.sleep(0)
        _emit(tracer, "visible")

    await asyncio.gather(hidden(), visible())
    spans = {s.name: dict(s.attributes or {}) for s in in_memory_span_exporter.get_finished_spans()}
    assert spans["hidden"][SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert spans["visible"][SpanAttributes.INPUT_VALUE] == "secret-in"


def test_span_ended_outside_block_keeps_override(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with using_trace_config(**HIDE_ALL):
        span = tracer.start_span("stream", openinference_span_kind="llm")
        span.set_input("secret-in")
    # Simulates a streamed response finishing after the block exits.
    span.set_output("secret-out")
    span.end()
    attrs = _attrs(in_memory_span_exporter)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE


def test_span_started_outside_block_ignores_override(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    span = tracer.start_span("pre", openinference_span_kind="chain")
    with using_trace_config(**HIDE_ALL):
        span.set_input("secret-in")
    span.end()
    assert _attrs(in_memory_span_exporter)[SpanAttributes.INPUT_VALUE] == "secret-in"


def test_override_keeps_other_instrumentor_fields() -> None:
    class _Uploader:
        def upload(self, blob: Any) -> None:
            return None

        def shutdown(self, timeout_sec: float = 0) -> None:
            pass

    uploader = _Uploader()
    base = TraceConfig(hide_outputs=True, base64_image_max_length=10, blob_uploader=uploader)
    with using_trace_config(hide_inputs=True):
        merged = get_current_trace_config(base)
    assert merged.hide_inputs is True
    assert merged.hide_outputs is True
    assert merged.base64_image_max_length == 10
    assert merged.blob_uploader is uploader
    assert base.hide_inputs is False


@pytest.mark.parametrize("trace_config", [TraceConfig(hide_inputs=True, hide_outputs=True)])
def test_instrumentor_masking_cannot_be_removed_by_scope(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with using_trace_config(hide_input_images=True):
        with using_trace_config(hide_embeddings_text=True):
            _emit(tracer)
    attrs = _attrs(in_memory_span_exporter)
    assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE


def test_nested_scopes_combine_hidden_fields() -> None:
    with using_trace_config(hide_inputs=True):
        with using_trace_config(hide_outputs=True):
            inner = get_current_trace_config(BASE)
        outer = get_current_trace_config(BASE)
    assert inner.hide_inputs and inner.hide_outputs
    assert outer.hide_inputs and not outer.hide_outputs


@pytest.mark.parametrize(
    "overrides",
    [
        {"hide_inputs": False},
        {"hide_inputs": "yes"},
        {"hide_inputs": 1},
        {"hide_everything": True},
        {"enable_genai_semconv": True},
        {"base64_image_max_length": True},
        {"blob_uploader": None},
    ],
)
def test_invalid_overrides_rejected(overrides: Dict[str, Any]) -> None:
    with pytest.raises(TypeError):
        using_trace_config(**overrides)


def test_thread_pool_workers_need_context_propagation(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with using_trace_config(**HIDE_ALL), ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(_emit, tracer, "plain").result()
        pool.submit(contextvars.copy_context().run, _emit, tracer, "propagated").result()
    spans = {s.name: dict(s.attributes or {}) for s in in_memory_span_exporter.get_finished_spans()}
    assert spans["plain"][SpanAttributes.INPUT_VALUE] == "secret-in"
    assert spans["propagated"][SpanAttributes.INPUT_VALUE] == REDACTED_VALUE


def test_start_span_honors_explicit_context_masking_attributes_and_suppression(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with (
        using_trace_config(**HIDE_ALL),
        using_session("alice-session"),
        tracer.start_as_current_span("alice-parent", openinference_span_kind="chain"),
    ):
        alice_ctx = context_api.get_current()

    with using_trace_config(hide_inputs=True), suppress_tracing():
        suppressed_ctx = context_api.get_current()

    # Worker ambient context belongs to Bob (unmasked, different user and session).
    with using_user("bob"), using_session("bob-session"):
        assert get_current_trace_config(BASE, alice_ctx).hide_inputs is True
        assert dict(get_attributes_from_context(alice_ctx)) == {
            SpanAttributes.SESSION_ID: "alice-session"
        }
        span = tracer.start_span("summarize", openinference_span_kind="chain", context=alice_ctx)
        span.set_input("alice-secret-in")
        span.set_output("alice-secret-out")
        span.end()

        suppressed_span = tracer.start_span(
            "should-not-export", openinference_span_kind="chain", context=suppressed_ctx
        )
        suppressed_span.set_input("secret")
        suppressed_span.end()

    finished = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    assert "should-not-export" not in finished
    summarize = finished["summarize"]
    assert summarize.parent is not None
    assert summarize.parent.span_id == finished["alice-parent"].context.span_id
    attrs = dict(summarize.attributes or {})
    assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "CHAIN"
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.SESSION_ID) == "alice-session"
    assert attrs.pop(SpanAttributes.USER_ID) == "bob"
    assert not attrs, f"Unexpected attributes on summarize: {attrs}"


def test_start_span_explicit_empty_context_preserves_ambient_attributes(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    with using_session("S2"):
        override_ctx = context_api.get_current()

    with using_session("S1"), using_user("U1"):
        empty_ctx_span = tracer.start_span(
            "empty-context", openinference_span_kind="chain", context=context_api.Context()
        )
        empty_ctx_span.end()

        override_span = tracer.start_span(
            "override-context", openinference_span_kind="chain", context=override_ctx
        )
        override_span.end()

    finished = {
        s.name: dict(s.attributes or {}) for s in in_memory_span_exporter.get_finished_spans()
    }
    assert set(finished) == {"empty-context", "override-context"}
    empty_attrs = finished["empty-context"]
    assert empty_attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "CHAIN"
    assert empty_attrs.pop(SpanAttributes.SESSION_ID) == "S1"
    assert empty_attrs.pop(SpanAttributes.USER_ID) == "U1"
    assert not empty_attrs, f"Unexpected attributes on empty-context: {empty_attrs}"
    override_attrs = finished["override-context"]
    assert override_attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "CHAIN"
    assert override_attrs.pop(SpanAttributes.SESSION_ID) == "S2"
    assert override_attrs.pop(SpanAttributes.USER_ID) == "U1"
    assert not override_attrs, f"Unexpected attributes on override-context: {override_attrs}"


def test_start_span_explicit_context_cannot_weaken_ambient_masking_or_suppression(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    unmasked_ctx = context_api.Context()
    with using_trace_config(hide_inputs=True):
        span = tracer.start_span("masked", openinference_span_kind="chain", context=unmasked_ctx)
        span.set_input("secret-in")
        span.set_output("visible-out")
        span.end()

    with suppress_tracing():
        suppressed = tracer.start_span(
            "suppressed", openinference_span_kind="chain", context=unmasked_ctx
        )
        suppressed.end()

    finished = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    assert set(finished) == {"masked"}
    attrs = dict(finished["masked"].attributes or {})
    assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "CHAIN"
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == "visible-out"
    assert attrs.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "text/plain"
    assert not attrs, f"Unexpected attributes on masked: {attrs}"


def test_tracer_llm_and_decision_sync_generators_capture_call_context(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tracer.llm
    def stream_llm(prompt: str) -> Generator[str, None, None]:
        yield f"reply:{prompt}"

    @tracer.decision
    def stream_decision(prompt: str) -> Generator[str, None, None]:
        yield f"choice:{prompt}"

    assert inspect.isgeneratorfunction(stream_llm)
    assert inspect.isgeneratorfunction(stream_decision)

    with (
        using_trace_config(**HIDE_ALL),
        using_session("call-session"),
        tracer.start_as_current_span("request", openinference_span_kind="chain") as request_span,
    ):
        llm_gen = stream_llm("PRIVATE-7731")
        decision_gen = stream_decision("PRIVATE-DECISION")
        request_span_id = request_span.get_span_context().span_id

    with tracer.start_as_current_span("consumer", openinference_span_kind="chain") as consumer:
        consumer_span_id = consumer.get_span_context().span_id
        assert list(llm_gen) == ["reply:PRIVATE-7731"]
        assert trace_api.get_current_span().get_span_context().span_id == consumer_span_id
        assert list(decision_gen) == ["choice:PRIVATE-DECISION"]

    with suppress_tracing():
        suppressed_gen = stream_llm("SUPPRESSED")
    assert list(suppressed_gen) == ["reply:SUPPRESSED"]

    spans = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    assert set(spans) == {"stream_llm", "stream_decision", "request", "consumer"}
    for name, kind in (("stream_llm", "LLM"), ("stream_decision", "DECISION")):
        span = spans[name]
        assert span.parent is not None
        assert span.parent.span_id == request_span_id
        attrs = dict(span.attributes or {})
        assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == kind
        assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
        assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
        assert attrs.pop(SpanAttributes.SESSION_ID) == "call-session"
        assert not attrs, f"Unexpected attributes on {name}: {attrs}"


async def test_tracer_llm_and_decision_async_generators_capture_call_context(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tracer.llm
    async def astream_llm(prompt: str) -> AsyncGenerator[str, None]:
        await asyncio.sleep(0)
        yield f"reply:{prompt}"

    @tracer.decision
    async def astream_decision(prompt: str) -> AsyncGenerator[str, None]:
        await asyncio.sleep(0)
        yield f"choice:{prompt}"

    assert inspect.isasyncgenfunction(astream_llm)
    assert inspect.isasyncgenfunction(astream_decision)

    with (
        using_trace_config(**HIDE_ALL),
        using_session("async-call-session"),
        tracer.start_as_current_span("request", openinference_span_kind="chain") as request_span,
    ):
        llm_gen = astream_llm("PRIVATE-7731")
        decision_gen = astream_decision("PRIVATE-DECISION")
        request_span_id = request_span.get_span_context().span_id

    with tracer.start_as_current_span("consumer", openinference_span_kind="chain") as consumer:
        consumer_span_id = consumer.get_span_context().span_id
        assert [c async for c in llm_gen] == ["reply:PRIVATE-7731"]
        assert trace_api.get_current_span().get_span_context().span_id == consumer_span_id
        assert [c async for c in decision_gen] == ["choice:PRIVATE-DECISION"]

    with suppress_tracing():
        suppressed_gen = astream_llm("SUPPRESSED")
    assert [c async for c in suppressed_gen] == ["reply:SUPPRESSED"]

    spans = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    assert set(spans) == {"astream_llm", "astream_decision", "request", "consumer"}
    for name, kind in (("astream_llm", "LLM"), ("astream_decision", "DECISION")):
        span = spans[name]
        assert span.parent is not None
        assert span.parent.span_id == request_span_id
        attrs = dict(span.attributes or {})
        assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == kind
        assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
        assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
        assert attrs.pop(SpanAttributes.SESSION_ID) == "async-call-session"
        assert not attrs, f"Unexpected attributes on {name}: {attrs}"


def test_using_decorators_on_generators_capture_call_context(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @using_session("deco-session")
    @tracer.llm
    def stream_stacked(prompt: str) -> Generator[str, None, None]:
        yield f"ok:{prompt}"

    assert inspect.isgeneratorfunction(stream_stacked)

    with using_trace_config(**HIDE_ALL):
        gen = stream_stacked("SECRET")

    assert list(gen) == ["ok:SECRET"]
    attrs = _attrs(in_memory_span_exporter)
    assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.SESSION_ID) == "deco-session"
    assert not attrs, f"Unexpected attributes on stream_stacked: {attrs}"


async def test_using_decorators_on_async_generators_capture_call_context(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @using_session("async-deco-session")
    @tracer.llm
    async def astream_stacked(prompt: str) -> AsyncGenerator[str, None]:
        await asyncio.sleep(0)
        yield f"ok:{prompt}"

    assert inspect.isasyncgenfunction(astream_stacked)

    with using_trace_config(**HIDE_ALL):
        gen = astream_stacked("SECRET")

    assert [c async for c in gen] == ["ok:SECRET"]
    attrs = _attrs(in_memory_span_exporter)
    assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert attrs.pop(SpanAttributes.SESSION_ID) == "async-deco-session"
    assert not attrs, f"Unexpected attributes on astream_stacked: {attrs}"


def test_unconsumed_tracer_llm_generator_does_not_leak_span_or_context(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tracer.llm
    def stream_llm(prompt: str) -> Generator[str, None, None]:
        yield prompt

    with using_trace_config(**HIDE_ALL):
        gen = stream_llm("SECRET")
    del gen
    assert get_current_trace_config(BASE) is BASE
    assert in_memory_span_exporter.get_finished_spans() == ()


def test_tracer_llm_sync_generator_close_throw_and_cross_thread(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tracer.llm
    def stream_llm(prompt: str) -> Generator[str, None, None]:
        yield f"chunk1:{prompt}"
        yield f"chunk2:{prompt}"

    with using_trace_config(**HIDE_ALL), using_session("close-session"):
        gen = stream_llm("SECRET-CLOSE")
    assert next(gen) == "chunk1:SECRET-CLOSE"
    gen.close()
    assert get_current_trace_config(BASE) is BASE
    assert dict(get_attributes_from_context()) == {}

    with using_trace_config(**HIDE_ALL), using_session("throw-session"):
        throw_gen = stream_llm("SECRET-THROW")
    assert next(throw_gen) == "chunk1:SECRET-THROW"
    with pytest.raises(RuntimeError, match="boom"):
        throw_gen.throw(RuntimeError("boom"))
    assert get_current_trace_config(BASE) is BASE
    assert dict(get_attributes_from_context()) == {}

    with using_trace_config(**HIDE_ALL), using_session("thread-session"):
        thread_gen = stream_llm("SECRET-THREAD")

    def consume(g: Generator[str, None, None]) -> tuple[list[str], dict[str, Any], bool]:
        items = list(g)
        return items, dict(get_attributes_from_context()), get_current_trace_config(BASE) is BASE

    with ThreadPoolExecutor(max_workers=1) as pool:
        items, worker_attrs, worker_unmasked = pool.submit(consume, thread_gen).result()
    assert items == ["chunk1:SECRET-THREAD", "chunk2:SECRET-THREAD"]
    assert worker_attrs == {}
    assert worker_unmasked is True

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 3
    by_session = {dict(s.attributes or {})[SpanAttributes.SESSION_ID]: s for s in spans}
    for session in ("close-session", "throw-session", "thread-session"):
        attrs = dict(by_session[session].attributes or {})
        assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
        assert attrs.pop(SpanAttributes.SESSION_ID) == session
        assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
        if session == "thread-session":
            assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
        assert not attrs, f"Unexpected attributes on {session}: {attrs}"
    assert by_session["throw-session"].status.status_code == StatusCode.ERROR
    assert any(e.name == "exception" for e in by_session["throw-session"].events)


async def test_tracer_llm_async_generator_aclose_athrow_cross_task_and_cancel(
    tracer: OITracer, in_memory_span_exporter: InMemorySpanExporter
) -> None:
    @tracer.llm
    async def astream_llm(prompt: str) -> AsyncGenerator[str, None]:
        yield f"chunk1:{prompt}"
        await asyncio.sleep(0)
        yield f"chunk2:{prompt}"

    with using_trace_config(**HIDE_ALL), using_session("aclose-session"):
        agen = astream_llm("SECRET-ACLOSE")
    assert await agen.__anext__() == "chunk1:SECRET-ACLOSE"
    await agen.aclose()
    assert get_current_trace_config(BASE) is BASE
    assert dict(get_attributes_from_context()) == {}

    with using_trace_config(**HIDE_ALL), using_session("athrow-session"):
        throw_agen = astream_llm("SECRET-ATHROW")
    assert await throw_agen.__anext__() == "chunk1:SECRET-ATHROW"
    with pytest.raises(RuntimeError, match="boom"):
        await throw_agen.athrow(RuntimeError("boom"))
    assert get_current_trace_config(BASE) is BASE
    assert dict(get_attributes_from_context()) == {}

    with using_trace_config(**HIDE_ALL), using_session("call-s"):
        cross_agen = astream_llm("SECRET-TASK")

    async def consume_in_other_task() -> list[str]:
        collected: list[str] = []
        with using_session("consumer-s"):
            async for item in cross_agen:
                assert dict(get_attributes_from_context()) == {
                    SpanAttributes.SESSION_ID: "consumer-s"
                }
                assert get_current_trace_config(BASE) is BASE
                collected.append(item)
        return collected

    assert await asyncio.create_task(consume_in_other_task()) == [
        "chunk1:SECRET-TASK",
        "chunk2:SECRET-TASK",
    ]

    first_chunk_seen = asyncio.Event()
    gate = asyncio.Event()

    @tracer.llm
    async def astream_blocked(prompt: str) -> AsyncGenerator[str, None]:
        yield f"first:{prompt}"
        await gate.wait()
        yield f"never:{prompt}"

    with using_trace_config(**HIDE_ALL), using_session("cancel-session"):
        cancel_agen = astream_blocked("SECRET-CANCEL")

    async def consume_until_cancelled() -> None:
        async for _ in cancel_agen:
            first_chunk_seen.set()

    task = asyncio.create_task(consume_until_cancelled())
    await first_chunk_seen.wait()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert get_current_trace_config(BASE) is BASE
    assert dict(get_attributes_from_context()) == {}

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 4
    by_session = {dict(s.attributes or {})[SpanAttributes.SESSION_ID]: s for s in spans}
    for session in ("aclose-session", "athrow-session", "call-s", "cancel-session"):
        attrs = dict(by_session[session].attributes or {})
        assert attrs.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
        assert attrs.pop(SpanAttributes.SESSION_ID) == session
        assert attrs.pop(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
        if session == "call-s":
            assert attrs.pop(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
        assert not attrs, f"Unexpected attributes on {session}: {attrs}"
    assert by_session["athrow-session"].status.status_code == StatusCode.ERROR
    assert any(e.name == "exception" for e in by_session["athrow-session"].events)
