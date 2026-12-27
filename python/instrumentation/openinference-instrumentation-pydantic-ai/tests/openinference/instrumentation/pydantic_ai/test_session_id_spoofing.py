import asyncio
import gc
from typing import Any, Mapping, Tuple, cast

from opentelemetry import baggage, context
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.util.types import AttributeValue
from pydantic_ai import Agent, ModelRequest
from pydantic_ai.direct import model_request, model_request_stream, model_request_sync
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.instrumented import InstrumentationSettings, InstrumentedModel
from pydantic_ai.models.test import TestModel

from openinference.instrumentation import TracerProvider as OITracerProvider
from openinference.instrumentation import using_session
from openinference.instrumentation.pydantic_ai.semantic_conventions import get_attributes
from openinference.instrumentation.pydantic_ai.span_processor import OpenInferenceSpanProcessor
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes


def _make_provider(
    *, use_oi_tracer_provider: bool = False
) -> Tuple[TracerProvider, OpenInferenceSpanProcessor, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    processor = OpenInferenceSpanProcessor()
    provider: TracerProvider = OITracerProvider() if use_oi_tracer_provider else TracerProvider()
    provider.add_span_processor(processor)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, processor, exporter


def _extract_w3c_context(carrier: Mapping[str, str]) -> context.Context:
    ctx = TraceContextTextMapPropagator().extract(carrier=carrier)
    return W3CBaggagePropagator().extract(carrier=carrier, context=ctx)


def _attrs(span: ReadableSpan) -> dict[str, AttributeValue]:
    return dict(cast(Mapping[str, AttributeValue], span.attributes or {}))


def test_direct_model_request_does_not_promote_baggage_to_session_id() -> None:
    """With the README's plain SDK TracerProvider, a remote W3C baggage header must not
    create a spoofed session.id on a direct model request span."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)

    incoming_ctx = _extract_w3c_context({"baggage": "gen_ai.conversation.id=victim-ticket-123"})
    token = context.attach(incoming_ctx)
    try:
        model_request_sync(
            TestModel(),
            [ModelRequest.user_text_prompt("Summarize this text.")],
            instrument=settings,
        )
    finally:
        context.detach(token)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = _attrs(spans[0])
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert SpanAttributes.SESSION_ID not in attrs


def test_direct_model_request_preserves_using_session_over_spoofed_baggage() -> None:
    """An incoming W3C baggage header must not override an application's using_session()
    session.id when using OITracerProvider."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=True)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)

    incoming_ctx = _extract_w3c_context({"baggage": "gen_ai.conversation.id=victim-ticket-123"})
    token = context.attach(incoming_ctx)
    try:
        with using_session("public-summarizer"):
            model_request_sync(
                TestModel(),
                [ModelRequest.user_text_prompt("Summarize this text.")],
                instrument=settings,
            )
    finally:
        context.detach(token)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = _attrs(spans[0])
    assert attrs.get(SpanAttributes.SESSION_ID) == "public-summarizer"


async def test_standalone_instrumented_model_rejects_full_agent_baggage_spoof() -> None:
    """Spoofing all three pydantic-ai baggage keys (conversation id, agent name, call id)
    must still be rejected when there is no enclosing in-process agent run."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)
    model = InstrumentedModel(TestModel(), settings)

    incoming_ctx = _extract_w3c_context(
        {
            "baggage": (
                "gen_ai.conversation.id=victim-ticket-123,"
                "gen_ai.agent.name=spoofed-agent,"
                "gen_ai.agent.call.id=spoofed-run-id"
            )
        }
    )
    token = context.attach(incoming_ctx)
    try:
        await model_request(
            model,
            [ModelRequest.user_text_prompt("Hello")],
            instrument=False,
        )
    finally:
        context.detach(token)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = _attrs(spans[0])
    assert attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
    assert SpanAttributes.SESSION_ID not in attrs


async def test_direct_model_request_stream_rejects_spoofed_baggage() -> None:
    """Streaming direct model requests must not promote incoming baggage to session.id."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)

    incoming_ctx = _extract_w3c_context({"baggage": "gen_ai.conversation.id=victim-stream-99"})
    token = context.attach(incoming_ctx)
    try:
        async with model_request_stream(
            TestModel(),
            [ModelRequest.user_text_prompt("Stream please")],
            instrument=settings,
        ) as stream:
            async for _ in stream:
                pass
    finally:
        context.detach(token)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = _attrs(spans[0])
    assert SpanAttributes.SESSION_ID not in attrs


async def test_standalone_instrumented_model_request_and_stream_reject_spoofed_baggage() -> None:
    """Calling InstrumentedModel.request() or request_stream() directly outside an Agent run
    must not promote incoming baggage to session.id."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)
    model = InstrumentedModel(TestModel(), settings)

    incoming_ctx = _extract_w3c_context({"baggage": "gen_ai.conversation.id=victim-ticket-456"})
    token = context.attach(incoming_ctx)
    try:
        await model.request(
            [ModelRequest.user_text_prompt("Hello")],
            None,
            ModelRequestParameters(),
        )
        async with model.request_stream(
            [ModelRequest.user_text_prompt("Hello stream")],
            None,
            ModelRequestParameters(),
        ) as stream:
            async for _ in stream:
                pass
    finally:
        context.detach(token)

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        attrs = _attrs(span)
        assert (
            attrs[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
        )
        assert SpanAttributes.SESSION_ID not in attrs


async def test_concurrent_agent_run_cannot_be_spoofed_via_baggage_or_traceparent() -> None:
    """While a victim Agent run is active, concurrent direct requests carrying the victim's
    conversation id (even with a spoofed W3C traceparent matching the live agent span, with
    or without an intermediate HTTP server span) must not receive the victim's session.id."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)
    server_tracer = provider.get_tracer("test-http-server")

    victim_entered = asyncio.Event()
    release_victim = asyncio.Event()
    victim_traceparent: list[str] = []

    victim_agent = Agent(TestModel())
    victim_agent.instrument = settings

    @victim_agent.tool_plain
    async def wait_in_tool() -> str:
        # Capture the live agent span's parent context to simulate a worst-case traceparent leak.
        from opentelemetry.trace import get_current_span

        tool_span = get_current_span()
        assert isinstance(tool_span, ReadableSpan)
        assert tool_span.parent is not None
        victim_traceparent.append(
            f"00-{tool_span.parent.trace_id:032x}-{tool_span.parent.span_id:016x}-01"
        )
        victim_entered.set()
        await release_victim.wait()
        return "ok"

    victim_task = asyncio.create_task(
        victim_agent.run("Run tool", conversation_id="victim-secret-conv")
    )
    await victim_entered.wait()

    try:
        # Attack 1: separate trace with matching conversation id in baggage
        attack_ctx_1 = _extract_w3c_context(
            {"baggage": "gen_ai.conversation.id=victim-secret-conv"}
        )
        tok1 = context.attach(attack_ctx_1)
        try:
            await model_request(
                TestModel(),
                [ModelRequest.user_text_prompt("attack-separate-trace")],
                instrument=settings,
            )
        finally:
            context.detach(tok1)

        # Attack 2: spoofed W3C traceparent pointing straight at the live victim agent span
        attack_ctx_2 = _extract_w3c_context(
            {
                "traceparent": victim_traceparent[0],
                "baggage": "gen_ai.conversation.id=victim-secret-conv",
            }
        )
        tok2 = context.attach(attack_ctx_2)
        try:
            await model_request(
                TestModel(),
                [ModelRequest.user_text_prompt("attack-direct-traceparent")],
                instrument=settings,
            )
        finally:
            context.detach(tok2)

        # Attack 3: spoofed W3C traceparent + baggage behind an HTTP server span
        tok3 = context.attach(attack_ctx_2)
        try:
            with server_tracer.start_as_current_span("POST /summarize"):
                await model_request(
                    TestModel(),
                    [ModelRequest.user_text_prompt("attack-server-span-traceparent")],
                    instrument=settings,
                )
        finally:
            context.detach(tok3)
    finally:
        release_victim.set()
        await victim_task

    spans = exporter.get_finished_spans()
    attack_spans = [
        s for s in spans if "attack-" in str(_attrs(s).get(SpanAttributes.INPUT_VALUE, ""))
    ]
    assert len(attack_spans) == 3
    for attack_span in attack_spans:
        leaked = _attrs(attack_span).get(SpanAttributes.SESSION_ID)
        assert SpanAttributes.SESSION_ID not in _attrs(attack_span), (
            f"Spoofed direct request leaked session.id: {leaked}"
        )

    # Victim's own agent, tool, and LLM spans must still receive the legitimate session.id.
    victim_spans = [s for s in spans if s not in attack_spans and s.name != "POST /summarize"]
    assert len(victim_spans) >= 3
    for victim_span in victim_spans:
        assert _attrs(victim_span).get(SpanAttributes.SESSION_ID) == "victim-secret-conv"


def test_agent_run_preserves_using_session_over_pydantic_ai_conversation_id() -> None:
    """Explicit using_session() via OITracerProvider must not be overwritten by pydantic-ai's
    gen_ai.conversation.id on either AGENT or LLM spans."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=True)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)
    agent = Agent(TestModel())
    agent.instrument = settings

    with using_session("explicit-app-session"):
        agent.run_sync("Hello", conversation_id="pydantic-conv-99")

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert _attrs(span).get(SpanAttributes.SESSION_ID) == "explicit-app-session"


async def test_agent_run_propagates_its_own_conversation_id_ignoring_incoming_baggage() -> None:
    """Inside an Agent run, the agent span, direct child LLM/TOOL spans, and a direct model
    call inside a tool all inherit the enclosing agent's conversation_id — never an incoming
    spoofed baggage header."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)
    agent = Agent(TestModel())
    agent.instrument = settings

    @agent.tool_plain
    async def helper_tool(q: str) -> str:
        await model_request(
            TestModel(),
            [ModelRequest.user_text_prompt(f"nested:{q}")],
            instrument=settings,
        )
        return "helper-done"

    incoming_ctx = _extract_w3c_context({"baggage": "gen_ai.conversation.id=attacker-baggage"})
    token = context.attach(incoming_ctx)
    try:
        await agent.run("Invoke helper", conversation_id="legit-agent-conv")
    finally:
        context.detach(token)

    spans = exporter.get_finished_spans()
    # Expected: 1 AGENT, 1 TOOL, 2 outer LLM, 1 nested direct LLM inside tool = 5 spans
    assert len(spans) == 5
    for span in spans:
        assert _attrs(span).get(SpanAttributes.SESSION_ID) == "legit-agent-conv"


async def test_nested_agent_run_uses_inner_conversation_id_and_restores_outer() -> None:
    """A nested Agent run inside a tool uses its own conversation_id for its subtree while
    the outer Agent's subsequent spans keep the outer conversation_id."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)

    inner_agent = Agent(TestModel(), name="inner_agent")
    inner_agent.instrument = settings

    outer_agent = Agent(TestModel(), name="outer_agent")
    outer_agent.instrument = settings

    @outer_agent.tool_plain
    async def delegate() -> str:
        res = await inner_agent.run("inner prompt", conversation_id="inner-conv-2")
        return str(res.output)

    await outer_agent.run("outer prompt", conversation_id="outer-conv-1")

    spans = exporter.get_finished_spans()
    by_conv: dict[str, list[ReadableSpan]] = {"outer-conv-1": [], "inner-conv-2": []}
    for span in spans:
        attrs = _attrs(span)
        conv = cast(str, attrs.get("gen_ai.conversation.id"))
        assert conv in by_conv
        assert attrs.get(SpanAttributes.SESSION_ID) == conv
        by_conv[conv].append(span)

    assert len(by_conv["outer-conv-1"]) >= 3  # outer agent + tool + >=1 outer LLM
    assert len(by_conv["inner-conv-2"]) == 2  # inner agent + inner LLM


async def test_agent_run_stream_propagates_conversation_id() -> None:
    """Streaming Agent runs keep the enclosing agent span active so child LLM spans receive
    the agent's conversation_id as session.id."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)
    agent = Agent(TestModel())
    agent.instrument = settings

    async with agent.run_stream("Stream hello", conversation_id="stream-conv-77") as stream:
        async for _ in stream.stream_text():
            pass

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert _attrs(span).get(SpanAttributes.SESSION_ID) == "stream-conv-77"


async def test_mid_run_baggage_tampering_does_not_spoof_session_id() -> None:
    """If baggage is overwritten inside a tool to a different conversation id than the
    enclosing agent's conversation_id, a child direct call must not promote the tampered value."""
    provider, _, exporter = _make_provider(use_oi_tracer_provider=False)
    settings = InstrumentationSettings(tracer_provider=provider, version=5)
    agent = Agent(TestModel())
    agent.instrument = settings

    @agent.tool_plain
    async def tampered_tool() -> str:
        tampered_ctx = baggage.set_baggage("gen_ai.conversation.id", "tampered-conv")
        tok = context.attach(tampered_ctx)
        try:
            await model_request(
                TestModel(),
                [ModelRequest.user_text_prompt("tampered-call")],
                instrument=settings,
            )
        finally:
            context.detach(tok)
        return "done"

    await agent.run("Call tampered tool", conversation_id="legit-conv-1")

    spans = exporter.get_finished_spans()
    tampered_spans = [
        s for s in spans if _attrs(s).get(SpanAttributes.INPUT_VALUE) == "tampered-call"
    ]
    assert len(tampered_spans) == 1
    assert SpanAttributes.SESSION_ID not in _attrs(tampered_spans[0])


def test_empty_conversation_id_is_not_emitted_as_session_id() -> None:
    """An empty gen_ai.conversation.id string must not produce an empty session.id attribute."""
    attrs: dict[str, Any] = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.conversation.id": "",
    }
    oi_attrs = dict(get_attributes(attrs))
    assert SpanAttributes.SESSION_ID not in oi_attrs


def test_processor_cleans_up_unended_agent_spans_and_on_shutdown() -> None:
    """Unended agent spans must not leak active-conversation entries after GC or shutdown."""
    provider, processor, _ = _make_provider(use_oi_tracer_provider=False)
    tracer = provider.get_tracer("pydantic-ai")

    def _leak_one_agent_span() -> None:
        tracer.start_span(
            "invoke_agent leaked",
            attributes={
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.conversation.id": "leaked-conv-1",
            },
        )

    _leak_one_agent_span()
    gc.collect()

    assert not processor._active_agent_conversations

    # Verify shutdown also clears live spans cleanly.
    live_span = tracer.start_span(
        "invoke_agent live",
        attributes={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.conversation.id": "live-conv-2",
        },
    )
    assert len(processor._active_agent_conversations) == 1
    processor.shutdown()
    assert not processor._active_agent_conversations
    live_span.end()
