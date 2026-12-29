import concurrent.futures
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, cast

import pytest
from haystack import Document, Pipeline, SuperComponent, component
from haystack.components.converters.image import document_to_image as document_to_image_mod
from haystack.components.extractors import LLMMetadataExtractor
from haystack.components.extractors import llm_metadata_extractor as llm_metadata_extractor_mod
from haystack.components.extractors.image import (
    LLMDocumentContentExtractor,
)
from haystack.components.extractors.image import (
    llm_document_content_extractor as llm_document_content_extractor_mod,
)
from haystack.components.generators.chat import AzureOpenAIChatGenerator, OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, ImageContent
from haystack.utils import Secret
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import (
    REDACTED_VALUE,
    TraceConfig,
    suppress_tracing,
    using_attributes,
    using_session,
    using_trace_config,
)
from openinference.instrumentation.haystack import HaystackInstrumentor
from openinference.semconv.trace import SpanAttributes

_SECRET_PROMPT = "IBAN DE89370400440532013000"
_SECRET_REPLY = '{"secret_category": "PRIVATE_ACCOUNT_99"}'
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQ"
    "DwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@component
class _EchoBase:
    @component.output_types(text=str)
    def run(self, text: str) -> dict[str, str]:
        return {"text": f"echo:{text}"}


@component
class _EchoSub(_EchoBase):
    pass


def _make_provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _attrs(span: ReadableSpan) -> dict[str, AttributeValue]:
    return dict(cast(Mapping[str, AttributeValue], span.attributes or {}))


def _all_span_values(spans: tuple[ReadableSpan, ...]) -> str:
    parts: list[str] = []
    for span in spans:
        parts.extend(str(v) for v in _attrs(span).values())
    return "\n".join(parts)


@pytest.fixture()
def stub_openai_base_url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Local OpenAI-compatible HTTP endpoint that returns a deterministic chat completion."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    payload = json.dumps(
        {
            "id": "chatcmpl-stub-4757",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": _SECRET_REPLY},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
    ).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_azure_openai_chat_generator_uninstrument_and_masked_reinstrument(
    stub_openai_base_url: str,
) -> None:
    """Inherited run() on AzureOpenAIChatGenerator must be wrapped once on the defining class,
    fully restored by uninstrument(), and must not leak plaintext prompts after masked
    re-instrumentation."""
    tp1, exp1 = _make_provider()
    tp2, exp2 = _make_provider()
    instrumentor = HaystackInstrumentor()

    azure_gen = AzureOpenAIChatGenerator(
        azure_endpoint=stub_openai_base_url,
        api_key=Secret.from_token("stub-key"),
        azure_deployment="gpt-4o-mini",
    )
    msg = [ChatMessage.from_user(_SECRET_PROMPT)]

    try:
        # 1. Initial unmasked instrumentation: exactly one span, subclass __dict__ untouched.
        instrumentor.instrument(tracer_provider=tp1)

        azure_gen.run(messages=msg)
        spans1 = exp1.get_finished_spans()
        assert len(spans1) == 1
        assert spans1[0].name == "AzureOpenAIChatGenerator.run"
        assert _attrs(spans1[0])[SpanAttributes.LLM_PROVIDER] == "azure"
        assert _SECRET_PROMPT in _all_span_values(spans1)
        assert "run" not in AzureOpenAIChatGenerator.__dict__

        # 2. Uninstrument: subclass must not keep a stale wrapper or export any spans.
        instrumentor.uninstrument()
        exp1.clear()
        assert "run" not in AzureOpenAIChatGenerator.__dict__

        azure_gen.run(messages=msg)
        assert exp1.get_finished_spans() == ()

        pipe = Pipeline()
        pipe.add_component("llm", azure_gen)
        pipe.run({"llm": {"messages": msg}})
        assert exp1.get_finished_spans() == ()

        # 3. Masked re-instrumentation on a fresh provider: zero spans on tp1, redacted on tp2.
        instrumentor.instrument(
            tracer_provider=tp2,
            config=TraceConfig(hide_inputs=True, hide_outputs=True),
        )
        azure_gen.run(messages=msg)

        assert exp1.get_finished_spans() == ()
        spans2 = exp2.get_finished_spans()
        assert len(spans2) == 1
        attrs2 = _attrs(spans2[0])
        assert attrs2[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
        assert attrs2[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
        assert _SECRET_PROMPT not in _all_span_values(spans2)
        assert _SECRET_REPLY not in _all_span_values(spans2)
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()


@pytest.mark.asyncio
async def test_azure_openai_chat_generator_run_async_uninstrument_and_reinstrument(
    stub_openai_base_url: str,
) -> None:
    """Inherited run_async() on AzureOpenAIChatGenerator must follow the same clean
    instrument -> uninstrument -> masked re-instrument lifecycle."""
    tp1, exp1 = _make_provider()
    tp2, exp2 = _make_provider()
    instrumentor = HaystackInstrumentor()

    azure_gen = AzureOpenAIChatGenerator(
        azure_endpoint=stub_openai_base_url,
        api_key=Secret.from_token("stub-key"),
        azure_deployment="gpt-4o-mini",
    )
    msg = [ChatMessage.from_user(_SECRET_PROMPT)]

    try:
        instrumentor.instrument(tracer_provider=tp1)

        await azure_gen.run_async(messages=msg)
        spans1 = exp1.get_finished_spans()
        assert len(spans1) == 1
        assert spans1[0].name == "AzureOpenAIChatGenerator.run_async"
        assert "run_async" not in AzureOpenAIChatGenerator.__dict__

        instrumentor.uninstrument()
        exp1.clear()
        assert "run_async" not in AzureOpenAIChatGenerator.__dict__

        await azure_gen.run_async(messages=msg)
        assert exp1.get_finished_spans() == ()

        instrumentor.instrument(
            tracer_provider=tp2,
            config=TraceConfig(hide_inputs=True, hide_outputs=True),
        )
        await azure_gen.run_async(messages=msg)

        assert exp1.get_finished_spans() == ()
        spans2 = exp2.get_finished_spans()
        assert len(spans2) == 1
        attrs2 = _attrs(spans2[0])
        assert attrs2[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
        assert attrs2[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
        assert _SECRET_PROMPT not in _all_span_values(spans2)
        assert _SECRET_REPLY not in _all_span_values(spans2)
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()


def test_super_component_and_user_subclass_uninstrument_cleanly() -> None:
    """SuperComponent (which inherits run from unregistered _SuperComponent) and user
    component subclasses are traced once while instrumented and export nothing after
    uninstrument()."""
    inner_pipe = Pipeline()
    inner_pipe.add_component("echo", _EchoSub())
    super_comp = SuperComponent(
        pipeline=inner_pipe,
        input_mapping={"text": ["echo.text"]},
        output_mapping={"echo.text": "text"},
    )

    tp1, exp1 = _make_provider()
    tp2, exp2 = _make_provider()
    instrumentor = HaystackInstrumentor()

    try:
        instrumentor.instrument(tracer_provider=tp1)

        out = super_comp.run(text=_SECRET_PROMPT)
        assert out == {"text": f"echo:{_SECRET_PROMPT}"}
        span_names = [s.name for s in exp1.get_finished_spans()]
        assert span_names.count("SuperComponent.run") == 1
        assert span_names.count("_EchoSub.run") == 1
        assert "run" not in SuperComponent.__dict__
        assert "run" not in _EchoSub.__dict__

        instrumentor.uninstrument()
        exp1.clear()
        assert "run" not in SuperComponent.__dict__
        assert "run" not in _EchoSub.__dict__

        super_comp.run(text=_SECRET_PROMPT)
        assert exp1.get_finished_spans() == ()

        instrumentor.instrument(
            tracer_provider=tp2,
            config=TraceConfig(hide_inputs=True, hide_outputs=True),
        )
        super_comp.run(text=_SECRET_PROMPT)
        assert exp1.get_finished_spans() == ()
        spans2 = exp2.get_finished_spans()
        assert [s.name for s in spans2].count("SuperComponent.run") == 1
        assert _SECRET_PROMPT not in _all_span_values(spans2)
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()


def test_llm_metadata_extractor_propagates_suppress_masking_and_session(
    stub_openai_base_url: str,
) -> None:
    """LLMMetadataExtractor's ThreadPoolExecutor workers must inherit suppress_tracing(),
    using_trace_config(), using_session()/using_attributes(), and the active parent span."""
    tp, exp = _make_provider()
    instrumentor = HaystackInstrumentor()

    chat_gen = OpenAIChatGenerator(
        api_key=Secret.from_token("stub-key"),
        api_base_url=f"{stub_openai_base_url}/v1",
        model="gpt-4o-mini",
    )
    extractor = LLMMetadataExtractor(
        prompt="Extract metadata for: {{ document.content }}",
        chat_generator=chat_gen,
        expected_keys=["secret_category"],
        max_workers=2,
    )
    docs = [Document(content=f"{_SECRET_PROMPT} #1"), Document(content=f"{_SECRET_PROMPT} #2")]

    try:
        instrumentor.instrument(tracer_provider=tp)

        # 1. suppress_tracing() suppresses both extractor and worker LLM spans.
        with suppress_tracing():
            res = extractor.run(documents=docs)
        assert len(res["documents"]) == 2
        assert exp.get_finished_spans() == ()

        # 2. using_trace_config() masks both extractor and worker LLM spans.
        with using_trace_config(hide_inputs=True, hide_outputs=True):
            extractor.run(documents=docs)
        masked_spans = exp.get_finished_spans()
        llm_spans = tuple(s for s in masked_spans if s.name == "OpenAIChatGenerator.run")
        assert len(llm_spans) == 2
        for span in masked_spans:
            attrs = _attrs(span)
            assert attrs[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
            assert attrs[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
        for llm_span in llm_spans:
            attrs = _attrs(llm_span)
            assert not any(k.startswith(SpanAttributes.LLM_INPUT_MESSAGES) for k in attrs)
            assert not any(k.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES) for k in attrs)
        extractor_and_llm_spans = tuple(
            s
            for s in masked_spans
            if s.name in ("LLMMetadataExtractor.run", "OpenAIChatGenerator.run")
        )
        assert _SECRET_PROMPT not in _all_span_values(extractor_and_llm_spans)
        assert _SECRET_REPLY not in _all_span_values(masked_spans)

        # 3. using_session() / using_attributes() and parent trace linkage propagate to workers.
        exp.clear()
        with using_session("sess-4757"), using_attributes(user_id="user-4757"):
            extractor.run(documents=docs)
        traced_spans = exp.get_finished_spans()
        (extractor_span,) = [s for s in traced_spans if s.name == "LLMMetadataExtractor.run"]
        worker_llm_spans = [s for s in traced_spans if s.name == "OpenAIChatGenerator.run"]
        assert len(worker_llm_spans) == 2
        for llm_span in worker_llm_spans:
            attrs = _attrs(llm_span)
            assert attrs[SpanAttributes.SESSION_ID] == "sess-4757"
            assert attrs[SpanAttributes.USER_ID] == "user-4757"
            assert llm_span.context is not None and extractor_span.context is not None
            assert llm_span.context.trace_id == extractor_span.context.trace_id
            assert llm_span.parent is not None
            assert llm_span.parent.span_id == extractor_span.context.span_id
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()

    assert (
        getattr(llm_metadata_extractor_mod, "ThreadPoolExecutor")
        is concurrent.futures.ThreadPoolExecutor
    )


def test_llm_document_content_extractor_propagates_suppress_masking_and_session(
    stub_openai_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMDocumentContentExtractor's ThreadPoolExecutor workers must inherit
    suppress_tracing(), using_trace_config(), using_session(), and parent span context."""
    monkeypatch.setattr(document_to_image_mod, "pillow_import", SimpleNamespace(check=lambda: None))
    monkeypatch.setattr(
        document_to_image_mod, "pypdfium2_import", SimpleNamespace(check=lambda: None)
    )

    tp, exp = _make_provider()
    instrumentor = HaystackInstrumentor()

    chat_gen = OpenAIChatGenerator(
        api_key=Secret.from_token("stub-key"),
        api_base_url=f"{stub_openai_base_url}/v1",
        model="gpt-4o-mini",
    )
    extractor = LLMDocumentContentExtractor(
        chat_generator=chat_gen,
        prompt=f"Transcribe image safely ({_SECRET_PROMPT})",
        max_workers=2,
    )
    monkeypatch.setattr(
        extractor._document_to_image_content,
        "run",
        lambda documents: {
            "image_contents": [
                ImageContent(base64_image=_TINY_PNG_B64, mime_type="image/png") for _ in documents
            ]
        },
    )
    docs = [Document(content="", meta={"file_path": "a.png"})]

    try:
        instrumentor.instrument(tracer_provider=tp)

        with suppress_tracing():
            res = extractor.run(documents=docs)
        assert len(res["documents"]) == 1
        assert exp.get_finished_spans() == ()

        with using_trace_config(hide_inputs=True, hide_outputs=True):
            extractor.run(documents=docs)
        masked_spans = exp.get_finished_spans()
        llm_spans = [s for s in masked_spans if s.name == "OpenAIChatGenerator.run"]
        assert len(llm_spans) == 1
        assert _SECRET_PROMPT not in _all_span_values(masked_spans)
        assert _SECRET_REPLY not in _all_span_values(masked_spans)

        exp.clear()
        with using_session("sess-img-4757"):
            extractor.run(documents=docs)
        traced_spans = exp.get_finished_spans()
        (extractor_span,) = [s for s in traced_spans if s.name == "LLMDocumentContentExtractor.run"]
        (llm_span,) = [s for s in traced_spans if s.name == "OpenAIChatGenerator.run"]
        assert _attrs(llm_span)[SpanAttributes.SESSION_ID] == "sess-img-4757"
        assert llm_span.context is not None and extractor_span.context is not None
        assert llm_span.context.trace_id == extractor_span.context.trace_id
        assert llm_span.parent is not None
        assert llm_span.parent.span_id == extractor_span.context.span_id
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()

    assert (
        getattr(llm_document_content_extractor_mod, "ThreadPoolExecutor")
        is concurrent.futures.ThreadPoolExecutor
    )
