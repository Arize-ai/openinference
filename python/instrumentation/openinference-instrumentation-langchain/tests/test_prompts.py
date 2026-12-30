import json
from typing import Any, Dict, List, Tuple
from uuid import uuid4

import pytest
from httpx import Response
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.outputs import Generation, LLMResult
from langchain_openai import OpenAI
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    suppress_tracing,
    using_attributes,
)
from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.instrumentation.langchain._tracer import OpenInferenceTracer, _prompts
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    PromptAttributes,
    SpanAttributes,
)

INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
JSON = OpenInferenceMimeTypeValues.JSON.value
LLM = OpenInferenceSpanKindValues.LLM.value
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_PROMPTS = SpanAttributes.LLM_PROMPTS
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
METADATA = SpanAttributes.METADATA
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
PROMPT_TEXT = PromptAttributes.PROMPT_TEXT
SESSION_ID = SpanAttributes.SESSION_ID
TAG_TAGS = SpanAttributes.TAG_TAGS
USER_ID = SpanAttributes.USER_ID


def _prompt_text_key(index: int) -> str:
    return f"{LLM_PROMPTS}.{index}.{PROMPT_TEXT}"


def test_completion_llm_invoke_records_indexed_prompt(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    FakeListLLM(responses=["a"]).invoke("hello")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "hello"
    assert LLM_PROMPTS not in attributes
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["hello"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_PROVIDER, None) == "fakelist"
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}


async def test_completion_llm_ainvoke_records_indexed_prompt(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    await FakeListLLM(responses=["a"]).ainvoke("hello async")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "hello async"
    assert LLM_PROMPTS not in attributes
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["hello async"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_PROVIDER, None) == "fakelist"
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}


def test_completion_llm_stream_records_indexed_prompt(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    chunks = list(FakeListLLM(responses=["streamed"]).stream("hello stream"))
    assert "".join(chunks) == "streamed"

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "hello stream"
    assert LLM_PROMPTS not in attributes
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["hello stream"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_PROVIDER, None) == "fakelist"
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}


async def test_completion_llm_astream_records_indexed_prompt(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    chunks = [chunk async for chunk in FakeListLLM(responses=["streamed"]).astream("hello astream")]
    assert "".join(chunks) == "streamed"

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "hello astream"
    assert LLM_PROMPTS not in attributes
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["hello astream"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_PROVIDER, None) == "fakelist"
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}


@pytest.mark.parametrize("is_async", [False, True])
async def test_openai_completion_records_indexed_prompt(
    is_async: bool,
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    respx_mock.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            status_code=200,
            json={
                "id": "cmpl-123",
                "object": "text_completion",
                "created": 1700000000,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"text": " world", "index": 0, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )
    )
    llm = OpenAI(model="gpt-3.5-turbo-instruct")
    if is_async:
        result = await llm.ainvoke("hello")
    else:
        result = llm.invoke("hello")
    assert result == " world"

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "hello"
    assert LLM_PROMPTS not in attributes
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["hello"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_MODEL_NAME, None) == "gpt-3.5-turbo-instruct"
    assert attributes.pop(LLM_PROVIDER, None) == "openai"
    assert attributes.pop(LLM_SYSTEM, None) == "openai"
    assert attributes.pop(LLM_FINISH_REASON, None) == "stop"
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT, None) == 2
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION, None) == 1
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL, None) == 3
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}


def test_multiple_prompts_in_single_llm_run(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    oi_tracer = OITracer(
        trace_api.get_tracer(__name__, tracer_provider=tracer_provider),
        config=TraceConfig(),
    )
    lc_tracer = OpenInferenceTracer(
        oi_tracer,  # type: ignore[arg-type]
        separate_trace_from_runtime_context=False,
    )
    run_id = uuid4()
    lc_tracer.on_llm_start(
        serialized={"name": "CompletionLLM"},
        prompts=["first prompt", "second prompt"],
        run_id=run_id,
    )
    lc_tracer.on_llm_end(
        response=LLMResult(
            generations=[
                [Generation(text="first reply")],
                [Generation(text="second reply")],
            ]
        ),
        run_id=run_id,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "first prompt"
    assert attributes.pop(_prompt_text_key(1), None) == "second prompt"
    assert LLM_PROMPTS not in attributes
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["first prompt", "second prompt"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert attributes == {}


@pytest.mark.parametrize("hide_inputs", [False, True])
@pytest.mark.parametrize("hide_prompts", [False, True])
def test_completion_prompt_respects_trace_config_masking(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    hide_inputs: bool,
    hide_prompts: bool,
) -> None:
    LangChainInstrumentor().uninstrument()
    config = TraceConfig(hide_inputs=hide_inputs, hide_prompts=hide_prompts)
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider, config=config)

    FakeListLLM(responses=["a"]).invoke("secret prompt")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    expected_prompt = REDACTED_VALUE if (hide_inputs or hide_prompts) else "secret prompt"
    assert attributes.pop(_prompt_text_key(0), None) == expected_prompt
    assert LLM_PROMPTS not in attributes
    if hide_inputs:
        assert attributes.pop(INPUT_VALUE, None) == REDACTED_VALUE
        assert INPUT_MIME_TYPE not in attributes
    else:
        assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["secret prompt"]}
        assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_PROVIDER, None) == "fakelist"
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}


def test_completion_prompt_context_and_suppress_tracing(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    with suppress_tracing():
        FakeListLLM(responses=["suppressed"]).invoke("should not trace")
    assert in_memory_span_exporter.get_finished_spans() == ()

    with using_attributes(session_id="sess-1", user_id="user-1", tags=["tag-a"]):
        FakeListLLM(responses=["ok"]).invoke("hello with context")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "hello with context"
    assert LLM_PROMPTS not in attributes
    assert attributes.pop(SESSION_ID, None) == "sess-1"
    assert attributes.pop(USER_ID, None) == "user-1"
    assert attributes.pop(TAG_TAGS, None) == ("tag-a",)
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["hello with context"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_PROVIDER, None) == "fakelist"
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        pytest.param(None, [], id="none"),
        pytest.param({}, [], id="empty_dict"),
        pytest.param({"prompts": []}, [], id="empty_list"),
        pytest.param({"prompts": ["hello"]}, [(_prompt_text_key(0), "hello")], id="single_prompt"),
        pytest.param(
            {"prompts": ["first", "second"]},
            [(_prompt_text_key(0), "first"), (_prompt_text_key(1), "second")],
            id="multiple_prompts",
        ),
        pytest.param(
            {"prompts": ("first", "second")},
            [(_prompt_text_key(0), "first"), (_prompt_text_key(1), "second")],
            id="tuple_prompts",
        ),
        pytest.param({"prompts": [""]}, [(_prompt_text_key(0), "")], id="empty_string_prompt"),
        pytest.param({"prompts": "hello"}, [(_prompt_text_key(0), "hello")], id="bare_string"),
        pytest.param({"prompts": b"hello"}, [], id="bytes_ignored"),
        pytest.param({"prompts": {"a": "b"}}, [], id="mapping_ignored"),
        pytest.param({"prompts": [123, 456]}, [], id="non_string_items_ignored"),
        pytest.param(
            {"prompts": ["first", None, "second"]},
            [(_prompt_text_key(0), "first"), (_prompt_text_key(1), "second")],
            id="non_string_item_skipped_contiguously",
        ),
    ],
)
def test_prompts_helper(
    inputs: Any,
    expected: List[Tuple[str, str]],
) -> None:
    assert list(_prompts(inputs)) == expected


def test_prompts_with_genai_semconv_enabled(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LangChainInstrumentor().uninstrument()
    config = TraceConfig(enable_genai_semconv=True)
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider, config=config)

    FakeListLLM(responses=["a"]).invoke("hello genai")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    assert attributes.pop(_prompt_text_key(0), None) == "hello genai"
    assert LLM_PROMPTS not in attributes
    assert attributes.pop("gen_ai.operation.name", None) == "text_completion"
    assert json.loads(attributes.pop("gen_ai.input.messages")) == [
        {"role": "user", "parts": [{"type": "text", "content": "hello genai"}]}
    ]
    assert attributes.pop("gen_ai.provider.name", None) == "fakelist"
    assert json.loads(attributes.pop(INPUT_VALUE)) == {"prompts": ["hello genai"]}
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE, None), str)
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS, None), str)
    assert attributes.pop(LLM_PROVIDER, None) == "fakelist"
    assert isinstance(attributes.pop(METADATA, None), str)
    assert attributes == {}
