"""`TraceConfig` hide_inputs / hide_outputs must also cover the steps that pass data through.

`_update_span` writes every run's inputs to `input.value` and outputs to `output.value`
whatever the run type, and masking is by attribute key. In a `prompt | model | parser` chain
the prompt span's `output.value` is the rendered prompt (the model's input), and the parser
span's `input.value` is the model's reply (the model's output). Hiding only one direction
leaves the hidden text on those spans.

Finding ANT-2026-8JCKL0OL, https://github.com/Arize-ai/openinference/issues/4759
"""

from typing import Dict

import pytest
from httpx import Response
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.instrumentation import REDACTED_VALUE, TraceConfig
from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.semconv.trace import SpanAttributes

QUESTION = "SECRET-QUESTION what is the launch code?"
ANSWER = "SECRET-ANSWER the launch code is 0000"


def _run_chain(respx_mock: MockRouter) -> None:
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": ANSWER},
        "finish_reason": "stop",
    }
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(status_code=200, json={"choices": [choice]})
    )
    chain = (
        ChatPromptTemplate.from_messages([("human", "{question}")])
        | ChatOpenAI(model="gpt-4o-mini")
        | StrOutputParser()
    )
    assert chain.invoke({"question": QUESTION}) == ANSWER


def _span_by_name(exporter: InMemorySpanExporter) -> Dict[str, ReadableSpan]:
    return {span.name: span for span in exporter.get_finished_spans()}


def test_hide_inputs_redacts_prompt_span_output(
    tracer_provider: trace_api.TracerProvider,
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LangChainInstrumentor().uninstrument()
    LangChainInstrumentor().instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_inputs=True)
    )
    _run_chain(respx_mock)

    spans = _span_by_name(in_memory_span_exporter)
    assert {"ChatPromptTemplate", "ChatOpenAI", "StrOutputParser"} <= set(spans)
    # The prompt template's output is the model's input messages.
    attributes = dict(spans["ChatPromptTemplate"].attributes or {})
    assert attributes.get(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert SpanAttributes.OUTPUT_MIME_TYPE not in attributes


def test_hide_outputs_redacts_parser_span_input(
    tracer_provider: trace_api.TracerProvider,
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LangChainInstrumentor().uninstrument()
    LangChainInstrumentor().instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_outputs=True)
    )
    _run_chain(respx_mock)

    spans = _span_by_name(in_memory_span_exporter)
    assert {"ChatPromptTemplate", "ChatOpenAI", "StrOutputParser"} <= set(spans)
    # The parser's input is the model's output message.
    attributes = dict(spans["StrOutputParser"].attributes or {})
    assert attributes.get(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert SpanAttributes.INPUT_MIME_TYPE not in attributes


@pytest.mark.parametrize("hide", ["inputs", "outputs"])
def test_hide_one_direction_still_exports_the_other(
    tracer_provider: trace_api.TracerProvider,
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
    hide: str,
) -> None:
    """Control: the unhidden direction of the chain is still exported."""
    LangChainInstrumentor().uninstrument()
    LangChainInstrumentor().instrument(
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_inputs=hide == "inputs", hide_outputs=hide == "outputs"),
    )
    _run_chain(respx_mock)

    spans = _span_by_name(in_memory_span_exporter)
    if hide == "inputs":
        assert ANSWER in str(spans["StrOutputParser"].attributes)
    else:
        assert QUESTION in str(spans["ChatPromptTemplate"].attributes)
