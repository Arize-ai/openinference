"""Tool schemas must not leak through llm.invocation_parameters.

``hide_llm_tools`` masks the ``llm.tools.*`` attributes, but the tool schemas were also serialized
into ``llm.invocation_parameters``, so they stayed visible even with masking on. Tools (and the
legacy ``functions`` argument) are now kept out of invocation parameters, matching the OpenAI
instrumentor. See #4530.
"""

import json
from typing import Any, Dict, List, Mapping, Optional, cast

import litellm
import litellm.anthropic_interface as litellm_anthropic
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import TraceConfig, safe_json_dumps
from openinference.instrumentation.litellm import LiteLLMInstrumentor
from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
)

_MESSAGES: List[Dict[str, str]] = [{"role": "user", "content": "hi"}]
_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "internal description",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
_FUNCTIONS: List[Dict[str, Any]] = [
    {
        "name": "lookup",
        "description": "internal description",
        "parameters": {"type": "object", "properties": {}},
    }
]
_ANTHROPIC_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "get_weather",
        "description": "internal description",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
]
_ANTHROPIC_MODEL = "anthropic/claude-3-haiku-20240307"


@pytest.fixture
def instrument(tracer_provider: TracerProvider) -> Any:
    def _instrument(config: Optional[TraceConfig] = None) -> None:
        LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider, config=config)

    return _instrument


def _assert_completion_span(span: Any, *, expected_tool_schema: Optional[str]) -> None:
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o-mini"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "openai"
    assert (
        attributes.pop(f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}")
        == "user"
    )
    assert (
        attributes.pop(f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}")
        == "hi"
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == safe_json_dumps({"messages": _MESSAGES})
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert json.loads(str(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "model": "gpt-4o-mini",
        "mock_response": "ok",
    }
    if expected_tool_schema is not None:
        assert (
            attributes.pop(f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}")
            == expected_tool_schema
        )
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "ok"
    assert (
        attributes.pop(f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}")
        == "assistant"
    )
    assert (
        attributes.pop(
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"
        )
        == "ok"
    )
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "stop"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 20
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 30
    cost = attributes.pop(SpanAttributes.LLM_COST_TOTAL, None)
    assert cost is None or isinstance(cost, float)
    assert not attributes


def test_completion_tools_recorded_but_not_in_invocation_parameters(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument()
    litellm.completion(model="gpt-4o-mini", messages=_MESSAGES, tools=_TOOLS, mock_response="ok")
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_completion_span(span, expected_tool_schema=safe_json_dumps(_TOOLS[0]))


def test_completion_hide_llm_tools_masks_tools_everywhere(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument(TraceConfig(hide_llm_tools=True))
    litellm.completion(model="gpt-4o-mini", messages=_MESSAGES, tools=_TOOLS, mock_response="ok")
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_completion_span(span, expected_tool_schema=None)


def test_completion_functions_not_in_invocation_parameters(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument()
    litellm.completion(
        model="gpt-4o-mini", messages=_MESSAGES, functions=_FUNCTIONS, mock_response="ok"
    )
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_completion_span(span, expected_tool_schema=None)


def test_completion_hide_llm_tools_masks_functions(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument(TraceConfig(hide_llm_tools=True))
    litellm.completion(
        model="gpt-4o-mini", messages=_MESSAGES, functions=_FUNCTIONS, mock_response="ok"
    )
    (span,) = in_memory_span_exporter.get_finished_spans()
    _assert_completion_span(span, expected_tool_schema=None)


def _mock_anthropic_response() -> Dict[str, Any]:
    return {
        "content": [{"text": "Hello", "type": "text"}],
        "id": "msg_01",
        "model": "claude-3-haiku-20240307",
        "role": "assistant",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }


@pytest.mark.parametrize("hide_llm_tools", [False, True])
def test_anthropic_create_tools_not_in_invocation_parameters(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
    monkeypatch: pytest.MonkeyPatch,
    hide_llm_tools: bool,
) -> None:
    monkeypatch.setattr(
        litellm_anthropic.messages,
        "create",
        lambda *args, **kwargs: _mock_anthropic_response(),
    )
    instrument(TraceConfig(hide_llm_tools=hide_llm_tools))
    try:
        litellm_anthropic.create(
            model=_ANTHROPIC_MODEL,
            messages=_MESSAGES,
            max_tokens=64,
            tools=_ANTHROPIC_TOOLS,
        )
    finally:
        LiteLLMInstrumentor().uninstrument()

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(cast(Mapping[str, AttributeValue], span.attributes))
    assert (
        attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "anthropic"
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "anthropic"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == "claude-3-haiku-20240307"
    assert (
        attributes.pop(f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}")
        == "user"
    )
    assert (
        attributes.pop(f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}")
        == "hi"
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == safe_json_dumps({"messages": _MESSAGES})
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert json.loads(str(attributes.pop(SpanAttributes.LLM_INVOCATION_PARAMETERS))) == {
        "model": _ANTHROPIC_MODEL,
        "max_tokens": 64,
    }
    if not hide_llm_tools:
        assert attributes.pop(
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
        ) == safe_json_dumps(_ANTHROPIC_TOOLS[0])
    assert (
        attributes.pop(f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}")
        == "assistant"
    )
    content_prefix = (
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}.0"
    )
    assert (
        attributes.pop(f"{content_prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}")
        == "text"
    )
    assert (
        attributes.pop(f"{content_prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}")
        == "Hello"
    )
    assert attributes.pop(SpanAttributes.OUTPUT_VALUE) == "Hello"
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.TEXT.value
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "end_turn"
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 20
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 30
    assert not attributes
