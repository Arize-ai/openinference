"""Tool schemas must not leak through llm.invocation_parameters.

``hide_llm_tools`` masks the ``llm.tools.*`` attributes, but the tool schemas were also serialized
into ``llm.invocation_parameters``, so they stayed visible even with masking on. Tools (and the
legacy ``functions`` argument) are now kept out of invocation parameters, matching the OpenAI
instrumentor. See #4530.
"""

from typing import Any, Dict, List, Mapping, Optional, cast

import litellm
import litellm.anthropic_interface as litellm_anthropic
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import TraceConfig, safe_json_dumps
from openinference.instrumentation.litellm import LiteLLMInstrumentor
from openinference.semconv.trace import SpanAttributes, ToolAttributes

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


def _attributes(span: Any) -> Dict[str, AttributeValue]:
    return dict(cast(Mapping[str, AttributeValue], span.attributes))


def _invocation_parameters(attributes: Mapping[str, AttributeValue]) -> str:
    return str(attributes.get(SpanAttributes.LLM_INVOCATION_PARAMETERS) or "")


def _tool_keys(attributes: Mapping[str, AttributeValue]) -> List[str]:
    return [key for key in attributes if key.startswith(SpanAttributes.LLM_TOOLS)]


@pytest.fixture
def instrument(tracer_provider: TracerProvider) -> Any:
    def _instrument(config: Optional[TraceConfig] = None) -> None:
        LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider, config=config)

    return _instrument


def test_completion_tools_recorded_but_not_in_invocation_parameters(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument()
    litellm.completion(model="gpt-4o-mini", messages=_MESSAGES, tools=_TOOLS, mock_response="ok")
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert attributes[
        f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
    ] == safe_json_dumps(_TOOLS[0])
    assert "lookup" not in _invocation_parameters(attributes)
    assert "internal description" not in _invocation_parameters(attributes)


def test_completion_hide_llm_tools_masks_tools_everywhere(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument(TraceConfig(hide_llm_tools=True))
    litellm.completion(model="gpt-4o-mini", messages=_MESSAGES, tools=_TOOLS, mock_response="ok")
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert _tool_keys(attributes) == []
    assert "lookup" not in _invocation_parameters(attributes)
    assert "internal description" not in _invocation_parameters(attributes)


def test_completion_functions_not_in_invocation_parameters(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument()
    litellm.completion(
        model="gpt-4o-mini", messages=_MESSAGES, functions=_FUNCTIONS, mock_response="ok"
    )
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert "lookup" not in _invocation_parameters(attributes)
    assert "internal description" not in _invocation_parameters(attributes)


def test_completion_hide_llm_tools_masks_functions(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument: Any,
) -> None:
    instrument(TraceConfig(hide_llm_tools=True))
    litellm.completion(
        model="gpt-4o-mini", messages=_MESSAGES, functions=_FUNCTIONS, mock_response="ok"
    )
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert "lookup" not in _invocation_parameters(attributes)
    assert "internal description" not in _invocation_parameters(attributes)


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
    hide_llm_tools: bool,
) -> None:
    instrument(TraceConfig(hide_llm_tools=hide_llm_tools))
    original = LiteLLMInstrumentor.original_anthropic_funcs["create"]
    LiteLLMInstrumentor.original_anthropic_funcs["create"] = lambda *args, **kwargs: (
        _mock_anthropic_response()
    )
    try:
        litellm_anthropic.create(
            model=_ANTHROPIC_MODEL,
            messages=_MESSAGES,
            max_tokens=64,
            tools=_ANTHROPIC_TOOLS,
        )
    finally:
        LiteLLMInstrumentor.original_anthropic_funcs["create"] = original

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = _attributes(span)
    assert "get_weather" not in _invocation_parameters(attributes)
    assert "internal description" not in _invocation_parameters(attributes)
    if hide_llm_tools:
        assert _tool_keys(attributes) == []
    else:
        assert attributes[
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
        ] == safe_json_dumps(_ANTHROPIC_TOOLS[0])
