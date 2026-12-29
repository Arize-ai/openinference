import json
from pathlib import Path
from typing import Any, Dict, Mapping

import pytest
from jsonschema import Draft202012Validator
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import TracerProvider

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    get_embedding_attributes,
    get_llm_attributes,
    get_retriever_attributes,
    using_attributes,
    using_session,
)
from openinference.instrumentation._genai_attributes import (
    GenAIAttributes,
    GenAIModalityValues,
    GenAIOperationNameValues,
    GenAIProviderNameValues,
    GenAIToolTypeValues,
)
from openinference.instrumentation._genai_conversion import (
    _normalize_tool_definition,
    get_genai_attributes,
    get_genai_base_attributes,
)
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    RerankerAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

# OTel GenAI semconv JSON schemas vendored at tests/fixtures/genai_schemas/.
# Source: https://github.com/open-telemetry/semantic-conventions-genai/tree/6fd0d763a092/model/gen-ai
# Refresh from ~/.cache/oi-conformance/semconv-genai/<ref>/model/gen-ai/ when bumping.
_SCHEMA_DIR = Path(__file__).parent / "fixtures" / "genai_schemas"
_GENAI_SCHEMA_VALIDATORS: Dict[str, Draft202012Validator] = {
    GenAIAttributes.GEN_AI_INPUT_MESSAGES: Draft202012Validator(
        json.loads((_SCHEMA_DIR / "gen-ai-input-messages.json").read_text())
    ),
    GenAIAttributes.GEN_AI_OUTPUT_MESSAGES: Draft202012Validator(
        json.loads((_SCHEMA_DIR / "gen-ai-output-messages.json").read_text())
    ),
}
_GENAI_PLAN_OPERATION = "plan"


def _load_json_attribute(attributes: Mapping[str, Any], key: str) -> Any:
    value = attributes[key]
    assert isinstance(value, str)
    parsed = json.loads(value)
    if validator := _GENAI_SCHEMA_VALIDATORS.get(key):
        errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.absolute_path))
        assert not errors, f"{key} does not conform to OTel GenAI semconv schema:\n" + "\n".join(
            f"  at {list(e.absolute_path)}: {e.message}" for e in errors
        )
    return parsed


@pytest.mark.parametrize(
    ("provider", "system", "expected"),
    [
        ("openai", "openai", GenAIProviderNameValues.OPENAI.value),
        ("azure", "openai", GenAIProviderNameValues.AZURE_AI_OPENAI.value),
        ("aws", "anthropic", GenAIProviderNameValues.AWS_BEDROCK.value),
        ("google", "vertexai", GenAIProviderNameValues.GCP_VERTEX_AI.value),
        ("mistralai", "mistralai", GenAIProviderNameValues.MISTRAL_AI.value),
        ("xai", "xai", GenAIProviderNameValues.X_AI.value),
    ],
)
def test_get_genai_base_attributes_maps_provider_names(
    provider: str,
    system: str,
    expected: str,
) -> None:
    genai_attributes = get_genai_base_attributes(
        {
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
            SpanAttributes.LLM_PROVIDER: provider,
            SpanAttributes.LLM_SYSTEM: system,
        }
    )
    assert genai_attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == expected


def test_get_genai_attributes_maps_llm_chat_attributes() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.LLM_FINISH_REASON: "tool_calls",
        SpanAttributes.SESSION_ID: "conversation-123",
        **get_llm_attributes(
            provider="azure",
            system="openai",
            model_name="gpt-4o-mini",
            invocation_parameters={
                "temperature": 0.5,
                "top_k": 40.0,
                "max_tokens": 128,
                "stop": ["DONE"],
                "n": 2,
                "stream": True,
            },
            input_messages=[
                {
                    "role": "user",
                    "content": "Describe this image",
                    "contents": [
                        {"type": "text", "text": "Describe this image"},
                        {"type": "image", "image": {"url": "https://example.com/cat.png"}},
                    ],
                }
            ],
            output_messages=[
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Denver"}',
                            },
                        }
                    ],
                }
            ],
            token_count={
                "prompt": 10,
                "completion": 4,
                "total": 14,
                "prompt_details": {"cache_read": 2, "cache_write": 1},
            },
            tools=[
                {
                    "json_schema": {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get the weather",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                }
            ],
        ),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert (
        genai_attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIOperationNameValues.CHAT.value
    )
    assert (
        genai_attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == GenAIProviderNameValues.AZURE_AI_OPENAI.value
    )
    assert genai_attributes[GenAIAttributes.GEN_AI_CONVERSATION_ID] == "conversation-123"
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "gpt-4o-mini"
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.5
    top_k = genai_attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_K]
    assert isinstance(top_k, int) and top_k == 40
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 128
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES] == ("DONE",)
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_CHOICE_COUNT] == 2
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert genai_attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert genai_attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    assert genai_attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 2
    assert genai_attributes["gen_ai.usage.cache_write.input_tokens"] == 1
    assert "gen_ai.usage.cache_creation.input_tokens" not in genai_attributes
    assert genai_attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("tool_call",)

    input_messages = _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert input_messages == [
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "Describe this image"},
                {
                    "type": "uri",
                    "modality": GenAIModalityValues.IMAGE.value,
                    "uri": "https://example.com/cat.png",
                },
            ],
        }
    ]

    output_messages = _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert output_messages == [
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "tool_call",
                    "id": "call-1",
                    "name": "get_weather",
                    "arguments": {"city": "Denver"},
                }
            ],
            "finish_reason": "tool_call",
        }
    ]

    tool_definitions = _load_json_attribute(
        genai_attributes, GenAIAttributes.GEN_AI_TOOL_DEFINITIONS
    )
    assert tool_definitions == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]


@pytest.mark.parametrize(
    ("tool_definition", "expected"),
    [
        pytest.param(
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {},
                },
            },
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather",
            },
            id="openai",
        ),
        pytest.param(
            {
                "name": "get_weather",
                "description": "Get the weather",
                "input_schema": {},
            },
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {},
            },
            id="anthropic",
        ),
        pytest.param(
            {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object"},
            },
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object"},
            },
            id="normalized",
        ),
        pytest.param(
            {"toolSpec": {"name": "get_weather", "inputSchema": {"json": {}}}},
            {"toolSpec": {"name": "get_weather", "inputSchema": {"json": {}}}},
            id="unknown-provider",
        ),
    ],
)
def test_normalize_tool_definition_by_provider_shape(
    tool_definition: Dict[str, Any],
    expected: Dict[str, Any],
) -> None:
    assert _normalize_tool_definition(tool_definition) == expected


def test_normalize_tool_definition_unwraps_openinference_tool_bucket() -> None:
    tool_definition = {
        ToolAttributes.TOOL_JSON_SCHEMA: json.dumps(
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
            }
        )
    }

    assert _normalize_tool_definition(tool_definition) == {
        "type": "function",
        "name": "get_weather",
        "parameters": {"type": "object"},
    }


def test_normalize_tool_definition_rejects_invalid_json() -> None:
    assert _normalize_tool_definition("not JSON") is None


def test_get_genai_attributes_reads_tool_definition_names_from_tool_name_and_description() -> None:
    openinference_attributes: Dict[str, Any] = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_NAME}": "get_weather",
        f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}": json.dumps(
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ),
        # A bare parameter schema carries no name of its own.
        f"{SpanAttributes.LLM_TOOLS}.1.{ToolAttributes.TOOL_NAME}": "get_time",
        f"{SpanAttributes.LLM_TOOLS}.1.{ToolAttributes.TOOL_DESCRIPTION}": "Get the time",
        f"{SpanAttributes.LLM_TOOLS}.1.{ToolAttributes.TOOL_JSON_SCHEMA}": json.dumps(
            {"type": "object", "properties": {"timezone": {"type": "string"}}}
        ),
        f"{SpanAttributes.LLM_TOOLS}.2.{ToolAttributes.TOOL_NAME}": "lookup",
        f"{SpanAttributes.LLM_TOOLS}.2.{ToolAttributes.TOOL_DESCRIPTION}": "Look something up",
        # A description alone cannot form a valid GenAI tool definition and is ignored.
        f"{SpanAttributes.LLM_TOOLS}.3.{ToolAttributes.TOOL_DESCRIPTION}": "Missing a name",
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    tool_definitions = _load_json_attribute(
        genai_attributes, GenAIAttributes.GEN_AI_TOOL_DEFINITIONS
    )
    assert [definition.get("name") for definition in tool_definitions] == [
        "get_weather",
        "get_time",
        "lookup",
    ]
    assert tool_definitions[0] == {
        "type": "function",
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
    assert tool_definitions[1]["description"] == "Get the time"
    assert tool_definitions[2] == {
        "type": GenAIToolTypeValues.FUNCTION.value,
        "name": "lookup",
        "description": "Look something up",
    }


def test_get_genai_attributes_maps_text_completion_prompts_and_choices() -> None:
    openinference_attributes: Dict[str, Any] = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.LLM_FINISH_REASON: "stop",
        SpanAttributes.LLM_PROMPTS: ("What is OpenTelemetry?",),
        f"{SpanAttributes.LLM_CHOICES}.0.completion.text": "OpenTelemetry is an observability framework.",
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert (
        genai_attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIOperationNameValues.TEXT_COMPLETION.value
    )
    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES) == [
        {
            "role": "user",
            "parts": [{"type": "text", "content": "What is OpenTelemetry?"}],
        }
    ]
    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES) == [
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "text",
                    "content": "OpenTelemetry is an observability framework.",
                }
            ],
            "finish_reason": "stop",
        }
    ]


def test_get_genai_attributes_maps_tool_span_attributes() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.TOOL_NAME: "lookup_weather",
        SpanAttributes.TOOL_DESCRIPTION: "Look up the weather",
        SpanAttributes.TOOL_ID: "call-123",
        SpanAttributes.TOOL_PARAMETERS: '{"city": "Denver"}',
        SpanAttributes.OUTPUT_VALUE: '{"forecast": "sunny"}',
        SpanAttributes.OUTPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert (
        genai_attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIOperationNameValues.EXECUTE_TOOL.value
    )
    assert genai_attributes[GenAIAttributes.GEN_AI_TOOL_NAME] == "lookup_weather"
    assert genai_attributes[GenAIAttributes.GEN_AI_TOOL_DESCRIPTION] == "Look up the weather"
    assert genai_attributes[GenAIAttributes.GEN_AI_TOOL_CALL_ID] == "call-123"
    assert genai_attributes[GenAIAttributes.GEN_AI_TOOL_TYPE] == GenAIToolTypeValues.FUNCTION.value
    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS) == {
        "city": "Denver"
    }
    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_TOOL_CALL_RESULT) == {
        "forecast": "sunny"
    }


def test_get_genai_attributes_prefers_json_input_over_tool_definition_for_tool_arguments() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.TOOL_NAME: "lookup_weather",
        SpanAttributes.INPUT_VALUE: '{"city": "Denver"}',
        SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        SpanAttributes.TOOL_PARAMETERS: (
            '{"type": "object", "properties": {"city": {"type": "string"}}}'
        ),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS) == {
        "city": "Denver"
    }


def test_get_genai_attributes_falls_back_to_tool_parameters_for_text_tool_input() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.TOOL_NAME: "lookup_weather",
        SpanAttributes.INPUT_VALUE: "Denver",
        SpanAttributes.TOOL_PARAMETERS: '{"city": "Denver"}',
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS) == {
        "city": "Denver"
    }


def test_oi_tracer_tool_decorator_exports_call_arguments_not_the_schema(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True),
    )

    @tracer.tool
    def get_weather(city: str) -> str:
        """Look up the weather."""
        return "sunny"

    get_weather("Denver")

    attributes = dict(in_memory_span_exporter.get_finished_spans()[0].attributes or {})
    assert json.loads(str(attributes[GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS])) == {
        "city": "Denver"
    }
    assert "properties" in json.loads(str(attributes[SpanAttributes.TOOL_PARAMETERS]))


def test_get_genai_attributes_prefers_tool_call_function_arguments_over_wrapped_input() -> None:
    # ag2 records the whole func_call in input.value and the bare arguments separately.
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.TOOL_NAME: "get_weather",
        SpanAttributes.INPUT_VALUE: json.dumps(
            {"name": "get_weather", "arguments": json.dumps({"city": "Denver"})}
        ),
        SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON: json.dumps({"city": "Denver"}),
        SpanAttributes.TOOL_PARAMETERS: json.dumps({"city": "str"}),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS) == {
        "city": "Denver"
    }


@pytest.mark.parametrize("writer", ["decorator", "ag2"])
def test_hide_inputs_keeps_call_arguments_out_of_genai_tool_call_arguments(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    writer: str,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True, hide_inputs=True),
    )

    if writer == "decorator":

        @tracer.tool
        def get_weather(city: str) -> str:
            return "sunny"

        get_weather("Denver")
    else:
        with tracer.start_as_current_span("get_weather", openinference_span_kind="tool") as span:
            span.set_tool(name="get_weather", parameters={"city": "str"})
            span.set_input({"name": "get_weather", "arguments": json.dumps({"city": "Denver"})})
            span.set_attribute(
                ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON, json.dumps({"city": "Denver"})
            )
            span.set_output("sunny")

    attributes = dict(in_memory_span_exporter.get_finished_spans()[0].attributes or {})
    assert attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert "Denver" not in str(attributes.get(GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS))


@pytest.mark.parametrize(
    ("output_value", "expected_result"),
    [
        ("", ""),
        (0, "0"),
        (False, "false"),
    ],
)
def test_get_genai_attributes_preserves_falsy_tool_results(
    output_value: Any,
    expected_result: str,
) -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.TOOL_NAME: "lookup_weather",
        SpanAttributes.OUTPUT_VALUE: output_value,
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert genai_attributes[GenAIAttributes.GEN_AI_TOOL_CALL_RESULT] == expected_result


def test_get_genai_attributes_maps_retrieval_attributes() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.RETRIEVER.value,
        SpanAttributes.INPUT_VALUE: "what is oidc?",
        SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.TEXT.value,
        **get_retriever_attributes(
            documents=[
                {
                    "id": "doc-1",
                    "content": "OIDC is an identity layer on top of OAuth 2.0.",
                    "metadata": {"source": "docs"},
                    "score": 0.9,
                }
            ]
        ),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert (
        genai_attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIOperationNameValues.RETRIEVAL.value
    )
    assert genai_attributes[GenAIAttributes.GEN_AI_RETRIEVAL_QUERY_TEXT] == "what is oidc?"
    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_RETRIEVAL_DOCUMENTS) == [
        {
            "id": "doc-1",
            "content": "OIDC is an identity layer on top of OAuth 2.0.",
            "metadata": {"source": "docs"},
            "score": 0.9,
        }
    ]


def test_get_genai_attributes_maps_embedding_attributes() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.EMBEDDING.value,
        SpanAttributes.EMBEDDING_INVOCATION_PARAMETERS: json.dumps({"encoding_format": "float"}),
        **get_embedding_attributes(
            model_name="text-embedding-3-large",
            embeddings=[{"text": "hello", "vector": [0.1, 0.2, 0.3]}],
        ),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert (
        genai_attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIOperationNameValues.EMBEDDINGS.value
    )
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "text-embedding-3-large"
    assert genai_attributes[GenAIAttributes.GEN_AI_REQUEST_ENCODING_FORMATS] == ("float",)
    assert genai_attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT] == 3


def test_get_genai_attributes_preserves_plan_operation_and_agent_name() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value,
        SpanAttributes.AGENT_NAME: "research_planner",
        GenAIAttributes.GEN_AI_OPERATION_NAME: _GENAI_PLAN_OPERATION,
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert genai_attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == _GENAI_PLAN_OPERATION
    assert genai_attributes[GenAIAttributes.GEN_AI_AGENT_NAME] == "research_planner"


def test_oi_tracer_emits_genai_semconv_when_enabled(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True),
    )

    with tracer.start_as_current_span(
        "llm-span",
        openinference_span_kind="llm",
    ) as span:
        span.set_attributes(
            get_llm_attributes(
                provider="openai",
                system="openai",
                model_name="gpt-4o-mini",
                input_messages=[{"role": "user", "content": "hello"}],
                output_messages=[{"role": "assistant", "content": "hi"}],
            )
        )
        span.set_attribute(SpanAttributes.LLM_FINISH_REASON, "stop")
        span.set_attribute(SpanAttributes.SESSION_ID, "session-123")

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})

    assert attributes[SpanAttributes.LLM_MODEL_NAME] == "gpt-4o-mini"
    assert attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAIOperationNameValues.CHAT.value
    assert attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "gpt-4o-mini"
    assert attributes[GenAIAttributes.GEN_AI_CONVERSATION_ID] == "session-123"
    assert _load_json_attribute(attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES) == [
        {
            "role": "user",
            "parts": [{"type": "text", "content": "hello"}],
        }
    ]


def test_oi_tracer_does_not_emit_genai_semconv_when_disabled(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=False),
    )

    with tracer.start_as_current_span(
        "llm-span",
        openinference_span_kind="llm",
    ) as span:
        span.set_attributes(
            get_llm_attributes(
                model_name="gpt-4o-mini",
                input_messages=[{"role": "user", "content": "hello"}],
            )
        )

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})
    assert not any(key.startswith("gen_ai.") for key in attributes)


def test_oi_tracer_preserves_user_defined_genai_attributes(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True),
    )

    tracer.start_span(
        "llm-span",
        openinference_span_kind="llm",
        attributes={
            SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini",
            GenAIAttributes.GEN_AI_REQUEST_MODEL: "custom-model",
        },
    ).end()

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})
    assert attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "custom-model"


def test_oi_tracer_preserves_user_defined_plan_operation(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True),
    )

    tracer.start_span(
        "plan research_planner",
        openinference_span_kind="agent",
        attributes={
            SpanAttributes.AGENT_NAME: "research_planner",
            GenAIAttributes.GEN_AI_OPERATION_NAME: _GENAI_PLAN_OPERATION,
        },
    ).end()

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})
    assert attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == _GENAI_PLAN_OPERATION
    assert attributes[GenAIAttributes.GEN_AI_AGENT_NAME] == "research_planner"


def test_oi_tracer_derives_genai_from_masked_attributes(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True, hide_input_text=True),
    )

    with tracer.start_as_current_span(
        "masked-llm-span",
        openinference_span_kind="llm",
    ) as span:
        span.set_attributes(
            get_llm_attributes(input_messages=[{"role": "user", "content": "secret"}])
        )

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})
    input_messages = _load_json_attribute(attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert input_messages == [
        {
            "role": "user",
            "parts": [{"type": "text", "content": REDACTED_VALUE}],
        }
    ]


def test_oi_tracer_does_not_derive_genai_tool_definitions_from_masked_tools(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True, hide_llm_tools=True),
    )

    with tracer.start_as_current_span(
        "masked-llm-span",
        openinference_span_kind="llm",
    ) as span:
        span.set_attributes(
            get_llm_attributes(
                tools=[
                    {
                        "name": "get_weather",
                        "description": "Get the weather",
                        "json_schema": {"type": "object", "properties": {}},
                    }
                ]
            )
        )

    attributes = dict(in_memory_span_exporter.get_finished_spans()[0].attributes or {})
    assert not any(key.startswith(f"{SpanAttributes.LLM_TOOLS}.") for key in attributes)
    assert GenAIAttributes.GEN_AI_TOOL_DEFINITIONS not in attributes


def test_oi_tracer_preserves_initial_genai_attributes_after_set_attribute(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True),
    )

    span = tracer.start_span(
        "llm-span",
        openinference_span_kind="llm",
        attributes={
            SpanAttributes.LLM_MODEL_NAME: "gpt-4o",
            GenAIAttributes.GEN_AI_REQUEST_MODEL: "custom-model",
        },
    )
    span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, 10)
    span.end()

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})
    assert attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "custom-model"
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 10


def test_oi_tracer_propagates_context_attributes_to_genai_semconv(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True),
    )

    with using_session("session-abc"):
        with tracer.start_as_current_span(
            "llm-span",
            openinference_span_kind="llm",
        ):
            pass

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})
    assert attributes[SpanAttributes.SESSION_ID] == "session-abc"
    assert attributes[GenAIAttributes.GEN_AI_CONVERSATION_ID] == "session-abc"


def test_get_genai_attributes_extracts_response_id_and_model_from_output_value() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.OUTPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        SpanAttributes.OUTPUT_VALUE: json.dumps(
            {
                "id": "chatcmpl-123",
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [{"finish_reason": "stop"}],
            }
        ),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert genai_attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "chatcmpl-123"
    assert genai_attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini-2024-07-18"


def test_get_genai_attributes_skips_response_extraction_for_non_llm_spans() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.OUTPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        SpanAttributes.OUTPUT_VALUE: json.dumps({"id": "tool-123", "model": "should-not-leak"}),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert GenAIAttributes.GEN_AI_RESPONSE_ID not in genai_attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL not in genai_attributes


def test_get_genai_attributes_maps_response_model_name_without_json_output() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.LLM_RESPONSE_MODEL_NAME: "gpt-4o-mini-2024-07-18",
        SpanAttributes.OUTPUT_MIME_TYPE: OpenInferenceMimeTypeValues.TEXT.value,
        SpanAttributes.OUTPUT_VALUE: "Hello there",
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert genai_attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini-2024-07-18"
    assert GenAIAttributes.GEN_AI_RESPONSE_ID not in genai_attributes


def test_get_genai_attributes_prefers_response_model_name_over_output_value() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.LLM_RESPONSE_MODEL_NAME: "gpt-4o-mini-2024-07-18",
        SpanAttributes.OUTPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        SpanAttributes.OUTPUT_VALUE: json.dumps({"id": "chatcmpl-123", "model": "gpt-4o-mini"}),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert genai_attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini-2024-07-18"
    assert genai_attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "chatcmpl-123"


def test_oi_tracer_keeps_genai_response_model_when_outputs_are_hidden(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(enable_genai_semconv=True, hide_outputs=True),
    )

    with tracer.start_as_current_span("llm-span", openinference_span_kind="llm") as span:
        span.set_attributes(get_llm_attributes(response_model_name="gpt-4o-mini-2024-07-18"))
        span.set_output(
            json.dumps({"id": "chatcmpl-123", "model": "gpt-4o-mini-2024-07-18"}),
            mime_type="application/json",
        )

    exported_span = in_memory_span_exporter.get_finished_spans()[0]
    attributes = dict(exported_span.attributes or {})
    assert attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini-2024-07-18"


def test_get_genai_attributes_omits_unknown_response_finish_reasons() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        **get_llm_attributes(output_messages=[{"role": "assistant", "content": "Hello"}]),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in genai_attributes
    # finish_reason is optional (and deprecated) on output messages, so none is invented.
    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": "Hello"}],
        }
    ]


def test_get_genai_attributes_reports_only_known_response_finish_reasons() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.LLM_OUTPUT_MESSAGES: json.dumps(
            [
                {"role": "assistant", "content": "cut off", "finish_reason": "length"},
                {"role": "assistant", "content": "no reason recorded"},
            ]
        ),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert genai_attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("length",)
    output_messages = _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert [message.get("finish_reason") for message in output_messages] == ["length", None]


def test_get_genai_attributes_ignores_empty_llm_finish_reason() -> None:
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.LLM_FINISH_REASON: "",
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in genai_attributes


def test_get_genai_attributes_keeps_system_role_messages_in_input_messages() -> None:
    """System role messages are part of the chat history and stay in
    gen_ai.input.messages. The schema admits "system" as a valid role."""
    openinference_attributes = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        **get_llm_attributes(
            input_messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello"},
            ],
        ),
    }

    genai_attributes = get_genai_attributes(openinference_attributes)

    assert _load_json_attribute(genai_attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES) == [
        {"role": "system", "parts": [{"type": "text", "content": "You are a helpful assistant."}]},
        {"role": "user", "parts": [{"type": "text", "content": "Hello"}]},
    ]
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in genai_attributes


def test_genai_semconv_only_exports_genai_in_place_of_openinference_attributes(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(genai_semconv_only=True),
    )

    with using_attributes(
        session_id="session-123",
        user_id="user-123",
        metadata={"k": "v"},
        tags=["t"],
    ):
        with tracer.start_as_current_span(
            "llm-span",
            openinference_span_kind="llm",
            attributes={"http.request.method": "POST", "user.email": "a@example.com"},
        ) as span:
            span.set_attributes(
                get_llm_attributes(
                    provider="openai",
                    system="openai",
                    model_name="gpt-4o-mini",
                    input_messages=[{"role": "user", "content": "hello"}],
                    output_messages=[{"role": "assistant", "content": "hi"}],
                    token_count={"prompt": 3, "completion": 1, "total": 4},
                )
            )
            span.set_input("hello")
            span.set_output("hi")
            span.set_attribute(RerankerAttributes.RERANKER_QUERY, "q")
            span.set_attribute(SpanAttributes.TRACE_ANNOTATIONS, "a")

    attributes = dict(in_memory_span_exporter.get_finished_spans()[0].attributes or {})
    assert _load_json_attribute(attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES) == [
        {"role": "user", "parts": [{"type": "text", "content": "hello"}]}
    ]
    assert _load_json_attribute(attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "hi"}]}
    ]
    attributes.pop(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    attributes.pop(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert attributes.pop(GenAIAttributes.GEN_AI_OPERATION_NAME) == (
        GenAIOperationNameValues.CHAT.value
    )
    assert attributes.pop(GenAIAttributes.GEN_AI_PROVIDER_NAME) == (
        GenAIProviderNameValues.OPENAI.value
    )
    assert attributes.pop(GenAIAttributes.GEN_AI_REQUEST_MODEL) == "gpt-4o-mini"
    assert attributes.pop(GenAIAttributes.GEN_AI_CONVERSATION_ID) == "session-123"
    assert attributes.pop(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 3
    assert attributes.pop(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 1
    assert attributes.pop("http.request.method") == "POST"
    assert attributes.pop("user.email") == "a@example.com"
    assert not attributes


def test_genai_semconv_only_keeps_user_defined_genai_attributes(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(genai_semconv_only=True),
    )

    tracer.start_span(
        "llm-span",
        openinference_span_kind="llm",
        attributes={
            SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini",
            GenAIAttributes.GEN_AI_REQUEST_MODEL: "custom-model",
        },
    ).end()

    attributes = dict(in_memory_span_exporter.get_finished_spans()[0].attributes or {})
    assert attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "custom-model"
    assert SpanAttributes.LLM_MODEL_NAME not in attributes


def test_genai_usage_maps_reasoning_output_tokens() -> None:
    """A reasoning token count reaches gen_ai, like the cache read and write counts.

    ``llm.token_count.completion_details.reasoning`` has a GenAI counterpart in
    ``gen_ai.usage.reasoning.output_tokens``. Without the mapping, a span with
    ``genai_semconv_only=True`` lost the count entirely: the OpenInference
    attribute was removed and no ``gen_ai.*`` attribute carried it.
    """
    attributes: Dict[str, Any] = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 8,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 5,
    }

    genai_attributes = get_genai_attributes(attributes)

    assert genai_attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert genai_attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 8
    assert genai_attributes[GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 5


def test_genai_semconv_only_keeps_reasoning_token_count(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """The count survives the OpenInference attribute removal as a gen_ai attribute."""
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        TraceConfig(genai_semconv_only=True),
    )

    tracer.start_span(
        "llm-span",
        openinference_span_kind="llm",
        attributes={
            SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini",
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 8,
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 5,
        },
    ).end()

    attributes = dict(in_memory_span_exporter.get_finished_spans()[0].attributes or {})
    assert attributes[GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 5
    assert SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING not in attributes
