import json
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, cast

import openai
import pytest
from openai.types.chat import ChatCompletionUserMessageParam
from opentelemetry.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.trace import StatusCode

from openinference.instrumentation.openllmetry import OpenInferenceSpanProcessor
from openinference.instrumentation.openllmetry._span_processor import (
    _extract_llm_provider_and_system,
    _parse_messages_from_json,
)
from openinference.semconv.trace import (
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)


def is_openinference_span(span: ReadableSpan) -> bool:
    """Check if a span is an OpenInference span."""
    if span.attributes is None:
        return False
    return SpanAttributes.OPENINFERENCE_SPAN_KIND in span.attributes


class TestOpenLLMetryInstrumentor:
    @pytest.mark.vcr
    def test_span_processor_with_legacy_message_format(
        self,
        openai_api_key: str,
    ) -> None:
        in_memory_span_exporter = InMemorySpanExporter()
        in_memory_span_exporter.clear()

        # Set up the tracer provider
        tracer_provider = TracerProvider()

        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())

        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

        # Define and invoke your OpenAI model
        client = openai.OpenAI()

        messages: list[ChatCompletionUserMessageParam] = [
            {"role": "user", "content": "What is the capital of Yemen?"}
        ]

        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=messages,
        )

        # Basic assertion on the result
        assert response.choices[0].message.content is not None
        assert (
            "Sanaa" in response.choices[0].message.content
            or "Sana'a" in response.choices[0].message.content
        )

        # Get spans
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK

        # Get attributes
        attributes = dict(cast(Mapping[str, Any], span.attributes))

        # OpenInference span kind
        assert is_openinference_span(span)
        assert (
            attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND]
            == OpenInferenceSpanKindValues.LLM.value
        )

        # Input / Output
        assert isinstance(attributes[SpanAttributes.INPUT_VALUE], str)
        assert attributes[SpanAttributes.INPUT_MIME_TYPE] == OpenInferenceMimeTypeValues.JSON.value
        assert isinstance(attributes[SpanAttributes.OUTPUT_VALUE], str)
        assert attributes[SpanAttributes.OUTPUT_MIME_TYPE] == OpenInferenceMimeTypeValues.JSON.value

        # LLM identity
        assert attributes[SpanAttributes.LLM_MODEL_NAME] == "gpt-4.1"
        assert attributes[SpanAttributes.LLM_FINISH_REASON] == "stop"
        # gen_ai.system is deprecated; latest OpenLLMetry only emits gen_ai.provider.name
        if SpanAttributes.LLM_SYSTEM in attributes:
            assert (
                attributes[SpanAttributes.LLM_SYSTEM] == OpenInferenceLLMSystemValues.OPENAI.value
            )
        assert isinstance(attributes[SpanAttributes.LLM_INVOCATION_PARAMETERS], str)
        total_tokens = attributes.get(SpanAttributes.LLM_TOKEN_COUNT_TOTAL)
        assert isinstance(total_tokens, (int, float))
        assert total_tokens > 0

        # LLM messages
        assert attributes["llm.input_messages.0.message.role"] == "user"
        assert isinstance(attributes["llm.input_messages.0.message.content"], str)
        assert attributes["llm.output_messages.0.message.role"] == "assistant"
        assert isinstance(attributes["llm.output_messages.0.message.content"], str)

    def test_openinference_span_processor_creation(self) -> None:
        """Test that the OpenInference span processor can be created and used."""
        # Create the span processor
        span_processor = OpenInferenceSpanProcessor()

        # Verify it's created successfully
        assert span_processor is not None
        assert hasattr(span_processor, "on_start")
        assert hasattr(span_processor, "on_end")

        # Test that it can be added to a tracer provider
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(span_processor)

        assert True

    def test_write_attributes_updates_mutable_attributes_in_place(self) -> None:
        """Test older SDK behavior where readable span attributes are still mutable."""
        span = SimpleNamespace(_attributes={"old": "value"})
        original_attributes = span._attributes

        OpenInferenceSpanProcessor._write_attributes(span, {"new": "value"})

        assert span._attributes is original_attributes
        assert span._attributes == {"new": "value"}

    def test_on_end_rebinds_immutable_attributes(self) -> None:
        """Test SDK >= 1.37 behavior where span attributes are immutable before on_end."""

        class _ImmutableAttributes(dict[str, Any]):
            _immutable = True

        original_attributes = _ImmutableAttributes(
            {
                "gen_ai.input.messages": json.dumps(
                    [{"role": "user", "parts": [{"type": "text", "content": "Hello"}]}]
                ),
                "gen_ai.output.messages": json.dumps(
                    [{"role": "assistant", "parts": [{"type": "text", "content": "Hi"}]}]
                ),
                "gen_ai.request.model": "gpt-4.1",
                "gen_ai.response.finish_reasons": ["length"],
                "gen_ai.usage.input_tokens": 1,
                "gen_ai.usage.output_tokens": 2,
                "gen_ai.provider.name": "openai",
            }
        )
        span = ReadableSpan(name="openai.chat", attributes=original_attributes)

        OpenInferenceSpanProcessor().on_end(span)

        assert span._attributes is not original_attributes
        attributes = cast(Mapping[str, Any], span.attributes)
        assert (
            attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND]
            == OpenInferenceSpanKindValues.LLM.value
        )
        assert attributes[SpanAttributes.LLM_MODEL_NAME] == "gpt-4.1"
        assert attributes[SpanAttributes.LLM_FINISH_REASON] == "length"
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 1
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 2
        assert span.status.status_code == StatusCode.OK


def _set_span_attributes(
    *,
    provider: Any = None,
    system: Any = None,
) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {}
    attrs[GenAIAttributes.GEN_AI_PROVIDER_NAME] = provider
    attrs[GenAIAttributes.GEN_AI_SYSTEM] = system
    return attrs


@pytest.mark.parametrize(
    "attrs, expected_provider, expected_system",
    [
        # OpenAI system only
        (
            _set_span_attributes(system="openai"),
            None,
            OpenInferenceLLMSystemValues.OPENAI.value,
        ),
        # Anthropic system only
        (
            _set_span_attributes(system="Anthropic"),
            None,
            OpenInferenceLLMSystemValues.ANTHROPIC.value,
        ),
        # Mistral system only
        (
            _set_span_attributes(system="MISTRALAI"),
            None,
            OpenInferenceLLMSystemValues.MISTRALAI.value,
        ),
        # Vertex AI system only
        (
            _set_span_attributes(system="VertexAI"),
            None,
            OpenInferenceLLMSystemValues.VERTEXAI.value,
        ),
        # Google Generative AI (provider present)
        (
            _set_span_attributes(provider="Google", system="VertexAI"),
            OpenInferenceLLMProviderValues.GOOGLE.value,
            OpenInferenceLLMSystemValues.VERTEXAI.value,
        ),
        # Valid provider, Invalid system
        (
            _set_span_attributes(provider="OpenAI", system="Langchain"),
            OpenInferenceLLMProviderValues.OPENAI.value,
            None,
        ),
        # Invalid provider, Valid system
        (
            _set_span_attributes(provider="CrewAI", system="OpenAI"),
            None,
            OpenInferenceLLMSystemValues.OPENAI.value,
        ),
        # Both invalid values
        (
            _set_span_attributes(provider="HuggingFace", system="HuggingFace"),
            None,
            None,
        ),
        # Explicit None values
        (
            _set_span_attributes(provider=None, system=None),
            None,
            None,
        ),
        # Empty span attributes
        (
            {},
            None,
            None,
        ),
    ],
)
def test_extract_llm_provider_and_system(
    attrs: Dict[str, Any],
    expected_provider: Optional[str],
    expected_system: Optional[str],
) -> None:
    provider, system = _extract_llm_provider_and_system(attrs)

    assert provider == expected_provider
    assert system == expected_system


class TestUpdatedGenAIMessageFormat:
    """Tests for the updated gen_ai.input/output.messages format (OTel GenAI semconv 0.5.1+)."""

    def test_parse_messages_from_json_simple(self) -> None:
        raw = json.dumps([{"role": "user", "parts": [{"type": "text", "content": "Hello"}]}])
        messages, finish_reasons = _parse_messages_from_json(raw)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"
        assert finish_reasons == [None]

    def test_parse_messages_from_json_with_tool_calls(self) -> None:
        raw = json.dumps(
            [
                {
                    "role": "assistant",
                    "parts": [
                        {"type": "text", "content": "Let me check."},
                        {
                            "type": "tool_call",
                            "name": "get_weather",
                            "id": "call_123",
                            "arguments": {"city": "Paris"},
                        },
                    ],
                    "finish_reason": "tool_calls",
                }
            ]
        )
        messages, finish_reasons = _parse_messages_from_json(raw)
        assert len(messages) == 1
        assert messages[0]["content"] == "Let me check."
        assert len(messages[0]["tool_calls"]) == 1
        assert messages[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert messages[0]["tool_calls"][0]["id"] == "call_123"
        assert finish_reasons == ["tool_calls"]

    def test_span_processor_with_invalid_json_messages(self) -> None:
        """Verify on_end handles malformed JSON message attributes without crashing."""
        in_memory_span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        tracer = tracer_provider.get_tracer(__name__)

        with tracer.start_as_current_span("openai.chat") as recording_span:
            recording_span.set_attribute("gen_ai.input.messages", "not valid json{{{")
            recording_span.set_attribute("gen_ai.output.messages", "also broken")
            recording_span.set_attribute("gen_ai.request.model", "gpt-4.1")
            recording_span.set_attribute("gen_ai.usage.input_tokens", 10)
            recording_span.set_attribute("gen_ai.usage.output_tokens", 5)
            recording_span.set_attribute("gen_ai.provider.name", "openai")

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK
        attributes = dict(cast(Mapping[str, Any], span.attributes))
        assert (
            attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND]
            == OpenInferenceSpanKindValues.LLM.value
        )
        assert attributes[SpanAttributes.LLM_MODEL_NAME] == "gpt-4.1"
        assert attributes[SpanAttributes.LLM_FINISH_REASON] == "stop"
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 10
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 5
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 15
        assert (
            attributes[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OPENAI.value
        )

    def test_span_processor_with_json_message_format(self) -> None:
        """Verify on_end sets OI attributes when spans use the updated message format."""
        in_memory_span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        tracer = tracer_provider.get_tracer(__name__)

        input_msgs = json.dumps(
            [
                {"role": "user", "parts": [{"type": "text", "content": "What is 2+2?"}]},
                {
                    "role": "tool",
                    "parts": [
                        {
                            "type": "tool_call_response",
                            "id": "call_123",
                            "response": {"result": 4},
                        }
                    ],
                },
            ]
        )
        output_msgs = json.dumps(
            [
                {
                    "role": "assistant",
                    "parts": [{"type": "text", "content": "4"}],
                    "finish_reason": "stop",
                }
            ]
        )

        with tracer.start_as_current_span("openai.chat") as recording_span:
            recording_span.set_attribute("gen_ai.input.messages", input_msgs)
            recording_span.set_attribute("gen_ai.output.messages", output_msgs)
            recording_span.set_attribute("gen_ai.request.model", "gpt-4.1")
            recording_span.set_attribute("gen_ai.response.model", "gpt-4.1-2026-04-14")
            recording_span.set_attribute("gen_ai.usage.input_tokens", 10)
            recording_span.set_attribute("gen_ai.usage.output_tokens", 5)
            recording_span.set_attribute("gen_ai.provider.name", "openai")

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK

        attributes = dict(cast(Mapping[str, Any], span.attributes))

        assert (
            attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND]
            == OpenInferenceSpanKindValues.LLM.value
        )
        assert attributes[SpanAttributes.LLM_MODEL_NAME] == "gpt-4.1"
        assert attributes[SpanAttributes.LLM_FINISH_REASON] == "stop"
        assert isinstance(attributes[SpanAttributes.INPUT_VALUE], str)
        assert isinstance(attributes[SpanAttributes.OUTPUT_VALUE], str)
        assert attributes["llm.input_messages.0.message.role"] == "user"
        assert attributes["llm.input_messages.0.message.content"] == "What is 2+2?"
        assert attributes["llm.input_messages.1.message.role"] == "tool"
        assert attributes["llm.input_messages.1.message.content"] == "{'result': 4}"
        assert attributes["llm.input_messages.1.message.tool_call_id"] == "call_123"
        assert attributes["llm.output_messages.0.message.role"] == "assistant"
        assert attributes["llm.output_messages.0.message.content"] == "4"
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 10
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 5
        assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 15
        # gen_ai.system is deprecated; v0.55.0+ only emits gen_ai.provider.name,
        # so LLM_SYSTEM is not set for new-format spans.
        assert SpanAttributes.LLM_SYSTEM not in attributes
        assert (
            attributes[SpanAttributes.LLM_PROVIDER] == OpenInferenceLLMProviderValues.OPENAI.value
        )


def test_legacy_format_records_tool_call_ids() -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)

    # Attribute layout written by opentelemetry-instrumentation-openai < 0.55.0.
    with tracer.start_as_current_span("openai.chat") as recording_span:
        recording_span.set_attribute("llm.request.type", "chat")
        recording_span.set_attribute("gen_ai.prompt.0.role", "user")
        recording_span.set_attribute("gen_ai.prompt.0.content", "What is the weather in Paris?")
        recording_span.set_attribute("gen_ai.prompt.1.role", "assistant")
        recording_span.set_attribute("gen_ai.prompt.1.tool_calls.0.id", "call_123")
        recording_span.set_attribute("gen_ai.prompt.1.tool_calls.0.name", "get_weather")
        recording_span.set_attribute("gen_ai.prompt.1.tool_calls.0.arguments", '{"city": "Paris"}')
        recording_span.set_attribute("gen_ai.prompt.2.role", "tool")
        recording_span.set_attribute("gen_ai.prompt.2.content", "Sunny")
        recording_span.set_attribute("gen_ai.prompt.2.tool_call_id", "call_123")
        recording_span.set_attribute("gen_ai.completion.0.role", "assistant")
        recording_span.set_attribute("gen_ai.completion.0.content", "It is sunny in Paris.")
        recording_span.set_attribute("gen_ai.request.model", "gpt-4.1")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, Any], spans[0].attributes))
    assert attributes["llm.input_messages.1.message.tool_calls.0.tool_call.id"] == "call_123"
    assert attributes["llm.input_messages.2.message.role"] == "tool"
    assert attributes["llm.input_messages.2.message.content"] == "Sunny"
    assert attributes["llm.input_messages.2.message.tool_call_id"] == "call_123"


def test_span_processor_records_reasoning_and_cache_write_tokens() -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)

    # Usage attributes written by the OpenLLMetry OpenAI (reasoning) and
    # Anthropic (cache creation) instrumentors.
    with tracer.start_as_current_span("chat") as recording_span:
        recording_span.set_attribute("llm.request.type", "chat")
        recording_span.set_attribute("gen_ai.prompt.0.role", "user")
        recording_span.set_attribute("gen_ai.prompt.0.content", "Hello")
        recording_span.set_attribute("gen_ai.completion.0.role", "assistant")
        recording_span.set_attribute("gen_ai.completion.0.content", "Hi")
        recording_span.set_attribute("gen_ai.request.model", "gpt-4.1")
        recording_span.set_attribute("gen_ai.usage.input_tokens", 20)
        recording_span.set_attribute("gen_ai.usage.output_tokens", 30)
        recording_span.set_attribute("llm.usage.total_tokens", 50)
        recording_span.set_attribute("llm.usage.reasoning_tokens", 16)
        recording_span.set_attribute("gen_ai.usage.cache_read_input_tokens", 4)
        recording_span.set_attribute("gen_ai.usage.cache_creation_input_tokens", 8)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, Any], spans[0].attributes))
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 20
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 30
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 50
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] == 16
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 4
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE] == 8


def test_span_processor_records_token_details_from_genai_usage_keys() -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)

    # Usage keys written by OpenLLMetry v0.55.0+ (OpenAI reasoning and cache
    # read, Anthropic cache creation).
    with tracer.start_as_current_span("chat") as recording_span:
        recording_span.set_attribute(
            "gen_ai.input.messages",
            json.dumps([{"role": "user", "parts": [{"type": "text", "content": "Hello"}]}]),
        )
        recording_span.set_attribute(
            "gen_ai.output.messages",
            json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": "Hi"}],
                        "finish_reason": "stop",
                    }
                ]
            ),
        )
        recording_span.set_attribute("gen_ai.request.model", "o4-mini")
        recording_span.set_attribute("gen_ai.usage.input_tokens", 1200)
        recording_span.set_attribute("gen_ai.usage.output_tokens", 300)
        # Not input + output, so the assertion shows which key was read.
        recording_span.set_attribute("gen_ai.usage.total_tokens", 1520)
        recording_span.set_attribute("gen_ai.usage.reasoning_tokens", 256)
        recording_span.set_attribute("gen_ai.usage.cache_read.input_tokens", 1024)
        recording_span.set_attribute("gen_ai.usage.cache_creation.input_tokens", 64)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, Any], spans[0].attributes))
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 1200
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 300
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 1520
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] == 256
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 1024
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE] == 64


def test_span_processor_prefers_genai_usage_keys_over_legacy_keys() -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat") as recording_span:
        recording_span.set_attribute("llm.request.type", "chat")
        recording_span.set_attribute("gen_ai.prompt.0.role", "user")
        recording_span.set_attribute("gen_ai.prompt.0.content", "Hello")
        recording_span.set_attribute("gen_ai.usage.reasoning_tokens", 256)
        recording_span.set_attribute("llm.usage.reasoning_tokens", 1)
        recording_span.set_attribute("gen_ai.usage.cache_read.input_tokens", 1024)
        recording_span.set_attribute("gen_ai.usage.cache_read_input_tokens", 1)

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, Any], spans[0].attributes))
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] == 256
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 1024


def test_langgraph_operation_without_kind_has_ok_status() -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("invoke_agent LangGraph") as recording_span:
        recording_span.set_attribute("gen_ai.provider.name", "langgraph")
        recording_span.set_attribute("gen_ai.operation.name", "invoke_agent")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.OK


def test_llm_span_without_content_has_ok_status() -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("openai.chat") as recording_span:
        recording_span.set_attribute("llm.request.type", "chat")
        recording_span.set_attribute("gen_ai.system", "openai")
        recording_span.set_attribute("gen_ai.request.model", "gpt-4.1")

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK


def test_span_with_recorded_exception_stays_unset() -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("openai.response") as recording_span:
        recording_span.set_attribute("gen_ai.operation.name", "chat")
        recording_span.set_attribute(
            "gen_ai.input.messages",
            json.dumps([{"role": "user", "parts": [{"type": "text", "content": "Hi"}]}]),
        )
        recording_span.record_exception(Exception("Response cancelled"))

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert is_openinference_span(span)
    assert span.status.status_code == StatusCode.UNSET


@pytest.mark.parametrize("kind", ["llm", "tool", "operation"])
def test_span_processor_preserves_error_status(kind: str) -> None:
    in_memory_span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(RuntimeError, match="test failure"):
        with tracer.start_as_current_span("failing_operation") as recording_span:
            if kind == "operation":
                recording_span.set_attribute("gen_ai.operation.name", "invoke_agent")
            else:
                recording_span.set_attribute("traceloop.span.kind", kind)
            if kind == "llm":
                recording_span.set_attribute(
                    "gen_ai.input.messages",
                    json.dumps([{"role": "user", "parts": [{"type": "text", "content": "Hi"}]}]),
                )
            raise RuntimeError("test failure")

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    if kind != "operation":
        assert is_openinference_span(span)
    assert "test failure" in (span.status.description or "")


class TestToolSpanMapping:
    """Tests for the OpenLLMetry/LangChain TOOL span attributes mapping."""

    def test_tool_span_with_json_result(self) -> None:
        """A tool span whose result is a JSON string should get a clean tool.name,
        unwrapped input/output, and application/json mime type for the output."""
        in_memory_span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        tracer = tracer_provider.get_tracer(__name__)

        # Mirrors the envelope LangChain/Traceloop instrumentation produces for a tool call.
        entity_input = json.dumps(
            {
                "input_str": "Paris",
                "tags": [],
                "metadata": {},
                "inputs": {"city": "Paris"},
                "kwargs": {},
            }
        )
        entity_output = json.dumps(
            {
                "output": '{"city": "Paris", "temp_c": 21, "condition": "sunny"}',
                "kwargs": {},
            }
        )

        with tracer.start_as_current_span("get_weather.tool") as recording_span:
            recording_span.set_attribute("traceloop.span.kind", "tool")
            recording_span.set_attribute("traceloop.entity.name", "get_weather")
            recording_span.set_attribute("traceloop.entity.input", entity_input)
            recording_span.set_attribute("traceloop.entity.output", entity_output)

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK
        attributes = dict(cast(Mapping[str, Any], span.attributes))

        assert (
            attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND]
            == OpenInferenceSpanKindValues.TOOL.value
        )

        # tool.name must be populated, not dropped
        assert attributes[SpanAttributes.TOOL_NAME] == "get_weather"

        # input.value must be the resolved tool arguments, not the raw
        # Traceloop envelope (input_str/tags/metadata/inputs/kwargs)
        assert attributes[SpanAttributes.INPUT_VALUE] == json.dumps(
            {"city": "Paris"}, separators=(",", ":")
        )
        assert attributes[SpanAttributes.INPUT_MIME_TYPE] == OpenInferenceMimeTypeValues.JSON.value

        # tool.parameters should mirror the resolved arguments
        assert attributes[SpanAttributes.TOOL_PARAMETERS] == json.dumps(
            {"city": "Paris"}, separators=(",", ":")
        )

        # output.value must be the bare tool result, and should be detected as JSON
        assert (
            attributes[SpanAttributes.OUTPUT_VALUE]
            == '{"city": "Paris", "temp_c": 21, "condition": "sunny"}'
        )
        assert attributes[SpanAttributes.OUTPUT_MIME_TYPE] == OpenInferenceMimeTypeValues.JSON.value

    def test_tool_span_with_plain_text_result(self) -> None:
        """A tool result that is not a JSON should be unwrapped as text/plain."""
        in_memory_span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        tracer = tracer_provider.get_tracer(__name__)

        entity_input = json.dumps(
            {
                "input_str": "Paris",
                "tags": [],
                "metadata": {},
                "inputs": {"city": "Paris"},
                "kwargs": {},
            }
        )
        entity_output = json.dumps(
            {
                "output": "It is sunny and 21C in Paris.",
                "kwargs": {},
            }
        )

        with tracer.start_as_current_span("get_weather.tool") as recording_span:
            recording_span.set_attribute("traceloop.span.kind", "tool")
            recording_span.set_attribute("traceloop.entity.name", "get_weather")
            recording_span.set_attribute("traceloop.entity.input", entity_input)
            recording_span.set_attribute("traceloop.entity.output", entity_output)

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK
        attributes = dict(cast(Mapping[str, Any], span.attributes))

        assert attributes[SpanAttributes.OUTPUT_VALUE] == "It is sunny and 21C in Paris."
        assert attributes[SpanAttributes.OUTPUT_MIME_TYPE] == OpenInferenceMimeTypeValues.TEXT.value

    def test_tool_span_with_null_result(self) -> None:
        """A tool result of JSON null should be unwrapped rather than treated as missing."""
        in_memory_span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        tracer = tracer_provider.get_tracer(__name__)

        entity_input = json.dumps({"inputs": {"path": "/tmp/output.txt"}})
        entity_output = json.dumps({"output": None, "kwargs": {}})

        with tracer.start_as_current_span("write_file.tool") as recording_span:
            recording_span.set_attribute("traceloop.span.kind", "tool")
            recording_span.set_attribute("traceloop.entity.input", entity_input)
            recording_span.set_attribute("traceloop.entity.output", entity_output)

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK
        attributes = dict(cast(Mapping[str, Any], span.attributes))

        assert attributes[SpanAttributes.INPUT_VALUE] == json.dumps(
            {"path": "/tmp/output.txt"}, separators=(",", ":")
        )
        assert attributes[SpanAttributes.OUTPUT_VALUE] == "null"
        assert attributes[SpanAttributes.OUTPUT_MIME_TYPE] == OpenInferenceMimeTypeValues.JSON.value

    def test_tool_span_name_fallback_when_entity_name_missing(self) -> None:
        """When traceloop.entity.name is absent, tool.name should fall back to the span name."""
        in_memory_span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        tracer = tracer_provider.get_tracer(__name__)

        entity_input = json.dumps({"inputs": {"city": "Paris"}})
        entity_output = json.dumps({"output": "sunny"})

        with tracer.start_as_current_span("get_weather.tool") as recording_span:
            recording_span.set_attribute("traceloop.span.kind", "tool")
            recording_span.set_attribute("traceloop.entity.input", entity_input)
            recording_span.set_attribute("traceloop.entity.output", entity_output)

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK
        attributes = dict(cast(Mapping[str, Any], span.attributes))

        assert attributes[SpanAttributes.TOOL_NAME] == "get_weather.tool"

    def test_non_tool_span_unaffected(self) -> None:
        """Workflow/Task/Agent spans should keep the original verbatim pass-through behavior."""
        in_memory_span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))

        tracer = tracer_provider.get_tracer(__name__)

        entity_input = json.dumps({"inputs": {"question": "hi"}, "kwargs": {}})
        entity_output = json.dumps({"output": "hello", "kwargs": {}})

        with tracer.start_as_current_span("my_chain.workflow") as recording_span:
            recording_span.set_attribute("traceloop.span.kind", "workflow")
            recording_span.set_attribute("traceloop.entity.input", entity_input)
            recording_span.set_attribute("traceloop.entity.output", entity_output)

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.OK
        attributes = dict(cast(Mapping[str, Any], span.attributes))

        assert (
            attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND]
            == OpenInferenceSpanKindValues.CHAIN.value
        )
        assert SpanAttributes.TOOL_NAME not in attributes
        assert attributes[SpanAttributes.INPUT_VALUE] == entity_input
        assert attributes[SpanAttributes.OUTPUT_VALUE] == entity_output
