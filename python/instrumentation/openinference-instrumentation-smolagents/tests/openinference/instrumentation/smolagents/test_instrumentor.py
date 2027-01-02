import json
from contextlib import contextmanager
from typing import Any, Iterator, Optional
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags
from opentelemetry.util._importlib_metadata import entry_points
from smolagents import (
    AzureOpenAIModel,
    LiteLLMModel,
    LiteLLMRouterModel,
    OpenAIServerModel,
    Tool,
    tool,
)
from smolagents.agents import (  # type: ignore[import-untyped]
    CodeAgent,
    ToolCallingAgent,
)
from smolagents.models import (  # type: ignore[import-untyped]
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
)

from openinference.instrumentation import OITracer
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from openinference.instrumentation.smolagents._wrappers import (
    _finalize_step_span,
    _llm_input_messages,
    _llm_output_messages,
    infer_llm_provider_from_class_name,
)
from openinference.semconv.trace import (
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)


def make_non_recording_span() -> NonRecordingSpan:
    """Helper to construct a dropped/invalid span as OTEL would produce."""
    return NonRecordingSpan(
        SpanContext(
            trace_id=0,
            span_id=0,
            is_remote=False,
            trace_flags=TraceFlags(0),
        )
    )


@contextmanager
def assert_no_attribute_error() -> Iterator[None]:
    """Helper to fail the test if an AttributeError sneaks through."""
    try:
        yield
    except AttributeError as e:
        pytest.fail(f"Unexpected AttributeError: {e}")


class TestFinalizeStepSpanWithDroppedSpan:
    """Guards against AttributeError when OTEL drops or misconfigures a span."""

    def test_with_observations_and_no_error_does_not_crash(self) -> None:
        span = make_non_recording_span()
        step_log = MagicMock()
        step_log.observations = "Test observations from Agent."
        step_log.error = None

        with assert_no_attribute_error():
            _finalize_step_span(span, step_log)

    def test_with_error_does_not_crash(self) -> None:
        span = make_non_recording_span()
        step_log = MagicMock()
        step_log.observations = None
        step_log.error = RuntimeError("Something went wrong.")

        with assert_no_attribute_error():
            _finalize_step_span(span, step_log)

    def test_with_expected_tool_error_does_not_crash(self) -> None:
        span = make_non_recording_span()

        tool_error = MagicMock()
        tool_error.__class__.__name__ = "AgentToolExecutionError"
        tool_error.dict.return_value = {"message": "Tool does not work."}

        step_log = MagicMock()
        step_log.observations = None
        step_log.error = tool_error

        with assert_no_attribute_error():
            _finalize_step_span(span, step_log)

    def test_with_no_observations_does_not_crash(self) -> None:
        span = make_non_recording_span()
        step_log = MagicMock(spec=[])

        with assert_no_attribute_error():
            _finalize_step_span(span, step_log)

    def test_early_return_means_no_side_effects(self) -> None:
        span = make_non_recording_span()
        step_log = MagicMock()
        step_log.observations = "Test observations from Agent."
        step_log.error = None

        with (
            patch.object(span, "set_attribute", wraps=span.set_attribute) as mock_set_attr,
            patch.object(span, "set_status", wraps=span.set_status) as mock_set_status,
        ):
            with assert_no_attribute_error():
                _finalize_step_span(span, step_log)

            mock_set_attr.assert_not_called()
            mock_set_status.assert_not_called()


class TestInstrumentor:
    def test_entrypoint_for_opentelemetry_instrument(self) -> None:
        (instrumentor_entrypoint,) = entry_points(
            group="opentelemetry_instrumentor", name="smolagents"
        )
        instrumentor = instrumentor_entrypoint.load()()
        assert isinstance(instrumentor, SmolagentsInstrumentor)

    # Ensure we're using the common OITracer from common openinference-instrumentation pkg
    def test_oitracer(self) -> None:
        assert isinstance(
            SmolagentsInstrumentor()._tracer,  # type: ignore[no-untyped-call,unused-ignore]
            OITracer,
        )

    def test_uninstrument_restores_generate_on_models_that_inherit_it(self) -> None:
        SmolagentsInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
        # These models inherit `generate` instead of defining their own, so once
        # uninstrumented they must resolve to their parent's original method again
        # rather than keep a wrapper that still creates LLM spans.
        assert AzureOpenAIModel.generate is OpenAIServerModel.generate
        assert LiteLLMRouterModel.generate is LiteLLMModel.generate


class TestModels:
    @pytest.mark.vcr
    def test_openai_server_model_has_expected_attributes(
        self,
        openai_api_key: str,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        model = OpenAIServerModel(
            model_id="gpt-4o",
            api_key=openai_api_key,
            api_base="https://api.openai.com/v1",
        )
        input_message_content = (
            "Who won the World Cup in 2018? Answer in one word with no punctuation."
        )
        output_message = model(
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": input_message_content}],
                }
            ]
        )
        output_message_content = output_message.content
        assert output_message_content == "France"

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "OpenAIModel.generate"
        assert span.status.is_ok
        attributes = dict(span.attributes or {})
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert "messages" in input_data
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert isinstance(json.loads(output_value), dict)
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4o"
        assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.OPENAI.value
        assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.OPENAI.value
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        assert json.loads(inv_params) == {}
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == input_message_content
        )
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == output_message_content
        )
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert not attributes

    def test_openai_server_model_stream_has_expected_attributes(
        self,
        openai_api_key: str,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        model = OpenAIServerModel(
            model_id="gpt-4o",
            api_key=openai_api_key,
            api_base="https://api.openai.com/v1",
        )
        input_message_content = "Say hello."
        content_event = MagicMock()
        content_event.usage = None
        content_event.choices = [MagicMock()]
        content_event.choices[0].delta.content = "Hello"
        content_event.choices[0].delta.tool_calls = None
        usage_event = MagicMock()
        usage_event.usage.prompt_tokens = 2
        usage_event.usage.completion_tokens = 1
        usage_event.choices = []

        with patch.object(model, "retryer", return_value=[content_event, usage_event]):
            output_stream = model.generate_stream(
                messages=[
                    ChatMessage(role=MessageRole.USER, content=input_message_content),
                ]
            )
            output_deltas = [next(output_stream)]
            assert not trace_api.get_current_span().get_span_context().is_valid
            output_deltas.extend(output_stream)

        assert [delta.content for delta in output_deltas] == ["Hello", ""]
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "OpenAIModel.generate_stream"
        assert span.status.is_ok
        attributes = dict(span.attributes or {})
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(attributes.pop(INPUT_VALUE), str)
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(attributes.pop(OUTPUT_VALUE), str)
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4o"
        assert attributes.pop(LLM_PROVIDER) == OpenInferenceLLMProviderValues.OPENAI.value
        assert attributes.pop(LLM_SYSTEM) == OpenInferenceLLMSystemValues.OPENAI.value
        assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == input_message_content
        assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 2
        assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 1
        assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 3
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == "Hello"
        )
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert not attributes

    def test_openai_server_model_closed_stream_has_partial_output_attributes(
        self,
        openai_api_key: str,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        model = OpenAIServerModel(
            model_id="gpt-4o",
            api_key=openai_api_key,
            api_base="https://api.openai.com/v1",
        )
        content_event = MagicMock()
        content_event.usage = None
        content_event.choices = [MagicMock()]
        content_event.choices[0].delta.content = "Hello"
        content_event.choices[0].delta.tool_calls = None

        with patch.object(model, "retryer", return_value=[content_event]):
            output_stream = model.generate_stream(
                messages=[ChatMessage(role=MessageRole.USER, content="Say hello.")]
            )
            assert next(output_stream).content == "Hello"
            output_stream.close()

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.is_ok
        attributes = dict(span.attributes or {})
        assert attributes[LLM_MODEL_NAME] == "gpt-4o"
        assert attributes[LLM_PROVIDER] == OpenInferenceLLMProviderValues.OPENAI.value
        assert attributes[LLM_SYSTEM] == OpenInferenceLLMSystemValues.OPENAI.value
        assert attributes[OUTPUT_MIME_TYPE] == JSON
        assert isinstance(attributes[OUTPUT_VALUE], str)
        assert (
            attributes[f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}"]
            == "Hello"
        )

    @pytest.mark.vcr
    def test_openai_server_model_with_chatmessage_image_url_has_expected_attributes(
        self,
        openai_api_key: str,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        model = OpenAIServerModel(
            model_id="gpt-4o",
            api_key=openai_api_key,
            api_base="https://api.openai.com/v1",
        )
        text_content = "What breed is this dog?"
        image_url = "https://fastly.picsum.photos/id/237/200/300.jpg?hmac=TmmQSbShHz9CdQm0NkEjx1Dyh_Y984R9LpNrpvH2D_U"

        output_message = model(
            messages=[
                ChatMessage(
                    role=MessageRole.USER,
                    content=[
                        {"type": "text", "text": text_content},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                )
            ]
        )
        assert output_message is not None
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "OpenAIModel.generate"
        assert span.status.is_ok
        attributes = dict(span.attributes or {})
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(attributes.pop(INPUT_VALUE), str)
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(attributes.pop(OUTPUT_VALUE), str)
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4o"
        assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.OPENAI.value
        assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.OPENAI.value
        assert isinstance(attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == text_content
        )
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.1.{MESSAGE_CONTENT_TYPE}")
            == "image"
        )
        assert (
            attributes.pop(
                f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.1.{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}"
            )
            == image_url
        )
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert isinstance(
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}"),
            str,
        )
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert not attributes

    @pytest.mark.vcr
    def test_openai_server_model_with_tool_has_expected_attributes(
        self,
        openai_api_key: str,
        in_memory_span_exporter: InMemorySpanExporter,
        tracer_provider: trace_api.TracerProvider,
    ) -> None:
        model = OpenAIServerModel(
            model_id="gpt-4o",
            api_key=openai_api_key,
            api_base="https://api.openai.com/v1",
        )
        input_message_content = "What is the weather in Paris?"

        class GetWeatherTool(Tool):  # type: ignore[misc]
            name = "get_weather"
            description = "Get the weather for a given city"
            inputs = {
                "location": {"type": "string", "description": "The city to get the weather for"}
            }
            output_type = "string"

            def forward(self, location: str) -> str:
                return "sunny"

        output_message = model(
            messages=[
                ChatMessage(
                    role=MessageRole.USER, content=[{"type": "text", "text": input_message_content}]
                )
            ],
            tools_to_call_from=[GetWeatherTool()],
        )
        output_message_content = output_message.content
        assert output_message_content is None
        tool_calls = output_message.tool_calls
        assert len(tool_calls) == 1
        tool_call = tool_calls[0]
        tool_function = getattr(tool_call, "function", None)
        assert tool_function is not None
        assert getattr(tool_function, "name", None) == "get_weather"
        assert getattr(tool_function, "arguments", None) == '{"location":"Paris"}'

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "OpenAIModel.generate"
        assert span.status.is_ok
        attributes = dict(span.attributes or {})
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert "messages" in input_data
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert isinstance(json.loads(output_value), dict)
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4o"
        assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.OPENAI.value
        assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.OPENAI.value
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        assert json.loads(inv_params) == {}
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == input_message_content
        )
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert isinstance(
            tool_json_schema := attributes.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}"), str
        )
        assert json.loads(tool_json_schema) == {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a given city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city to get the weather for",
                        },
                    },
                    "required": ["location"],
                },
            },
        }
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}")
            == tool_call.id
        )
        assert (
            attributes.pop(
                f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}"
            )
            == "get_weather"
        )
        assert isinstance(
            tool_call_arguments_json := attributes.pop(
                f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
            ),
            str,
        )
        assert json.loads(tool_call_arguments_json) == {"location": "Paris"}
        assert not attributes

    @pytest.mark.vcr
    def test_litellm_reasoning_model_has_expected_attributes(
        self,
        anthropic_api_key: str,
        in_memory_span_exporter: InMemorySpanExporter,
        patch_tiktoken_encoding: None,
    ) -> None:
        model_params = {"thinking": {"type": "enabled", "budget_tokens": 4000}}

        model = LiteLLMModel(
            model_id="anthropic/claude-3-7-sonnet-20250219",
            api_key=anthropic_api_key,
            **model_params,
        )

        input_message_content = (
            "Who won the World Cup in 2018? Answer in one word with no punctuation."
        )
        output_message = model(
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": input_message_content}],
                }
            ]
        )
        output_message_content = output_message.content
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "LiteLLMModel.generate"
        assert span.status.is_ok
        attributes = dict(span.attributes or {})
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert "messages" in input_data
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert isinstance(json.loads(output_value), dict)
        assert attributes.pop(LLM_MODEL_NAME) == "anthropic/claude-3-7-sonnet-20250219"
        assert attributes.pop(LLM_PROVIDER, None) == OpenInferenceLLMProviderValues.ANTHROPIC.value
        assert attributes.pop(LLM_SYSTEM, None) == OpenInferenceLLMSystemValues.ANTHROPIC.value
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        assert json.loads(inv_params) == model_params
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == input_message_content
        )
        assert (
            attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
        assert isinstance(attributes.pop(LLM_TOKEN_COUNT_TOTAL), int)
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == output_message_content
        )
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert isinstance(
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.1.{MESSAGE_CONTENT_TEXT}"),
            str,
        )
        assert (
            attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.1.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert not attributes


class TestAgents:
    @pytest.mark.vcr
    def test_tool_calling_agent_with_image_has_expected_attributes(
        self,
        openai_api_key: str,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        import pathlib

        from PIL import Image

        model = OpenAIServerModel(
            model_id="gpt-4o",
            api_key=openai_api_key,
            api_base="https://api.openai.com/v1",
        )
        image_path = pathlib.Path(__file__).parent / "fixtures" / "img.png"
        pil_image = Image.open(image_path)

        agent = ToolCallingAgent(
            tools=[],
            model=model,
            max_steps=3,
        )
        agent.run(
            "Describe what you see in this image briefly.",
            images=[pil_image],
        )

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 4
        llm_span = spans[0]
        assert llm_span.name == "OpenAIModel.generate"
        assert llm_span.status.is_ok

        llm_attrs = dict(llm_span.attributes or {})
        assert llm_attrs.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert llm_attrs.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(llm_attrs.pop(INPUT_VALUE), str)
        assert llm_attrs.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(llm_attrs.pop(OUTPUT_VALUE), str)
        assert llm_attrs.pop(LLM_MODEL_NAME) == "gpt-4o"
        assert llm_attrs.pop(LLM_PROVIDER) == OpenInferenceLLMProviderValues.OPENAI.value
        assert llm_attrs.pop(LLM_SYSTEM) == OpenInferenceLLMSystemValues.OPENAI.value
        assert isinstance(llm_attrs.pop(LLM_INVOCATION_PARAMETERS), str)
        assert llm_attrs.pop(LLM_TOKEN_COUNT_PROMPT) == 1102
        assert llm_attrs.pop(LLM_TOKEN_COUNT_COMPLETION) == 44
        assert llm_attrs.pop(LLM_TOKEN_COUNT_TOTAL) == 1146

        assert llm_attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
        assert (
            llm_attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert isinstance(
            llm_attrs.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}"),
            str,
        )
        assert llm_attrs.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
        assert (
            llm_attrs.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}")
            == "text"
        )
        assert (
            llm_attrs.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
            == "New task:\nDescribe what you see in this image briefly."
        )
        assert (
            llm_attrs.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENTS}.1.{MESSAGE_CONTENT_TYPE}")
            == "image"
        )
        image_url_value = llm_attrs.pop(
            f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENTS}.1.{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}"
        )
        assert str(image_url_value).startswith("data:image/png;base64,")

        assert llm_attrs.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert (
            llm_attrs.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_ID}")
            == "call_UemzWkeWxboyk7wCbBNRfUZp"
        )
        assert (
            llm_attrs.pop(
                f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_NAME}"
            )
            == "final_answer"
        )
        assert isinstance(
            llm_attrs.pop(
                f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
            ),
            str,
        )
        assert isinstance(llm_attrs.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}"), str)
        assert not llm_attrs

        agent_span = spans[3]
        assert agent_span.name == "ToolCallingAgent.run"
        assert agent_span.status.is_ok

        agent_attrs = dict(agent_span.attributes or {})
        assert agent_attrs.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.AGENT.value
        assert isinstance(agent_attrs.pop(INPUT_VALUE), str)
        assert isinstance(agent_attrs.pop(OUTPUT_VALUE), str)
        assert agent_attrs.pop(LLM_TOKEN_COUNT_PROMPT) == 1102
        assert agent_attrs.pop(LLM_TOKEN_COUNT_COMPLETION) == 44
        assert agent_attrs.pop(LLM_TOKEN_COUNT_TOTAL) == 1146
        assert agent_attrs.pop("smolagents.max_steps") == 3
        assert "final_answer" in str(agent_attrs.pop("smolagents.tools_names"))
        assert not agent_attrs


class TestRuns:
    @pytest.mark.parametrize("agent_type", [ToolCallingAgent, CodeAgent])
    @pytest.mark.parametrize("stream", [True, False], ids=["streaming", "non_streaming"])
    def test_run_planning_error_has_error_status(
        self,
        agent_type: type[ToolCallingAgent | CodeAgent],
        stream: bool,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        model = MagicMock()
        model.model_id = "test-model"
        agent = agent_type(
            tools=[],
            model=model,
            max_steps=1,
            planning_interval=1,
            verbosity_level=-1,
        )
        # The SDK cannot render this custom planning prompt before its first model call.
        agent.prompt_templates["planning"]["initial_plan"] = (
            "Plan how to solve: {{ task }}. Customer details: {{ customer_context }}."
        )
        expected_error = "UndefinedError: 'customer_context' is undefined"
        original_span = trace_api.get_current_span()

        with pytest.raises(Exception, match=expected_error) as exc_info:
            output = agent.run("Summarize the customer request.", stream=stream)
            if stream:
                list(output)

        assert trace_api.get_current_span() is original_span
        model.generate.assert_not_called()
        model.generate_stream.assert_not_called()

        if stream:
            # Further iteration/close must not export the run a second time.
            assert list(output) == []
            output.close()

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == f"{agent_type.__name__}.run"
        assert span.status.status_code == trace_api.StatusCode.ERROR
        assert span.parent is None
        assert span.end_time is not None
        attributes = dict(span.attributes or {})
        assert attributes[OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.AGENT.value

        assert len(span.events) == 1
        event = span.events[0]
        assert event.name == "exception"
        assert event.attributes is not None
        assert event.attributes["exception.type"] == type(exc_info.value).__name__
        assert event.attributes["exception.message"] == str(exc_info.value)

    def test_streaming_and_non_streaming_code_agent_runs(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        class FakeModel:
            def __init__(self, streaming: bool = False):
                self.streaming = streaming
                self.call_count = 0

            def __call__(
                self,
                messages: list[dict[str, Any]],
                stop_sequences: Optional[list[str]] = None,
                grammar: Optional[Any] = None,
                tools_to_call_from: Optional[list[Tool]] = None,
            ) -> Any:
                self.call_count += 1
                return ChatMessage(
                    role="assistant",
                    content="""
Thought: Let's return a simple answer.
Code:
```py
final_answer("Test result from CodeAgent")
```<end_code>
""",
                )

            def generate(
                self,
                messages: list[dict[str, Any]],
                stop_sequences: Optional[list[str]] = None,
                grammar: Optional[Any] = None,
                tools_to_call_from: Optional[list[Tool]] = None,
            ) -> Any:
                return self(messages, stop_sequences, grammar, tools_to_call_from)

        # Handle non-streaming (normal) run
        non_streaming_model = FakeModel(streaming=False)
        code_agent_non_stream = CodeAgent(
            tools=[],
            model=non_streaming_model,
            max_steps=5,
            additional_authorized_imports=["json", "os"],
        )
        result_non_stream = code_agent_non_stream.run("Test question for non-streaming")

        assert result_non_stream == "Test result from CodeAgent"

        non_stream_spans = in_memory_span_exporter.get_finished_spans()
        assert len(non_stream_spans) > 0

        agent_spans_non_stream = [
            span
            for span in non_stream_spans
            if span.attributes is not None
            and span.attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
            == OpenInferenceSpanKindValues.AGENT.value
        ]
        assert len(agent_spans_non_stream) >= 1

        # Check attributes in main span
        main_span_non_stream = agent_spans_non_stream[0]
        main_span_non_stream_attributes = dict(main_span_non_stream.attributes or {})
        assert main_span_non_stream.name == "CodeAgent.run"
        assert main_span_non_stream_attributes.get(SpanAttributes.INPUT_VALUE) is not None
        assert (
            main_span_non_stream_attributes.get(SpanAttributes.OUTPUT_VALUE)
            == "Test result from CodeAgent"
        )
        assert main_span_non_stream_attributes.get("smolagents.max_steps") == 5

        step_spans_non_stream = [
            span
            for span in non_stream_spans
            if span.attributes is not None
            and span.attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
            == OpenInferenceSpanKindValues.CHAIN.value
        ]
        assert len(step_spans_non_stream) >= 1

        # Check attributes in step span
        step_span_non_stream = step_spans_non_stream[0]
        step_span_non_stream_attributes = dict(step_span_non_stream.attributes or {})
        assert step_span_non_stream.name == "Step 1"
        assert step_span_non_stream_attributes.get(SpanAttributes.INPUT_VALUE) is not None
        assert step_span_non_stream_attributes.get(SpanAttributes.OUTPUT_VALUE) is not None

        # Check token usage metadata
        assert SpanAttributes.LLM_TOKEN_COUNT_PROMPT in main_span_non_stream_attributes
        assert SpanAttributes.LLM_TOKEN_COUNT_COMPLETION in main_span_non_stream_attributes
        assert SpanAttributes.LLM_TOKEN_COUNT_TOTAL in main_span_non_stream_attributes

        in_memory_span_exporter.clear()

        # Handle streaming (generator) run
        streaming_model = FakeModel(streaming=True)
        code_agent_stream = CodeAgent(
            tools=[],
            model=streaming_model,
            max_steps=3,
            additional_authorized_imports=["json"],
        )
        result_stream = code_agent_stream.run("Test question for streaming", stream=True)

        # Check that CodeAgent result is a generator
        assert hasattr(result_stream, "__iter__")
        assert hasattr(result_stream, "__next__")

        # Collect chunks for final output
        output_chunks = []
        for chunk in result_stream:
            output_chunks.append(str(chunk))
        final_output = "".join(output_chunks)
        assert "Test result from CodeAgent" in final_output

        stream_spans = in_memory_span_exporter.get_finished_spans()
        assert len(stream_spans) > 0

        agent_spans_stream = [
            span
            for span in stream_spans
            if span.attributes is not None
            and span.attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
            == OpenInferenceSpanKindValues.AGENT.value
        ]
        assert len(agent_spans_stream) >= 1

        # Check attributes in main span
        main_span_stream = agent_spans_stream[0]
        main_span_stream_attributes = dict(main_span_stream.attributes or {})
        assert main_span_stream.name == "CodeAgent.run"
        assert main_span_stream_attributes.get(SpanAttributes.INPUT_VALUE) is not None
        assert main_span_stream_attributes.get("smolagents.max_steps") == 3

        output_value = main_span_stream_attributes.get(SpanAttributes.OUTPUT_VALUE)
        assert output_value == "Test result from CodeAgent"

        step_spans_stream = [
            span
            for span in stream_spans
            if span.attributes is not None
            and span.attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
            == OpenInferenceSpanKindValues.CHAIN.value
        ]
        assert len(step_spans_stream) >= 1

        # Check attributes in step span
        step_span_stream = step_spans_stream[0]
        step_span_stream_attributes = dict(step_span_stream.attributes or {})
        assert step_span_stream.name == "Step 1"
        assert step_span_stream_attributes.get(SpanAttributes.INPUT_VALUE) is not None
        assert step_span_stream_attributes.get(SpanAttributes.OUTPUT_VALUE) is not None

        # Check token usage metadata
        assert SpanAttributes.LLM_TOKEN_COUNT_PROMPT in main_span_stream_attributes
        assert SpanAttributes.LLM_TOKEN_COUNT_COMPLETION in main_span_stream_attributes
        assert SpanAttributes.LLM_TOKEN_COUNT_TOTAL in main_span_stream_attributes

        # Check common attributes & status codes
        common_attributes = [
            SpanAttributes.OPENINFERENCE_SPAN_KIND,
            SpanAttributes.INPUT_VALUE,
            "smolagents.max_steps",
            "smolagents.tools_names",
        ]
        for attr in common_attributes:
            assert attr in main_span_non_stream_attributes
            assert attr in main_span_stream_attributes

        assert main_span_non_stream.status.status_code == trace_api.StatusCode.OK
        assert main_span_stream.status.status_code == trace_api.StatusCode.OK

    def test_streamed_run_fallback_on_error_before_final_answer(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        class FakeModel:
            model_id = "fake-model"

            def __init__(self) -> None:
                self.calls = 0

            def generate(
                self,
                messages: list[dict[str, Any]],
                stop_sequences: Optional[list[str]] = None,
                **kwargs: Any,
            ) -> Any:
                self.calls += 1
                if self.calls == 1:
                    return ChatMessage(
                        role="assistant",
                        content="Thought: step 1.\n<code>\nx = 1 + 1\n</code>",
                    )
                raise RuntimeError("model failure")

            __call__ = generate

        agent = CodeAgent(tools=[], model=FakeModel(), max_steps=3, verbosity_level=-1)
        stream_iter = agent.run("Compute 1 + 1", stream=True)
        events = []
        with pytest.raises(Exception, match="model failure"):
            for event in stream_iter:
                events.append(event)

        assert len(events) > 0
        spans = in_memory_span_exporter.get_finished_spans()
        (run_span,) = [s for s in spans if s.name == "CodeAgent.run"]
        attributes = dict(run_span.attributes or {})
        assert attributes.get(SpanAttributes.OUTPUT_VALUE) == "".join(str(e) for e in events)

    def test_multiagents(self) -> None:
        class FakeModelMultiagentsManagerAgent:
            def __call__(
                self,
                messages: list[dict[str, Any]],
                stop_sequences: Optional[list[str]] = None,
                grammar: Optional[Any] = None,
                tools_to_call_from: Optional[list[Tool]] = None,
            ) -> Any:
                if tools_to_call_from is not None:
                    if len(messages) < 3:
                        return ChatMessage(
                            role="assistant",
                            content="",
                            tool_calls=[
                                ChatMessageToolCall(
                                    id="call_0",
                                    type="function",
                                    function=ChatMessageToolCallFunction(
                                        name="search_agent",
                                        arguments="Who is the current US president?",
                                    ),
                                )
                            ],
                        )
                    else:
                        assert "Report on the current US president" in str(messages)
                        return ChatMessage(
                            role="assistant",
                            content="",
                            tool_calls=[
                                ChatMessageToolCall(
                                    id="call_0",
                                    type="function",
                                    function=ChatMessageToolCallFunction(
                                        name="final_answer", arguments="Final report."
                                    ),
                                )
                            ],
                        )
                else:
                    if len(messages) < 3:
                        return ChatMessage(
                            role="assistant",
                            content="""
Thought: Let's call our search agent.
Code:
```py
result = search_agent("Who is the current US president?")
```<end_code>
""",
                        )
                    else:
                        assert "Report on the current US president" in str(messages)
                        return ChatMessage(
                            role="assistant",
                            content="""
Thought: Let's return the report.
Code:
```py
final_answer("Final report.")
```<end_code>
""",
                        )

            def generate(
                self,
                messages: list[dict[str, Any]],
                stop_sequences: Optional[list[str]] = None,
                grammar: Optional[Any] = None,
                tools_to_call_from: Optional[list[Tool]] = None,
            ) -> Any:
                return self(messages, stop_sequences, grammar, tools_to_call_from)

            def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
                if not message.tool_calls:
                    message.tool_calls = [
                        ChatMessageToolCall(
                            id="call_0",
                            type="function",
                            function=ChatMessageToolCallFunction(
                                name="final_answer", arguments="Final report."
                            ),
                        )
                    ]
                return message

        manager_model = FakeModelMultiagentsManagerAgent()

        class FakeModelMultiagentsManagedAgent:
            def __call__(
                self,
                messages: list[dict[str, Any]],
                stop_sequences: Optional[list[str]] = None,
                grammar: Optional[Any] = None,
                tools_to_call_from: Optional[list[Tool]] = None,
            ) -> Any:
                return ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ChatMessageToolCall(
                            id="call_0",
                            type="function",
                            function=ChatMessageToolCallFunction(
                                name="final_answer",
                                arguments="Report on the current US president",
                            ),
                        )
                    ],
                )

            def generate(
                self,
                messages: list[dict[str, Any]],
                stop_sequences: Optional[list[str]] = None,
                grammar: Optional[Any] = None,
                tools_to_call_from: Optional[list[Tool]] = None,
            ) -> Any:
                return self(messages, stop_sequences, grammar, tools_to_call_from)

        managed_model = FakeModelMultiagentsManagedAgent()

        web_agent = ToolCallingAgent(
            tools=[],
            model=managed_model,
            max_steps=10,
            name="search_agent",
            description=(
                "Runs web searches for you. Give it your request as an argument. "
                "Make the request as detailed as needed, you can ask for thorough reports"
            ),
        )

        manager_code_agent = CodeAgent(
            tools=[],
            model=manager_model,
            managed_agents=[web_agent],
        )

        report = manager_code_agent.run("Fake question.")
        assert report == "Final report."

        manager_toolcalling_agent = ToolCallingAgent(
            tools=[],
            model=manager_model,
            managed_agents=[web_agent],
        )

        report = manager_toolcalling_agent.run("Fake question.")
        assert report == "Final report."


class TestTools:
    def test_tool_invocation_returning_string_has_expected_attributes(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        class GetWeatherTool(Tool):  # type: ignore[misc]
            name = "get_weather"
            description = "Get the weather for a given city"
            inputs = {
                "location": {"type": "string", "description": "The city to get the weather for"}
            }
            output_type = "string"

            def forward(self, location: str) -> str:
                return "sunny"

        weather_tool = GetWeatherTool()

        result = weather_tool("Paris")
        assert result == "sunny"

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        attributes = dict(span.attributes or {})

        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == TOOL
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        assert json.loads(input_value) == {
            "args": ["Paris"],
            "sanitize_inputs_outputs": False,
            "kwargs": {},
        }
        assert attributes.pop(OUTPUT_VALUE) == "sunny"
        assert attributes.pop(OUTPUT_MIME_TYPE) == TEXT
        assert attributes.pop(TOOL_NAME) == "get_weather"
        assert attributes.pop(TOOL_DESCRIPTION) == "Get the weather for a given city"
        assert isinstance(tool_parameters := attributes.pop(TOOL_PARAMETERS), str)
        assert json.loads(tool_parameters) == {
            "location": {
                "type": "string",
                "description": "The city to get the weather for",
            },
        }
        assert not attributes

    def test_tool_invocation_with_a_keyword_argument_named_method_runs_the_tool(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        class CheckPaymentTool(Tool):  # type: ignore[misc]
            name = "check_payment"
            description = "Check how an order was paid"
            inputs = {
                "order_id": {"type": "string", "description": "The order to check"},
                "method": {
                    "type": "string",
                    "description": "The payment method",
                    "nullable": True,
                },
            }
            output_type = "string"

            def forward(self, order_id: str, method: str = "card") -> str:
                return f"{order_id}:{method}"

        result = CheckPaymentTool()(order_id="o1", method="voucher")
        assert result == "o1:voucher"

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        attributes = dict(span.attributes or {})

        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == TOOL
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        assert json.loads(input_value) == {
            "args": [],
            "sanitize_inputs_outputs": False,
            "kwargs": {"order_id": "o1", "method": "voucher"},
        }
        assert attributes.pop(OUTPUT_VALUE) == "o1:voucher"
        assert attributes.pop(OUTPUT_MIME_TYPE) == TEXT
        assert attributes.pop(TOOL_NAME) == "check_payment"
        assert attributes.pop(TOOL_DESCRIPTION) == "Check how an order was paid"
        assert isinstance(tool_parameters := attributes.pop(TOOL_PARAMETERS), str)
        assert json.loads(tool_parameters) == {
            "order_id": {"type": "string", "description": "The order to check"},
            "method": {
                "type": "string",
                "description": "The payment method",
                "nullable": True,
            },
        }
        assert not attributes

    def test_tool_invocation_returning_dict_has_expected_attributes(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        class GetWeatherTool(Tool):  # type: ignore[misc]
            name = "get_weather"
            description = "Get detailed weather information for a given city"
            inputs = {
                "location": {"type": "string", "description": "The city to get the weather for"}
            }
            output_type = "object"

            def forward(self, location: str) -> dict[str, Any]:
                return {"condition": "sunny", "temperature": 25, "humidity": 60}

        weather_tool = GetWeatherTool()

        result = weather_tool("Paris")
        assert result == {"condition": "sunny", "temperature": 25, "humidity": 60}

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        attributes = dict(span.attributes or {})

        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == TOOL
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        assert json.loads(input_value) == {
            "args": ["Paris"],
            "sanitize_inputs_outputs": False,
            "kwargs": {},
        }
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert json.loads(output_value) == {"condition": "sunny", "temperature": 25, "humidity": 60}
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert attributes.pop(TOOL_NAME) == "get_weather"
        assert (
            attributes.pop(TOOL_DESCRIPTION) == "Get detailed weather information for a given city"
        )
        assert isinstance(tool_parameters := attributes.pop(TOOL_PARAMETERS), str)
        assert json.loads(tool_parameters) == {
            "location": {
                "type": "string",
                "description": "The city to get the weather for",
            },
        }
        assert not attributes

    def test_tool_invocation_returning_tuple_has_expected_attributes(
        self, in_memory_span_exporter: InMemorySpanExporter
    ) -> None:
        @tool  # type: ignore[misc]
        def get_population(location: str) -> tuple[str, str]:
            """
            Get Population of the location and location type for the given location.

            Args:
                location: the location
            """
            return f"Population In {location} is 10 million", "City"

        result = get_population("Paris")
        assert result == ("Population In Paris is 10 million", "City")

        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        attributes = dict(span.attributes or {})

        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == TOOL
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        assert json.loads(input_value) == {
            "args": ["Paris"],
            "sanitize_inputs_outputs": False,
            "kwargs": {},
        }
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert json.loads(output_value) == ["Population In Paris is 10 million", "City"]
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert attributes.pop(TOOL_NAME) == "get_population"
        assert (
            attributes.pop(TOOL_DESCRIPTION) == "Get Population of the location and location "
            "type for the given location."
        )
        assert isinstance(tool_parameters := attributes.pop(TOOL_PARAMETERS), str)
        assert json.loads(tool_parameters) == {
            "location": {
                "type": "string",
                "description": "the location",
            },
        }
        assert not attributes


class TestInferLLMProviderFromClassName:
    def test_returns_none_when_instance_is_none(self) -> None:
        result = infer_llm_provider_from_class_name(None)
        assert result is None

    @pytest.mark.parametrize(
        "class_name, model_id, expected",
        [
            ("LiteLLMModel", "anthropic/claude-3-opus", OpenInferenceLLMProviderValues.ANTHROPIC),
            ("LiteLLMModel", "openai/gpt-4", OpenInferenceLLMProviderValues.OPENAI),
            ("LiteLLMModel", "azure/gpt-4", OpenInferenceLLMProviderValues.AZURE),
            ("LiteLLMModel", "cohere/command-r", OpenInferenceLLMProviderValues.COHERE),
            ("LiteLLMRouterModel", "anthropic/claude-3", OpenInferenceLLMProviderValues.ANTHROPIC),
            ("LiteLLMRouterModel", "openai/gpt-3.5", OpenInferenceLLMProviderValues.OPENAI),
        ],
    )
    def test_litellm_models_with_valid_provider_prefix(
        self, class_name: str, model_id: str, expected: OpenInferenceLLMProviderValues
    ) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name
        mock_instance.model_id = model_id

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result == expected

    @pytest.mark.parametrize(
        "class_name, model_id",
        [
            ("LiteLLMModel", "invalid_provider/some-model"),
            ("LiteLLMModel", "gpt-4"),
            ("LiteLLMRouterModel", "unknown/model"),
        ],
    )
    def test_litellm_models_with_invalid_model_id_returns_none(
        self, class_name: str, model_id: str
    ) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name
        mock_instance.model_id = model_id

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None

    @pytest.mark.parametrize(
        "model_id",
        [None, 12345, [], {}],
    )
    def test_litellm_model_with_invalid_model_id_type(self, model_id: Any) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = "LiteLLMModel"
        mock_instance.model_id = model_id

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None

    def test_litellm_model_with_missing_model_id_attribute(self) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = "LiteLLMModel"
        del mock_instance.model_id

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None

    @pytest.mark.parametrize(
        "class_name, expected",
        [
            ("OpenAIModel", OpenInferenceLLMProviderValues.OPENAI),
            ("AzureOpenAIModel", OpenInferenceLLMProviderValues.AZURE),
            ("AmazonBedrockModel", OpenInferenceLLMProviderValues.AWS),
        ],
    )
    def test_known_server_models_return_expected_provider(
        self, class_name: str, expected: OpenInferenceLLMProviderValues
    ) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result == expected

    @pytest.mark.parametrize(
        "class_name",
        ["InferenceClientModel", "UnknownModelClass", "CustomModel"],
    )
    def test_unknown_or_special_class_names_return_none(self, class_name: str) -> None:
        mock_instance = MagicMock()
        mock_instance.__class__.__name__ = class_name

        result = infer_llm_provider_from_class_name(mock_instance)
        assert result is None


class TestLlmInputMessages:
    def test_dict_messages_with_list_content(self) -> None:
        arguments = {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi there"}]},
            ]
        }
        result = dict(_llm_input_messages(arguments))
        assert (
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"]
            == "user"
        )
        assert (
            result[
                f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
                f"{MessageAttributes.MESSAGE_CONTENTS}.0."
                f"{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
            ]
            == "Hello"
        )
        assert (
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}"]
            == "assistant"
        )
        assert (
            result[
                f"{SpanAttributes.LLM_INPUT_MESSAGES}.1."
                f"{MessageAttributes.MESSAGE_CONTENTS}.0."
                f"{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
            ]
            == "Hi there"
        )

    def test_chatmessage_objects_with_string_content(self) -> None:
        arguments = {
            "messages": [
                ChatMessage(role=MessageRole.USER, content="Hello"),
                ChatMessage(role=MessageRole.ASSISTANT, content="Hi there"),
            ]
        }
        result = dict(_llm_input_messages(arguments))
        assert (
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"]
            == "user"
        )
        assert isinstance(
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"], str
        )
        assert (
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENT}"]
            == "Hello"
        )
        assert (
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_ROLE}"]
            == "assistant"
        )
        assert (
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENT}"]
            == "Hi there"
        )

    def test_chatmessage_objects_with_list_text_content(self) -> None:
        arguments = {
            "messages": [
                ChatMessage(
                    role=MessageRole.USER,
                    content=[{"type": "text", "text": "Describe this image"}],
                ),
            ]
        }
        result = dict(_llm_input_messages(arguments))
        assert (
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"]
            == "user"
        )
        assert isinstance(
            result[f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"], str
        )
        text_key = (
            f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.0."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
        )
        assert result[text_key] == "Describe this image"
        type_key = (
            f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.0."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"
        )
        assert result[type_key] == "text"

    def test_chatmessage_with_image_url_content(self) -> None:
        image_url = "data:image/png;base64,abc123"
        arguments = {
            "messages": [
                ChatMessage(
                    role=MessageRole.USER,
                    content=[
                        {"type": "text", "text": "What is in this image?"},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                ),
            ]
        }
        result = dict(_llm_input_messages(arguments))
        text_key = (
            f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.0."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
        )
        assert result[text_key] == "What is in this image?"
        image_url_key = (
            f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.1."
            f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
        )
        assert result[image_url_key] == image_url
        image_type_key = (
            f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.1."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"
        )
        assert result[image_type_key] == "image"

    def test_chatmessage_with_base64_image_content(self) -> None:
        arguments = {
            "messages": [
                ChatMessage(
                    role=MessageRole.USER,
                    content=[{"type": "image", "image": "iVBORw0KGgo="}],
                ),
            ]
        }
        result = dict(_llm_input_messages(arguments))
        image_url_key = (
            f"{SpanAttributes.LLM_INPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.0."
            f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
        )
        assert result[image_url_key] == "data:image/png;base64,iVBORw0KGgo="


class TestLlmOutputMessages:
    def test_chatmessage_role_is_plain_string(self) -> None:
        output = ChatMessage(role=MessageRole.ASSISTANT, content="Paris")
        result = dict(_llm_output_messages(output))
        role_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"
        assert result[role_key] == "assistant"
        assert isinstance(result[role_key], str)

    def test_chatmessage_content_is_captured(self) -> None:
        output = ChatMessage(role=MessageRole.ASSISTANT, content="Hello world")
        result = dict(_llm_output_messages(output))
        text_key = (
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.0."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
        )
        assert result[text_key] == "Hello world"

    def test_chatmessage_with_list_text_content(self) -> None:
        output = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=[{"type": "text", "text": "Here is the result"}],
        )
        result = dict(_llm_output_messages(output))
        text_key = (
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.0."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
        )
        assert result[text_key] == "Here is the result"

    def test_chatmessage_with_list_image_url_content(self) -> None:
        image_url = "data:image/png;base64,abc123"
        output = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=[
                {"type": "text", "text": "Here is the image"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        )
        result = dict(_llm_output_messages(output))
        text_key = (
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.0."
            f"{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"
        )
        assert result[text_key] == "Here is the image"
        image_url_key = (
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_CONTENTS}.1."
            f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
        )
        assert result[image_url_key] == image_url

    def test_chatmessage_with_tool_calls(self) -> None:
        output = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=[
                ChatMessageToolCall(
                    id="call_123",
                    type="function",
                    function=ChatMessageToolCallFunction(
                        name="get_weather", arguments='{"location": "Paris"}'
                    ),
                )
            ],
        )
        result = dict(_llm_output_messages(output))
        role_key = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"
        assert result[role_key] == "assistant"
        assert isinstance(result[role_key], str)
        tool_name_key = (
            f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.0."
            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
        )
        assert result[tool_name_key] == "get_weather"


# message attributes
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_CONTENT_IMAGE = MessageContentAttributes.MESSAGE_CONTENT_IMAGE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_NAME = MessageAttributes.MESSAGE_NAME
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS

# image attributes
IMAGE_URL = ImageAttributes.IMAGE_URL

# mime types
JSON = OpenInferenceMimeTypeValues.JSON.value
TEXT = OpenInferenceMimeTypeValues.TEXT.value

# span kinds
CHAIN = OpenInferenceSpanKindValues.CHAIN.value
LLM = OpenInferenceSpanKindValues.LLM.value
TOOL = OpenInferenceSpanKindValues.TOOL.value

# span attributes
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROMPTS = SpanAttributes.LLM_PROMPTS
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
LLM_TOOLS = SpanAttributes.LLM_TOOLS
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
TOOL_DESCRIPTION = SpanAttributes.TOOL_DESCRIPTION
TOOL_NAME = SpanAttributes.TOOL_NAME
TOOL_PARAMETERS = SpanAttributes.TOOL_PARAMETERS

# tool attributes
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA

# tool call attributes
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
