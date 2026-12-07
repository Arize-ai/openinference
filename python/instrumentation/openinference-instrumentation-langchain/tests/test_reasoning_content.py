from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from openinference.semconv.trace import MessageAttributes, MessageContentAttributes, SpanAttributes
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import REDACTED_VALUE, TraceConfig
from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.instrumentation.langchain._tracer import _get_attributes_from_message_content


class _FakeReasoningChatModel(BaseChatModel):
    response_content: List[Any]

    @property
    def _llm_type(self) -> str:
        return "fake-reasoning-chat-model"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.response_content))]
        )


def test_get_attributes_from_message_content_reasoning() -> None:
    assert list(
        _get_attributes_from_message_content(
            {
                "type": "thinking",
                "thinking": "Let me think step by step.",
                "signature": "sig_abc123",
            }
        )
    ) == [
        (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "reasoning"),
        (MessageContentAttributes.MESSAGE_CONTENT_TEXT, "Let me think step by step."),
        (MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE, "sig_abc123"),
    ]

    assert list(
        _get_attributes_from_message_content(
            {
                "type": "thinking",
                "thinking": "Thinking without signature.",
            }
        )
    ) == [
        (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "reasoning"),
        (MessageContentAttributes.MESSAGE_CONTENT_TEXT, "Thinking without signature."),
    ]

    assert list(
        _get_attributes_from_message_content(
            {
                "type": "redacted_thinking",
                "data": "EmwKAhgB...",
            }
        )
    ) == [
        (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "reasoning"),
        (MessageContentAttributes.MESSAGE_CONTENT_DATA, "EmwKAhgB..."),
    ]

    assert list(
        _get_attributes_from_message_content(
            {
                "type": "reasoning",
                "reasoning": "Structured reasoning summary.",
            }
        )
    ) == [
        (MessageContentAttributes.MESSAGE_CONTENT_TYPE, "reasoning"),
        (MessageContentAttributes.MESSAGE_CONTENT_TEXT, "Structured reasoning summary."),
    ]


def test_reasoning_content_in_llm_input_and_output_messages(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    thinking_text = "Rayleigh scattering scatters shorter wavelengths."
    thinking_signature = "EuYBCkQYAiJA..."
    answer_text = "The sky is blue because of Rayleigh scattering."

    history_thinking = "Previous reasoning."
    history_signature = "sig_prev"
    history_answer = "Previous answer."

    model = _FakeReasoningChatModel(
        response_content=[
            {
                "type": "thinking",
                "thinking": thinking_text,
                "signature": thinking_signature,
            },
            {
                "type": "text",
                "text": answer_text,
            },
        ]
    )

    model.invoke(
        [
            HumanMessage(content="First question?"),
            AIMessage(
                content=[
                    {
                        "type": "thinking",
                        "thinking": history_thinking,
                        "signature": history_signature,
                    },
                    {
                        "type": "text",
                        "text": history_answer,
                    },
                ]
            ),
            HumanMessage(content="Why is the sky blue?"),
        ]
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    in_prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.{MessageAttributes.MESSAGE_CONTENTS}"
    assert (
        attributes[f"{in_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"] == "reasoning"
    )
    assert (
        attributes[f"{in_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
        == history_thinking
    )
    assert (
        attributes[f"{in_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}"]
        == history_signature
    )
    assert attributes[f"{in_prefix}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"] == "text"
    assert (
        attributes[f"{in_prefix}.1.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
        == history_answer
    )

    out_prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}"
    assert (
        attributes[f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_ROLE}"]
        == "assistant"
    )
    assert (
        attributes[f"{out_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"] == "reasoning"
    )
    assert (
        attributes[f"{out_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
        == thinking_text
    )
    assert (
        attributes[f"{out_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}"]
        == thinking_signature
    )
    assert attributes[f"{out_prefix}.1.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"] == "text"
    assert (
        attributes[f"{out_prefix}.1.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"] == answer_text
    )


def test_reasoning_content_respects_hide_text_config(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    LangChainInstrumentor().uninstrument()
    LangChainInstrumentor().instrument(
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_input_text=True, hide_output_text=True),
    )

    model = _FakeReasoningChatModel(
        response_content=[
            {
                "type": "thinking",
                "thinking": "Secret output thinking.",
                "signature": "sig_out",
            },
            {
                "type": "text",
                "text": "Secret output answer.",
            },
        ]
    )

    model.invoke(
        [
            AIMessage(
                content=[
                    {
                        "type": "thinking",
                        "thinking": "Secret input thinking.",
                        "signature": "sig_in",
                    },
                    {
                        "type": "text",
                        "text": "Secret input answer.",
                    },
                ]
            ),
            HumanMessage(content="Follow up?"),
        ]
    )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})

    in_prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}"
    assert (
        attributes[f"{in_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"] == "reasoning"
    )
    assert (
        attributes[f"{in_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
        == REDACTED_VALUE
    )
    assert (
        attributes[f"{in_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}"]
        == "sig_in"
    )
    assert (
        attributes[f"{in_prefix}.1.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
        == REDACTED_VALUE
    )

    out_prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}"
    assert (
        attributes[f"{out_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}"] == "reasoning"
    )
    assert (
        attributes[f"{out_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
        == REDACTED_VALUE
    )
    assert (
        attributes[f"{out_prefix}.0.{MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE}"]
        == "sig_out"
    )
    assert (
        attributes[f"{out_prefix}.1.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}"]
        == REDACTED_VALUE
    )
