from typing import Any, Iterator, Sequence

import pytest
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
    TextBlock,
    ThinkingBlock,
)
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from openinference.instrumentation.llama_index._handler import (
    _get_attributes_from_thinking_block,
)
from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
)


class _ThinkingLLM(CustomLLM):
    blocks: list[Any]

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(is_chat_model=True)

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return ChatResponse(message=ChatMessage(role="assistant", blocks=self.blocks))

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        raise NotImplementedError

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        raise NotImplementedError


def _instrument(tracer_provider: TracerProvider, config: TraceConfig = TraceConfig()) -> None:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider, config=config)


def _llm_span_attributes(exporter: InMemorySpanExporter) -> dict[str, Any]:
    spans = [
        s
        for s in exporter.get_finished_spans()
        if s.attributes and LLM_OUTPUT_MESSAGES + ".0.message.role" in s.attributes
    ]
    assert len(spans) == 1
    return dict(spans[0].attributes or {})


def test_thinking_block_recorded_as_reasoning(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _instrument(tracer_provider)
    llm = _ThinkingLLM(
        blocks=[
            ThinkingBlock(
                content="Rayleigh scattering.", additional_information={"signature": "sig"}
            ),
            TextBlock(text="Blue light scatters more."),
        ]
    )
    llm.chat([ChatMessage(role="user", content="Why is the sky blue?")])

    attributes = _llm_span_attributes(in_memory_span_exporter)
    prefix = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}"
    assert attributes[f"{prefix}.0.{MESSAGE_CONTENT_TYPE}"] == "reasoning"
    assert attributes[f"{prefix}.0.{MESSAGE_CONTENT_TEXT}"] == "Rayleigh scattering."
    assert attributes[f"{prefix}.0.{MESSAGE_CONTENT_SIGNATURE}"] == "sig"
    assert attributes[f"{prefix}.1.{MESSAGE_CONTENT_TYPE}"] == "text"
    assert attributes[f"{prefix}.1.{MESSAGE_CONTENT_TEXT}"] == "Blue light scatters more."


def test_thinking_block_in_input_messages(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _instrument(tracer_provider)
    llm = _ThinkingLLM(blocks=[TextBlock(text="ok")])
    history = ChatMessage(
        role="assistant",
        blocks=[ThinkingBlock(content="Earlier thought."), TextBlock(text="Earlier answer.")],
    )
    llm.chat([ChatMessage(role="user", content="hi"), history])

    attributes = _llm_span_attributes(in_memory_span_exporter)
    prefix = f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENTS}"
    assert attributes[f"{prefix}.0.{MESSAGE_CONTENT_TYPE}"] == "reasoning"
    assert attributes[f"{prefix}.0.{MESSAGE_CONTENT_TEXT}"] == "Earlier thought."
    assert f"{prefix}.0.{MESSAGE_CONTENT_SIGNATURE}" not in attributes
    assert attributes[f"{prefix}.1.{MESSAGE_CONTENT_TEXT}"] == "Earlier answer."


def test_reasoning_text_masked_with_hide_output_text(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _instrument(tracer_provider, TraceConfig(hide_output_text=True))
    llm = _ThinkingLLM(blocks=[ThinkingBlock(content="secret"), TextBlock(text="answer")])
    llm.chat([ChatMessage(role="user", content="hi")])

    attributes = _llm_span_attributes(in_memory_span_exporter)
    prefix = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}"
    assert attributes[f"{prefix}.0.{MESSAGE_CONTENT_TYPE}"] == "reasoning"
    assert attributes.get(f"{prefix}.0.{MESSAGE_CONTENT_TEXT}") != "secret"


@pytest.mark.parametrize(
    "additional_information,expected",
    [
        pytest.param({}, {}, id="ollama-mistral-openai-chat"),
        pytest.param(
            {"signature": "sig", "type": "thinking"},
            {MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE: "sig"},
            id="anthropic-bedrock",
        ),
        pytest.param(
            {"thought": True, "thought_signature": b"sig"},
            {MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE: "c2ln"},
            id="google-genai",
        ),
        pytest.param(
            {"id": "rs_1", "type": "reasoning", "encrypted_content": "enc", "status": None},
            {
                MessageContentAttributes.MESSAGE_CONTENT_ID: "rs_1",
                MessageContentAttributes.MESSAGE_CONTENT_ENCRYPTED_CONTENT: "enc",
            },
            id="openai-responses",
        ),
    ],
)
def test_thinking_block_provider_fields(
    additional_information: dict[str, Any], expected: dict[str, Any]
) -> None:
    block = ThinkingBlock(content="thought", additional_information=additional_information)
    assert dict(_get_attributes_from_thinking_block(block)) == {
        MESSAGE_CONTENT_TYPE: "reasoning",
        MESSAGE_CONTENT_TEXT: "thought",
        **expected,
    }


@pytest.fixture(autouse=True)
def uninstrument_after() -> Iterator[None]:
    yield
    LlamaIndexInstrumentor().uninstrument()


LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENT_SIGNATURE = MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE
