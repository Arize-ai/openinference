from typing import Any, Dict, Iterator, List

import pytest
from httpx import Response
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

from openinference.instrumentation import REDACTED_VALUE, TraceConfig
from openinference.instrumentation.langchain import LangChainInstrumentor

IN = "llm.input_messages"
OUT = "llm.output_messages"


def _message_attributes(
    exporter: InMemorySpanExporter, prefix: str, index: int = 0
) -> Dict[str, Any]:
    (span,) = [s for s in exporter.get_finished_spans() if s.name == "GenericFakeChatModel"] or [
        exporter.get_finished_spans()[0]
    ]
    head = f"{prefix}.{index}."
    return {
        key[len(head) :]: value
        for key, value in (span.attributes or {}).items()
        if key.startswith(head)
    }


def _invoke(message: AIMessage, history: List[BaseMessage] | None = None) -> None:
    model = GenericFakeChatModel(messages=iter([message]))
    model.invoke(history or [HumanMessage(content="Why is the sky blue?")])


THINKING = "The user asks about Rayleigh scattering."
ANSWER = "Shorter wavelengths scatter more."


@pytest.mark.parametrize(
    "message,expected",
    [
        pytest.param(
            AIMessage(
                content=[
                    {"type": "thinking", "thinking": THINKING, "signature": "sig-1"},
                    {"type": "text", "text": ANSWER},
                ]
            ),
            {
                "message.contents.0.message_content.type": "reasoning",
                "message.contents.0.message_content.text": THINKING,
                "message.contents.0.message_content.signature": "sig-1",
                "message.contents.1.message_content.type": "text",
                "message.contents.1.message_content.text": ANSWER,
            },
            id="anthropic-thinking",
        ),
        pytest.param(
            AIMessage(
                content=[
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": ANSWER},
                ]
            ),
            {
                "message.contents.0.message_content.type": "reasoning",
                "message.contents.0.message_content.data": "opaque",
                "message.contents.1.message_content.type": "text",
                "message.contents.1.message_content.text": ANSWER,
            },
            id="anthropic-redacted-thinking",
        ),
        pytest.param(
            AIMessage(
                content=[
                    {"type": "reasoning", "reasoning": THINKING, "id": "rs_1"},
                    {"type": "text", "text": ANSWER},
                ]
            ),
            {
                "message.contents.0.message_content.type": "reasoning",
                "message.contents.0.message_content.text": THINKING,
                "message.contents.0.message_content.id": "rs_1",
                "message.contents.1.message_content.type": "text",
                "message.contents.1.message_content.text": ANSWER,
            },
            id="langchain-v1-reasoning-block",
        ),
        pytest.param(
            AIMessage(
                content=[
                    {"type": "thinking", "thinking": THINKING},
                    {"type": "text", "text": ANSWER, "extras": {"signature": "sig-2"}},
                ]
            ),
            {
                "message.contents.0.message_content.type": "reasoning",
                "message.contents.0.message_content.text": THINKING,
                "message.contents.1.message_content.type": "text",
                "message.contents.1.message_content.text": ANSWER,
                "message.contents.1.message_content.signature": "sig-2",
            },
            id="gemini-thinking-with-text-signature",
        ),
        pytest.param(
            AIMessage(content=ANSWER, additional_kwargs={"reasoning_content": THINKING}),
            {
                "message.contents.0.message_content.type": "reasoning",
                "message.contents.0.message_content.text": THINKING,
                "message.contents.1.message_content.type": "text",
                "message.contents.1.message_content.text": ANSWER,
            },
            id="additional-kwargs-reasoning-content",
        ),
    ],
)
def test_output_reasoning(
    in_memory_span_exporter: InMemorySpanExporter,
    message: AIMessage,
    expected: Dict[str, Any],
) -> None:
    _invoke(message)
    attributes = _message_attributes(in_memory_span_exporter, OUT)
    assert attributes.pop("message.role") == "assistant"
    assert attributes == expected


def test_input_assistant_turn_with_reasoning(in_memory_span_exporter: InMemorySpanExporter) -> None:
    history: List[BaseMessage] = [
        HumanMessage(content="Why is the sky blue?"),
        AIMessage(content=ANSWER, additional_kwargs={"reasoning_content": THINKING}),
        HumanMessage(content="Shorter?"),
    ]
    _invoke(AIMessage(content="Yes."), history)
    assert _message_attributes(in_memory_span_exporter, IN, 1) == {
        "message.role": "assistant",
        "message.contents.0.message_content.type": "reasoning",
        "message.contents.0.message_content.text": THINKING,
        "message.contents.1.message_content.type": "text",
        "message.contents.1.message_content.text": ANSWER,
    }


def test_reasoning_with_empty_answer(in_memory_span_exporter: InMemorySpanExporter) -> None:
    _invoke(AIMessage(content="", additional_kwargs={"reasoning_content": THINKING}))
    assert _message_attributes(in_memory_span_exporter, OUT) == {
        "message.role": "assistant",
        "message.contents.0.message_content.type": "reasoning",
        "message.contents.0.message_content.text": THINKING,
    }


def test_openai_responses_reasoning_summary(
    in_memory_span_exporter: InMemorySpanExporter,
    respx_mock: MockRouter,
) -> None:
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1764564000,
        "status": "completed",
        "model": "o4-mini",
        "output": [
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [
                    {"type": "summary_text", "text": "First."},
                    {"type": "summary_text", "text": "Second."},
                ],
                "encrypted_content": "enc-1",
            },
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": ANSWER, "annotations": []}],
            },
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=Response(status_code=200, json=response)
    )
    ChatOpenAI(model="o4-mini", use_responses_api=True).invoke("Why is the sky blue?")
    attributes = _message_attributes(in_memory_span_exporter, OUT)
    assert attributes["message.contents.0.message_content.type"] == "reasoning"
    assert attributes["message.contents.0.message_content.text"] == "First.\nSecond."
    assert attributes["message.contents.0.message_content.id"] == "rs_1"
    assert attributes["message.contents.0.message_content.encrypted_content"] == "enc-1"
    assert attributes["message.contents.1.message_content.type"] == "text"
    assert attributes["message.contents.1.message_content.text"] == ANSWER


@pytest.fixture
def hide_output_text(
    tracer_provider: TracerProvider,
) -> Iterator[None]:
    LangChainInstrumentor().uninstrument()
    LangChainInstrumentor().instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_output_text=True)
    )
    yield


@pytest.mark.usefixtures("hide_output_text")
def test_reasoning_masked_by_hide_output_text(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _invoke(AIMessage(content=ANSWER, additional_kwargs={"reasoning_content": THINKING}))
    attributes = _message_attributes(in_memory_span_exporter, OUT)
    assert attributes["message.contents.0.message_content.type"] == "reasoning"
    assert attributes["message.contents.0.message_content.text"] == REDACTED_VALUE
    assert attributes["message.contents.1.message_content.text"] == REDACTED_VALUE
