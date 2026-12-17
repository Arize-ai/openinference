"""Reproducers for the findings in https://github.com/Arize-ai/openinference/issues/4747.

Every test drives real beeai-framework classes through the instrumentor. Model calls
are answered in-process by small `ChatModel` / `EmbeddingModel` subclasses that
implement the provider hooks (`_create`, `_create_stream`) with canned output, so no
network or cassette is needed.
"""

import datetime
from typing import Any, AsyncGenerator, Callable, Optional

import pytest
from beeai_framework.agents.lite import LiteAgent
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.types import RequirementAgentRunStateStep
from beeai_framework.backend import (
    AssistantMessage,
    ChatModel,
    ChatModelOutput,
    ChatModelParameters,
    EmbeddingModel,
    MessageToolCallContent,
    UserMessage,
)
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.types import ChatModelInput, EmbeddingModelInput, EmbeddingModelOutput
from beeai_framework.context import RunContext
from beeai_framework.tools import ToolInputValidationError, tool
from beeai_framework.workflows import Workflow
from beeai_framework.workflows.agent import AgentWorkflow
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, using_trace_config
from openinference.instrumentation.beeai import BeeAIInstrumentor
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes

SECRET = "IBAN-DE89370400440532013000"


class FakeChatModel(ChatModel):
    """Chat model that replays scripted responses; one list of chunks per call."""

    def __init__(self, responses: list[list[ChatModelOutput]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._responses = list(responses)

    @property
    def model_id(self) -> str:
        return "fake-model"

    @property
    def provider_id(self) -> ProviderName:
        return "openai"

    def _next(self) -> list[ChatModelOutput]:
        return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        return ChatModelOutput.from_chunks(self._next())

    async def _create_stream(
        self, input: ChatModelInput, run: RunContext
    ) -> AsyncGenerator[ChatModelOutput, None]:
        for chunk in self._next():
            yield chunk


class FakeEmbeddingModel(EmbeddingModel):
    @property
    def model_id(self) -> str:
        return "fake-embedding"

    @property
    def provider_id(self) -> ProviderName:
        return "openai"

    async def _create(self, input: EmbeddingModelInput, run: RunContext) -> EmbeddingModelOutput:
        return EmbeddingModelOutput(
            values=input.values,
            embeddings=[[0.25, 0.5, 0.75] for _ in input.values],
        )


def text_chunk(text: str) -> ChatModelOutput:
    return ChatModelOutput(output=[AssistantMessage(text)])


@pytest.fixture
def instrument_with(
    tracer_provider: trace_api.TracerProvider,
) -> Callable[..., BeeAIInstrumentor]:
    """Re-instrument with a TraceConfig; the autouse fixture in conftest uninstruments."""

    def _instrument(**config: Any) -> BeeAIInstrumentor:
        # BeeAIInstrumentor() is a singleton whose __init__ resets `_cleanup`, so reuse the
        # instance conftest created instead of constructing another one.
        instrumentor = BeeAIInstrumentor._instance
        assert isinstance(instrumentor, BeeAIInstrumentor)
        instrumentor.uninstrument()
        instrumentor.instrument(tracer_provider=tracer_provider, config=TraceConfig(**config))
        return instrumentor

    return _instrument


def attribute_leaks(spans: tuple[ReadableSpan, ...], secret: str) -> list[str]:
    """Return `<span name> <attribute key>` for every attribute value containing `secret`."""
    return [
        f"{span.name} {key}"
        for span in spans
        for key, value in (span.attributes or {}).items()
        if secret in str(value)
    ]


def event_leaks(spans: tuple[ReadableSpan, ...], secret: str) -> list[str]:
    return [
        f"{span.name} {event.name} {key}"
        for span in spans
        for event in span.events
        for key, value in (event.attributes or {}).items()
        if secret in str(value)
    ]


# ANT-2026-8S2QCOTS: hide_inputs leaks the prompt through the output.value fallback


@pytest.mark.asyncio
async def test_hide_inputs_generic_agent_output_value_does_not_contain_prompt(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    instrument_with(hide_inputs=True)
    agent = LiteAgent(llm=FakeChatModel([[text_chunk("Done.")]]))

    await agent.run(f"My IBAN is {SECRET}, please remember it.")

    spans = in_memory_span_exporter.get_finished_spans()
    agent_spans = [s for s in spans if s.name == "LiteAgent"]
    assert len(agent_spans) == 1, "agent span was not exported"
    attributes = dict(agent_spans[0].attributes or {})
    assert attributes.get(SpanAttributes.INPUT_VALUE) == REDACTED_VALUE
    assert attributes.get(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert SpanAttributes.OUTPUT_MIME_TYPE not in attributes
    assert attribute_leaks(spans, SECRET) == []


@pytest.mark.asyncio
async def test_using_trace_config_hide_inputs_redacts_generic_agent_output_value(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    agent = LiteAgent(llm=FakeChatModel([[text_chunk("Done.")]]))

    with using_trace_config(hide_inputs=True):
        await agent.run(f"My IBAN is {SECRET}, please remember it.")

    spans = in_memory_span_exporter.get_finished_spans()
    agent_spans = [s for s in spans if s.name == "LiteAgent"]
    assert len(agent_spans) == 1, "agent span was not exported"
    assert (agent_spans[0].attributes or {}).get(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert attribute_leaks(spans, SECRET) == []


@pytest.mark.asyncio
async def test_hide_inputs_workflow_attributes_do_not_contain_prompt(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    class State(BaseModel):
        prompt: str
        answer: Optional[str] = None

    def respond(state: State) -> str:
        state.answer = "Done."
        return Workflow.END

    workflow = Workflow(State, name="PlainWorkflow")
    workflow.add_step("respond", respond)
    instrument_with(hide_inputs=True)

    await workflow.run(State(prompt=f"My IBAN is {SECRET}"))

    spans = in_memory_span_exporter.get_finished_spans()
    workflow_spans = [s for s in spans if s.name == "PlainWorkflow"]
    assert len(workflow_spans) == 1, "workflow span was not exported"
    attributes = dict(workflow_spans[0].attributes or {})
    assert attributes.get(SpanAttributes.OUTPUT_VALUE) == REDACTED_VALUE
    assert attributes.get(f"{SpanAttributes.METADATA}.state.prompt") == REDACTED_VALUE
    assert attributes.get(f"{SpanAttributes.METADATA}.steps.0.name") == "respond"
    assert attribute_leaks(spans, SECRET) == []


@pytest.mark.asyncio
async def test_hide_outputs_workflow_attributes_do_not_contain_answer(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    class State(BaseModel):
        prompt: str
        answer: Optional[str] = None

    def respond(state: State) -> str:
        state.answer = f"Your IBAN is {SECRET}"
        return Workflow.END

    workflow = Workflow(State, name="PlainWorkflow")
    workflow.add_step("respond", respond)
    instrument_with(hide_outputs=True)

    await workflow.run(State(prompt="What is my IBAN?"))

    spans = in_memory_span_exporter.get_finished_spans()
    assert [s.name for s in spans if s.name == "PlainWorkflow"], "workflow span was not exported"
    assert attribute_leaks(spans, SECRET) == []


@pytest.mark.asyncio
async def test_hide_inputs_agent_workflow_attributes_do_not_contain_prompt(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    final_answer = [
        text_chunk(""),
    ]
    final_answer[0].output[0].content.append(
        MessageToolCallContent(id="call_1", tool_name="final_answer", args='{"response": "Done."}')
    )
    llm = FakeChatModel([final_answer])
    workflow = AgentWorkflow(name="AgentWorkflowUnderTest")
    workflow.add_agent(name="Assistant", llm=llm, tools=[])
    instrument_with(hide_inputs=True)

    await workflow.run([UserMessage(f"My IBAN is {SECRET}, please remember it.")])

    spans = in_memory_span_exporter.get_finished_spans()
    assert [s.name for s in spans if s.name == "AgentWorkflowUnderTest"]
    assert attribute_leaks(spans, SECRET) == []


@pytest.mark.asyncio
async def test_hide_inputs_embedding_output_value_does_not_contain_input_text(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    instrument_with(hide_inputs=True, hide_embeddings_text=True)

    await FakeEmbeddingModel().create([f"My IBAN is {SECRET}"])

    spans = in_memory_span_exporter.get_finished_spans()
    assert [s.name for s in spans if s.name == "CreateEmbeddings"]
    assert attribute_leaks(spans, SECRET) == []


# ANT-2026-OGOWW1HJ: event child spans put the event payload (model output) in input.value


@pytest.mark.asyncio
async def test_hide_outputs_streamed_chat_chunks_are_not_exported(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    instrument_with(hide_outputs=True)
    llm = FakeChatModel(
        [[text_chunk("The "), text_chunk(f"answer is {SECRET}"), text_chunk(".")]],
        parameters=ChatModelParameters(stream=True),
    )

    await llm.run([UserMessage("What is my IBAN?")])

    spans = in_memory_span_exporter.get_finished_spans()
    assert [s.name for s in spans if s.name == "FakeChatModel"]
    assert attribute_leaks(spans, SECRET) == []


@pytest.mark.asyncio
async def test_hide_outputs_embedding_vectors_are_not_exported(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    instrument_with(hide_outputs=True, hide_embeddings_vectors=True)

    await FakeEmbeddingModel().create(["hello"])

    spans = in_memory_span_exporter.get_finished_spans()
    assert [s.name for s in spans if s.name == "CreateEmbeddings"]
    assert attribute_leaks(spans, "0.25") == []


# ANT-2026-VZ8HGIN3: RequirementAgent final_answer events become child spans carrying the run state


@pytest.mark.asyncio
async def test_requirement_agent_final_answer_chunks_do_not_create_state_dump_spans(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    instrument_with()
    words = ["alpha ", "beta ", "gamma ", "delta ", "epsilon "]
    call_id = "call_final"
    chunks = [
        ChatModelOutput(
            output=[
                AssistantMessage(
                    MessageToolCallContent(
                        id=call_id, tool_name="final_answer", args='{"response": "'
                    )
                )
            ]
        ),
        *[
            ChatModelOutput(
                output=[
                    AssistantMessage(
                        MessageToolCallContent(id=call_id, tool_name="final_answer", args=word)
                    )
                ]
            )
            for word in words
        ],
        ChatModelOutput(
            output=[
                AssistantMessage(
                    MessageToolCallContent(id=call_id, tool_name="final_answer", args='"}')
                )
            ]
        ),
    ]
    llm = FakeChatModel([chunks], parameters=ChatModelParameters(stream=True))
    agent = RequirementAgent(llm=llm, tools=[])

    await agent.run(f"Please remember {SECRET}")

    spans = in_memory_span_exporter.get_finished_spans()
    # Only the FinalAnswerTool's own TOOL span; no event span per streamed chunk.
    final_answer_attributes = [dict(s.attributes or {}) for s in spans if s.name == "final_answer"]
    assert [a.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) for a in final_answer_attributes] == [
        OpenInferenceSpanKindValues.TOOL.value
    ], (
        "final_answer spans' input.value sizes: "
        f"{[len(str(a.get(SpanAttributes.INPUT_VALUE))) for a in final_answer_attributes]}"
    )


# ANT-2026-ICPC6Q69: a root run whose finish handling raises is never exported or evicted


@pytest.mark.asyncio
async def test_root_run_is_exported_and_evicted_when_output_fails_to_serialize(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    class State(BaseModel):
        # e.g. a YAML message with unquoted dates parsed into an untyped dict
        data: dict[Any, Any] = {}

    def respond(state: State) -> str:
        state.data = {datetime.date(2026, 1, 1): "booking"}
        return Workflow.END

    workflow = Workflow(State, name="UnserializableWorkflow")
    workflow.add_step("respond", respond)
    instrumentor = instrument_with()

    await workflow.run(State())

    assert [s.name for s in in_memory_span_exporter.get_finished_spans()].count(
        "UnserializableWorkflow"
    ) == 1
    assert instrumentor._processes == {}
    assert instrumentor._processes_deps == {}


# ANT-2026-N06L0NO7: a failed run exports error.explain() as output.value, which quotes the input


@pytest.mark.asyncio
async def test_hide_inputs_failed_tool_run_error_text_does_not_contain_input(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    @tool
    def lookup_account(account_number: int) -> str:
        """Look up an account.

        Args:
            account_number: The account number.
        """
        return "ok"

    instrument_with(hide_inputs=True)

    with pytest.raises(ToolInputValidationError):
        await lookup_account.run({"account_number": f"my iban is {SECRET}"})

    spans = in_memory_span_exporter.get_finished_spans()
    assert [s.name for s in spans if s.status.status_code == StatusCode.ERROR]
    assert attribute_leaks(spans, SECRET) == []


@pytest.mark.asyncio
async def test_hide_inputs_failed_tool_run_exception_event_does_not_contain_input(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    @tool
    def lookup_account(account_number: int) -> str:
        """Look up an account.

        Args:
            account_number: The account number.
        """
        return "ok"

    instrument_with(hide_inputs=True)

    with pytest.raises(ToolInputValidationError):
        await lookup_account.run({"account_number": f"my iban is {SECRET}"})

    spans = in_memory_span_exporter.get_finished_spans()
    assert [s.name for s in spans if s.status.status_code == StatusCode.ERROR]
    assert event_leaks(spans, SECRET) == []


# ANT-2026-88O2TX27: _sync_steps compares every new step against all newly added steps


@pytest.mark.asyncio
async def test_requirement_agent_step_sync_is_not_quadratic_in_parallel_tool_calls(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @tool
    def echo(text: str) -> str:
        """Echo the text.

        Args:
            text: The text to echo.
        """
        return text

    calls_count = 40
    parallel_calls = AssistantMessage(
        [
            MessageToolCallContent(id=f"call_{i}", tool_name="echo", args=f'{{"text": "hi {i}"}}')
            for i in range(calls_count)
        ]
    )
    final_answer = AssistantMessage(
        MessageToolCallContent(id="call_final", tool_name="final_answer", args='{"response": "ok"}')
    )
    llm = FakeChatModel(
        [[ChatModelOutput(output=[parallel_calls])], [ChatModelOutput(output=[final_answer])]],
        allow_parallel_tool_calls=True,
    )
    agent = RequirementAgent(llm=llm, tools=[echo])
    instrument_with()

    eq_calls = 0
    original_eq = RequirementAgentRunStateStep.__eq__

    def counting_eq(self: Any, other: Any) -> bool:
        nonlocal eq_calls
        eq_calls += 1
        return bool(original_eq(self, other))

    monkeypatch.setattr(RequirementAgentRunStateStep, "__eq__", counting_eq)

    await agent.run("Echo hi many times")

    assert [s.name for s in in_memory_span_exporter.get_finished_spans()].count("RequirementAgent")
    # Steps are only ever appended, so a linear pass needs a handful of comparisons per step.
    assert eq_calls < 5 * calls_count, f"{eq_calls} step comparisons for {calls_count} new steps"


@pytest.mark.asyncio
async def test_hide_inputs_requirement_agent_step_metadata_does_not_contain_tool_input(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with: Callable[..., BeeAIInstrumentor],
) -> None:
    @tool
    def echo(text: str) -> str:
        """Echo the text.

        Args:
            text: The text to echo.
        """
        return "echoed"

    tool_call = AssistantMessage(
        MessageToolCallContent(id="call_1", tool_name="echo", args=f'{{"text": "{SECRET}"}}')
    )
    final_answer = AssistantMessage(
        MessageToolCallContent(id="call_final", tool_name="final_answer", args='{"response": "ok"}')
    )
    llm = FakeChatModel(
        [[ChatModelOutput(output=[tool_call])], [ChatModelOutput(output=[final_answer])]]
    )
    agent = RequirementAgent(llm=llm, tools=[echo])
    instrument_with(hide_inputs=True)

    await agent.run("Echo my IBAN")

    agent_spans = [
        s for s in in_memory_span_exporter.get_finished_spans() if s.name == "RequirementAgent"
    ]
    assert len(agent_spans) == 1, "agent span was not exported"
    step_attributes = {
        key: value
        for key, value in (agent_spans[0].attributes or {}).items()
        if key.startswith(f"{SpanAttributes.METADATA}.steps.")
    }
    assert step_attributes, "no step metadata was exported"
    assert [key for key, value in step_attributes.items() if SECRET in str(value)] == []
