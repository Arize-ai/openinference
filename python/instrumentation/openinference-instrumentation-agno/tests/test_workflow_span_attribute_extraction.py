"""Recording workflow spans must not change what the workflow does or exposes.

Input and output extraction that raises must not fail the step, a content-less result must
not export its repr (which holds the hidden input), step inputs are recorded as compact JSON,
and the run's user_id must not replace the user.id set in context.
"""

import asyncio
import json
from typing import Any, Generator, List

import pytest
from agno.workflow.step import Step
from agno.workflow.types import StepInput, StepOutput
from agno.workflow.workflow import Workflow
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from openinference.instrumentation import TraceConfig, using_user
from openinference.instrumentation.agno import AgnoInstrumentor
from openinference.semconv.trace import SpanAttributes


@pytest.fixture()
def span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(span_exporter: InMemorySpanExporter) -> TracerProvider:
    provider = TracerProvider(resource=Resource(attributes={}))
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider


@pytest.fixture()
def instrumented(tracer_provider: TracerProvider) -> Generator[None, None, None]:
    AgnoInstrumentor().instrument(tracer_provider=tracer_provider)
    yield
    AgnoInstrumentor().uninstrument()


@pytest.fixture()
def instrumented_hiding_inputs(tracer_provider: TracerProvider) -> Generator[None, None, None]:
    AgnoInstrumentor().instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_inputs=True)
    )
    yield
    AgnoInstrumentor().uninstrument()


def _span(exporter: InMemorySpanExporter, name: str) -> ReadableSpan:
    (span,) = [s for s in exporter.get_finished_spans() if s.name == name]
    return span


def _nested_list(depth: int) -> List[Any]:
    value: List[Any] = []
    for _ in range(depth):
        value = [value]
    return value


def test_step_output_with_deeply_nested_content_is_not_lost(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    # str() of this content raises RecursionError.
    published: List[str] = []

    def guard(step_input: StepInput) -> StepOutput:
        return StepOutput(content=_nested_list(3000), stop=True)

    def publish(step_input: StepInput) -> StepOutput:
        published.append("published")
        return StepOutput(content="published")

    workflow = Workflow(
        name="GuardedWorkflow",
        steps=[Step(name="guard", executor=guard), Step(name="publish", executor=publish)],
    )

    workflow.run(input="a post")

    assert published == [], "the guard step's stop=True was lost, so the next step ran"


def test_unserializable_pydantic_input_does_not_skip_the_first_step(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    class Post(BaseModel):
        text: str

    ran: List[str] = []

    def guard(step_input: StepInput) -> StepOutput:
        ran.append("guard")
        return StepOutput(content="rejected", stop=True)

    def publish(step_input: StepInput) -> StepOutput:
        ran.append("publish")
        return StepOutput(content="published")

    workflow = Workflow(
        name="SchemaWorkflow",
        input_schema=Post,
        steps=[Step(name="guard", executor=guard), Step(name="publish", executor=publish)],
    )

    # A lone surrogate: model_dump_json() raises on it.
    workflow.run(input={"text": "\ud800"})

    assert ran == ["guard"]


def test_contentless_workflow_result_does_not_leak_hidden_input_into_output(
    span_exporter: InMemorySpanExporter,
    instrumented_hiding_inputs: None,
) -> None:
    def last(step_input: StepInput) -> StepOutput:
        return StepOutput(content=None)

    workflow = Workflow(name="NoContentWorkflow", steps=[Step(name="last", executor=last)])

    workflow.run(input="card 4111-1111-1111-1111")

    span = _span(span_exporter, "NoContentWorkflow.run")
    attributes = dict(span.attributes or {})
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == "__REDACTED__"
    assert SpanAttributes.OUTPUT_VALUE not in attributes
    assert SpanAttributes.OUTPUT_MIME_TYPE not in attributes
    assert not any("4111" in str(value) for value in attributes.values())


def test_nested_dict_input_is_recorded_as_compact_json(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    payload: Any = {"leaf": 0}
    for _ in range(200):
        payload = {"child": payload}

    def echo(step_input: StepInput) -> StepOutput:
        return StepOutput(content="ok")

    workflow = Workflow(name="NestedWorkflow", steps=[Step(name="echo", executor=echo)])

    workflow.run(input=payload)

    value = dict(_span(span_exporter, "echo.execute").attributes or {})[SpanAttributes.INPUT_VALUE]
    assert isinstance(value, str)
    assert len(value) <= 2 * len(json.dumps(payload)), "input.value grows with nesting depth"


def test_pydantic_step_input_is_recorded_as_compact_json(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    class Author(BaseModel):
        name: str

    class Post(BaseModel):
        text: str
        author: Author

    def echo(step_input: StepInput) -> StepOutput:
        return StepOutput(content="ok")

    workflow = Workflow(
        name="PydanticWorkflow",
        input_schema=Post,
        steps=[Step(name="echo", executor=echo)],
    )

    workflow.run(input={"text": "hi", "author": {"name": "ann"}})

    value = dict(_span(span_exporter, "echo.execute").attributes or {})[SpanAttributes.INPUT_VALUE]
    assert value == '{"text":"hi","author":{"name":"ann"}}'


async def test_background_workflow_span_keeps_user_id_from_context(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    async def step(step_input: StepInput) -> StepOutput:
        return StepOutput(content="ok")

    workflow = Workflow(name="BackgroundUserWorkflow", steps=[Step(name="step", executor=step)])

    with using_user("mallory"):
        placeholder = await workflow.arun(input="hello", user_id="alice", background=True)
    (task,) = [
        t
        for t in asyncio.all_tasks()
        if t.get_name() == f"workflow-background-{placeholder.run_id}"
    ]
    await asyncio.wait_for(task, timeout=5)

    span = _span(span_exporter, "BackgroundUserWorkflow._aexecute")
    assert dict(span.attributes or {})[SpanAttributes.USER_ID] == "mallory"
