"""Workflows, steps and parallels created without a name run and get default span names.

agno sets an unnamed component's name to None, which must not raise in the wrapper before
the component runs.
"""

import functools
from typing import Generator, List

import pytest
from agno.workflow.parallel import Parallel
from agno.workflow.step import Step
from agno.workflow.types import StepInput, StepOutput
from agno.workflow.workflow import Workflow
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.agno import AgnoInstrumentor


@pytest.fixture()
def span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def instrumented(span_exporter: InMemorySpanExporter) -> Generator[None, None, None]:
    provider = TracerProvider(resource=Resource(attributes={}))
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    AgnoInstrumentor().instrument(tracer_provider=provider)
    yield
    AgnoInstrumentor().uninstrument()


def _say(word: str, step_input: StepInput) -> StepOutput:
    return StepOutput(content=word)


def test_unnamed_components_run_with_default_span_names(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    # A functools.partial executor has no __name__, so agno leaves each step's name None.
    first = Step(executor=functools.partial(_say, "a"))
    second = Step(executor=functools.partial(_say, "b"))
    last = Step(executor=functools.partial(_say, "done"))
    workflow = Workflow(steps=[Parallel(first, second), last])  # type: ignore[arg-type]

    result = workflow.run(input="go")

    assert result.content == "done"
    names: List[str] = sorted(s.name for s in span_exporter.get_finished_spans())
    assert names == [
        "Parallel.execute",
        "Step.execute",
        "Step.execute",
        "Step.execute",
        "Workflow.run",
    ]


async def test_unnamed_components_run_async_with_default_span_names(
    span_exporter: InMemorySpanExporter,
    instrumented: None,
) -> None:
    first = Step(executor=functools.partial(_say, "a"))
    second = Step(executor=functools.partial(_say, "b"))
    last = Step(executor=functools.partial(_say, "done"))
    workflow = Workflow(steps=[Parallel(first, second), last])  # type: ignore[arg-type]

    result = await workflow.arun(input="go")

    assert result.content == "done"
    names: List[str] = sorted(s.name for s in span_exporter.get_finished_spans())
    assert names == [
        "Parallel.aexecute",
        "Step.aexecute",
        "Step.aexecute",
        "Step.aexecute",
        "Workflow.arun",
    ]
