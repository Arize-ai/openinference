import uuid
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.tracers.schemas import Run
from opentelemetry import trace as trace_api

from openinference.instrumentation.langchain._tracer import _update_span


def _make_run(error: str) -> Run:
    now = datetime.now(timezone.utc)
    return Run(
        id=uuid.uuid4(),
        name="graph",
        start_time=now,
        end_time=now,
        run_type="chain",
        error=error,
        inputs={},
        outputs={},
        extra={},
    )


@pytest.mark.parametrize(
    "error",
    [
        "Command(goto='next')",
        "ParentCommand(graph='parent')",
        "GraphInterrupt((Interrupt(value='confirm?'),))",
    ],
)
def test_ignored_control_flow_exceptions_set_span_status_ok(error: str) -> None:
    """Ignored control-flow exceptions set the span status to OK."""
    span = MagicMock()

    _update_span(span, _make_run(error))

    span.set_status.assert_called_once_with(trace_api.StatusCode.OK)


@pytest.mark.parametrize(
    "error",
    [
        "KeyError('missing key')",
        "RuntimeError('runtime error')",
        "TypeError('invalid type')",
        "ValueError('invalid value')",
    ],
)
def test_other_exceptions_set_span_status_error(error: str) -> None:
    """Other exceptions set the span status to ERROR."""
    span = MagicMock()

    _update_span(span, _make_run(error))

    (status,), _ = span.set_status.call_args
    assert status.status_code is trace_api.StatusCode.ERROR


def test_generator_exit_leaves_span_status_unset_and_records_no_exception() -> None:
    """GeneratorExit from early stream exit leaves status UNSET and skips exception events (#4557)."""
    from openinference.instrumentation.langchain._tracer import _record_exception

    span = MagicMock()
    _record_exception(span, GeneratorExit())
    _update_span(span, _make_run("GeneratorExit()"))

    span.record_exception.assert_not_called()
    span.add_event.assert_not_called()
    span.set_status.assert_not_called()


def test_early_stream_break_does_not_mark_span_error(
    in_memory_span_exporter: Any,
) -> None:
    """Breaking out of chain.stream() leaves spans non-ERROR with no exception event (#4557)."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.prompts import ChatPromptTemplate

    chain = ChatPromptTemplate.from_template("hi {x}") | FakeListChatModel(
        responses=["one two three"]
    )
    for _chunk in chain.stream({"x": 1}):
        break

    spans = in_memory_span_exporter.get_finished_spans()
    assert spans
    for span in spans:
        assert span.status.status_code is not trace_api.StatusCode.ERROR
        assert all(event.name != "exception" for event in span.events)
