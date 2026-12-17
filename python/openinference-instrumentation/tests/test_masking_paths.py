"""
Masking must cover every path by which a span's content can be exported: error text,
spans used as context managers, tracers wrapping a TracerProvider's tracer, feedback
attributes, and diagnostics about failed attribute callbacks.
"""

import logging
import warnings
from typing import Any, Callable, Dict, Iterator, Mapping

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    TracerProvider,
    get_annotation_attributes,
    get_evaluation_attributes,
)
from openinference.semconv.trace import SpanAttributes

SECRET = "4111-1111-1111-1111"


def _make_tracer(exporter: InMemorySpanExporter, config: TraceConfig) -> OITracer:
    tracer_provider = TracerProvider(config=config)
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    return tracer_provider.get_tracer(__name__)


def _assert_no_secret_in_events(exporter: InMemorySpanExporter) -> None:
    for span in exporter.get_finished_spans():
        for event in span.events:
            for value in (event.attributes or {}).values():
                assert SECRET not in str(value)


def test_hidden_inputs_redact_error_text_of_decorated_function(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig(hide_inputs=True))

    @tracer.tool
    def parse_card(card_number: str) -> int:
        return int(card_number)

    with pytest.raises(ValueError):
        parse_card(SECRET)

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == REDACTED_VALUE
    (event,) = span.events
    assert event.name == "exception"
    assert event.attributes is not None
    assert event.attributes["exception.type"] == "ValueError"
    assert event.attributes["exception.message"] == REDACTED_VALUE
    stacktrace = str(event.attributes["exception.stacktrace"])
    assert "parse_card" in stacktrace
    assert stacktrace.endswith(f"ValueError: {REDACTED_VALUE}\n")
    _assert_no_secret_in_events(in_memory_span_exporter)


def test_hidden_outputs_redact_status_description_and_exception_events(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig(hide_outputs=True))

    with tracer.start_as_current_span("span") as span:
        span.set_status(StatusCode.ERROR, f"model replied {SECRET}")
        span.add_event("exception", {"exception.message": SECRET, "exception.type": "E"})
        span.record_exception(ValueError(SECRET), attributes={"extra": "kept"})

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.status.description == REDACTED_VALUE
    added, recorded = span_data.events
    assert added.attributes is not None
    assert dict(added.attributes) == {"exception.message": REDACTED_VALUE, "exception.type": "E"}
    assert recorded.attributes is not None
    assert recorded.attributes["exception.message"] == REDACTED_VALUE
    assert recorded.attributes["extra"] == "kept"
    _assert_no_secret_in_events(in_memory_span_exporter)


def test_error_text_is_kept_when_nothing_is_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig())

    with pytest.raises(ValueError):
        with tracer.start_span("manual"):
            raise ValueError(SECRET)

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.status.description == f"ValueError: {SECRET}"
    (event,) = span_data.events
    assert event.attributes is not None
    assert event.attributes["exception.message"] == SECRET
    assert event.attributes["exception.escaped"] == "True"


def test_start_span_as_context_manager_masks_attributes(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig(hide_inputs=True, hide_outputs=True))

    with tracer.start_span("manual", openinference_span_kind="chain") as span:
        span.set_attribute(SpanAttributes.INPUT_VALUE, SECRET)
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, SECRET)

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.attributes is not None
    assert span_data.attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert span_data.attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    assert span_data.attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "CHAIN"


def test_start_span_as_context_manager_redacts_raised_error_when_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig(hide_inputs=True))

    with pytest.raises(ValueError):
        with tracer.start_span("manual"):
            raise ValueError(SECRET)

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.status.status_code is StatusCode.ERROR
    assert span_data.status.description == REDACTED_VALUE
    (event,) = span_data.events
    assert event.attributes is not None
    assert event.attributes["exception.escaped"] == "True"
    _assert_no_secret_in_events(in_memory_span_exporter)


@pytest.mark.parametrize("record_exception", [True, False])
@pytest.mark.parametrize("set_status_on_exception", [True, False])
def test_start_span_as_context_manager_honors_exception_options(
    in_memory_span_exporter: InMemorySpanExporter,
    record_exception: bool,
    set_status_on_exception: bool,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig())

    with pytest.raises(ValueError):
        with tracer.start_span(
            "manual",
            record_exception=record_exception,
            set_status_on_exception=set_status_on_exception,
        ):
            raise ValueError("boom")

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert len(span_data.events) == int(record_exception)
    expected = StatusCode.ERROR if set_status_on_exception else StatusCode.UNSET
    assert span_data.status.status_code is expected


def test_tracer_provider_config_masks_spans_of_a_tracer_wrapping_its_tracer(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer_provider = TracerProvider(config=TraceConfig(hide_inputs=True, hide_outputs=True))
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    # Instrumentors wrap the tracer they get from the provider in an OITracer of their own.
    tracer = OITracer(tracer_provider.get_tracer(__name__), config=TraceConfig())  # type: ignore[arg-type]

    with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attribute(SpanAttributes.INPUT_VALUE, SECRET)
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, SECRET)

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.attributes is not None
    assert span_data.attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert span_data.attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE


def test_hide_settings_are_inherited_through_every_wrapped_tracer(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer_provider = TracerProvider(config=TraceConfig(hide_outputs=True))
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    middle = OITracer(tracer_provider.get_tracer(__name__), config=TraceConfig(hide_inputs=True))  # type: ignore[arg-type]
    tracer = OITracer(middle, config=TraceConfig())  # type: ignore[arg-type]

    with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attribute(SpanAttributes.INPUT_VALUE, SECRET)
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, SECRET)

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.attributes is not None
    assert span_data.attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert span_data.attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE


def test_tracer_provider_without_config_keeps_the_wrapping_tracer_config(
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The provider's default TraceConfig() reads the environment; it must not override
    # an instrumentor that explicitly shows inputs.
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),  # type: ignore[arg-type]
        config=TraceConfig(hide_inputs=False),
    )

    with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attribute(SpanAttributes.INPUT_VALUE, SECRET)

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.attributes is not None
    assert span_data.attributes[SpanAttributes.INPUT_VALUE] == SECRET


@pytest.mark.parametrize("scope", ["span", "trace", "session"])
@pytest.mark.parametrize(
    "get_feedback_attributes",
    [
        lambda feedback, scope: get_annotation_attributes(annotations=feedback, scope=scope),
        lambda feedback, scope: get_evaluation_attributes(evaluations=feedback, scope=scope),
    ],
    ids=["annotation", "evaluation"],
)
@pytest.mark.parametrize(
    "config",
    [TraceConfig(hide_inputs=True), TraceConfig(hide_outputs=True)],
    ids=["hide_inputs", "hide_outputs"],
)
def test_hide_settings_redact_feedback_explanation_and_metadata(
    in_memory_span_exporter: InMemorySpanExporter,
    scope: str,
    get_feedback_attributes: Callable[..., Dict[str, AttributeValue]],
    config: TraceConfig,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, config)
    feedback = [
        {
            "name": "correctness",
            "label": "incorrect",
            "score": 0,
            "explanation": f"The answer quotes the card {SECRET}",
            "metadata": {"question": SECRET},
        }
    ]

    with tracer.start_as_current_span("judge", openinference_span_kind="evaluator") as span:
        span.set_attributes(get_feedback_attributes(feedback, scope))

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.attributes is not None
    feedback_attributes = {
        k: v for k, v in span_data.attributes.items() if "annotation" in k or "evaluation" in k
    }
    redacted = {k for k, v in feedback_attributes.items() if v == REDACTED_VALUE}
    assert {k.rsplit(".", 1)[1] for k in redacted} == {"explanation", "metadata"}
    assert {k.rsplit(".", 1)[1] for k in feedback_attributes} == {
        "name",
        "label",
        "score",
        "explanation",
        "metadata",
    }


def test_feedback_explanation_is_kept_when_nothing_is_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig())
    attributes = get_evaluation_attributes(
        evaluations=[{"name": "correctness", "explanation": f"quotes {SECRET}"}]
    )

    with tracer.start_as_current_span("judge") as span:
        span.set_attributes(attributes)

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    assert span_data.attributes is not None
    assert span_data.attributes["evaluations.0.evaluation.explanation"] == f"quotes {SECRET}"


@pytest.fixture
def callback_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    # The package logger does not propagate, so caplog's root handler would miss it.
    package_logger = logging.getLogger("openinference.instrumentation.logging")
    package_logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        package_logger.removeHandler(caplog.handler)


def _no_input_attributes(prompt: str) -> Mapping[str, AttributeValue]:
    return {}


def _fail_on_input(prompt: str) -> Mapping[str, AttributeValue]:
    raise ValueError(f"cannot parse prompt {prompt!r}")


def _fail_on_output(output: Any) -> Mapping[str, AttributeValue]:
    raise ValueError(f"cannot parse model output {output!r}")


@pytest.mark.parametrize(
    "config",
    [TraceConfig(hide_inputs=True), TraceConfig(hide_outputs=True)],
    ids=["hide_inputs", "hide_outputs"],
)
def test_callback_error_log_does_not_quote_hidden_content(
    in_memory_span_exporter: InMemorySpanExporter,
    callback_logs: pytest.LogCaptureFixture,
    config: TraceConfig,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, config)

    @tracer.llm(process_input=_fail_on_input, process_output=_fail_on_output)
    def generate(prompt: str) -> str:
        return f"Refund to card {SECRET}"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert generate(SECRET) == f"Refund to card {SECRET}"

    messages = [record.getMessage() for record in callback_logs.records]
    assert messages == [
        "Failed to get attributes from inputs: ValueError",
        "Failed to get attributes from outputs: ValueError",
    ]


def test_callback_error_log_quotes_the_error_when_nothing_is_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
    callback_logs: pytest.LogCaptureFixture,
) -> None:
    tracer = _make_tracer(in_memory_span_exporter, TraceConfig())

    @tracer.llm(process_input=_no_input_attributes, process_output=_fail_on_output)
    def generate(prompt: str) -> str:
        return "result"

    with warnings.catch_warnings():
        # A failing callback must not raise into the caller, even with warnings as errors.
        warnings.simplefilter("error")
        assert generate("hi") == "result"

    messages = [record.getMessage() for record in callback_logs.records]
    assert messages == ["Failed to get attributes from outputs: cannot parse model output 'result'"]
