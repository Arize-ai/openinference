from importlib.metadata import version
from typing import Any, Dict, Generator, Iterator, List, Sequence, Tuple, cast
from unittest.mock import patch

import guardrails
import pytest
from guardrails import AsyncGuard, Guard
from guardrails.validator_base import (  # type: ignore[import-untyped]
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._importlib_metadata import entry_points
from pydash.strings import words as _words

from openinference.instrumentation import REDACTED_VALUE, OITracer, TraceConfig
from openinference.instrumentation.guardrails import GuardrailsInstrumentor
from openinference.semconv.trace import SpanAttributes

GUARDRAILS_VERSION = cast(
    Tuple[int, int, int],
    tuple(map(int, version("guardrails-ai").split(".")[:3])),
)

if GUARDRAILS_VERSION < (0, 5, 0):
    from guardrails.utils.llm_response import LLMResponse  # type: ignore
else:
    from guardrails.classes.llm.llm_response import LLMResponse  # type: ignore


@register_validator(name="two-words", data_type="string")
class TwoWords(Validator):  # type: ignore[misc]
    def _get_fix_value(self, value: str) -> str:
        words = value.split()
        if len(words) == 1:
            words = _words(value)
        if len(words) == 1:
            value = f"{value} {value}"
            words = value.split()
        return " ".join(words[:2])

    def validate(self, value: Any, *args: Any, **kwargs: Any) -> ValidationResult:
        if len(value.split()) != 2:
            return FailResult(
                error_message="must be exactly two words",
                fix_value=self._get_fix_value(str(value)),
            )
        return PassResult()


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(in_memory_span_exporter: InMemorySpanExporter) -> TracerProvider:
    resource = Resource(attributes={})
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    return tracer_provider


@pytest.fixture()
def setup_guardrails_instrumentation(
    tracer_provider: TracerProvider,
) -> Generator[None, None, None]:
    GuardrailsInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]
    yield
    GuardrailsInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]


class TestInstrumentor:
    def test_entrypoint_for_opentelemetry_instrument(self) -> None:
        (instrumentor_entrypoint,) = entry_points(  # type: ignore[no-untyped-call,unused-ignore]
            group="opentelemetry_instrumentor", name="guardrails"
        )
        instrumentor = instrumentor_entrypoint.load()()
        assert isinstance(instrumentor, GuardrailsInstrumentor)

    # Ensure we're using the common OITracer from common openinference-instrumentation pkg
    def test_oitracer(self, setup_guardrails_instrumentation: Any) -> None:
        assert isinstance(GuardrailsInstrumentor()._tracer, OITracer)  # type: ignore[no-untyped-call,unused-ignore]


@patch(
    "guardrails.llm_providers.ArbitraryCallable._invoke_llm",
    return_value=LLMResponse(output="More Than Two"),
)
def test_guardrails_instrumentation(
    mock_invoke_llm: Any,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_guardrails_instrumentation: Any,
) -> None:
    # we expect the guard to raise an exception here because the mock LLMResponse has more
    # than two words
    guard = Guard().use(TwoWords, on_fail="exception")
    with pytest.raises(Exception):
        guard(
            llm_api=lambda prompt: "yoo whatever",
            prompt="oh look im a bad person",
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) >= 3  # Expecting at least 3 spans from the guardrails module

    expected_span_names = {
        "ArbitraryCallable.__call__",
        "AsyncValidatorService.after_run_validator",
        "Runner.step",
    }
    found_span_names = set(span.name for span in spans)
    assert expected_span_names.issubset(found_span_names), "Missing expected spans"

    for span in spans:
        attributes = dict(span.attributes or dict())
        if span.name == "ArbitraryCallable.__call__":
            assert attributes.get("openinference.span.kind") == "LLM"
            assert span.status.is_ok

        elif span.name == "AsyncValidatorService.after_run_validator":
            assert attributes.get("validator_name") == "two-words"
            assert attributes.get("validator_on_fail") == "EXCEPTION"
            # 3 letter response
            assert attributes["output.value"] == "fail"
            # this may be counter intuitive but the exception from the validator actually
            # occurs in the span for guard_parse, not post_validation
            assert span.status.is_ok, "post_validation span status should be OK"

        elif span.name == "Runner.step":
            assert attributes["openinference.span.kind"] == "GUARDRAIL"
            assert "input.value" in attributes
            assert not span.status.is_ok, "guard_parse span status should not be OK"


def test_guardrails_uninstrumentation(tracer_provider: TracerProvider) -> None:
    # Store references to the original functions
    original_prompt_callable_base_call = guardrails.llm_providers.PromptCallableBase.__call__
    original_runner_step = guardrails.run.Runner.step
    original_validator_service_base_after_run_validator = (
        guardrails.validator_service.ValidatorServiceBase.after_run_validator
    )
    original_guard_from_constructors = {
        name: guardrails.guard.Guard.__dict__[f"from_{name}"]
        for name in ("pydantic", "string", "rail_string", "rail")
    }
    original_trace_validator_result = guardrails.utils.telemetry_utils.trace_validator_result

    # Instrument the Guardrails to wrap methods
    GuardrailsInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]

    # Ensure methods are wrapped
    assert hasattr(guardrails.llm_providers.PromptCallableBase.__call__, "__wrapped__"), (
        "Expected PromptCallableBase.__call__ to be wrapped"
    )
    assert hasattr(guardrails.run.Runner.step, "__wrapped__"), "Expected Runner.step to be wrapped"
    assert hasattr(
        guardrails.validator_service.ValidatorServiceBase.after_run_validator, "__wrapped__"
    ), "Expected ValidatorServiceBase.after_run_validator to be wrapped"
    assert hasattr(guardrails.utils.telemetry_utils.trace_validator_result, "__wrapped__"), (
        "Expected trace_validator_result to be wrapped"
    )

    # Uninstrument the Guardrails to unwrap methods
    GuardrailsInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]

    # Ensure methods are unwrapped and point to the original functions
    assert (
        guardrails.llm_providers.PromptCallableBase.__call__ is original_prompt_callable_base_call
    ), "Expected PromptCallableBase.__call__ to be unwrapped"
    assert guardrails.run.Runner.step is original_runner_step, (
        "Expected Runner.step to be unwrapped"
    )
    assert (
        guardrails.validator_service.ValidatorServiceBase.after_run_validator
        is original_validator_service_base_after_run_validator
    ), "Expected ValidatorServiceBase.after_run_validator to be unwrapped"
    assert (
        guardrails.guard.Guard.__dict__["from_pydantic"]
        is original_guard_from_constructors["pydantic"]
    ), "Expected Guard.from_pydantic to be unwrapped"
    assert (
        guardrails.guard.Guard.__dict__["from_string"] is original_guard_from_constructors["string"]
    ), "Expected Guard.from_string to be unwrapped"
    assert (
        guardrails.guard.Guard.__dict__["from_rail_string"]
        is original_guard_from_constructors["rail_string"]
    ), "Expected Guard.from_rail_string to be unwrapped"
    assert (
        guardrails.guard.Guard.__dict__["from_rail"] is original_guard_from_constructors["rail"]
    ), "Expected Guard.from_rail to be unwrapped"
    assert guardrails.utils.telemetry_utils.trace_validator_result is (
        original_trace_validator_result
    ), "Expected trace_validator_result to be unwrapped"


@register_validator(name="record-metadata", data_type="string")
class RecordMetadata(Validator):  # type: ignore[misc]
    """Passes, but returns validation-result metadata, like validators that report details."""

    def __init__(self, result_metadata: Any = None, **kwargs: Any) -> None:
        super().__init__(result_metadata=result_metadata, **kwargs)
        self._result_metadata = result_metadata

    def validate(self, value: Any, *args: Any, **kwargs: Any) -> ValidationResult:
        return PassResult(metadata=self._result_metadata)


@register_validator(name="needs-secret-arg", data_type="string")
class NeedsSecretArg(Validator):  # type: ignore[misc]
    """A validator whose constructor takes a credential, like BugFreeSQL's db URL."""

    def __init__(self, conn: str, **kwargs: Any) -> None:
        super().__init__(conn=conn, **kwargs)
        self._conn = conn

    def validate(self, value: Any, *args: Any, **kwargs: Any) -> ValidationResult:
        return PassResult()


def _collect_strings(spans: Sequence[ReadableSpan]) -> List[str]:
    """Every attribute value and event attribute value of every span, stringified."""
    strings: List[str] = []
    for span in spans:
        strings.extend(k + "=" + str(v) for k, v in (span.attributes or {}).items())
        for event in span.events:
            strings.extend(
                f"{event.name}:{k}=" + str(v) for k, v in (event.attributes or {}).items()
            )
    return strings


def _assert_absent(secret: str, spans: Sequence[ReadableSpan]) -> None:
    leaks = [s for s in _collect_strings(spans) if secret in s]
    assert not leaks, f"{secret!r} leaked into exported spans: {leaks}"


def _validator_result_events(spans: Sequence[ReadableSpan], name: str) -> List[Dict[str, Any]]:
    return [
        dict(event.attributes or {})
        for span in spans
        for event in span.events
        if event.name == f"{name}_result"
    ]


@pytest.fixture()
def instrument_with_config(
    tracer_provider: TracerProvider,
    request: pytest.FixtureRequest,
) -> Generator[None, None, None]:
    GuardrailsInstrumentor().instrument(  # type: ignore[no-untyped-call,unused-ignore]
        tracer_provider=tracer_provider,
        config=request.param,
    )
    yield
    GuardrailsInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]


HIDE_INPUTS = TraceConfig(hide_inputs=True)
HIDE_OUTPUTS = TraceConfig(hide_outputs=True)


@pytest.mark.parametrize(
    "instrument_with_config",
    [HIDE_INPUTS, HIDE_OUTPUTS],
    ids=["hide_inputs", "hide_outputs"],
    indirect=True,
)
def test_validator_result_event_values_are_redacted_when_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with_config: Any,
) -> None:
    # Guardrails' `<validator>_result` events carry the validated value in their `input` and
    # `output` attributes, and span events bypass TraceConfig masking.
    answer_secret = "answer-secret-9f3b"
    guard = Guard().use(TwoWords, on_fail="noop")
    outcome = guard(llm_api=lambda prompt, **kwargs: answer_secret, prompt="say two words")
    assert outcome.raw_llm_output == answer_secret

    spans = in_memory_span_exporter.get_finished_spans()
    _assert_absent(answer_secret, spans)
    events = _validator_result_events(spans, "two-words")
    assert events
    for event in events:
        assert event["input"] == REDACTED_VALUE
        assert event["output"] == REDACTED_VALUE
        assert event["result"] == "fail"


@pytest.mark.parametrize(
    "instrument_with_config, expected_output_value",
    [(HIDE_INPUTS, "pass"), (HIDE_OUTPUTS, REDACTED_VALUE)],
    ids=["hide_inputs", "hide_outputs"],
    indirect=["instrument_with_config"],
)
def test_validator_result_metadata_is_not_recorded_when_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with_config: Any,
    expected_output_value: str,
) -> None:
    # Validator metadata keys aren't OpenInference keys, so TraceConfig can't mask them.
    metadata_secret = "metadata-secret-77c1"
    guard = Guard().use(RecordMetadata(result_metadata={"note": metadata_secret}))
    guard(llm_api=lambda prompt, **kwargs: "hello", prompt="hi")

    spans = in_memory_span_exporter.get_finished_spans()
    _assert_absent(metadata_secret, spans)
    (validator_span,) = [span for span in spans if span.name.endswith(".after_run_validator")]
    attributes = dict(validator_span.attributes or {})
    assert attributes.pop("validator_name") == "record-metadata"
    assert attributes.pop("validator_on_fail") == "NOOP"
    assert attributes.pop(OUTPUT_VALUE) == expected_output_value
    assert not attributes


@pytest.mark.parametrize("instrument_with_config", [TraceConfig()], ids=["default"], indirect=True)
def test_validator_result_events_and_metadata_are_recorded_by_default(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with_config: Any,
) -> None:
    guard = Guard().use(RecordMetadata(result_metadata={"note": "visible note"}))
    guard(llm_api=lambda prompt, **kwargs: "hello", prompt="hi")

    spans = in_memory_span_exporter.get_finished_spans()
    events = _validator_result_events(spans, "record-metadata")
    assert events
    for event in events:
        assert event["input"] == "hello"
        assert event["output"] == "hello"
    (validator_span,) = [span for span in spans if span.name.endswith(".after_run_validator")]
    attributes = dict(validator_span.attributes or {})
    assert attributes.pop("validator_name") == "record-metadata"
    assert attributes.pop("validator_on_fail") == "NOOP"
    assert attributes.pop(OUTPUT_VALUE) == "pass"
    assert attributes.pop("note") == "visible note"
    assert not attributes


@pytest.mark.parametrize("instrument_with_config", [TraceConfig()], ids=["default"], indirect=True)
def test_validator_constructor_args_are_not_recorded_on_guardrails_validate_span(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with_config: Any,
) -> None:
    # The tracer injected into Guard.from_* turns on Guardrails' own `<validator>.validate`
    # spans, which record validator constructor arguments under `args`.
    conn_secret = "postgresql://user:hunter2-pw@db/prod"
    guard = Guard.from_string(validators=[NeedsSecretArg(conn=conn_secret)])
    guard.parse(llm_output="hello there", metadata={"user_message": "visible question"})

    spans = in_memory_span_exporter.get_finished_spans()
    _assert_absent(conn_secret, spans)
    (validate_span,) = [span for span in spans if span.name == "needs-secret-arg.validate"]
    attributes = dict(validate_span.attributes or {})
    assert attributes.pop("on_fail_descriptor")
    assert attributes.pop("instance_id")
    assert "visible question" in str(attributes.pop("input"))
    assert not attributes


@pytest.mark.parametrize(
    "instrument_with_config", [HIDE_INPUTS], ids=["hide_inputs"], indirect=True
)
def test_guard_metadata_is_not_recorded_on_guardrails_validate_span_when_inputs_hidden(
    in_memory_span_exporter: InMemorySpanExporter,
    instrument_with_config: Any,
) -> None:
    # The same spans record the guard's metadata under `input`.
    metadata_secret = "metadata-secret-user-question"
    guard = Guard.from_string(validators=[NeedsSecretArg(conn="db://localhost")])
    guard.parse(llm_output="hello there", metadata={"user_message": metadata_secret})

    spans = in_memory_span_exporter.get_finished_spans()
    _assert_absent(metadata_secret, spans)
    (validate_span,) = [span for span in spans if span.name == "needs-secret-arg.validate"]
    attributes = dict(validate_span.attributes or {})
    assert attributes.pop("on_fail_descriptor")
    assert attributes.pop("instance_id")
    assert not attributes


def test_per_call_api_key_is_not_exported_in_runner_step_input(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_guardrails_instrumentation: Any,
) -> None:
    # Runner.step's `call_log` argument stringifies CallInputs.kwargs, which holds the api_key
    # the caller passed to guard(...).
    api_key = "sk-test-0123456789abcdef"
    guard = Guard().use(TwoWords, on_fail="noop")
    guard(
        llm_api=lambda prompt, **kwargs: "two words",
        prompt="say two words",
        api_key=api_key,
    )

    spans = in_memory_span_exporter.get_finished_spans()
    (step_span,) = [span for span in spans if span.name == "Runner.step"]
    assert "say two words" in str(dict(step_span.attributes or {})[INPUT_VALUE])
    _assert_absent(api_key, spans)


def test_guard_built_in_a_span_does_not_parent_later_streamed_spans(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_guardrails_instrumentation: Any,
) -> None:
    # Given a tracer, Guardrails saves the context current when Guard.from_string runs and uses
    # it as the parent when nothing is current later.
    app_tracer = tracer_provider.get_tracer("app")
    with app_tracer.start_as_current_span("request-a") as request_a:
        guard = Guard.from_string(validators=[TwoWords(on_fail="noop")])
    request_a_trace_id = request_a.get_span_context().trace_id

    def stream_llm(prompt: str, **kwargs: Any) -> Iterator[str]:
        yield from ["two ", "words"]

    for _ in guard(llm_api=stream_llm, prompt="request b question", stream=True):
        pass

    guardrails_spans = [
        span for span in in_memory_span_exporter.get_finished_spans() if span.name != "request-a"
    ]
    assert any(span.name == "two-words.validate" for span in guardrails_spans)
    in_request_a = [
        span.name
        for span in guardrails_spans
        if span.context is not None and span.context.trace_id == request_a_trace_id
    ]
    assert not in_request_a, f"spans exported into request-a's trace: {in_request_a}"


async def test_guard_built_in_a_span_does_not_parent_later_async_guard_spans(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    setup_guardrails_instrumentation: Any,
) -> None:
    app_tracer = tracer_provider.get_tracer("app")
    with app_tracer.start_as_current_span("request-a") as request_a:
        guard = AsyncGuard.from_string(validators=[TwoWords(on_fail="noop")])
    request_a_trace_id = request_a.get_span_context().trace_id

    async def llm(prompt: str, **kwargs: Any) -> str:
        return "two words"

    await guard(llm_api=llm, prompt="request b question")

    guardrails_spans = [
        span for span in in_memory_span_exporter.get_finished_spans() if span.name != "request-a"
    ]
    assert any(span.name == "call" for span in guardrails_spans)
    in_request_a = [
        span.name
        for span in guardrails_spans
        if span.context is not None and span.context.trace_id == request_a_trace_id
    ]
    assert not in_request_a, f"spans exported into request-a's trace: {in_request_a}"


def test_callable_on_fail_does_not_raise_from_instrumentation(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_guardrails_instrumentation: Any,
) -> None:
    # Guardrails sets `on_fail_descriptor` to the plain string "custom" for a callable on_fail.
    handled: List[Any] = []

    def on_fail(value: Any, fail_results: Any) -> str:
        handled.append(value)
        return "handled value"

    guard = Guard().use(TwoWords, on_fail=on_fail)
    outcome = guard.parse(llm_output="one")

    assert handled == ["one"]
    assert outcome.validated_output == "handled value"
    (validator_span,) = [
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name.endswith(".after_run_validator")
    ]
    attributes = dict(validator_span.attributes or {})
    assert attributes.pop("validator_name") == "two-words"
    assert attributes.pop("validator_on_fail") == "custom"
    assert attributes.pop(OUTPUT_VALUE) == "fail"
    assert not attributes


def test_mixed_list_validation_metadata_does_not_raise_from_instrumentation(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_guardrails_instrumentation: Any,
) -> None:
    guard = Guard().use(RecordMetadata(result_metadata={"tags": [{"name": "x"}, "billing"]}))
    outcome = guard.parse(llm_output="hello")

    assert outcome.validation_passed
    (validator_span,) = [
        span
        for span in in_memory_span_exporter.get_finished_spans()
        if span.name.endswith(".after_run_validator")
    ]
    attributes = dict(validator_span.attributes or {})
    assert attributes.pop("validator_name") == "record-metadata"
    assert attributes.pop("validator_on_fail") == "NOOP"
    assert attributes.pop(OUTPUT_VALUE) == "pass"
    assert attributes.pop("tags.0.name") == "x"
    assert attributes.pop("tags.1") == "billing"
    assert not attributes


INPUT_VALUE = SpanAttributes.INPUT_VALUE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
