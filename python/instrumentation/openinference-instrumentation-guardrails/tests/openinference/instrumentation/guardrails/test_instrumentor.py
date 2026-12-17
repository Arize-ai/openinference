from importlib.metadata import version
from typing import Any, Generator, List, Tuple, cast
from unittest.mock import patch

import guardrails
import pytest
from guardrails import Guard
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

from openinference.instrumentation import OITracer
from openinference.instrumentation.guardrails import GuardrailsInstrumentor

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


def test_callable_on_fail_handler_runs(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_guardrails_instrumentation: Any,
) -> None:
    """Guardrails describes a callable ``on_fail`` with a plain string, not an enum member."""
    handled = []

    def on_fail(value: Any, fail_result: FailResult) -> str:
        handled.append(value)
        return "fixed value"

    outcome = Guard().use(TwoWords, on_fail=on_fail).validate("more than two")

    assert handled == ["more than two"]
    assert outcome.validated_output == "fixed value"
    (span,) = _get_post_validation_spans(in_memory_span_exporter)
    attributes = dict(span.attributes or {})
    assert attributes["validator_name"] == "two-words"
    assert attributes["validator_on_fail"] == "custom"
    assert attributes["output.value"] == "fail"
    assert span.status.is_ok


def test_attribute_errors_do_not_fail_the_guard_call(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_guardrails_instrumentation: Any,
) -> None:
    # A list that mixes mappings with scalars cannot be flattened into span attributes.
    metadata = {"tags": [{"name": "urgent"}, "billing"]}
    with patch.object(TwoWords, "validate", return_value=PassResult(metadata=metadata)):
        outcome = Guard().use(TwoWords, on_fail="exception").validate("two words")

    assert outcome.validation_passed
    (span,) = _get_post_validation_spans(in_memory_span_exporter)
    assert dict(span.attributes or {})["output.value"] == "pass"
    assert span.status.is_ok


def _get_post_validation_spans(exporter: InMemorySpanExporter) -> List[ReadableSpan]:
    return [
        span for span in exporter.get_finished_spans() if span.name.endswith(".after_run_validator")
    ]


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
