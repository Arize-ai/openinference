import contextvars
import logging
from importlib import import_module, metadata
from typing import Any, Callable, Collection, Mapping, Tuple

import opentelemetry.context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.instrumentor import (  # type: ignore[import-untyped,unused-ignore]
    BaseInstrumentor,
)
from packaging.version import Version
from wrapt import ObjectProxy, wrap_function_wrapper

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.guardrails._wrap_guard_call import (
    _GuardrailsTracer,
    _ParseCallableWrapper,
    _PostValidationWrapper,
    _PromptCallableWrapper,
    _TraceValidatorResultWrapper,
)
from openinference.instrumentation.guardrails.version import __version__

logger = logging.getLogger(__name__)

_instruments = ("guardrails-ai>=0.4.5,<0.5.1",)

_VALIDATION_MODULE = "guardrails.validator_service"
_LLM_PROVIDERS_MODULE = "guardrails.llm_providers"
_RUNNER_MODULE = "guardrails.run"
_TELEMETRY_MODULE = "guardrails.utils.telemetry_utils"


class _Contextvars(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    def __init__(self, cv: Any) -> None:
        super().__init__(cv)

    @staticmethod
    def Context() -> contextvars.Context:
        return contextvars.copy_context()


class GuardrailsInstrumentor(BaseInstrumentor):  # type: ignore[misc,unused-ignore]
    """An instrumentor for the Guardrails framework."""

    __slots__ = (
        "_tracer",
        "_original_guardrails_llm_providers_call",
        "_original_guardrails_runner_step",
        "_original_guardrails_validation_after_run",
        "_original_guard_from_constructors",
        "_original_trace_validator_result",
    )

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        version = Version(metadata.version("guardrails-ai"))
        if (version.major, version.minor, version.micro) >= (0, 5, 1):
            logger.info("Guardrails version >= 0.5.1 detected, skipping instrumentation")
            return

        import guardrails as gd

        if not (tracer_provider := kwargs.get("tracer_provider")):
            tracer_provider = trace_api.get_tracer_provider()
        if not (config := kwargs.get("config")):
            config = TraceConfig()
        else:
            assert isinstance(config, TraceConfig)
        self._tracer = OITracer(
            trace_api.get_tracer(__name__, __version__, tracer_provider),
            config=config,
        )

        gd.guard.contextvars = _Contextvars(gd.guard.contextvars)
        gd.async_guard.contextvars = _Contextvars(gd.async_guard.contextvars)
        self._original_guard_from_constructors = {
            name: gd.guard.Guard.__dict__[f"from_{name}"]
            for name in ("pydantic", "string", "rail_string", "rail")
        }
        guardrails_tracer = _GuardrailsTracer(self._tracer, config)

        def guard_from_constructor_wrapper(
            wrapped: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            # Given a tracer, Guardrails saves the context current at construction and parents
            # later guard spans to it when no span is current, so build the Guard under an empty
            # context to keep later calls out of the trace that built it.
            token = context_api.attach(context_api.Context())
            try:
                return wrapped(*args, **{**kwargs, "tracer": guardrails_tracer})
            finally:
                context_api.detach(token)

        for name in ("pydantic", "string", "rail_string", "rail"):
            wrap_function_wrapper(
                "guardrails.guard",
                f"Guard.from_{name}",
                guard_from_constructor_wrapper,
            )

        telemetry_module = import_module(_TELEMETRY_MODULE)
        self._original_trace_validator_result = telemetry_module.trace_validator_result
        wrap_function_wrapper(
            _TELEMETRY_MODULE,
            "trace_validator_result",
            _TraceValidatorResultWrapper(config=config),
        )

        runner_module = import_module(_RUNNER_MODULE)
        self._original_guardrails_runner_step = runner_module.Runner.step
        runner_wrapper = _ParseCallableWrapper(tracer=self._tracer)  # type: ignore[arg-type]
        wrap_function_wrapper(
            _RUNNER_MODULE,
            "Runner.step",
            runner_wrapper,
        )

        llm_providers_module = import_module(_LLM_PROVIDERS_MODULE)
        self._original_guardrails_llm_providers_call = (
            llm_providers_module.PromptCallableBase.__call__
        )
        prompt_callable_wrapper = _PromptCallableWrapper(tracer=self._tracer)  # type: ignore[arg-type]
        wrap_function_wrapper(
            _LLM_PROVIDERS_MODULE,
            "PromptCallableBase.__call__",
            prompt_callable_wrapper,
        )

        validation_module = import_module(_VALIDATION_MODULE)
        self._original_guardrails_validation_after_run = (
            validation_module.ValidatorServiceBase.after_run_validator
        )
        post_validator_wrapper = _PostValidationWrapper(tracer=self._tracer, config=config)  # type: ignore[arg-type]
        wrap_function_wrapper(
            _VALIDATION_MODULE,
            "ValidatorServiceBase.after_run_validator",
            post_validator_wrapper,
        )

    def _uninstrument(self, **kwargs: Any) -> None:
        import guardrails as gd

        # not unwrapping by checking and using the __wrap__ attribute below because the
        # original package itself also uses wrapping
        if self._original_guardrails_llm_providers_call is not None:
            llm_providers = import_module(_LLM_PROVIDERS_MODULE)
            llm_providers.PromptCallableBase.__call__ = self._original_guardrails_llm_providers_call
            self._original_guardrails_llm_providers_call = None

        if self._original_guardrails_runner_step is not None:
            runner_module = import_module(_RUNNER_MODULE)
            runner_module.Runner.step = self._original_guardrails_runner_step
            self._original_guardrails_runner_step = None

        if self._original_guardrails_validation_after_run is not None:
            validation_module = import_module(_VALIDATION_MODULE)
            validation_module.ValidatorServiceBase.after_run_validator = (
                self._original_guardrails_validation_after_run
            )
            self._original_guardrails_validation_after_run = None

        if self._original_trace_validator_result is not None:
            telemetry_module = import_module(_TELEMETRY_MODULE)
            setattr(
                telemetry_module, "trace_validator_result", self._original_trace_validator_result
            )
            self._original_trace_validator_result = None

        if wrapped := getattr(gd.guard.contextvars, "__wrapped__", None):
            gd.guard.contextvars = wrapped
        if wrapped := getattr(gd.async_guard.contextvars, "__wrapped__", None):
            gd.async_guard.contextvars = wrapped

        if self._original_guard_from_constructors is not None:
            for name, original in self._original_guard_from_constructors.items():
                setattr(gd.guard.Guard, f"from_{name}", original)
            self._original_guard_from_constructors = None  # type: ignore[assignment]
