import json
import logging
from abc import ABC
from contextlib import contextmanager
from enum import Enum
from inspect import signature
from typing import Any, Callable, Iterator, List, Mapping, Optional, Tuple

import opentelemetry.context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue
from wrapt import ObjectProxy

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    get_attributes_from_context,
    safe_json_dumps,
)
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Runner.step arguments that are never recorded: `api` holds the LLM callable with the caller's
# keyword arguments (e.g. `api_key`), and `call_log`'s string form expands them as well.
_EXCLUDED_INPUT_ARGUMENTS = ("self", "kwargs", "api", "call_log")


class SafeJSONEncoder(json.JSONEncoder):
    """
    Safely encodes non-JSON-serializable objects.
    """

    def default(self, o: Any) -> Any:
        try:
            return super().default(o)
        except TypeError:
            if hasattr(o, "dict") and callable(o.dict):  # pydantic v1 models, e.g., from Cohere
                return o.dict()
            return repr(o)


def _flatten(mapping: Optional[Mapping[str, Any]]) -> Iterator[Tuple[str, AttributeValue]]:
    if not mapping:
        return
    for key, value in mapping.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            for sub_key, sub_value in _flatten(value):
                yield f"{key}.{sub_key}", sub_value
        elif isinstance(value, List) and any(isinstance(item, Mapping) for item in value):
            for index, item in enumerate(value):
                if isinstance(item, Mapping):
                    for sub_key, sub_value in _flatten(item):
                        yield f"{key}.{index}.{sub_key}", sub_value
                elif item is not None:
                    yield f"{key}.{index}", item
        else:
            if isinstance(value, Enum):
                value = value.value
            yield key, value


def _get_input_value(method: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """
    Parses a method call's inputs into a JSON string. Ensures a consistent
    output regardless of whether the those inputs are passed as positional or
    keyword arguments.
    """

    # For typical class methods, the corresponding instance of inspect.Signature
    # does not include the self parameter. However, the inspect.Signature
    # instance for __call__ does include the self parameter.
    method_signature = signature(method)
    first_parameter_name = next(iter(method_signature.parameters), None)
    signature_contains_self_parameter = first_parameter_name in ["self"]
    bound_arguments = method_signature.bind(
        *(
            [None]  # the value bound to the method's self argument is discarded below, so pass None
            if signature_contains_self_parameter
            else []  # no self parameter, so no need to pass a value
        ),
        *args,
        **kwargs,
    )
    return safe_json_dumps(
        {
            **{
                argument_name: argument_value
                for argument_name, argument_value in bound_arguments.arguments.items()
                if argument_name not in _EXCLUDED_INPUT_ARGUMENTS
            },
            **bound_arguments.arguments.get("kwargs", {}),
        },
        cls=SafeJSONEncoder,
    )


class _WithTracer(ABC):
    """
    Base class for wrappers that need a tracer. Acts as a trait for the wrappers
    """

    def __init__(self, tracer: trace_api.Tracer, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._tracer = tracer


class _GuardCallWrapper(_WithTracer):
    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        span_name = "parse"
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.GUARDRAIL,
                        SpanAttributes.INPUT_VALUE: _get_input_value(
                            wrapped,
                            *args,
                            **kwargs,
                        ),
                    }
                )
            ),
        ) as span:
            span.set_attributes(dict(get_attributes_from_context()))
            try:
                response = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            span.set_status(trace_api.StatusCode.OK)
        return response


class _PromptCallableWrapper(_WithTracer):
    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        if instance:
            span_name = f"{instance.__class__.__name__}.{wrapped.__name__}"
        else:
            span_name = wrapped.__name__
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM,
                        INPUT_VALUE: _get_input_value(
                            wrapped,
                            *args,
                            **kwargs,
                        ),
                    }
                )
            ),
        ) as span:
            span.set_attributes(dict(get_attributes_from_context()))
            try:
                response = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            span.set_status(trace_api.StatusCode.OK)
        return response


class _ParseCallableWrapper(_WithTracer):
    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        if instance:
            span_name = f"{instance.__class__.__name__}.{wrapped.__name__}"
        else:
            span_name = wrapped.__name__
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.GUARDRAIL,
                        INPUT_VALUE: _get_input_value(
                            wrapped,
                            *args,
                            **kwargs,
                        ),
                    }
                )
            ),
        ) as span:
            span.set_attributes(dict(get_attributes_from_context()))
            try:
                response = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            span.set_status(trace_api.StatusCode.OK)
        return response


class _PostValidationWrapper(_WithTracer):
    def __init__(self, tracer: trace_api.Tracer, config: TraceConfig) -> None:
        super().__init__(tracer=tracer)
        self._config = config

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        if instance:
            span_name = f"{instance.__class__.__name__}.{wrapped.__name__}"
        else:
            span_name = wrapped.__name__
        with self._tracer.start_as_current_span(
            span_name,
        ) as span:
            span.set_attributes(dict(get_attributes_from_context()))
            try:
                self._set_validation_attributes(span, args)
            except Exception:
                logger.exception("Failed to set validator attributes on span")
            try:
                response = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            span.set_status(trace_api.StatusCode.OK)
        return response

    def _set_validation_attributes(self, span: trace_api.Span, args: Tuple[Any, ...]) -> None:
        validator = args[0]
        span.set_attribute("validator_name", validator.rail_alias)
        on_fail = validator.on_fail_descriptor
        # Guardrails uses the plain string "custom" when `on_fail` is a callable.
        span.set_attribute(
            "validator_on_fail", on_fail.name if isinstance(on_fail, Enum) else on_fail
        )

        validation_result = args[2]
        if validator.rail_alias == "arize/dataset_embeddings":
            span.set_attribute(
                INPUT_VALUE,
                validation_result.metadata.get("user_message")
                if validation_result.metadata
                else "",
            )
        span.set_attribute(OUTPUT_VALUE, validation_result.outcome)
        # Metadata keys aren't OpenInference keys, so TraceConfig can't mask them; validators put
        # the validated text in them (e.g. `user_message` above).
        if self._config.hide_inputs or self._config.hide_outputs:
            return
        span.set_attributes(
            dict(_flatten(validation_result.metadata if validation_result.metadata else {}))
        )


class _RedactedEventsSpan(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    """Redacts the validated value Guardrails records in its `<validator>_result` span events."""

    def add_event(self, name: str, attributes: Any = None, *args: Any, **kwargs: Any) -> None:
        if attributes:
            attributes = {
                key: REDACTED_VALUE if key in ("input", "output") else value
                for key, value in attributes.items()
            }
        self.__wrapped__.add_event(name, attributes, *args, **kwargs)


class _TraceValidatorResultWrapper:
    """
    Wraps Guardrails' `trace_validator_result`, which adds the validated value to whatever span is
    current. Span events bypass TraceConfig masking, so redact them when inputs or outputs are
    hidden.
    """

    def __init__(self, config: TraceConfig) -> None:
        self._config = config

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if args and (self._config.hide_inputs or self._config.hide_outputs):
            args = (_RedactedEventsSpan(args[0]), *args[1:])
        return wrapped(*args, **kwargs)


class _GuardrailsSpan(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    def __init__(self, span: trace_api.Span, dropped_keys: Tuple[str, ...]) -> None:
        super().__init__(span)
        self._self_dropped_keys = dropped_keys

    def set_attribute(self, key: str, value: Any) -> None:
        if key not in self._self_dropped_keys:
            self.__wrapped__.set_attribute(key, value)

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        self.__wrapped__.set_attributes(
            {key: value for key, value in attributes.items() if key not in self._self_dropped_keys}
        )


class _GuardrailsTracer(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    """
    The tracer handed to Guardrails for its own spans. Guardrails records validator constructor
    arguments, which can hold credentials, under `args`, and the guard's metadata under `input`.
    Neither is an OpenInference key that TraceConfig can mask, so `args` is always dropped and
    `input` is dropped when inputs are hidden.
    """

    def __init__(self, tracer: OITracer, config: TraceConfig) -> None:
        super().__init__(tracer)
        self._self_dropped_keys = ("args", "input") if config.hide_inputs else ("args",)

    @contextmanager
    def start_as_current_span(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        with self.__wrapped__.start_as_current_span(*args, **kwargs) as span:
            yield _GuardrailsSpan(span, self._self_dropped_keys)


INPUT_VALUE = SpanAttributes.INPUT_VALUE
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
