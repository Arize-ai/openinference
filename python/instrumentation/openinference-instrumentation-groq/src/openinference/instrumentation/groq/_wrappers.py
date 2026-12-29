import json
import logging
from abc import ABC
from contextlib import contextmanager
from enum import Enum
from inspect import Signature, signature
from itertools import chain
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Tuple

import opentelemetry.context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from opentelemetry.trace import INVALID_SPAN
from opentelemetry.util.types import AttributeValue

from groq import NOT_GIVEN, APIResponse, AsyncAPIResponse, NotGiven
from openinference.instrumentation import get_attributes_from_context, safe_json_dumps
from openinference.instrumentation.groq._request_attributes_extractor import (
    _RequestAttributesExtractor,
)
from openinference.instrumentation.groq._response_attributes_extractor import (
    _ResponseAttributesExtractor,
)
from openinference.instrumentation.groq._stream import (
    _AsyncStream,
    _ChatCompletionAccumulator,
    _Stream,
)
from openinference.instrumentation.groq._utils import (
    _finish_tracing,
    _materialize_content_iterables,
)
from openinference.instrumentation.groq._with_span import _WithSpan
from openinference.semconv.trace import (
    EmbeddingAttributes,
    MessageAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _flatten(mapping: Mapping[str, Any]) -> Iterator[Tuple[str, AttributeValue]]:
    for key, value in mapping.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            for sub_key, sub_value in _flatten(value):
                yield f"{key}.{sub_key}", sub_value
        elif isinstance(value, List) and any(isinstance(item, Mapping) for item in value):
            for index, sub_mapping in enumerate(value):
                for sub_key, sub_value in _flatten(sub_mapping):
                    yield f"{key}.{index}.{sub_key}", sub_value
        else:
            if isinstance(value, Enum):
                value = value.value
            yield key, value


class _WithTracer(ABC):
    """
    Base class for wrappers that need a tracer.
    """

    def __init__(self, tracer: trace_api.Tracer, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._tracer = tracer

    @contextmanager
    def _start_as_current_span(
        self,
        span_name: str,
        attributes: Iterable[Tuple[str, AttributeValue]],
        context_attributes: Iterable[Tuple[str, AttributeValue]],
        extra_attributes: Iterable[Tuple[str, AttributeValue]],
    ) -> Iterator[_WithSpan]:
        # Because OTEL has a default limit of 128 attributes, we split our
        # attributes into two tiers, where "extra_attributes" are added first to
        # ensure that the most important "attributes" are added last and are not
        # dropped.
        try:
            span = self._tracer.start_span(name=span_name, attributes=dict(extra_attributes))
        except Exception:
            span = INVALID_SPAN
        with trace_api.use_span(
            span,
            end_on_exit=False,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            yield _WithSpan(
                span=span,
                context_attributes=dict(context_attributes),
                extra_attributes=dict(attributes),
            )


def _parse_args(
    signature: Signature,
    *args: Tuple[Any],
    **kwargs: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Map the call's arguments to parameter names, keeping only values the caller set.

    Applying signature defaults would add every optional parameter the caller left
    out, and the SDK marks those with a sentinel (``Omit`` on groq >= 1.0, the
    ``NOT_GIVEN`` singleton before that) that is not caller input: on groq 1.0.0 a
    two-argument call ends up recording 34 parameters.
    """
    bound_arguments = signature.bind(*args, **kwargs).arguments
    request_data: Dict[str, Any] = {}
    for key, value in bound_arguments.items():
        try:
            if value is not None and value is not NOT_GIVEN:
                try:
                    # ensure the value is JSON-serializable
                    safe_json_dumps(value)
                    request_data[key] = value
                except json.JSONDecodeError:
                    request_data[key] = str(value)
        except Exception:
            request_data[key] = str(value)
    return request_data


class _CompletionsWrapper(_WithTracer):
    """
    Wrapper for the pipeline processing
    Captures all calls to the pipeline
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._request_extractor = _RequestAttributesExtractor()
        self._response_extractor = _ResponseAttributesExtractor()

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        kwargs = _materialize_content_iterables(kwargs)

        # Prepare invocation parameters by merging args and kwargs
        invocation_parameters = {}
        for arg in args:
            if arg and isinstance(arg, dict):
                invocation_parameters.update(arg)
        invocation_parameters.update(kwargs)
        request_parameters = _parse_args(signature(wrapped), *args, **kwargs)
        span_name = "Completions"
        with self._start_as_current_span(
            span_name=span_name,
            attributes=chain(
                self._request_extractor.get_attributes_from_request(request_parameters),
                _get_server_attributes(instance),
            ),
            context_attributes=get_attributes_from_context(),
            extra_attributes=self._request_extractor.get_extra_attributes_from_request(
                request_parameters
            ),
        ) as span:
            try:
                response = wrapped(*args, **kwargs)
            except Exception as exception:
                span.record_exception(exception)
                status = trace_api.Status(
                    status_code=trace_api.StatusCode.ERROR,
                    description=f"{type(exception).__name__}: {exception}",
                )
                span.finish_tracing(status=status)
                raise
            if request_parameters.get("stream") is True and (
                hasattr(response, "__iter__") or hasattr(response, "__aiter__")
            ):
                # Nothing has arrived yet: the span is finished from the stream
                # wrapper once the caller consumes, closes, or drops it.
                return _Stream(
                    stream=response,
                    with_span=span,
                    accumulator=_ChatCompletionAccumulator(
                        request_parameters=request_parameters,
                        response_extractor=self._response_extractor,
                    ),
                )
            if _is_api_response(response) and not _is_parseable(response, request_parameters):
                # The body is unread or parsing would run caller code: the outcome is unknown
                span.finish_tracing()
                return response
            try:
                # with_raw_response returns the HTTP response, so parse it for the completion.
                # The parsed completion is cached for the caller's own parse().
                completion = response.parse() if _is_api_response(response) else response
                _finish_tracing(
                    status=trace_api.Status(status_code=trace_api.StatusCode.OK),
                    with_span=span,
                    attributes=self._response_extractor.get_attributes(response=completion),
                    extra_attributes=self._response_extractor.get_extra_attributes(
                        response=completion, request_parameters=request_parameters
                    ),
                )
            except Exception:
                logger.exception(f"Failed to finalize response of type {type(response)}")
                span.finish_tracing()
        return response


class _AsyncCompletionsWrapper(_WithTracer):
    """
    Wrapper for the pipeline processing
    Captures all calls to the pipeline
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._request_extractor = _RequestAttributesExtractor()
        self._response_extractor = _ResponseAttributesExtractor()

    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)

        kwargs = _materialize_content_iterables(kwargs)

        # Prepare invocation parameters by merging args and kwargs
        invocation_parameters = {}
        for arg in args:
            if arg and isinstance(arg, dict):
                invocation_parameters.update(arg)
        invocation_parameters.update(kwargs)
        request_parameters = _parse_args(signature(wrapped), *args, **kwargs)

        span_name = "AsyncCompletions"
        with self._start_as_current_span(
            span_name=span_name,
            attributes=chain(
                self._request_extractor.get_attributes_from_request(request_parameters),
                _get_server_attributes(instance),
            ),
            context_attributes=get_attributes_from_context(),
            extra_attributes=self._request_extractor.get_extra_attributes_from_request(
                request_parameters
            ),
        ) as span:
            try:
                response = await wrapped(*args, **kwargs)
            except Exception as exception:
                span.record_exception(exception)
                status = trace_api.Status(
                    status_code=trace_api.StatusCode.ERROR,
                    description=f"{type(exception).__name__}: {exception}",
                )
                span.finish_tracing(status=status)
                raise
            if request_parameters.get("stream") is True and (
                hasattr(response, "__iter__") or hasattr(response, "__aiter__")
            ):
                # Nothing has arrived yet: the span is finished from the stream
                # wrapper once the caller consumes, closes, or drops it.
                return _AsyncStream(
                    stream=response,
                    with_span=span,
                    accumulator=_ChatCompletionAccumulator(
                        request_parameters=request_parameters,
                        response_extractor=self._response_extractor,
                    ),
                )
            if _is_api_response(response) and not _is_parseable(response, request_parameters):
                # The body is unread or parsing would run caller code: the outcome is unknown
                span.finish_tracing()
                return response
            try:
                # with_raw_response returns the HTTP response, so parse it for the completion.
                # The parsed completion is cached for the caller's own parse().
                completion = await response.parse() if _is_api_response(response) else response
                _finish_tracing(
                    status=trace_api.Status(status_code=trace_api.StatusCode.OK),
                    with_span=span,
                    attributes=self._response_extractor.get_attributes(response=completion),
                    extra_attributes=self._response_extractor.get_extra_attributes(
                        response=completion, request_parameters=request_parameters
                    ),
                )
            except Exception:
                logger.exception(f"Failed to finalize response of type {type(response)}")
                span.finish_tracing()
        return response


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _get_server_attributes(instance: Any) -> Iterator[Tuple[str, AttributeValue]]:
    """Yield server.address and server.port from the Groq client's base URL.

    Only host and port are recorded: paths, queries, and credentials are never included.
    """
    try:
        client = getattr(instance, "_client", None)
        base_url = getattr(client, "base_url", None)
        host = getattr(base_url, "host", None)
        if not host or not isinstance(host, str):
            return
        attributes: List[Tuple[str, AttributeValue]] = [(SERVER_ADDRESS, host)]
        port = getattr(base_url, "port", None)
        if isinstance(port, int) and not isinstance(port, bool):
            attributes.append((SERVER_PORT, port))
        else:
            scheme = getattr(base_url, "scheme", None)
            if isinstance(scheme, str):
                default_port = _DEFAULT_PORTS.get(scheme.lower())
                if default_port is not None:
                    attributes.append((SERVER_PORT, default_port))
    except Exception:
        logger.debug("Failed to read server attributes from Groq client", exc_info=True)
        return
    yield from attributes


def _is_api_response(response: Any) -> bool:
    """
    with_raw_response and with_streaming_response return the HTTP response, wrapped in an
    APIResponse, instead of the chat completion.
    """
    return isinstance(response, (APIResponse, AsyncAPIResponse))


def _is_parseable(response: Any, request_parameters: Mapping[str, Any]) -> bool:
    """
    A raw response is parsed only if its body has been read and isn't a stream. A post_parser is
    caller code, so it must only run when the caller parses the response itself.
    """
    return (
        request_parameters.get("stream") is not True
        and response.is_closed
        and isinstance(getattr(getattr(response, "_options", None), "post_parser", None), NotGiven)
    )


CHAIN = OpenInferenceSpanKindValues.CHAIN
RETRIEVER = OpenInferenceSpanKindValues.RETRIEVER
EMBEDDING = OpenInferenceSpanKindValues.EMBEDDING
LLM = OpenInferenceSpanKindValues.LLM
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
EMBEDDING_VECTOR = EmbeddingAttributes.EMBEDDING_VECTOR
EMBEDDING_TEXT = EmbeddingAttributes.EMBEDDING_TEXT
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
