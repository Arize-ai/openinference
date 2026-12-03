from __future__ import annotations

import inspect
import logging
import weakref
from abc import ABC
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar, Token
from functools import partial
from itertools import chain
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
)
from weakref import WeakSet

import opentelemetry.context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.trace import INVALID_SPAN
from opentelemetry.util.types import AttributeValue
from wrapt import ObjectProxy

from openinference.instrumentation import (
    TraceConfig,
    get_attributes_from_context,
    get_current_trace_config,
    safe_json_dumps,
)
from openinference.instrumentation.anthropic._content import (
    _attributes_or_nothing,
    _dump_json,
    _get,
    _get_message_contents_attributes,
    _get_metadata_attributes,
    _get_offered_tools,
    _get_output_message_attributes,
    _get_request_params,
    _hides_input_images,
    _require,
    _to_json,
    _to_jsonable,
)
from openinference.instrumentation.anthropic._sdk_spans import (
    _running_step_of,
    _sending_request_of,
)
from openinference.instrumentation.anthropic._stream import (
    _MessagesStream,
    _RawStreamInterceptor,
)
from openinference.instrumentation.anthropic._utils import _get_token_counts
from openinference.instrumentation.anthropic._with_span import _WithSpan
from openinference.semconv.trace import (
    DocumentAttributes,
    EmbeddingAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

if TYPE_CHECKING:
    from pydantic import BaseModel

    from anthropic.lib.streaming import (
        AsyncMessageStreamManager,
        BetaAsyncMessageStreamManager,
        BetaMessageStreamManager,
        MessageStreamManager,
    )
    from anthropic.types import Message, MessageParam, TextBlockParam, ToolUnionParam, Usage
    from anthropic.types.message_create_params import MessageCreateParamsBase


def _stop_on_exception(
    wrapped: Callable[..., Iterator[Tuple[str, Any]]],
) -> Callable[..., Iterator[Tuple[str, Any]]]:
    def wrapper(*args: Any, **kwargs: Any) -> Iterator[Tuple[str, Any]]:
        try:
            yield from wrapped(*args, **kwargs)
        except Exception:
            logger.exception("Failed to get attribute.")

    return wrapper


class _Params:
    def __init__(
        self,
        kwargs: Mapping[str, Any],
        get_attributes: Optional[
            Callable[[Mapping[str, Any]], Iterator[Tuple[str, AttributeValue]]]
        ] = None,
    ) -> None:
        self._get_attributes = get_attributes or (lambda kwargs: iter(kwargs.items()))
        self._kwargs = dict(kwargs)
        self._token: Optional[Token[Optional[_Params]]] = None
        self._updated = False  # prevent spurious updates

    def __iter__(self) -> Iterator[Tuple[str, AttributeValue]]:
        return self._get_attributes(dict(self._kwargs))

    @property
    def request_messages(self) -> Any:
        return self._kwargs.get("messages")

    def __enter__(self) -> _Params:
        self._token = _params.set(self)
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        if self._token:
            _params.reset(self._token)

    def update(self, kwargs: Mapping[Any, Any]) -> None:
        # a mapping, not keyword arguments: a request body can have any keys, e.g. "self" or
        # non-strings from extra_body
        if self._updated:
            return
        self._kwargs.update(kwargs)
        self._updated = True


_params: ContextVar[Optional[_Params]] = ContextVar("params", default=None)


class _PrepareRequestDataWrapper:
    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        params = _params.get()
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY) or params is None:
            return wrapped(*args, **kwargs)
        ans = wrapped(*args, **kwargs)
        if kwargs.get("location") == "body" and isinstance(ans, Mapping):
            try:
                params.update(ans)
            except Exception:
                logger.exception("Failed to record the prepared request body")
        return ans


class _AsyncPrepareRequestDataWrapper:
    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        params = _params.get()
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY) or params is None:
            return await wrapped(*args, **kwargs)
        ans = await wrapped(*args, **kwargs)
        if kwargs.get("location") == "body" and isinstance(ans, Mapping):
            try:
                params.update(ans)
            except Exception:
                logger.exception("Failed to record the prepared request body")
        return ans


class _WithTracer(ABC):
    """
    Base class for wrappers that need a tracer.
    """

    # every wrapper made, so uninstrument() can turn off the ones the SDK
    # keeps in cached accessors like client.messages.with_raw_response
    _instances: WeakSet[_WithTracer] = WeakSet()

    def __init__(
        self,
        tracer: trace_api.Tracer,
        span_name: str,
        *args: Any,
        config: Optional[TraceConfig] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._tracer = tracer
        self._span_name = span_name
        # the trace config, for the attributes that the tracer's masking does not cover
        self._config = config or TraceConfig()
        self._active = True
        _WithTracer._instances.add(self)

    def _current_config(self) -> TraceConfig:
        # resolved once per call, at span start, so that the whole span (including a stream
        # that finishes later) uses any using_trace_config override active at that point
        return get_current_trace_config(self._config)

    @staticmethod
    def _params(kwargs: Mapping[str, Any], config: TraceConfig) -> _Params:
        return _Params(
            kwargs, get_attributes=partial(_get_attributes_from_messages_create, config=config)
        )

    @contextmanager
    def _start_as_current_span(
        self,
        config: TraceConfig,
        attributes: Optional[Mapping[str, Any]] = None,
        params: AbstractContextManager[Iterable[Tuple[str, AttributeValue]]] = nullcontext(()),
    ) -> Iterator[_WithSpan]:
        try:
            span = self._tracer.start_span(
                name=self._span_name,
                record_exception=False,
                set_status_on_exception=False,
                attributes=attributes,
            )
        except Exception:
            span = INVALID_SPAN
        with ExitStack() as stack:
            stack.enter_context(_sending_request_of(span))
            yield _WithSpan(
                span=span,
                params=stack.enter_context(params),
                context_metadata=(attributes or {}).get(METADATA),
                config=config,
            )


@_stop_on_exception
def _get_attributes_from_messages_create(
    kwargs: MessageCreateParamsBase,
    config: Optional[TraceConfig] = None,
) -> Iterator[Tuple[str, AttributeValue]]:
    yield from _get_llm_model_name_from_input(kwargs)
    invocation_parameters = _get_request_params(kwargs)
    invocation_parameters.pop("extra_headers", None)
    invocation_parameters.pop("model", None)
    invocation_parameters.pop("output_format", None)
    system = invocation_parameters.pop("system", None)
    messages = invocation_parameters.pop("messages", None)
    # a list, because the messages are read twice
    messages = list(messages) if isinstance(messages, Iterable) else []
    yield from _get_llm_input_messages(messages, system, _hides_input_images(config))
    tools = invocation_parameters.pop("tools", None)
    tools = _get_offered_tools(tools if isinstance(tools, Iterable) else (), messages)
    if tools:
        yield from _get_llm_tools(tools)
    yield LLM_INVOCATION_PARAMETERS, _to_json(invocation_parameters)


class _MessagesWrapper(_WithTracer):
    """
    Wrapper for the pipeline processing
    Captures all calls to the pipeline
    """

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if not self._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        config = self._current_config()
        with self._start_as_current_span(
            config,
            params=self._params(kwargs, config),
            attributes=dict(
                chain(
                    get_attributes_from_context(),
                    _get_llm_provider(instance),
                    _get_llm_system(),
                    _get_llm_span_kind(),
                    _get_inputs(kwargs),
                )
            ),
        ) as span:
            try:
                response = wrapped(*args, **kwargs)
            except BaseException as exception:
                # BaseException, so that e.g. KeyboardInterrupt also finishes the span
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                span.finish_tracing()
                raise
        if _is_api_response(response):
            _finish_api_response_tracing(span, response, streaming=kwargs.get("stream", False))
            return response
        streaming = kwargs.get("stream", False)
        if streaming:
            return _MessagesStream(response, span, is_beta=self._span_name.startswith("beta."))
        else:
            _finish_message_tracing(span, response)
            return response


class _AsyncMessagesWrapper(_WithTracer):
    """
    Wrapper for the pipeline processing
    Captures all calls to the pipeline
    """

    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if not self._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)

        config = self._current_config()
        with self._start_as_current_span(
            config,
            params=self._params(kwargs, config),
            attributes=dict(
                chain(
                    get_attributes_from_context(),
                    _get_llm_provider(instance),
                    _get_llm_system(),
                    _get_llm_span_kind(),
                    _get_inputs(kwargs),
                )
            ),
        ) as span:
            try:
                response = await wrapped(*args, **kwargs)
            except BaseException as exception:
                # BaseException, so that e.g. a cancelled task's CancelledError also finishes
                # the span
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                span.finish_tracing()
                raise
        if _is_api_response(response):
            await _async_finish_api_response_tracing(
                span, response, streaming=kwargs.get("stream", False)
            )
            return response
        streaming = kwargs.get("stream", False)
        if streaming:
            return _MessagesStream(response, span, is_beta=self._span_name.startswith("beta."))
        else:
            _finish_message_tracing(span, response)
            return response


def _finish_message_tracing(span: _WithSpan, message: Any) -> None:
    span.finish_tracing(
        status=trace_api.Status(trace_api.StatusCode.OK),
        extra_attributes=dict(
            chain(
                _get_llm_model_name_from_response(message),
                _get_output_messages(message),
                _get_metadata(message, span),
                _get_llm_token_counts_from_response(message),
                _get_outputs(message),
            )
        ),
    )


class _CountTokensWrapper(_WithTracer):
    """
    Wrapper for messages.count_tokens, which counts the input tokens of a request without
    sending it to the model, so its span has the request's input and the count as its output.
    """

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if not self._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        config = self._current_config()
        with self._start_as_current_span(
            config,
            params=self._params(kwargs, config),
            attributes=dict(
                chain(
                    _get_llm_provider(instance),
                    _get_llm_system(),
                    _get_llm_span_kind(),
                    _get_inputs(kwargs),
                )
            ),
        ) as span:
            try:
                response = wrapped(*args, **kwargs)
            except BaseException as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                span.finish_tracing()
                raise
        if _is_api_response(response):
            _finish_api_response_tracing(
                span, response, streaming=False, finish=_finish_count_tokens_tracing
            )
        else:
            _finish_count_tokens_tracing(span, response)
        return response


class _AsyncCountTokensWrapper(_WithTracer):
    """
    See _CountTokensWrapper.
    """

    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if not self._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)

        config = self._current_config()
        with self._start_as_current_span(
            config,
            params=self._params(kwargs, config),
            attributes=dict(
                chain(
                    _get_llm_provider(instance),
                    _get_llm_system(),
                    _get_llm_span_kind(),
                    _get_inputs(kwargs),
                )
            ),
        ) as span:
            try:
                response = await wrapped(*args, **kwargs)
            except BaseException as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                span.finish_tracing()
                raise
        if _is_api_response(response):
            await _async_finish_api_response_tracing(
                span, response, streaming=False, finish=_finish_count_tokens_tracing
            )
        else:
            _finish_count_tokens_tracing(span, response)
        return response


def _finish_count_tokens_tracing(span: _WithSpan, response: Any) -> None:
    span.finish_tracing(
        status=trace_api.Status(trace_api.StatusCode.OK),
        extra_attributes=dict(_get_count_tokens_outputs(response)),
    )


@_stop_on_exception
def _get_count_tokens_outputs(response: Any) -> Iterator[Tuple[str, Any]]:
    # The response, e.g. the count and, on beta, the context management's effect on it, with the
    # API's field names. The count is not recorded as a token count, since nothing is generated
    # or billed.
    yield OUTPUT_VALUE, safe_json_dumps(_to_jsonable(response))
    yield OUTPUT_MIME_TYPE, JSON


def _is_api_response(response: Any) -> bool:
    """
    messages.with_raw_response and messages.with_streaming_response return the HTTP response,
    wrapped in an APIResponse, instead of the message.
    """
    from anthropic import APIResponse, AsyncAPIResponse

    return isinstance(response, (APIResponse, AsyncAPIResponse))


def _parsing_runs_caller_code(response: Any) -> bool:
    """
    Parsing applies the request's post_parser, which is caller code: messages.parse() sets one
    to validate the response against the caller's output_format, and middleware can set one on
    any request. Caller code must run only when the caller parses a raw response itself.
    """
    from anthropic import NotGiven

    options = getattr(response, "_options", None)
    return not isinstance(getattr(options, "post_parser", None), NotGiven)


def _finish_api_response_tracing(
    span: _WithSpan,
    response: Any,
    streaming: bool,
    finish: Callable[[_WithSpan, Any], None] = _finish_message_tracing,
) -> None:
    """
    The output attributes are recorded only if the body has been read and parsing runs no caller
    code; the response caches the parsed message for the caller's own parse(). An unread body
    leaves the outcome unknown, e.g. a stream can still end in an error event, so the status is
    left unset. An event stream counts as unread even if a transport buffered its body.
    """
    if streaming or not response.is_closed:
        span.finish_tracing()
        return
    if _parsing_runs_caller_code(response):
        span.finish_tracing(status=trace_api.Status(trace_api.StatusCode.OK))
        return
    try:
        message = response.parse()
    except Exception:
        logger.exception("Failed to parse the raw response")
        span.finish_tracing(status=trace_api.Status(trace_api.StatusCode.OK))
        return
    finish(span, message)


async def _async_finish_api_response_tracing(
    span: _WithSpan,
    response: Any,
    streaming: bool,
    finish: Callable[[_WithSpan, Any], None] = _finish_message_tracing,
) -> None:
    """
    See _finish_api_response_tracing.
    """
    if streaming or not response.is_closed:
        span.finish_tracing()
        return
    if _parsing_runs_caller_code(response):
        span.finish_tracing(status=trace_api.Status(trace_api.StatusCode.OK))
        return
    try:
        message = await response.parse()
    except Exception:
        logger.exception("Failed to parse the raw response")
        span.finish_tracing(status=trace_api.Status(trace_api.StatusCode.OK))
        return
    finish(span, message)


class _MessagesStreamWrapper(_WithTracer):
    # The manager proxy class to instantiate. Each must be a differently-named
    # proxy so Python name-mangling resolves __api_request against the correct
    # SDK manager class (e.g. _MessageStreamManager strips to
    # MessageStreamManager, matching the SDK attribute _MessageStreamManager__api_request).
    def __init__(
        self,
        tracer: trace_api.Tracer,
        span_name: str,
        manager_class: "Type[_MessageStreamManager]",
        config: Optional[TraceConfig] = None,
    ) -> None:
        super().__init__(tracer=tracer, span_name=span_name, config=config)
        self._manager_class = manager_class

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if not self._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        config = self._current_config()
        params = self._params(kwargs, config)
        with self._start_as_current_span(
            config,
            params=params,
            attributes=dict(
                chain(
                    get_attributes_from_context(),
                    _get_llm_provider(instance),
                    _get_llm_system(),
                    _get_llm_span_kind(),
                    _get_inputs(kwargs),
                )
            ),
        ) as span:
            try:
                response = wrapped(*args, **kwargs)
            except BaseException as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR))
                span.record_exception(exception)
                span.finish_tracing()
                raise
        return self._manager_class(response, span, params)


class _AsyncMessagesStreamWrapper(_WithTracer):
    def __init__(
        self,
        tracer: trace_api.Tracer,
        span_name: str,
        manager_class: "Type[_AsyncMessageStreamManager]",
        config: Optional[TraceConfig] = None,
    ) -> None:
        super().__init__(tracer=tracer, span_name=span_name, config=config)
        self._manager_class = manager_class

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if not self._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        config = self._current_config()
        params = self._params(kwargs, config)
        with self._start_as_current_span(
            config,
            params=params,
            attributes=dict(
                chain(
                    get_attributes_from_context(),
                    _get_llm_provider(instance),
                    _get_llm_system(),
                    _get_llm_span_kind(),
                    _get_inputs(kwargs),
                )
            ),
        ) as span:
            try:
                response = wrapped(*args, **kwargs)
            except BaseException as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR))
                span.record_exception(exception)
                span.finish_tracing()
                raise
        return self._manager_class(response, span, params)


# Sync stream manager proxies.
# These proxy the SDK's MessageStreamManager, intercept the raw HTTP stream for
# span accumulation via _RawStreamInterceptor, and return the real MessageStream
# so callers have full access to .text_stream, .get_final_message(), etc.


class _MessageStreamManager(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    __slots__ = ("_self_with_span", "_self_params", "_self_interceptor", "_self_message_stream")

    def __init__(
        self,
        manager: "MessageStreamManager",
        with_span: _WithSpan,
        params: _Params,
    ) -> None:
        super().__init__(manager)
        self._self_with_span = with_span
        self._self_params = params
        self._self_interceptor: Optional[_RawStreamInterceptor] = None
        self._self_message_stream: Any = None

    def __enter__(self) -> Any:
        try:
            # the request is sent here, after stream() has returned, and anthropic>=1.8.0
            # prepares its body here, so the params are made current again for the body
            # preparation wrapper, and the span is made current for the request, see _sdk_spans
            with self._self_params, _sending_request_of(self._self_with_span.span):
                message_stream = self.__wrapped__.__enter__()
        except BaseException as exception:
            # a failed request never reaches __exit__, so the span has to be finished here
            self._self_with_span.set_status(
                trace_api.Status(trace_api.StatusCode.ERROR, str(exception))
            )
            self._self_with_span.record_exception(exception)
            self._self_with_span.finish_tracing()
            raise
        interceptor = _RawStreamInterceptor(
            message_stream._raw_stream, self._self_with_span, message_stream
        )
        message_stream._raw_stream = interceptor
        self._self_interceptor = interceptor
        self._self_message_stream = message_stream
        return message_stream

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Any,
    ) -> None:
        if self._self_interceptor is not None:
            self._self_interceptor._finish_tracing()
        if self._self_message_stream is not None:
            self._self_message_stream.close()


class _BetaMessageStreamManager(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    __slots__ = ("_self_with_span", "_self_params", "_self_interceptor", "_self_message_stream")

    def __init__(
        self,
        manager: "BetaMessageStreamManager",
        with_span: _WithSpan,
        params: _Params,
    ) -> None:
        super().__init__(manager)
        self._self_with_span = with_span
        self._self_params = params
        self._self_interceptor: Optional[_RawStreamInterceptor] = None
        self._self_message_stream: Any = None

    def __enter__(self) -> Any:
        try:
            # the request is sent here, after stream() has returned, and anthropic>=1.8.0
            # prepares its body here, so the params are made current again for the body
            # preparation wrapper, and the span is made current for the request, see _sdk_spans
            with self._self_params, _sending_request_of(self._self_with_span.span):
                message_stream = self.__wrapped__.__enter__()
        except BaseException as exception:
            # a failed request never reaches __exit__, so the span has to be finished here
            self._self_with_span.set_status(
                trace_api.Status(trace_api.StatusCode.ERROR, str(exception))
            )
            self._self_with_span.record_exception(exception)
            self._self_with_span.finish_tracing()
            raise
        interceptor = _RawStreamInterceptor(
            message_stream._raw_stream, self._self_with_span, message_stream
        )
        message_stream._raw_stream = interceptor
        self._self_interceptor = interceptor
        self._self_message_stream = message_stream
        return message_stream

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Any,
    ) -> None:
        if self._self_interceptor is not None:
            self._self_interceptor._finish_tracing()
        if self._self_message_stream is not None:
            self._self_message_stream.close()


# Async stream manager proxies.


class _AsyncMessageStreamManager(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    __slots__ = ("_self_with_span", "_self_params", "_self_interceptor", "_self_message_stream")

    def __init__(
        self,
        manager: "AsyncMessageStreamManager",
        with_span: _WithSpan,
        params: _Params,
    ) -> None:
        super().__init__(manager)
        self._self_with_span = with_span
        self._self_params = params
        self._self_interceptor: Optional[_RawStreamInterceptor] = None
        self._self_message_stream: Any = None

    async def __aenter__(self) -> Any:
        try:
            # the request is sent here, after stream() has returned, and anthropic>=1.8.0
            # prepares its body here, so the params are made current again for the body
            # preparation wrapper, and the span is made current for the request, see _sdk_spans
            with self._self_params, _sending_request_of(self._self_with_span.span):
                message_stream = await self.__wrapped__.__aenter__()
        except BaseException as exception:
            # a failed request never reaches __exit__, so the span has to be finished here
            self._self_with_span.set_status(
                trace_api.Status(trace_api.StatusCode.ERROR, str(exception))
            )
            self._self_with_span.record_exception(exception)
            self._self_with_span.finish_tracing()
            raise
        interceptor = _RawStreamInterceptor(
            message_stream._raw_stream, self._self_with_span, message_stream
        )
        message_stream._raw_stream = interceptor
        self._self_interceptor = interceptor
        self._self_message_stream = message_stream
        return message_stream

    async def __aexit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Any,
    ) -> None:
        if self._self_interceptor is not None:
            self._self_interceptor._finish_tracing()
        if self._self_message_stream is not None:
            await self._self_message_stream.close()


class _BetaAsyncMessageStreamManager(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    __slots__ = ("_self_with_span", "_self_params", "_self_interceptor", "_self_message_stream")

    def __init__(
        self,
        manager: "BetaAsyncMessageStreamManager",
        with_span: _WithSpan,
        params: _Params,
    ) -> None:
        super().__init__(manager)
        self._self_with_span = with_span
        self._self_params = params
        self._self_interceptor: Optional[_RawStreamInterceptor] = None
        self._self_message_stream: Any = None

    async def __aenter__(self) -> Any:
        try:
            # the request is sent here, after stream() has returned, and anthropic>=1.8.0
            # prepares its body here, so the params are made current again for the body
            # preparation wrapper, and the span is made current for the request, see _sdk_spans
            with self._self_params, _sending_request_of(self._self_with_span.span):
                message_stream = await self.__wrapped__.__aenter__()
        except BaseException as exception:
            # a failed request never reaches __exit__, so the span has to be finished here
            self._self_with_span.set_status(
                trace_api.Status(trace_api.StatusCode.ERROR, str(exception))
            )
            self._self_with_span.record_exception(exception)
            self._self_with_span.finish_tracing()
            raise
        interceptor = _RawStreamInterceptor(
            message_stream._raw_stream, self._self_with_span, message_stream
        )
        message_stream._raw_stream = interceptor
        self._self_interceptor = interceptor
        self._self_message_stream = message_stream
        return message_stream

    async def __aexit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Any,
    ) -> None:
        if self._self_interceptor is not None:
            self._self_interceptor._finish_tracing()
        if self._self_message_stream is not None:
            await self._self_message_stream.close()


@_stop_on_exception
def _get_inputs(arguments: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    # as JSON, so e.g. response blocks passed back as input are dumped rather than repr'd
    yield INPUT_VALUE, safe_json_dumps(_to_jsonable(_get_request_params(arguments)))
    yield INPUT_MIME_TYPE, JSON


@_stop_on_exception
def _get_outputs(response: "BaseModel") -> Iterator[Tuple[str, Any]]:
    yield OUTPUT_VALUE, _dump_json(response)
    yield OUTPUT_MIME_TYPE, JSON


@_stop_on_exception
def _get_llm_tools(tools: Iterable[ToolUnionParam]) -> Iterator[Tuple[str, Any]]:
    for tool_index, tool_schema in enumerate(tools):
        yield f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}", safe_json_dumps(tool_schema)
        # Custom and server tools carry a name and only custom tools carry a description,
        # while toolsets such as mcp_toolset carry neither. Emit each one present as its own
        # spec attribute (spec/tool_calling.md) so consumers need not parse the schema blob.
        if not isinstance(tool_schema, Mapping):
            continue
        if isinstance(name := tool_schema.get("name"), str) and name:
            yield f"{LLM_TOOLS}.{tool_index}.{TOOL_NAME}", name
        if isinstance(description := tool_schema.get("description"), str) and description:
            yield f"{LLM_TOOLS}.{tool_index}.{TOOL_DESCRIPTION}", description


@_stop_on_exception
def _get_llm_span_kind() -> Iterator[Tuple[str, Any]]:
    yield OPENINFERENCE_SPAN_KIND, LLM


# The base classes of the clients of the platforms that host Claude, by name, so that none of
# their modules, some of which need optional dependencies, has to be imported to check them.
_PLATFORM_CLIENT_PROVIDERS = {
    "BaseBedrockClient": OpenInferenceLLMProviderValues.AWS.value,
    "BaseMantleClient": OpenInferenceLLMProviderValues.AWS.value,  # Bedrock Mantle
    "AnthropicAWS": OpenInferenceLLMProviderValues.AWS.value,  # Claude Platform on AWS
    "AsyncAnthropicAWS": OpenInferenceLLMProviderValues.AWS.value,
    "BaseVertexClient": OpenInferenceLLMProviderValues.GOOGLE.value,
    "BaseGoogleCloudClient": OpenInferenceLLMProviderValues.GOOGLE.value,  # on Google Cloud
    "BaseFoundryClient": OpenInferenceLLMProviderValues.AZURE.value,  # Microsoft Foundry
}


@_stop_on_exception
def _get_llm_provider(instance: Any = None) -> Iterator[Tuple[str, Any]]:
    """
    The provider hosting the model, from the client the resource `instance` belongs to.
    """
    client = getattr(instance, "_client", None)
    for cls in type(client).__mro__:
        if (provider := _PLATFORM_CLIENT_PROVIDERS.get(cls.__name__)) and cls.__module__.startswith(
            "anthropic."
        ):
            yield LLM_PROVIDER, provider
            return
    yield LLM_PROVIDER, LLM_PROVIDER_ANTHROPIC


@_stop_on_exception
def _get_llm_system() -> Iterator[Tuple[str, Any]]:
    yield LLM_SYSTEM, LLM_SYSTEM_ANTHROPIC


@_stop_on_exception
def _get_llm_token_counts(usage: "Usage") -> Iterator[Tuple[str, Any]]:
    yield from _get_token_counts(usage)


@_stop_on_exception
def _get_llm_token_counts_from_response(message: "Message") -> Iterator[Tuple[str, Any]]:
    yield from _get_token_counts(message.usage)


@_stop_on_exception
def _get_llm_model_name_from_input(arguments: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    if model_name := arguments.get("model"):
        yield LLM_MODEL_NAME, model_name
        yield LLM_REQUEST_MODEL_NAME, model_name


@_stop_on_exception
def _get_llm_model_name_from_response(message: "Message") -> Iterator[Tuple[str, Any]]:
    if model_name := message.model:
        yield LLM_MODEL_NAME, model_name
        yield LLM_RESPONSE_MODEL_NAME, model_name


@_stop_on_exception
def _get_llm_input_messages(
    messages: Iterable[MessageParam],
    system: str | Iterable[TextBlockParam] | None = None,
    hide_images: bool = False,
) -> Iterator[Tuple[str, Any]]:
    """
    Extracts the messages from the chat response.

    The Anthropic Messages API takes `system` as a separate top-level parameter
    rather than as a system role entry in `messages`. When provided, prepend a
    synthetic system message so OI consumers see system content in
    LLM_INPUT_MESSAGES alongside user/assistant turns.

    The system message comes first, and each message is guarded individually, so a failure on
    one message keeps the indices of, and does not drop, the others.
    """
    if system:
        yield from _attributes_or_nothing(_get_llm_input_system_message, system, hide_images)
    i = 1 if system else 0
    for message in messages:
        content = _get(message, "content")
        blocks = (
            list(content) if not isinstance(content, str) and isinstance(content, Iterable) else []
        )
        if blocks:
            # Reuse the materialized content so one-shot SDK iterables are not consumed twice.
            message = message.copy()
            message["content"] = blocks
        tool_results = [block for block in blocks if _get(block, "type") == "tool_result"]
        # Each result needs its own message so parallel tool results cannot overwrite one another.
        # Anthropic requires tool results before the remaining content of a user message.
        for block in tool_results:
            yield f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_ROLE}", "tool"
            yield from _get_message_contents_attributes(
                f"{LLM_INPUT_MESSAGES}.{i}", [block], hide_images
            )
            i += 1
        if tool_results:
            remaining = [block for block in blocks if _get(block, "type") != "tool_result"]
            if not remaining:
                continue
            message["content"] = remaining
        yield from _attributes_or_nothing(_get_llm_input_message, i, message, hide_images)
        i += 1


def _get_llm_input_system_message(
    system: str | Iterable[TextBlockParam],
    hide_images: bool = False,
) -> Iterator[Tuple[str, Any]]:
    yield f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}", "system"
    if isinstance(system, str):
        yield f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}", system
        return
    yield from _get_message_contents_attributes(f"{LLM_INPUT_MESSAGES}.0", system, hide_images)


def _get_llm_input_message(
    i: int, message: MessageParam, hide_images: bool = False
) -> Iterator[Tuple[str, Any]]:
    if role := _require(message, "role"):
        yield f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_ROLE}", role
    if content := _require(message, "content"):
        if isinstance(content, str):
            yield f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_CONTENT}", content
            return
        yield from _get_message_contents_attributes(
            f"{LLM_INPUT_MESSAGES}.{i}", content, hide_images
        )


@_stop_on_exception
def _get_metadata(message: Message, span: _WithSpan) -> Iterator[Tuple[str, Any]]:
    yield from _get_metadata_attributes(
        message, span.context_metadata, span.config, span.request_messages
    )


@_stop_on_exception
def _get_output_messages(response: Message) -> Iterator[Tuple[str, Any]]:
    """
    Extracts the tool call information from the response
    """
    yield from _get_output_message_attributes(response)


CHAIN = OpenInferenceSpanKindValues.CHAIN.value
EMBEDDING = OpenInferenceSpanKindValues.EMBEDDING.value
LLM = OpenInferenceSpanKindValues.LLM.value
RETRIEVER = OpenInferenceSpanKindValues.RETRIEVER.value

JSON = OpenInferenceMimeTypeValues.JSON.value
TEXT = OpenInferenceMimeTypeValues.TEXT.value

DOCUMENT_CONTENT = DocumentAttributes.DOCUMENT_CONTENT
DOCUMENT_ID = DocumentAttributes.DOCUMENT_ID
DOCUMENT_SCORE = DocumentAttributes.DOCUMENT_SCORE
DOCUMENT_METADATA = DocumentAttributes.DOCUMENT_METADATA
EMBEDDING_EMBEDDINGS = SpanAttributes.EMBEDDING_EMBEDDINGS
EMBEDDING_MODEL_NAME = SpanAttributes.EMBEDDING_MODEL_NAME
EMBEDDING_TEXT = EmbeddingAttributes.EMBEDDING_TEXT
EMBEDDING_VECTOR = EmbeddingAttributes.EMBEDDING_VECTOR
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_REQUEST_MODEL_NAME = SpanAttributes.LLM_REQUEST_MODEL_NAME
LLM_RESPONSE_MODEL_NAME = SpanAttributes.LLM_RESPONSE_MODEL_NAME
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROMPT_TEMPLATE = SpanAttributes.LLM_PROMPT_TEMPLATE
LLM_PROMPT_TEMPLATE_VARIABLES = SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES
LLM_PROMPT_TEMPLATE_VERSION = SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION
LLM_TOOLS = SpanAttributes.LLM_TOOLS
IMAGE_URL = ImageAttributes.IMAGE_URL
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENT_IMAGE = MessageContentAttributes.MESSAGE_CONTENT_IMAGE
MESSAGE_CONTENT_SIGNATURE = MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE
MESSAGE_CONTENT_DATA = MessageContentAttributes.MESSAGE_CONTENT_DATA
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID
METADATA = SpanAttributes.METADATA
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
RETRIEVAL_DOCUMENTS = SpanAttributes.RETRIEVAL_DOCUMENTS
SESSION_ID = SpanAttributes.SESSION_ID
TAG_TAGS = SpanAttributes.TAG_TAGS
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
TOOL_NAME = ToolAttributes.TOOL_NAME
TOOL_DESCRIPTION = ToolAttributes.TOOL_DESCRIPTION
USER_ID = SpanAttributes.USER_ID
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_PROVIDER_ANTHROPIC = OpenInferenceLLMProviderValues.ANTHROPIC.value
LLM_SYSTEM_ANTHROPIC = OpenInferenceLLMSystemValues.ANTHROPIC.value


def _get_chain_span_kind() -> Iterator[Tuple[str, AttributeValue]]:
    yield OPENINFERENCE_SPAN_KIND, CHAIN


def _get_tool_definition(tool: Any) -> Any:
    """The definition of a runnable tool as it is sent to the API, else the tool unchanged."""
    if callable(to_dict := getattr(tool, "to_dict", None)):
        try:
            return to_dict()
        except Exception:
            logger.exception("Failed to get the definition of a tool.")
    return tool


def _set_tool_output(span: trace_api.Span, result: Any) -> None:
    if result is None:
        return
    if isinstance(result, (dict, list)):
        span.set_attribute(OUTPUT_VALUE, safe_json_dumps(result))
        span.set_attribute(OUTPUT_MIME_TYPE, JSON)
    else:
        span.set_attribute(OUTPUT_VALUE, str(result))
        span.set_attribute(OUTPUT_MIME_TYPE, TEXT)


def _set_tool_error(span: trace_api.Span, exception: Exception) -> None:
    span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
    span.record_exception(exception)


class _ToolWrapper(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    """Traces each invocation of a runnable tool with a TOOL span."""

    __slots__ = ("_self_owner",)

    def __init__(self, tool: Any, owner: _WithTracer) -> None:
        super().__init__(tool)
        # the wrapper of the runner, which has the tracer and says if it is still instrumented
        self._self_owner = owner

    def _get_attributes(self, args: Tuple[Any, ...], kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        tool = self.__wrapped__
        attributes: Dict[str, Any] = {
            OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
            SpanAttributes.TOOL_NAME: getattr(tool, "name", "tool"),
        }
        try:
            definition = _get_tool_definition(tool)
            if isinstance(definition, Mapping):
                if description := definition.get("description"):
                    attributes[SpanAttributes.TOOL_DESCRIPTION] = description
                # the definition of the parameters, not the arguments of the invocation, which
                # are only recorded as the input and so are masked with it
                if input_schema := definition.get("input_schema"):
                    attributes[SpanAttributes.TOOL_PARAMETERS] = safe_json_dumps(input_schema)
            if input_args := (args[0] if args else kwargs):
                attributes[INPUT_VALUE] = safe_json_dumps(input_args)
                attributes[INPUT_MIME_TYPE] = JSON
        except Exception:
            logger.exception("Failed to get the attributes of a tool span.")
        return attributes

    def _start_span(self, args: Tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        # the exception is recorded by the caller, not by the tracer, to record it only once
        return self._self_owner._tracer.start_as_current_span(
            name=self.name,
            attributes=self._get_attributes(args, kwargs),
            record_exception=False,
            set_status_on_exception=False,
        )

    def call(self, *args: Any, **kwargs: Any) -> Any:
        owner = self._self_owner
        if not owner._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return self.__wrapped__.call(*args, **kwargs)
        if inspect.iscoroutinefunction(self.__wrapped__.call):
            return self._acall(*args, **kwargs)
        with self._start_span(args, kwargs) as span:
            try:
                result = self.__wrapped__.call(*args, **kwargs)
            except Exception as exception:
                _set_tool_error(span, exception)
                raise
            _set_tool_output(span, result)
            span.set_status(trace_api.Status(trace_api.StatusCode.OK))
            return result

    async def _acall(self, *args: Any, **kwargs: Any) -> Any:
        with self._start_span(args, kwargs) as span:
            try:
                result = await self.__wrapped__.call(*args, **kwargs)
            except Exception as exception:
                _set_tool_error(span, exception)
                raise
            _set_tool_output(span, result)
            span.set_status(trace_api.Status(trace_api.StatusCode.OK))
            return result


@_stop_on_exception
def _get_tool_runner_output(item: Any) -> Iterator[Tuple[str, Any]]:
    """The output of a tool runner from the last item it yielded: a message or a stream of one."""
    message = getattr(item, "current_message_snapshot", item)
    if hasattr(message, "content"):
        yield from _get_output_messages(message)
    if hasattr(message, "model_dump_json"):
        yield from _get_outputs(message)


class _ToolRunnerSpan:
    """
    The span of a tool runner, started with the runner's first step, in the context that the
    runner is consumed in, like the spans of the steps. It is held by the runner's proxy and by
    a finalizer that ends the span if the proxy is collected before the runner is done, so it
    must not refer to the proxy.
    """

    __slots__ = ("_start", "_span", "_with_span", "_last_item", "_done")

    def __init__(self, start: Callable[[], Optional[trace_api.Span]]) -> None:
        self._start = start
        self._done = False
        self._span: Optional[trace_api.Span] = None
        self._with_span: Optional[_WithSpan] = None
        self._last_item: Any = None

    @property
    def span(self) -> Optional[trace_api.Span]:
        """The span to make current for a step, started if need be; None once it is ended."""
        if self._done:
            return None
        if self._with_span is None:
            try:
                self._span = self._start()
            except Exception:
                logger.exception("Failed to start the span of a tool runner.")
            self._with_span = _WithSpan(span=self._span or INVALID_SPAN)
            if self._span is None:
                self._done = True
        return self._span

    def yielded(self, item: Any) -> None:
        self._last_item = item

    def finish(self, result: Any = None, exception: Optional[BaseException] = None) -> None:
        """Ends the span, once."""
        self._done = True
        if self._with_span is None or self._with_span.is_finished:
            return
        try:
            if exception is not None:
                self._with_span.set_status(
                    trace_api.Status(trace_api.StatusCode.ERROR, str(exception))
                )
                if isinstance(exception, Exception):
                    self._with_span.record_exception(exception)
                self._with_span.finish_tracing()
            else:
                last = result if result is not None else self._last_item
                self._with_span.finish_tracing(
                    status=trace_api.Status(trace_api.StatusCode.OK),
                    extra_attributes=dict(_get_tool_runner_output(last)) if last else None,
                )
        except Exception:
            logger.exception("Failed to finish the span of a tool runner.")

    def finish_abandoned(self) -> None:
        """Ends the span of a runner that is closed or collected before it is done."""
        self._done = True
        if self._with_span is None or self._with_span.is_finished:
            return
        try:
            self._with_span.finish_tracing()
        except Exception:
            logger.exception("Failed to end the span of an abandoned tool runner.")


class _BetaToolRunnerProxy(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    """
    Proxies a tool runner. The span of the runner is current only while the runner runs a step,
    when the model is called and the tools are run, so that nothing outside the runner is its
    child, and it is ended when the runner is done, fails, is closed or is collected.
    """

    __slots__ = ("_self_state",)

    def __init__(self, runner: Any, state: _ToolRunnerSpan) -> None:
        super().__init__(runner)
        self._self_state = state
        weakref.finalize(self, state.finish_abandoned)

    def _step(self) -> AbstractContextManager[Any]:
        span = self._self_state.span
        return nullcontext() if span is None else _running_step_of(span)

    def generate_tool_call_response(self, *args: Any, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self.__wrapped__.generate_tool_call_response):
            return self._generate_tool_call_response_async(*args, **kwargs)
        with self._step():
            return self.__wrapped__.generate_tool_call_response(*args, **kwargs)

    async def _generate_tool_call_response_async(self, *args: Any, **kwargs: Any) -> Any:
        with self._step():
            return await self.__wrapped__.generate_tool_call_response(*args, **kwargs)

    def until_done(self, *args: Any, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self.__wrapped__.until_done):
            return self._until_done_async(*args, **kwargs)
        try:
            with self._step():
                result = self.__wrapped__.until_done(*args, **kwargs)
        except BaseException as exc:
            self._self_state.finish(exception=exc)
            raise
        self._self_state.finish(result=result)
        return result

    async def _until_done_async(self, *args: Any, **kwargs: Any) -> Any:
        try:
            with self._step():
                result = await self.__wrapped__.until_done(*args, **kwargs)
        except BaseException as exc:
            self._self_state.finish(exception=exc)
            raise
        self._self_state.finish(result=result)
        return result

    def close(self, *args: Any, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self.__wrapped__.close):
            return self._close_async(*args, **kwargs)
        try:
            return self.__wrapped__.close(*args, **kwargs)
        finally:
            self._self_state.finish_abandoned()

    async def _close_async(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self.__wrapped__.close(*args, **kwargs)
        finally:
            self._self_state.finish_abandoned()

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        try:
            with self._step():
                item = self.__wrapped__.__next__()
        except StopIteration:
            self._self_state.finish()
            raise
        except BaseException as exc:
            self._self_state.finish(exception=exc)
            raise
        self._self_state.yielded(item)
        return item

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        try:
            with self._step():
                item = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._self_state.finish()
            raise
        except BaseException as exc:
            self._self_state.finish(exception=exc)
            raise
        self._self_state.yielded(item)
        return item


class _BetaToolRunnerWrapper(_WithTracer):
    """
    Wrapper for beta.messages.tool_runner, sync and async, which returns the runner without
    making a request. The runner calls the model and the tools as it is consumed, so its CHAIN
    span has the LLM spans and the TOOL spans as children.
    """

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if not self._active or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        modified_kwargs = dict(kwargs)
        inputs = dict(kwargs)
        # Only a sequence is read here, since the SDK reads the tools more than once. A one-shot
        # iterable or a toolset is passed on as it is, with no TOOL spans and no tools in the
        # input, so that tracing does not change what the SDK does with it.
        if isinstance(tools := kwargs.get("tools"), Sequence) and not isinstance(tools, str):
            inputs["tools"] = [_get_tool_definition(tool) for tool in tools]
            modified_kwargs["tools"] = [
                _ToolWrapper(tool, self) if hasattr(tool, "call") else tool for tool in tools
            ]
        else:
            inputs.pop("tools", None)
        provider = dict(_get_llm_provider(instance))

        def start() -> Optional[trace_api.Span]:
            if not self._active:  # uninstrumented since the runner was made
                return None
            return self._tracer.start_span(
                name=self._span_name,
                record_exception=False,
                set_status_on_exception=False,
                attributes=dict(
                    chain(
                        get_attributes_from_context(),
                        provider.items(),
                        _get_llm_system(),
                        _get_chain_span_kind(),
                        _get_inputs(inputs),
                    )
                ),
            )

        # the span is not started here: the runner makes no request until it is consumed
        return _BetaToolRunnerProxy(wrapped(*args, **modified_kwargs), _ToolRunnerSpan(start))
