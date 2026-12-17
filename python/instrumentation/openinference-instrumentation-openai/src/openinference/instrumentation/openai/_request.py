import logging
from abc import ABC
from contextlib import contextmanager
from itertools import chain
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    Tuple,
)

import anyio
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from opentelemetry.trace import INVALID_SPAN
from opentelemetry.util.types import AttributeValue
from typing_extensions import TypeAlias

from openinference.instrumentation import (
    TraceConfig,
    get_attributes_from_context,
    get_current_trace_config,
    infer_llm_provider_from_host,
)
from openinference.instrumentation.openai._image_utils import (
    get_attributes_from_image_files,
    redact_images_from_request_parameters,
)
from openinference.instrumentation.openai._request_attributes_extractor import (
    _RequestAttributesExtractor,
)
from openinference.instrumentation.openai._response_accumulator import (
    _ChatCompletionAccumulator,
    _CompletionAccumulator,
    _ImagesAccumulator,
    _ResponsesAccumulator,
)
from openinference.instrumentation.openai._response_attributes_extractor import (
    _ResponseAttributesExtractor,
)
from openinference.instrumentation.openai._stream import _ResponseAccumulator, _Stream
from openinference.instrumentation.openai._utils import (
    _as_input_attributes,
    _as_output_attributes,
    _finish_tracing,
    _get_decision_type,
    _get_failed_response_status,
    _io_value_and_type,
    _without_generated_image_results,
)
from openinference.instrumentation.openai._with_span import _WithSpan
from openinference.semconv.trace import (
    OpenInferenceDecisionSystemValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

__all__ = (
    "_Request",
    "_AsyncRequest",
)


logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _WithTracer(ABC):
    def __init__(self, tracer: trace_api.Tracer, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._tracer = tracer

    def _current_trace_config(self) -> Optional[TraceConfig]:
        """The tracer's config with any active ``using_trace_config`` override applied."""
        config = getattr(self._tracer, "_self_config", None)
        return get_current_trace_config(config) if isinstance(config, TraceConfig) else None

    @contextmanager
    def _start_as_current_span(
        self,
        span_name: str,
        attributes: Iterable[Tuple[str, AttributeValue]],
        context_attributes: Iterable[Tuple[str, AttributeValue]],
        extra_attributes: Iterable[Tuple[str, AttributeValue]],
    ) -> Iterator[_WithSpan]:
        # Because OTEL has a default limit of 128 attributes, we split our attributes into
        # two tiers, where the addition of "extra_attributes" is deferred until the end
        # and only after the "attributes" are added.
        try:
            span = self._tracer.start_span(name=span_name, attributes=dict(attributes))
        except Exception:
            logger.exception("Failed to start span")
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
                extra_attributes=dict(extra_attributes),
            )


_RequestParameters: TypeAlias = Mapping[str, Any]


class _WithOpenAI(ABC):
    __slots__ = (
        "_openai",
        "_stream_types",
        "_decision_type",
        "_request_attributes_extractor",
        "_response_attributes_extractor",
        "_response_accumulator_factories",
    )

    def __init__(self, openai: ModuleType, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._openai = openai
        self._stream_types = (openai.Stream, openai.AsyncStream)
        # The Decisions API (`client.decisions.create`) was added in openai 3.26.0. Older
        # SDKs have no `Decision` type, in which case nothing can match it.
        self._decision_type: Optional[type] = _get_decision_type(openai)
        self._request_attributes_extractor = _RequestAttributesExtractor(openai=openai)
        self._response_attributes_extractor = _ResponseAttributesExtractor(openai=openai)

        def responses_accumulator(request_parameters: _RequestParameters, hide_inputs: bool) -> Any:
            return _ResponsesAccumulator(
                request_parameters=request_parameters,
                chat_completion_type=openai.types.responses.response.Response,
                response_attributes_extractor=self._response_attributes_extractor,
                hide_inputs=hide_inputs,
            )

        # Each factory takes the request parameters and whether `hide_inputs` is set.
        self._response_accumulator_factories: Mapping[
            type, Callable[[_RequestParameters, bool], _ResponseAccumulator]
        ] = {
            openai.types.Completion: lambda request_parameters, _: _CompletionAccumulator(
                request_parameters=request_parameters,
                completion_type=openai.types.Completion,
                response_attributes_extractor=self._response_attributes_extractor,
            ),
            openai.types.chat.ChatCompletion: lambda request_parameters, _: (
                _ChatCompletionAccumulator(
                    request_parameters=request_parameters,
                    chat_completion_type=openai.types.chat.ChatCompletion,
                    response_attributes_extractor=self._response_attributes_extractor,
                )
            ),
            openai.types.responses.response.Response: responses_accumulator,
            openai.types.ImagesResponse: lambda request_parameters, _: _ImagesAccumulator(),
        }

    def _is_decision(self, cast_to: type) -> bool:
        return self._decision_type is not None and cast_to is self._decision_type

    def _get_span_kind(self, cast_to: type) -> str:
        if cast_to is self._openai.types.CreateEmbeddingResponse:
            return OpenInferenceSpanKindValues.EMBEDDING.value
        if self._is_decision(cast_to):
            return OpenInferenceSpanKindValues.DECISION.value
        return OpenInferenceSpanKindValues.LLM.value

    def _get_attributes_from_instance(
        self,
        instance: Any,
        cast_to: type,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if (
            not (base_url := getattr(instance, "base_url", None))
            or not (host := getattr(base_url, "host", None))
            or not isinstance(host, str)
        ):
            return
        # The host is recorded for every call, so a span shows which endpoint it went to
        # (e.g. a gateway or self-hosted proxy) even when no provider can be inferred from it.
        # Only the host and port are recorded: the path and query can carry tenant identifiers.
        yield SERVER_ADDRESS, host
        if port := _get_port(base_url):
            yield SERVER_PORT, port
        if provider := infer_llm_provider_from_host(host):
            # DECISION spans identify the model under `decision.*` rather than `llm.*`, so
            # decision model usage is not counted as LLM usage. The well-known values are
            # shared between the two namespaces, so the inferred value carries over as is.
            # See https://github.com/Arize-ai/openinference/blob/main/spec/spans/decision.md
            if self._is_decision(cast_to):
                yield SpanAttributes.DECISION_PROVIDER, provider.value
            else:
                yield SpanAttributes.LLM_PROVIDER, provider.value

    def _get_attributes_from_request(
        self,
        cast_to: type,
        request_parameters: Mapping[str, Any],
        request_files: Any = None,
        image_file_attributes: Optional[Iterable[Tuple[str, AttributeValue]]] = None,
        extract_image_files: bool = True,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        yield SpanAttributes.OPENINFERENCE_SPAN_KIND, self._get_span_kind(cast_to=cast_to)
        if self._is_decision(cast_to):
            yield SpanAttributes.DECISION_SYSTEM, OpenInferenceDecisionSystemValues.OPENAI.value
        else:
            yield SpanAttributes.LLM_SYSTEM, OpenInferenceLLMSystemValues.OPENAI.value
        try:
            # Get the configuration from the tracer to check image hiding settings
            if TYPE_CHECKING:
                assert isinstance(self, _WithTracer)
            config = self._current_trace_config()

            # Apply image redaction if configured
            hide_inputs = bool(config and getattr(config, "hide_inputs", False))
            hide_images = bool(config and getattr(config, "hide_input_images", False))
            max_length = int(getattr(config, "base64_image_max_length", 0) if config else 0)

            if hide_images or (config and max_length > 0):
                # Redact images if hide_input_images=True OR if base64_image_max_length is set
                processed_params = redact_images_from_request_parameters(
                    dict(request_parameters),
                    hide_input_images=hide_images,
                    base64_image_max_length=max_length,
                )
            else:
                processed_params = dict(request_parameters)

            yield from _as_input_attributes(
                _io_value_and_type(_without_generated_image_results(processed_params))
            )
            if (
                extract_image_files
                and cast_to is self._openai.types.ImagesResponse
                and not hide_inputs
                and not hide_images
            ):
                yield from (
                    image_file_attributes
                    if image_file_attributes is not None
                    else get_attributes_from_image_files(
                        request_files, _max_data_url_length(config)
                    )
                )
        except Exception:
            logger.exception(
                f"Failed to get input attributes from request parameters of "
                f"type {type(request_parameters)}"
            )

    def _get_extra_attributes_from_request(
        self,
        cast_to: type,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # Secondary attributes should be added after input and output to ensure
        # that input and output are not dropped if there are too many attributes.
        try:
            if TYPE_CHECKING:
                assert isinstance(self, _WithTracer)
            config = self._current_trace_config()
            # Masking redacts images only under the attribute keys of images, so an image that the
            # extractors record elsewhere, e.g. inside a tool output serialized as message content,
            # is redacted before they see it. With a blob uploader, an oversized image under an
            # image key is uploaded by the masking instead, so only hidden images are redacted here.
            hide_images = bool(config and getattr(config, "hide_input_images", False))
            max_length = _max_data_url_length(config)
            if hide_images or (max_length is not None and max_length > 0):
                request_parameters = redact_images_from_request_parameters(
                    dict(request_parameters),
                    hide_input_images=hide_images,
                    base64_image_max_length=max_length or 0,
                )
            yield from self._request_attributes_extractor.get_attributes_from_request(
                cast_to=cast_to,
                request_parameters=request_parameters,
            )
        except Exception:
            logger.exception(
                f"Failed to get extra attributes from request options of "
                f"type {type(request_parameters)}"
            )

    def _is_streaming(self, response: Any) -> bool:
        return isinstance(response, self._stream_types)

    def _parsing_runs_caller_code(self, response: Any) -> bool:
        """
        Parsing a raw response applies the request's post_parser, which is caller code: e.g.
        `chat.completions.parse()` and `responses.parse()` set one to validate the answer against
        the caller's pydantic model. It must only run when the caller parses the response itself.
        """
        post_parser = getattr(getattr(response, "_options", None), "post_parser", None)
        return post_parser is not None and not isinstance(post_parser, self._openai.NotGiven)

    def _finalize_response(
        self,
        response: Any,
        with_span: _WithSpan,
        cast_to: type,
        request_parameters: Mapping[str, Any],
    ) -> Any:
        """
        Monkey-patch the response object to trace the stream, or finish tracing if the response is
        not a stream.
        """

        if TYPE_CHECKING:
            assert isinstance(self, _WithTracer)
        config = self._current_trace_config()
        hide_inputs = bool(config and getattr(config, "hide_inputs", False))
        # `.with_streaming_response` on the async client returns an `AsyncAPIResponse`, whose
        # `.parse()` is a coroutine. `_AsyncRequest` awaits it before calling this method, and the
        # parsed result is cached in `._parsed_by_type`, so it must not be called again here.
        is_async_response = isinstance(response, self._openai.AsyncAPIResponse)
        # On the sync client, `.with_streaming_response` returns an `APIResponse` whose binary body
        # (e.g. a file or speech download) is left unread so the caller can stream it, as on the
        # async client. `.parse()` would read the whole body into memory first.
        is_unread_binary = (
            isinstance(response, self._openai.APIResponse)
            and cast_to is self._openai.HttpxBinaryResponseContent
        )
        runs_caller_code = self._parsing_runs_caller_code(response)
        parsed: Any = response
        if (
            not is_async_response
            and not is_unread_binary
            and not runs_caller_code
            and hasattr(response, "parse")
            and callable(response.parse)
        ):
            # `.request()` may be called under `.with_raw_response` and it's necessary to call
            # `.parse()` to get back the usual response types.
            # E.g. see https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/_base_client.py#L518  # noqa: E501
            try:
                parsed = response.parse()
            except Exception:
                logger.exception(f"Failed to parse response of type {type(response)}")
        if (
            self._is_streaming(response)
            or hasattr(
                # FIXME: Ideally we shouldn't rely on a private attribute (but it may be
                # impossible). The assumption here is that calling `.parse()` stores the
                # stream object in `._parsed` and calling `.parse()` again will not
                # overwrite the monkey-patched version.
                # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/_response.py#L65  # noqa: E501
                response,
                "_parsed",
            )
            # Note that we must have called `.parse()` beforehand, otherwise `._parsed` is None.
            and self._is_streaming(response._parsed)
            or hasattr(response, "_parsed_by_type")
            and hasattr(response._parsed_by_type, "get")
            and self._is_streaming(response._parsed_by_type.get(cast_to))
        ):
            # For streaming, we need an (optional) accumulator to process each chunk iteration.
            try:
                response_accumulator_factory = self._response_accumulator_factories.get(cast_to)
                response_accumulator = (
                    response_accumulator_factory(request_parameters, hide_inputs)
                    if response_accumulator_factory
                    else None
                )
            except Exception:
                # Note that cast_to may not be hashable.
                logger.exception(f"Failed to get response accumulator for {cast_to}")
                response_accumulator = None
            if hasattr(response, "_parsed") and self._is_streaming(parsed := response._parsed):
                # Monkey-patch a private attribute assumed to be caching the output of `.parse()`.
                response._parsed = _Stream(
                    stream=parsed,
                    with_span=with_span,
                    response_accumulator=response_accumulator,
                )
                return response
            if (
                hasattr(response, "_parsed_by_type")
                and isinstance(response._parsed_by_type, dict)
                and self._is_streaming(parsed := response._parsed_by_type.get(cast_to))
            ):
                # New in openai v1.8.0. Streaming with .with_raw_response now returns
                # LegacyAPIResponse and caching is done differently.
                # See https://github.com/openai/openai-python/blob/d231d1fa783967c1d3a1db3ba1b52647fff148ac/src/openai/_legacy_response.py#L112-L113  # noqa: E501
                stream = _Stream(
                    stream=parsed,
                    with_span=with_span,
                    response_accumulator=response_accumulator,
                )
                response._parsed_by_type[cast_to] = stream
                if is_async_response:
                    _finish_tracing_on_close(response, stream)
                return response
            return _Stream(
                stream=response,
                with_span=with_span,
                response_accumulator=response_accumulator,
            )
        if runs_caller_code:
            # The caller's own `.parse()` applies the post_parser; the span gets the response
            # parsed without it, which runs no caller code and is not cached on the response.
            try:
                if isinstance(response, self._openai.APIResponse):
                    response.read()
                parsed = response._parse()
            except Exception:
                logger.exception(f"Failed to parse response of type {type(response)}")
                with_span.finish_tracing()
                return response
        elif is_async_response:
            parsed = response._parsed_by_type.get(cast_to)
            if parsed is None:
                # Not parsed (e.g. binary audio, which is left unread so it stays streamed).
                with_span.finish_tracing(status=trace_api.Status(trace_api.StatusCode.OK))
                return response
        elif is_unread_binary:
            with_span.finish_tracing(status=trace_api.Status(trace_api.StatusCode.OK))
            return response
        response_attributes = _ResponseAttributes(
            request_parameters=request_parameters,
            response=parsed,
            response_attributes_extractor=self._response_attributes_extractor,
            hide_inputs=hide_inputs,
        )
        _finish_tracing(
            status=response_attributes.get_status(),
            with_span=with_span,
            has_attributes=response_attributes,
        )
        return response


class _Request(_WithTracer, _WithOpenAI):
    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[type, Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        try:
            cast_to, request_parameters, request_files = _parse_request_args(args)
            # Use consistent span names: "CreateEmbeddings" for embeddings, class name for others
            if cast_to is self._openai.types.CreateEmbeddingResponse:
                span_name = "CreateEmbeddings"
            else:
                # E.g. cast_to = openai.types.chat.ChatCompletion => span_name = "ChatCompletion"
                span_name = cast_to.__name__.split(".")[-1]
        except Exception:
            logger.exception("Failed to parse request args")
            return wrapped(*args, **kwargs)
        with self._start_as_current_span(
            span_name=span_name,
            attributes=chain(
                self._get_attributes_from_instance(instance, cast_to=cast_to),
                self._get_attributes_from_request(
                    cast_to=cast_to,
                    request_parameters=request_parameters,
                    request_files=request_files,
                ),
            ),
            context_attributes=get_attributes_from_context(),
            extra_attributes=self._get_extra_attributes_from_request(
                cast_to=cast_to,
                request_parameters=request_parameters,
            ),
        ) as with_span:
            try:
                response = wrapped(*args, **kwargs)
            except BaseException as exception:
                with_span.record_exception(exception)
                status = trace_api.Status(
                    status_code=trace_api.StatusCode.ERROR,
                    # Follow the format in OTEL SDK for description, see:
                    # https://github.com/open-telemetry/opentelemetry-python/blob/2b9dcfc5d853d1c10176937a6bcaade54cda1a31/opentelemetry-api/src/opentelemetry/trace/__init__.py#L588  # noqa E501
                    description=f"{type(exception).__name__}: {exception}",
                )
                with_span.finish_tracing(status=status)
                raise
            try:
                response = self._finalize_response(
                    response=response,
                    with_span=with_span,
                    cast_to=cast_to,
                    request_parameters=request_parameters,
                )
            except Exception:
                logger.exception(f"Failed to finalize response of type {type(response)}")
                with_span.finish_tracing()
        return response


class _AsyncRequest(_WithTracer, _WithOpenAI):
    async def __call__(
        self,
        wrapped: Callable[..., Awaitable[Any]],
        instance: Any,
        args: Tuple[type, Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)
        try:
            cast_to, request_parameters, request_files = _parse_request_args(args)
            # Use consistent span names: "CreateEmbeddings" for embeddings, class name for others
            if cast_to is self._openai.types.CreateEmbeddingResponse:
                span_name = "CreateEmbeddings"
            else:
                # E.g. cast_to = openai.types.chat.ChatCompletion => span_name = "ChatCompletion"
                span_name = cast_to.__name__.split(".")[-1]
        except Exception:
            logger.exception("Failed to parse request args")
            return await wrapped(*args, **kwargs)
        image_file_attributes: Optional[Tuple[Tuple[str, AttributeValue], ...]] = None
        config = self._current_trace_config()
        if cast_to is self._openai.types.ImagesResponse and not (
            config
            and (
                getattr(config, "hide_inputs", False) or getattr(config, "hide_input_images", False)
            )
        ):
            try:
                image_file_attributes = await anyio.to_thread.run_sync(
                    lambda: tuple(
                        get_attributes_from_image_files(request_files, _max_data_url_length(config))
                    )
                )
            except Exception:
                logger.exception("Failed to extract image file attributes")
        extract_image_files = image_file_attributes is not None
        with self._start_as_current_span(
            span_name=span_name,
            attributes=chain(
                self._get_attributes_from_instance(instance, cast_to=cast_to),
                self._get_attributes_from_request(
                    cast_to=cast_to,
                    request_parameters=request_parameters,
                    request_files=request_files,
                    image_file_attributes=image_file_attributes,
                    extract_image_files=extract_image_files,
                ),
            ),
            context_attributes=get_attributes_from_context(),
            extra_attributes=self._get_extra_attributes_from_request(
                cast_to=cast_to,
                request_parameters=request_parameters,
            ),
        ) as with_span:
            try:
                response = await wrapped(*args, **kwargs)
            except BaseException as exception:
                with_span.record_exception(exception)
                status = trace_api.Status(
                    status_code=trace_api.StatusCode.ERROR,
                    # Follow the format in OTEL SDK for description, see:
                    # https://github.com/open-telemetry/opentelemetry-python/blob/2b9dcfc5d853d1c10176937a6bcaade54cda1a31/opentelemetry-api/src/opentelemetry/trace/__init__.py#L588  # noqa E501
                    description=f"{type(exception).__name__}: {exception}",
                )
                with_span.finish_tracing(status=status)
                raise
            if isinstance(response, self._openai.AsyncAPIResponse) and (
                cast_to is not self._openai.HttpxBinaryResponseContent
            ):
                # Under `.with_streaming_response`, `.parse()` is a coroutine. Awaiting it caches
                # the parsed result (or the stream) on the response, and the caller's own
                # `.parse()` gets it back, as with the sync `.parse()` in `_finalize_response`.
                try:
                    if self._parsing_runs_caller_code(response):
                        # Only the body is read; `_finalize_response` parses it without the
                        # caller's post_parser, which the caller's own `.parse()` applies.
                        await response.read()
                    else:
                        await response.parse()
                except BaseException as exception:
                    # E.g. a body read that fails or is cancelled. The body is consumed by now, so
                    # the caller's own `.parse()` could not raise the original error; re-raise it.
                    with_span.record_exception(exception)
                    with_span.finish_tracing(
                        status=trace_api.Status(
                            status_code=trace_api.StatusCode.ERROR,
                            description=f"{type(exception).__name__}: {exception}",
                        )
                    )
                    raise
            try:
                response = self._finalize_response(
                    response=response,
                    with_span=with_span,
                    cast_to=cast_to,
                    request_parameters=request_parameters,
                )
            except Exception:
                logger.exception(f"Failed to finalize response of type {type(response)}")
                with_span.finish_tracing()
        return response


def _finish_tracing_on_close(response: Any, stream: _Stream) -> None:
    # A caller may read the body with `.iter_lines()` and the like, or not at all, instead of
    # iterating the stream returned by `.parse()`. Closing the response, which leaving
    # `.with_streaming_response` does, then has to end the span.
    close = response.close

    async def close_and_finish() -> None:
        try:
            await close()
        finally:
            stream._finish_tracing(status=None)

    response.close = close_and_finish


def _max_data_url_length(config: Optional[TraceConfig]) -> Optional[int]:
    """
    The longest image data URL that the span can record, past which an upload is redacted without
    being read, or None if there is no such limit. With a blob uploader, a longer URL is uploaded
    rather than redacted, so the upload is read.
    """
    if config is None or getattr(config, "blob_uploader", None) is not None:
        return None
    max_length = getattr(config, "base64_image_max_length", None)
    return max_length if isinstance(max_length, int) else None


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _get_port(base_url: Any) -> Optional[int]:
    """The base URL's port, or its scheme's default port when the URL leaves it out."""
    port = getattr(base_url, "port", None)
    if isinstance(port, int):
        return port
    scheme = getattr(base_url, "scheme", None)
    return _DEFAULT_PORTS.get(scheme) if isinstance(scheme, str) else None


def _parse_request_args(args: Tuple[type, Any]) -> Tuple[type, Mapping[str, Any], Any]:
    # We don't use `signature(request).bind()` because `request` could have been monkey-patched
    # (incorrectly) by others and the signature at runtime may not match the original.
    # The targeted signature of `request` is here:
    # https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/_base_client.py#L846-L847  # noqa: E501
    cast_to: type = args[0]
    request_parameters: Mapping[str, Any] = (
        json_data
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/_models.py#L427  # noqa: E501
        if hasattr(args[1], "json_data") and isinstance(json_data := args[1].json_data, Mapping)
        else {}
    )
    # FIXME: Because request parameters is just a Mapping, it can contain any value as long as it
    # serializes correctly in an HTTP request body. For example, Enum values may be present if a
    # third-party library puts them there. Enums can turn into their intended string values via
    # `json.dumps` when the final HTTP request body is serialized, but can pose problems when we
    # try to extract attributes. However, this round-trip seems expensive, so we opted to treat
    # only the Enums that we know about: e.g. message role sometimes can be an Enum, so we will
    # convert it only when it's encountered.
    # try:
    #     request_parameters = json.loads(json.dumps(request_parameters))
    # except Exception:
    #     pass
    request_files = getattr(args[1], "files", None)
    return cast_to, request_parameters, request_files


class _ResponseAttributes:
    __slots__ = (
        "_response",
        "_request_parameters",
        "_response_attributes_extractor",
        "_hide_inputs",
    )

    def __init__(
        self,
        response: Any,
        request_parameters: Mapping[str, Any],
        response_attributes_extractor: _ResponseAttributesExtractor,
        hide_inputs: bool = False,
    ) -> None:
        # A raw response (e.g. from `.with_raw_response`) is parsed by `_finalize_response`.
        self._request_parameters = request_parameters
        self._response = response
        self._response_attributes_extractor = response_attributes_extractor
        self._hide_inputs = hide_inputs

    def get_status(self) -> trace_api.Status:
        return _get_failed_response_status(self._response) or trace_api.Status(
            status_code=trace_api.StatusCode.OK
        )

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        yield from _as_output_attributes(
            _io_value_and_type(self._response, hide_inputs=self._hide_inputs),
        )

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        yield from self._response_attributes_extractor.get_attributes_from_response(
            response=self._response,
            request_parameters=self._request_parameters,
        )
