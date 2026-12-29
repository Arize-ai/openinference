"""
OpenInference instrumentation for AWS Bedrock (boto3 and aioboto3).

This module patches botocore's ClientCreator and aiobotocore's AioClientCreator so that
Bedrock clients (bedrock-runtime and bedrock-agent-runtime) are instrumented with
OpenTelemetry spans. Sync and async clients are handled separately: sync uses
_model_invocation_wrapper and BufferedStreamingBody for invoke_model; async uses
_async_model_invocation_wrapper and _LazyAsyncInvokeModelBody so that the response
body is read only when the caller first reads it, and span attributes are set at that time.

Streaming APIs (invoke_model_with_response_stream, converse_stream, invoke_agent, etc.)
use wrappers that start a span and wrap the event stream so the span is ended when
the stream is fully consumed, closed, or dropped.

Request/response body types (from botocore/aiobotocore service shapes): InvokeModel
request body is the API ``body`` payload (shape blob), so kwargs["body"] may be str,
bytes, or a seekable file-like object (e.g. io.BytesIO); file-like bodies are read
and restored before parsing. Response body is botocore's
StreamingBody (sync read) or aiobotocore's StreamingBody (async read) respectively.

Edge cases and limitations:
- Suppression: All wrappers check _SUPPRESS_INSTRUMENTATION_KEY first and call through
  unwrapped without creating spans.
- Errors: API or parse failures set span status to ERROR, record_exception when we
  handle the exception, and end the span. Sync invoke_model uses a context manager
  that also records and sets status on any uncaught exception.
- Sync invoke_model: a body read that fails (e.g. a truncated response) marks the span
  ERROR, and the caller's read() raises the same error.
- Async invoke_model: Span is completed on first read of the response body, when the
  body is closed, or in __del__ if the body is never read (best-effort).
- Streaming: Span ends when the event stream is fully consumed or on first exception.
  A stream that is closed or dropped before its end ends the span with the output
  read so far and leaves the status unset.
- Double consumption of the same stream is not supported; the underlying stream is
  single-read.
- Missing response body: If InvokeModel returns without a body we raise ValueError
  after setting span status to ERROR.
"""

import io
import json
import logging
import weakref
from functools import wraps
from importlib import import_module
from inspect import signature
from typing import (
    IO,
    Any,
    AsyncIterator,
    Callable,
    Collection,
    Dict,
    List,
    Optional,
    Tuple,
    TypeVar,
    cast,
)

from botocore.client import BaseClient
from botocore.response import StreamingBody
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.instrumentation.instrumentor import (  # type: ignore[import-untyped,unused-ignore]
    BaseInstrumentor,
)
from opentelemetry.trace import Status, StatusCode, Tracer
from opentelemetry.util.types import AttributeValue
from wrapt import wrap_function_wrapper

from openinference.instrumentation import (
    OITracer,
    TraceConfig,
    get_attributes_from_context,
)
from openinference.instrumentation.bedrock._converse_attributes import (
    get_attributes_from_request_data as _get_converse_request_attributes,
)
from openinference.instrumentation.bedrock._converse_attributes import (
    get_attributes_from_response_data as _get_converse_response_attributes,
)
from openinference.instrumentation.bedrock._rag_wrappers import (
    _retrieve_and_generate_wrapper,
    _retrieve_wrapper,
)
from openinference.instrumentation.bedrock._wrappers import (
    _apply_guardrail_wrapper,
    _ConverseStream,
    _InvokeAgentWithResponseStream,
    _InvokeModelWithResponseStream,
    _RetrieveAndGenerateStream,
)
from openinference.instrumentation.bedrock.package import _instruments
from openinference.instrumentation.bedrock.utils import _extract_invoke_model_attributes
from openinference.instrumentation.bedrock.utils.anthropic import (
    _attributes as anthropic_attributes,
)
from openinference.instrumentation.bedrock.utils.json_utils import parse_invoke_model_body
from openinference.instrumentation.bedrock.version import __version__

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

ClientCreator = TypeVar("ClientCreator", bound=Callable[..., BaseClient])

_MODULE = "botocore.client"
_AIO_MODULE = "aiobotocore.client"
_BASE_MODULE = "botocore"
_AIO_BASE_MODULE = "aiobotocore"
# Converse / ConverseStream require this botocore version or newer.
_MINIMUM_CONVERSE_BOTOCORE_VERSION = "1.34.116"

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# -----------------------------------------------------------------------------
# Instrumented client and response body helpers
# -----------------------------------------------------------------------------


class InstrumentedClient(BaseClient):  # type: ignore
    """
    Type stub for an instrumented Bedrock client.

    After _instrument_client() runs, the client's Bedrock API methods are replaced
    with wrapped versions that create spans and set OpenInference attributes. The
    original methods are stored as _unwrapped_* so the wrappers can call through.
    """

    invoke_model: Callable[..., Any]
    _unwrapped_invoke_model: Callable[..., Any]

    converse: Callable[..., Any]
    _unwrapped_converse: Callable[..., Any]

    invoke_agent: Callable[..., Any]
    _unwrapped_invoke_agent: Callable[..., Any]

    invoke_inline_agent: Callable[..., Any]
    _unwrapped_invoke_inline_agent: Callable[..., Any]

    retrieve: Callable[..., Any]
    _unwrapped_retrieve: Callable[..., Any]

    retrieve_and_generate: Callable[..., Any]
    _unwrapped_retrieve_and_generate: Callable[..., Any]

    retrieve_and_generate_stream: Callable[..., Any]
    _unwrapped_retrieve_and_generate_stream: Callable[..., Any]

    apply_guardrail: Callable[..., Any]
    _unwrapped_apply_guardrail: Callable[..., Any]


class BufferedStreamingBody(StreamingBody):  # type: ignore
    """
    Sync streaming body that buffers the full response on first read(), so we can
    parse it for span attributes and then reset() to allow the caller to read again.

    Used by the sync invoke_model wrapper: read once for attribution, reset(), then
    return the same body to the caller. Expects botocore's StreamingBody interface
    (_raw_stream, _content_length).

    The first read() goes through botocore's StreamingBody.read(), which translates
    transport errors and checks Content-Length. The body then continues over the
    buffered bytes, so every StreamingBody method (read(n), iteration, iter_lines(),
    readlines(), readinto(), tell(), close(), `with`) sees the whole response. If that
    first read fails, every later read raises the same error.
    """

    _raw_stream: IO[bytes]

    def __init__(self, raw_stream: IO[bytes], content_length: int) -> None:
        super().__init__(raw_stream, content_length)
        self._buffer: Optional[io.IOBase] = None
        self._read_error: Optional[Exception] = None

    def read(self, amt: Optional[int] = None) -> bytes:
        if self._buffer is None:
            if self._read_error is not None:
                raise self._read_error
            try:
                data = super().read()
            except Exception as e:
                self._read_error = e
                raise
            self._buffer = self._raw_stream = io.BytesIO(data)
            self._amount_read = 0
        output: bytes = super().read(amt)
        return output

    def reset(self) -> None:
        """Rewind the buffer so the body can be read again by the caller."""
        if self._buffer is not None:
            self._buffer.seek(0)
            self._amount_read = 0


class _LazyAsyncInvokeModelBody:
    """
    Async response body that defers reading and span completion until first read.

    real_stream is aiobotocore's StreamingBody (async read()). On the first read of any
    size, the whole body is read from the real stream, parsed for span attributes, and
    the span is ended. Reads are then served from the buffered bytes, from the caller's
    current position, so `read(n)` loops reach the end of the body.

    It mirrors aiobotocore's StreamingBody interface (read, readinto, readlines,
    iter_chunks, iter_lines, async iteration, tell, close, `async with`); any other
    attribute is looked up on the real stream. If the body is closed or dropped without
    being read, the span is ended without response attributes.
    """

    _DEFAULT_CHUNK_SIZE = 1024

    def __init__(
        self,
        real_stream: Any,
        span: trace_api.Span,
        kwargs: Dict[str, Any],
        response: Dict[str, Any],
        is_claude_message_api: bool,
    ) -> None:
        self._real_stream = real_stream
        self._span = span
        self._kwargs = kwargs
        self._response = response
        self._is_claude_message_api = is_claude_message_api
        self._buffer: Optional[io.BytesIO] = None
        self._span_ended = False

    def __getattr__(self, name: str) -> Any:
        if name == "_real_stream":
            raise AttributeError(name)
        return getattr(self._real_stream, name)

    def _end_span(self) -> None:
        if not self._span_ended:
            self._span_ended = True
            self._span.end()

    async def _load(self) -> io.BytesIO:
        if self._buffer is not None:
            return self._buffer
        # Stream read is a legitimate failure (network/service error): record and propagate.
        try:
            body_bytes = cast(bytes, await self._real_stream.read())
        except Exception as e:
            try:
                self._span.record_exception(e)
                self._span.set_status(Status(StatusCode.ERROR))
            finally:
                self._end_span()
            raise
        self._buffer = io.BytesIO(body_bytes)
        # Instrumentation failures (JSON parsing, attribute extraction) are internal errors.
        # Log and continue so the caller always receives their response bytes, mirroring the
        # sync _model_invocation_wrapper which uses logger.warning for the same errors.
        try:
            # json.loads() accepts bytes in Python 3.6+ (decodes as UTF-8).
            response_body = json.loads(body_bytes)
            if self._is_claude_message_api:
                anthropic_attributes.set_response_attributes(self._span, response_body)
            else:
                _extract_invoke_model_attributes.set_response_attributes(
                    self._span, self._kwargs, response_body, self._response
                )
            self._span.set_attributes(dict(get_attributes_from_context()))
            self._span.set_status(Status(StatusCode.OK))
        except Exception:
            logger.warning("Failed to extract response attributes", exc_info=True)
        finally:
            self._end_span()
        return self._buffer

    async def read(self, amt: Optional[int] = None) -> bytes:
        buffer = await self._load()
        return buffer.read(-1 if amt is None else amt)

    async def readinto(self, b: bytearray) -> int:
        chunk = await self.read(len(b))
        b[: len(chunk)] = chunk
        return len(chunk)

    async def readlines(self) -> List[bytes]:
        return [line async for line in self.iter_lines()]

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.iter_chunks(self._DEFAULT_CHUNK_SIZE)

    async def __anext__(self) -> bytes:
        if chunk := await self.read(self._DEFAULT_CHUNK_SIZE):
            return chunk
        raise StopAsyncIteration

    async def iter_lines(
        self, chunk_size: int = _DEFAULT_CHUNK_SIZE, keepends: bool = False
    ) -> AsyncIterator[bytes]:
        pending = b""
        async for chunk in self.iter_chunks(chunk_size):
            lines = (pending + chunk).splitlines(True)
            for line in lines[:-1]:
                yield line.splitlines(keepends)[0]
            pending = lines[-1]
        if pending:
            yield pending.splitlines(keepends)[0]

    async def iter_chunks(self, chunk_size: int = _DEFAULT_CHUNK_SIZE) -> AsyncIterator[bytes]:
        while chunk := await self.read(chunk_size):
            yield chunk

    def tell(self) -> int:
        return 0 if self._buffer is None else self._buffer.tell()

    def close(self) -> Any:
        try:
            return self._real_stream.close()
        finally:
            self._end_span()

    async def __aenter__(self) -> "_LazyAsyncInvokeModelBody":
        await self._real_stream.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> Any:
        try:
            return await self._real_stream.__aexit__(*args)
        finally:
            self._end_span()

    def __del__(self) -> None:
        """Best-effort: end the span if the body was never read."""
        try:
            self._end_span()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# Client instrumentation
# -----------------------------------------------------------------------------


# clients whose methods were replaced, so uninstrument() can restore them (#3969)
_instrumented_clients: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _restore_client_methods(client: Any) -> None:
    """
    Drop instance-level wrappers so class methods are used again.

    Keep ``_unwrapped_*`` backups: wrappers look those up at call time, so deleting
    them can AttributeError into user code for a saved method alias or in-flight call.
    """
    for name in [n for n in vars(client) if n.startswith("_unwrapped_")]:
        public = name.removeprefix("_unwrapped_")
        if public in vars(client):
            delattr(client, public)


def _instrument_client(
    client: Any, bound_arguments: Any, tracer: Tracer, module_version: str, is_async: bool
) -> BaseClient:
    """
    Attach tracing wrappers to a Bedrock client's API methods.

    Dispatches by service_name (bedrock-agent-runtime vs bedrock-runtime) and
    for bedrock-runtime uses is_async to choose sync vs async invoke_model wrapper.
    """
    instrumented = False
    # --- bedrock-agent-runtime: agents and RAG ---
    if bound_arguments.arguments.get("service_name") == "bedrock-agent-runtime":
        client = cast(InstrumentedClient, client)

        client._unwrapped_invoke_agent = client.invoke_agent
        client.invoke_agent = _InvokeAgentWithResponseStream(tracer)(client.invoke_agent)

        client._unwrapped_invoke_inline_agent = client.invoke_inline_agent
        client.invoke_inline_agent = _InvokeAgentWithResponseStream(tracer)(
            client.invoke_inline_agent
        )

        client._unwrapped_retrieve = client.retrieve
        client.retrieve = _retrieve_wrapper(tracer)(client)

        client._unwrapped_retrieve_and_generate = client.retrieve_and_generate
        client.retrieve_and_generate = _retrieve_and_generate_wrapper(tracer)(client)

        client._unwrapped_retrieve_and_generate_stream = client.retrieve_and_generate_stream
        client.retrieve_and_generate_stream = _RetrieveAndGenerateStream(tracer)(
            client.retrieve_and_generate_stream
        )
        instrumented = True

    # --- bedrock-runtime: invoke_model, streaming, converse ---
    if bound_arguments.arguments.get("service_name") == "bedrock-runtime":
        client = cast(InstrumentedClient, client)

        # Non-streaming invoke_model: sync uses botocore StreamingBody (sync read),
        # async uses aiobotocore StreamingBody (async read). We choose wrapper accordingly.
        client._unwrapped_invoke_model = client.invoke_model
        if is_async:
            client.invoke_model = _async_model_invocation_wrapper(tracer)(client)
        else:
            client.invoke_model = _model_invocation_wrapper(tracer)(client)

        # Streaming invoke_model: same wrapper handles sync and async (see _wrappers).
        client._unwrapped_invoke_model_with_response_stream = (
            client.invoke_model_with_response_stream
        )
        client.invoke_model_with_response_stream = _InvokeModelWithResponseStream(tracer)(
            client.invoke_model_with_response_stream
        )

        # Converse / ConverseStream only if botocore is new enough.
        if module_version >= _MINIMUM_CONVERSE_BOTOCORE_VERSION:
            client._unwrapped_converse = client.converse
            client.converse = _model_converse_wrapper(tracer)(client)
            client._unwrapped_converse_stream = client.converse_stream
            client.converse_stream = _ConverseStream(tracer)(client.converse_stream)
        client._unwrapped_apply_guardrail = client.apply_guardrail
        client.apply_guardrail = _apply_guardrail_wrapper(tracer)(client)
        instrumented = True

    if instrumented:
        try:
            _instrumented_clients.add(client)
        except TypeError:
            # Rare non-weakrefable client; skip tracking rather than break construction.
            logger.exception("Failed to track instrumented Bedrock client for uninstrument")
    return client


def _sync_client_creation_wrapper(tracer: Tracer, module_version: str) -> Any:
    """Wraps botocore ClientCreator.create_client so new sync clients are instrumented."""

    def _client_wrapper(
        wrapped: ClientCreator,
        instance: Optional[Any],
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> BaseClient:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        call_signature = signature(wrapped)
        bound_arguments = call_signature.bind(*args, **kwargs)
        bound_arguments.apply_defaults()
        client = wrapped(*args, **kwargs)
        return _instrument_client(client, bound_arguments, tracer, module_version, is_async=False)

    return _client_wrapper


def _async_client_creation_wrapper(tracer: Tracer, module_version: str) -> Any:
    """
    Wraps aiobotocore AioClientCreator.create_client so new async clients are instrumented.

    Returns a coroutine; the session's _create_client awaits it and receives the
    instrumented client (same pattern as unwrapped create_client).
    """

    def _client_wrapper(
        wrapped: ClientCreator,
        instance: Optional[Any],
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        call_signature = signature(wrapped)
        bound_arguments = call_signature.bind(*args, **kwargs)
        bound_arguments.apply_defaults()

        async def async_wrapper() -> BaseClient:
            async_client = await wrapped(*args, **kwargs)
            return _instrument_client(
                async_client, bound_arguments, tracer, module_version, is_async=True
            )

        return async_wrapper()

    return _client_wrapper


# -----------------------------------------------------------------------------
# invoke_model wrappers (non-streaming)
# -----------------------------------------------------------------------------


def _model_invocation_wrapper(tracer: Tracer) -> Callable[[InstrumentedClient], Callable[..., Any]]:
    """
    Wraps sync invoke_model: one span per call; body is buffered, read once for
    attribution, then reset so the caller can read it again.
    """

    def _invocation_wrapper(wrapped_client: InstrumentedClient) -> Callable[..., Any]:
        @wraps(wrapped_client.invoke_model)
        def instrumented_response(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
                return wrapped_client._unwrapped_invoke_model(*args, **kwargs)  # type: ignore

            with tracer.start_as_current_span("bedrock.invoke_model") as span:
                is_claude_message_api = False
                try:
                    # kwargs["body"] is InvokeModelRequest payload (blob: str, bytes,
                    # or seekable file-like object).
                    if "body" in kwargs:
                        request_body = parse_invoke_model_body(kwargs["body"])
                        model_id = str(kwargs.get("modelId"))
                        is_claude_message_api = (
                            _extract_invoke_model_attributes.is_claude_message_api(model_id)
                        )
                        if is_claude_message_api:
                            anthropic_attributes.set_input_attributes(span, request_body, model_id)
                        else:
                            _extract_invoke_model_attributes.set_input_attributes(
                                span, request_body, kwargs
                            )
                except Exception:
                    logger.warning("Failed to extract input attributes", exc_info=True)

                response = wrapped_client._unwrapped_invoke_model(*args, **kwargs)

                body = response.get("body")
                if body is not None:
                    # Botocore response body has _raw_stream and _content_length.
                    response["body"] = BufferedStreamingBody(body._raw_stream, body._content_length)
                    try:
                        body_bytes = response["body"].read()
                    except Exception as e:
                        # The caller's read() raises the same error.
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, f"{type(e).__name__}: {e}"))
                        return response  # type: ignore
                    response["body"].reset()
                    try:
                        response_body = json.loads(body_bytes)
                        if is_claude_message_api:
                            anthropic_attributes.set_response_attributes(span, response_body)
                        else:
                            _extract_invoke_model_attributes.set_response_attributes(
                                span, kwargs, response_body, response
                            )
                    except Exception:
                        logger.warning("Failed to extract response attributes", exc_info=True)

                span.set_attributes(dict(get_attributes_from_context()))
                span.set_status(Status(StatusCode.OK))
                return response  # type: ignore

        return instrumented_response

    return _invocation_wrapper


def _async_model_invocation_wrapper(
    tracer: Tracer,
) -> Callable[[InstrumentedClient], Callable[..., Any]]:
    """
    Wraps async invoke_model: span is left open (end_on_exit=False) and the
    response body is replaced with _LazyAsyncInvokeModelBody so the span is
    completed on first read() of the body.
    """

    def _invocation_wrapper(wrapped_client: InstrumentedClient) -> Callable[..., Any]:
        @wraps(wrapped_client.invoke_model)
        async def instrumented_response(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
                return await wrapped_client._unwrapped_invoke_model(*args, **kwargs)  # type: ignore

            with tracer.start_as_current_span(
                "bedrock.invoke_model",
                end_on_exit=False,
            ) as span:
                is_claude_message_api = False
                try:
                    # kwargs["body"] is InvokeModelRequest payload (blob: str, bytes,
                    # or seekable file-like object).
                    if "body" in kwargs:
                        request_body = parse_invoke_model_body(kwargs["body"])
                        model_id = str(kwargs.get("modelId"))
                        is_claude_message_api = (
                            _extract_invoke_model_attributes.is_claude_message_api(model_id)
                        )
                        if is_claude_message_api:
                            anthropic_attributes.set_input_attributes(span, request_body, model_id)
                        else:
                            _extract_invoke_model_attributes.set_input_attributes(
                                span, request_body, kwargs
                            )
                except Exception:
                    logger.warning("Failed to extract input attributes", exc_info=True)
                try:
                    response = await wrapped_client._unwrapped_invoke_model(*args, **kwargs)
                except Exception as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.end()
                    raise
                body = response.get("body")
                if body is None:
                    logger.warning(
                        "InvokeModel response missing 'body'; span ended without attributes"
                    )
                    span.end()
                    return response  # type: ignore
                # Lazy body: on first read() we consume the stream, set response attrs, end span.
                response["body"] = _LazyAsyncInvokeModelBody(
                    body, span, kwargs, response, is_claude_message_api
                )
                return response  # type: ignore

        return instrumented_response

    return _invocation_wrapper


def _model_converse_wrapper(tracer: Tracer) -> Callable[[InstrumentedClient], Callable[..., Any]]:
    """
    Wraps bedrock-runtime converse: one span per call; sets input/output and
    token usage. Chooses sync or async implementation based on client type.
    """

    def _converse_wrapper(wrapped_client: InstrumentedClient) -> Callable[..., Any]:
        def _process_converse(
            span: trace_api.Span,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any],
            response: Dict[str, Any],
        ) -> Dict[str, Any]:
            """Set output message and token usage on span from response."""
            try:
                span.set_attributes(_get_converse_response_attributes(kwargs, response))  # type: ignore[arg-type]
            except Exception:
                logger.warning("Failed to set response attributes on span", exc_info=True)
            span.set_attributes(dict(get_attributes_from_context()))
            span.set_status(Status(StatusCode.OK))
            return response

        # Use async wrapper when client is async (aiobotocore).
        if hasattr(wrapped_client, "__aenter__"):

            @wraps(wrapped_client.converse)
            async def async_instrumented_response(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
                    return await wrapped_client._unwrapped_converse(*args, **kwargs)  # type: ignore

                with tracer.start_as_current_span("bedrock.converse") as span:
                    try:
                        span.set_attributes(_get_converse_request_attributes(kwargs))  # type: ignore[arg-type]
                    except Exception:
                        logger.warning("Failed to set request attributes on span", exc_info=True)
                    try:
                        response = await wrapped_client._unwrapped_converse(*args, **kwargs)
                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.end()
                        raise
                    return _process_converse(span, args, kwargs, response)

            return async_instrumented_response
        else:

            @wraps(wrapped_client.converse)
            def sync_instrumented_response(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
                    return wrapped_client._unwrapped_converse(*args, **kwargs)  # type: ignore

                with tracer.start_as_current_span("bedrock.converse") as span:
                    try:
                        span.set_attributes(_get_converse_request_attributes(kwargs))  # type: ignore[arg-type]
                    except Exception:
                        logger.warning("Failed to set request attributes on span", exc_info=True)
                    try:
                        response = wrapped_client._unwrapped_converse(*args, **kwargs)
                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.end()
                        raise
                    return _process_converse(span, args, kwargs, response)

            return sync_instrumented_response

    return _converse_wrapper


class BedrockInstrumentor(BaseInstrumentor):  # type: ignore[misc,unused-ignore]
    """
    OpenTelemetry instrumentor for AWS Bedrock (boto3 and aiobotocore).

    Patches ClientCreator.create_client (sync) and AioClientCreator.create_client
    (async) so that newly created clients have their Bedrock API methods wrapped.
    Sync and async clients are instrumented independently; aiobotocore is optional.
    """

    __slots__ = (
        "_tracer",
        "_original_client_creator",
        "_original_aio_client_creator",
    )

    def __init__(self) -> None:
        # BaseInstrumentor.__new__ is unannotated; a typed __init__ makes
        # BedrockInstrumentor() a typed call under mypy --strict.
        super().__init__()

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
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

        # Patch sync client creation (boto3).
        boto = import_module(_MODULE)
        botocore = import_module(_BASE_MODULE)
        self._original_client_creator = boto.ClientCreator.create_client
        wrap_function_wrapper(
            _MODULE,
            "ClientCreator.create_client",
            _sync_client_creation_wrapper(
                tracer=self._tracer,  # type: ignore[arg-type,unused-ignore]
                module_version=botocore.__version__,
            ),
        )
        # Patch async client creation (aiobotocore) if available.
        try:
            aioboto = import_module(_AIO_MODULE)
            self._original_aio_client_creator = aioboto.AioClientCreator.create_client
            wrap_function_wrapper(
                _AIO_MODULE,
                "AioClientCreator.create_client",
                _async_client_creation_wrapper(
                    tracer=self._tracer,  # type: ignore[arg-type,unused-ignore]
                    # Converse check uses botocore version (same as sync);
                    # aiobotocore wraps botocore.
                    module_version=botocore.__version__,
                ),
            )
        except ImportError:
            # aiobotocore not installed; initialize slot so _uninstrument can always read it.
            self._original_aio_client_creator = None

    def _uninstrument(self, **kwargs: Any) -> None:
        """Restore per-client wrappers, then original create_client implementations."""
        # Restore tracked clients before nulling creators so a restore failure cannot leave
        # ClientCreator.create_client as None on a subsequent uninstrument().
        for client in list(_instrumented_clients):
            try:
                _restore_client_methods(client)
            except Exception:
                logger.exception("Failed to restore instrumented Bedrock client methods")
            finally:
                _instrumented_clients.discard(client)

        boto = import_module(_MODULE)
        if self._original_client_creator is not None:
            boto.ClientCreator.create_client = self._original_client_creator
            self._original_client_creator = None
        try:
            aioboto = import_module(_AIO_MODULE)
            # Only restore if we actually patched it; _original_aio_client_creator is None when
            # aiobotocore was unavailable at _instrument time.
            if self._original_aio_client_creator is not None:
                aioboto.AioClientCreator.create_client = self._original_aio_client_creator
                self._original_aio_client_creator = None
        except ImportError:
            pass


def _set_span_attribute(span: trace_api.Span, name: str, value: AttributeValue) -> None:
    """Set a span attribute only if value is non-empty."""
    if value is not None and value != "":
        span.set_attribute(name, value)
