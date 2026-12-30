from __future__ import annotations

import logging
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Generator,
    Iterator,
    Optional,
    Protocol,
    Tuple,
)

from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue
from wrapt import ObjectProxy

from openinference.instrumentation.mistralai._utils import _finish_tracing
from openinference.instrumentation.mistralai._with_span import _WithSpan

if TYPE_CHECKING:
    from mistralai.client.models import CompletionEvent

__all__ = (
    "_Stream",
    "_ResponseAccumulator",
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _ResponseAccumulator(Protocol):
    def process_chunk(self, chunk: Any) -> None: ...

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]: ...

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]: ...


class _Stream(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    __slots__ = (
        "_self_with_span",
        "_self_iteration_count",
        "_self_is_finished",
        "_self_response_accumulator",
    )

    def __init__(
        self,
        stream: Optional[Generator[CompletionEvent, None, None]],
        with_span: _WithSpan,
        response_accumulator: Optional[_ResponseAccumulator] = None,
    ) -> None:
        super().__init__(stream)
        self._self_with_span = with_span
        self._self_iteration_count = 0
        self._self_is_finished = with_span.is_finished
        self._self_response_accumulator = response_accumulator

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        # pass through mistaken calls
        if not hasattr(self.__wrapped__, "__next__"):
            self.__wrapped__.__next__()
        try:
            chunk: Any = self.__wrapped__.__next__()
        except Exception as exception:
            if not self._self_is_finished:
                if isinstance(exception, StopIteration):
                    status = trace_api.Status(status_code=trace_api.StatusCode.OK)
                else:
                    status = trace_api.Status(
                        status_code=trace_api.StatusCode.ERROR,
                        # Follow the format in OTEL SDK for description, see:
                        # https://github.com/open-telemetry/opentelemetry-python/blob/2b9dcfc5d853d1c10176937a6bcaade54cda1a31/opentelemetry-api/src/opentelemetry/trace/__init__.py#L588  # noqa E501
                        description=f"{type(exception).__name__}: {exception}",
                    )
                    self._self_with_span.record_exception(exception)
                self._finish_tracing(status=status)
            raise
        else:
            self._process_chunk(chunk)
            return chunk

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    def __enter__(self) -> Any:
        # The SDK's EventStream returns itself from __enter__; return the proxy
        # instead so iteration inside a `with` block is still traced.
        obj = self.__wrapped__.__enter__()
        if obj is self.__wrapped__:
            return self
        return obj

    def __exit__(self, *args: Any) -> Any:
        try:
            return self.__wrapped__.__exit__(*args)
        finally:
            # Exited before exhaustion: leave the span status UNSET to
            # distinguish a truncated stream from a completed one.
            self._finish_tracing()

    def close(self) -> None:
        try:
            close = getattr(self.__wrapped__, "close", None)
            if callable(close):
                close()
        finally:
            self._finish_tracing()

    def __del__(self) -> None:
        # Abandoned (possibly never iterated): the span must still be ended.
        try:
            self._finish_tracing()
        except BaseException:
            pass

    def _process_chunk(self, chunk: Any) -> None:
        if not self._self_iteration_count:
            try:
                self._self_with_span.add_event("First Token Stream Event")
            except Exception:
                logger.exception("Failed to add event to span")
        self._self_iteration_count += 1
        if self._self_response_accumulator is not None:
            try:
                self._self_response_accumulator.process_chunk(chunk)
            except Exception:
                logger.exception("Failed to accumulate response")

    def _finish_tracing(
        self,
        status: Optional[trace_api.Status] = None,
    ) -> None:
        if self._self_is_finished:
            return
        _finish_tracing(
            status=status,
            with_span=self._self_with_span,
            has_attributes=self,
        )
        self._self_is_finished = True

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if self._self_response_accumulator is not None:
            yield from self._self_response_accumulator.get_attributes()

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if self._self_response_accumulator is not None:
            yield from self._self_response_accumulator.get_extra_attributes()


class _AsyncStream(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    __slots__ = (
        "stream",
        "_self_with_span",
        "_self_iteration_count",
        "_self_is_finished",
        "_self_response_accumulator",
    )

    def __init__(
        self,
        stream: Any,
        with_span: _WithSpan,
        response_accumulator: Optional[_ResponseAccumulator] = None,
    ) -> None:
        self.stream = stream
        self._self_with_span = with_span
        self._self_iteration_count = 0
        self._self_is_finished = with_span.is_finished
        self._self_response_accumulator = response_accumulator

    async def stream_async_with_accumulator(self) -> "_TracedAsyncEventStream":
        try:
            event_stream = await self.stream
        except Exception as exception:
            self._self_with_span.record_exception(exception)
            self._finish_tracing(
                status=trace_api.Status(
                    status_code=trace_api.StatusCode.ERROR,
                    description=f"{type(exception).__name__}: {exception}",
                )
            )
            raise
        except BaseException:
            # Cancelled while the request was in flight: end the span with status UNSET.
            self._finish_tracing()
            raise

        async def generator() -> AsyncGenerator[Any, None]:
            try:
                async for event in event_stream:
                    self._process_chunk(event)
                    if event.data.choices[0].finish_reason is not None:
                        self._finish_tracing()
                    yield event
            except Exception as exception:
                # Handle exceptions that occur during the async for loop
                status = trace_api.Status(
                    status_code=trace_api.StatusCode.ERROR,
                    description=f"{type(exception).__name__}: {exception}",
                )
                self._self_with_span.record_exception(exception)
                self._finish_tracing(status=status)
                raise
            finally:
                # Closed or abandoned before the final chunk (aclose(), break
                # followed by garbage collection): end the span with status UNSET.
                self._finish_tracing()

        return _TracedAsyncEventStream(generator(), event_stream, self._finish_tracing)

    def _process_chunk(self, chunk: Any) -> None:
        if not self._self_iteration_count:
            try:
                self._self_with_span.add_event("First Token Stream Event")
            except Exception:
                logger.exception("Failed to add event to span")
        self._self_iteration_count += 1
        if self._self_response_accumulator is not None:
            try:
                self._self_response_accumulator.process_chunk(chunk)
            except Exception:
                logger.exception("Failed to accumulate response")

    def _finish_tracing(
        self,
        status: Optional[trace_api.Status] = None,
    ) -> None:
        if self._self_is_finished:
            return
        _finish_tracing(
            status=status,
            with_span=self._self_with_span,
            has_attributes=self,
        )
        self._self_is_finished = True

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if self._self_response_accumulator is not None:
            yield from self._self_response_accumulator.get_attributes()

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if self._self_response_accumulator is not None:
            yield from self._self_response_accumulator.get_extra_attributes()


class _TracedAsyncEventStream(ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    """
    Proxies the SDK's EventStreamAsync, so `async with` and its attributes still work,
    while iteration goes through the traced generator.
    """

    __slots__ = ("_self_events", "_self_finish_tracing")

    def __init__(
        self,
        events: AsyncGenerator[Any, None],
        event_stream: Any,
        finish_tracing: Callable[[], None],
    ) -> None:
        super().__init__(event_stream)
        self._self_events = events
        self._self_finish_tracing = finish_tracing

    def __aiter__(self) -> "_TracedAsyncEventStream":
        return self

    async def __anext__(self) -> Any:
        return await self._self_events.__anext__()

    async def aclose(self) -> None:
        await self._end()

    async def close(self) -> None:
        # mistralai 3 has close(); 2 does not, so only the span is ended there.
        try:
            if hasattr(self.__wrapped__, "close"):
                await self.__wrapped__.close()
        finally:
            await self._end()

    async def _end(self) -> None:
        # aclose() on an unstarted generator skips its finally, so end the span here too.
        try:
            await self._self_events.aclose()
        finally:
            self._self_finish_tracing()

    async def __aenter__(self) -> "_TracedAsyncEventStream":
        await self.__wrapped__.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> Any:
        try:
            return await self.__wrapped__.__aexit__(*args)
        finally:
            # Exited before the final chunk: the span ends with status UNSET.
            await self._end()
