"""
Makes the span of a LangChain run the current OpenTelemetry span while the body of that run
executes, so that spans created inside it by anything else (another instrumentor such as
httpx or an LLM SDK, or a manually started span) become its children.

LangChain reports runs through callbacks, and a callback is the wrong place to attach a
context: `on_*_start` and `on_*_end` can fire in different threads or tasks, and an error
between them would leave the context attached forever. So nothing is attached in the tracer.
Instead, the functions that *execute* a run's body are wrapped, and the context is attached
and detached around that execution, in the frame (or in the copied `contextvars.Context`)
where the body runs. Every attach is therefore paired with its detach in the same context.

The boundaries are:

- `set_config_context`, through which LangChain and LangGraph enter the copied context that
  runs a child: a step of a sequence, a parallel branch, a fallback, a graph node. The token
  is set and reset inside that copied context.
- `BaseChatModel._generate_with_cache` and `BaseLLM._generate_helper` (and their async
  twins), which receive the run manager of the run they execute.
- Methods that start their own run and then execute its body (tools, retrievers, legacy
  chains, model streams). Here the run is only known once the `on_*_start` callback
  manager method returns, so that method is wrapped to attach, in the caller's frame, the
  span of the run it has just started.

The async wrappers also end a run that a cancellation leaves open. Some versions of LangChain
send no end or error callback for a cancelled chat model, tool or retriever call, and without
one the run would stay in the tracer and its span would never be exported. A run is ended once
the cancellation leaves the method that would have reported it, and only if it is still open,
so a run that LangChain does end is left to it. For chat models that method is `agenerate`,
which collects the runs that `_agenerate_with_cache` executes for it.

All of this relies on LangChain internals. Each patch is applied independently, and one whose
target is missing is skipped, leaving that boundary without propagation.
"""

import asyncio
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from importlib import import_module
from inspect import iscoroutinefunction, signature
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Iterator, List, Optional, Tuple
from uuid import UUID

from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.utils import unwrap
from wrapt import wrap_function_wrapper

if TYPE_CHECKING:
    from openinference.instrumentation.langchain._tracer import OpenInferenceTracer

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_Wrapper = Callable[[Callable[..., Any], Any, Tuple[Any, ...], Any], Any]


class _Scope:
    """One execution of a method that starts its own run and then executes the run's body."""

    __slots__ = ("run_id", "token", "started", "claimed")

    def __init__(self) -> None:
        self.run_id: Optional[UUID] = None
        self.token: Optional[object] = None
        self.started = False
        self.claimed = False


# The scope waiting for the run it is about to start. It is cleared as soon as a run begins
# to start, so that runs started by a callback handler, later in the body, or in contexts
# copied from it, are left alone.
_awaiting_run: ContextVar[Optional[_Scope]] = ContextVar(
    "openinference_langchain_awaiting_run", default=None
)

# The chat model runs being generated for the innermost `BaseChatModel.agenerate` call. The
# list is shared with the tasks in which `agenerate` generates them, which copy the context.
_generating: ContextVar[Optional[List[UUID]]] = ContextVar(
    "openinference_langchain_generating", default=None
)

_AGENERATE = ("langchain_core.language_models.chat_models", "BaseChatModel", "agenerate")
_GENERATE = (
    ("langchain_core.language_models.chat_models", "BaseChatModel", "_generate_with_cache"),
    ("langchain_core.language_models.chat_models", "BaseChatModel", "_agenerate_with_cache"),
    ("langchain_core.language_models.llms", "BaseLLM", "_generate_helper"),
    ("langchain_core.language_models.llms", "BaseLLM", "_agenerate_helper"),
)
_RUN = (
    ("langchain_core.retrievers", "BaseRetriever", "invoke"),
    ("langchain_core.retrievers", "BaseRetriever", "ainvoke"),
    ("langchain_classic.chains.base", "Chain", "invoke"),
    ("langchain_classic.chains.base", "Chain", "ainvoke"),
    ("langchain.chains.base", "Chain", "invoke"),
    ("langchain.chains.base", "Chain", "ainvoke"),
    # `set_config_context` covers the body of the first two where it exists. It does not in
    # older versions of LangChain, and before Python 3.11 a coroutine cannot be run in a chosen
    # context, so it is awaited in the caller's context instead of the copy.
    ("langchain_core.runnables.base", "Runnable", "_call_with_config"),
    ("langchain_core.runnables.base", "Runnable", "_acall_with_config"),
    ("langchain_core.tools.base", "BaseTool", "run"),
    ("langchain_core.tools.base", "BaseTool", "arun"),
)
# Run by a method above before it starts its own run, and free to start runs of its own (a
# chain's memory may invoke a model), which must not be taken for the run of that method.
_BEFORE_RUN = (
    ("langchain_classic.chains.base", "Chain", "prep_inputs"),
    ("langchain_classic.chains.base", "Chain", "aprep_inputs"),
    ("langchain.chains.base", "Chain", "prep_inputs"),
    ("langchain.chains.base", "Chain", "aprep_inputs"),
)
_STREAM = (
    ("langchain_core.language_models.chat_models", "BaseChatModel", "stream"),
    ("langchain_core.language_models.chat_models", "BaseChatModel", "astream"),
    ("langchain_core.language_models.llms", "BaseLLM", "stream"),
    ("langchain_core.language_models.llms", "BaseLLM", "astream"),
)
_START = (
    "on_llm_start",
    "on_chat_model_start",
    "on_chain_start",
    "on_tool_start",
    "on_retriever_start",
)
# Each caller binds `set_config_context` by name at import, so it is replaced in the calling
# modules rather than where it is defined. LangGraph has its own, which moved in 0.6.
_SET_CONFIG_CONTEXT = (
    ("langchain_core.runnables.base",),
    ("langchain_core.runnables.fallbacks",),
    ("langgraph._internal._runnable", "langgraph.utils.runnable"),
)


class _ContextPropagator:
    __slots__ = ("_tracer", "_patched")

    def __init__(self, tracer: "OpenInferenceTracer") -> None:
        self._tracer = tracer
        self._patched: List[Tuple[Any, str]] = []

    def instrument(self) -> None:
        for names in _SET_CONFIG_CONTEXT:
            for module_name in names:
                if self._patch(module_name, None, "set_config_context", self._config_context):
                    break
        self._patch(*_AGENERATE, self._wrap_agenerate)
        for module_name, class_name, method in _GENERATE:
            self._patch(module_name, class_name, method, self._wrap_generate)
        for module_name, class_name, method in _RUN:
            self._patch(module_name, class_name, method, self._wrap_run)
        for module_name, class_name, method in _BEFORE_RUN:
            self._patch(module_name, class_name, method, self._wrap_before_run)
        for module_name, class_name, method in _STREAM:
            self._patch(module_name, class_name, method, self._wrap_stream)
        for class_name in ("CallbackManager", "AsyncCallbackManager"):
            for method in _START:
                self._patch(
                    "langchain_core.callbacks.manager", class_name, method, self._wrap_start
                )

    def uninstrument(self) -> None:
        for owner, name in reversed(self._patched):
            unwrap(owner, name)
        self._patched.clear()

    def _patch(
        self,
        module_name: str,
        class_name: Optional[str],
        method: str,
        wrapper_for: Callable[[Callable[..., Any]], _Wrapper],
    ) -> bool:
        try:
            owner: Any = import_module(module_name)
            if class_name is not None:
                owner = getattr(owner, class_name)
            original = getattr(owner, method)
            wrap_function_wrapper(owner, method, wrapper_for(original))
        except ImportError:
            # An optional package, or a module of another version of it.
            return False
        except Exception:
            target = ".".join(filter(None, (module_name, class_name, method)))
            logger.debug("Context is not propagated across %s", target, exc_info=True)
            return False
        self._patched.append((owner, method))
        return True

    def _attach(self, run_id: Optional[UUID]) -> Optional[object]:
        """Make the span of the run current, unless there is none or it already is."""
        try:
            if run_id is None or (span := self._tracer.get_span(run_id)) is None:
                return None
            if trace_api.get_current_span() is span:
                return None
            return context_api.attach(trace_api.set_span_in_context(span))
        except Exception:
            logger.exception("Failed to attach context.")
            return None

    @contextmanager
    def _activate(self, run_id: Optional[UUID]) -> Iterator[None]:
        token = self._attach(run_id)
        try:
            yield
        finally:
            if token is not None:
                context_api.detach(token)  # type: ignore[arg-type]

    @contextmanager
    def _starting(self, scope: _Scope) -> Iterator[None]:
        """Attach the span of the run the wrapped method starts, once it has started."""
        if scope.started:
            # Later reads of a stream: the run is known, and has no span once it has ended.
            with self._activate(scope.run_id):
                yield
            return
        scope.started = True
        awaiting = _awaiting_run.set(scope)
        try:
            yield
        finally:
            # The run clears the variable where it starts. If it is still set here, the run
            # started in a copy of this context (e.g. in a task), and its token belongs there.
            attached_here = _awaiting_run.get() is None
            _awaiting_run.reset(awaiting)
            token, scope.token = scope.token, None
            if token is not None and attached_here:
                context_api.detach(token)  # type: ignore[arg-type]

    def _started(self, scope: _Scope, result: Any) -> None:
        try:
            run_managers = result if isinstance(result, list) else [result]
            if len(run_managers) == 1:
                scope.run_id = run_managers[0].run_id
        except Exception:
            logger.exception("Failed to identify the run that started.")
            return
        # The callback manager returns after the tracer has started the span, and it returns
        # into the frame of the method that executes the run, whose scope holds this token.
        scope.token = self._attach(scope.run_id)

    def _wrap_start(self, original: Callable[..., Any]) -> _Wrapper:
        def claim() -> Optional[_Scope]:
            if (scope := _awaiting_run.get()) is None or scope.claimed:
                return None
            scope.claimed = True
            _awaiting_run.set(None)
            return scope

        def sync(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Any:
            scope = claim()
            result = wrapped(*args, **kwargs)
            if scope is not None:
                self._started(scope, result)
            return result

        async def asynchronous(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Any:
            scope = claim()
            result = await wrapped(*args, **kwargs)
            if scope is not None:
                self._started(scope, result)
            return result

        return asynchronous if iscoroutinefunction(original) else sync

    def _wrap_before_run(self, original: Callable[..., Any]) -> _Wrapper:
        def sync(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Any:
            awaiting = _awaiting_run.set(None)
            try:
                return wrapped(*args, **kwargs)
            finally:
                _awaiting_run.reset(awaiting)

        async def asynchronous(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Any:
            awaiting = _awaiting_run.set(None)
            try:
                return await wrapped(*args, **kwargs)
            finally:
                _awaiting_run.reset(awaiting)

        return asynchronous if iscoroutinefunction(original) else sync

    def _wrap_run(self, original: Callable[..., Any]) -> _Wrapper:
        def sync(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Any:
            with self._starting(_Scope()):
                return wrapped(*args, **kwargs)

        async def asynchronous(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Any:
            scope = _Scope()
            with self._starting(scope):
                try:
                    return await wrapped(*args, **kwargs)
                except asyncio.CancelledError as error:
                    self._tracer._end_abandoned_run(scope.run_id, error)
                    raise

        return asynchronous if iscoroutinefunction(original) else sync

    def _wrap_agenerate(self, _: Callable[..., Any]) -> _Wrapper:
        async def wrapper(wrapped: Callable[..., Any], __: Any, args: Any, kwargs: Any) -> Any:
            runs: List[UUID] = []
            token = _generating.set(runs)
            try:
                return await wrapped(*args, **kwargs)
            except asyncio.CancelledError as error:
                for run_id in runs:
                    self._tracer._end_abandoned_run(run_id, error)
                raise
            finally:
                _generating.reset(token)

        return wrapper

    def _wrap_generate(self, original: Callable[..., Any]) -> _Wrapper:
        parameters = signature(original)

        def run_id_for(instance: Any, args: Any, kwargs: Any) -> Optional[UUID]:
            try:
                arguments = parameters.bind(instance, *args, **kwargs).arguments
                if (run_manager := arguments.get("run_manager")) is None:
                    # Several prompts run in one call, which belongs to none of their runs.
                    run_managers: Any = arguments.get("run_managers") or ()
                    run_manager = run_managers[0] if len(run_managers) == 1 else None
                return getattr(run_manager, "run_id", None)
            except Exception:
                logger.exception("Failed to identify the run being executed.")
                return None

        def sync(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
            with self._activate(run_id_for(instance, args, kwargs)):
                return wrapped(*args, **kwargs)

        async def asynchronous(
            wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any
        ) -> Any:
            run_id = run_id_for(instance, args, kwargs)
            if run_id is not None and (runs := _generating.get()) is not None:
                runs.append(run_id)
            with self._activate(run_id):
                return await wrapped(*args, **kwargs)

        return asynchronous if iscoroutinefunction(original) else sync

    def _wrap_stream(self, _: Callable[..., Any]) -> _Wrapper:
        # A generator's body runs in the context of whoever advances it, and is suspended in
        # between, so the context is attached around each advancement rather than across them.
        def sync(stream: Any) -> Iterator[Any]:
            scope = _Scope()
            advance: Callable[[], Any] = partial(next, stream)
            try:
                while True:
                    with self._starting(scope):
                        try:
                            chunk = advance()
                        except StopIteration:
                            return
                    try:
                        yield chunk
                    except GeneratorExit:
                        raise
                    except BaseException as error:
                        if (throw := getattr(stream, "throw", None)) is None:
                            raise
                        advance = partial(throw, error)
                    else:
                        advance = partial(next, stream)
            finally:
                if (close := getattr(stream, "close", None)) is not None:
                    with self._activate(scope.run_id):
                        close()

        async def asynchronous(stream: Any) -> AsyncIterator[Any]:
            scope = _Scope()
            advance: Callable[[], Any] = stream.__anext__
            try:
                while True:
                    with self._starting(scope):
                        try:
                            chunk = await advance()
                        except StopAsyncIteration:
                            return
                    try:
                        yield chunk
                    except GeneratorExit:
                        raise
                    except BaseException as error:
                        if (throw := getattr(stream, "athrow", None)) is None:
                            raise
                        advance = partial(throw, error)
                    else:
                        advance = stream.__anext__
            finally:
                if (close := getattr(stream, "aclose", None)) is not None:
                    with self._activate(scope.run_id):
                        await close()

        def wrapper(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Any:
            # Calling a generator function runs none of its body, so nothing starts here.
            stream = wrapped(*args, **kwargs)
            if hasattr(stream, "__anext__"):
                return asynchronous(stream)
            if hasattr(stream, "__next__"):
                return sync(stream)
            return stream

        return wrapper

    def _config_context(self, _: Callable[..., Any]) -> _Wrapper:
        @contextmanager
        def wrapper(wrapped: Callable[..., Any], _: Any, args: Any, kwargs: Any) -> Iterator[Any]:
            try:
                config = args[0] if args else kwargs.get("config")
                # A child's callback manager names the run that it is a child of.
                run_id = getattr((config or {}).get("callbacks"), "parent_run_id", None)
            except Exception:
                logger.exception("Failed to identify the run being executed.")
                run_id = None
            with wrapped(*args, **kwargs) as context:
                # The child runs in this copied context, so the token is set and reset in
                # it, and never in the context of the caller or of whoever consumes a stream.
                token = context.run(self._attach, run_id)
                try:
                    yield context
                finally:
                    if token is not None:
                        context.run(context_api.detach, token)

        return wrapper
