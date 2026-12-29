import logging
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from importlib import import_module
from types import ModuleType
from typing import Any, Callable, Collection, Optional, cast

from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.instrumentor import (  # type: ignore[attr-defined,unused-ignore]
    BaseInstrumentor,
)
from wrapt import wrap_function_wrapper

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.haystack._wrappers import (
    _AsyncComponentRunWrapper,
    _AsyncPipelineRunAsyncGeneratorWrapper,
    _AsyncPipelineRunComponentWrapper,
    _AsyncPipelineWrapper,
    _ComponentRunWrapper,
    _PipelineRunComponentWrapper,
    _PipelineWrapper,
)
from openinference.instrumentation.haystack.version import __version__

logger = logging.getLogger(__name__)

_instruments = ("haystack-ai >= 2.18.0",)

_THREAD_POOL_MODULES = (
    "haystack.components.extractors.llm_metadata_extractor",
    "haystack.components.extractors.image.llm_document_content_extractor",
)


def _make_context_propagating_executor(original_executor: Any) -> Any:
    """Wrap a ThreadPoolExecutor class or factory so submitted work inherits contextvars."""
    if isinstance(original_executor, type) and issubclass(original_executor, ThreadPoolExecutor):

        class _ContextPropagatingThreadPoolExecutor(original_executor):  # type: ignore[misc]
            def submit(
                self,
                fn: Callable[..., Any],
                /,
                *args: Any,
                **kwargs: Any,
            ) -> Future[Any]:
                ctx = copy_context()
                return cast(Future[Any], super().submit(ctx.run, fn, *args, **kwargs))

        return _ContextPropagatingThreadPoolExecutor

    def _factory(*args: Any, **kwargs: Any) -> Any:
        executor = original_executor(*args, **kwargs)
        original_submit = executor.submit

        def _submit(fn: Callable[..., Any], /, *fn_args: Any, **fn_kwargs: Any) -> Any:
            ctx = copy_context()
            return original_submit(ctx.run, fn, *fn_args, **fn_kwargs)

        executor.submit = _submit
        return executor

    return _factory


class HaystackInstrumentor(BaseInstrumentor):  # type: ignore[misc,unused-ignore]
    """An instrumentor for the Haystack framework."""

    __slots__ = (
        "_original_pipeline_run",
        "_original_pipeline_run_component",
        "_original_component_run_methods",
        "_original_async_pipeline_run",
        "_original_async_pipeline_run_async",
        "_original_async_pipeline_run_async_generator",
        "_original_async_pipeline_run_component_async",
        "_original_component_run_async_methods",
        "_original_thread_pool_executors",
        "_async_pipeline_cls",
        "_tracer",
    )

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
        from haystack.core.pipeline.pipeline import Pipeline

        # haystack-ai < 3.0.0 keeps async pipeline execution in a dedicated `AsyncPipeline` class
        # (also exported as `haystack.AsyncPipeline`). haystack-ai >= 3.0.0 removed it and merged
        # its async methods (`run_async`, `run_async_generator`, `_run_component_async`) into the
        # unified `Pipeline`. Resolve whichever exists so both versions are instrumented.
        async_pipeline_cls: type[Any] = Pipeline
        async_pipeline_module = "haystack.core.pipeline.pipeline"
        try:
            from haystack.core.pipeline.async_pipeline import AsyncPipeline

            async_pipeline_cls = AsyncPipeline
            async_pipeline_module = "haystack.core.pipeline.async_pipeline"
        except ImportError:
            pass
        self._async_pipeline_cls = async_pipeline_cls

        self._original_pipeline_run = Pipeline.run
        wrap_function_wrapper(
            "haystack.core.pipeline.pipeline",
            "Pipeline.run",
            _PipelineWrapper(tracer=self._tracer),  # type: ignore[arg-type]
        )
        # When the async pipeline is a distinct class it has its own sync `run`; on haystack-ai
        # >= 3.0.0 it is `Pipeline`, whose `run` we already wrapped above.
        self._original_async_pipeline_run: Optional[Callable[..., Any]] = None
        if async_pipeline_cls is not Pipeline:
            self._original_async_pipeline_run = async_pipeline_cls.run
            wrap_function_wrapper(
                async_pipeline_module,
                f"{async_pipeline_cls.__name__}.run",
                _PipelineWrapper(tracer=self._tracer),  # type: ignore[arg-type]
            )
        self._original_async_pipeline_run_async = async_pipeline_cls.run_async
        wrap_function_wrapper(
            async_pipeline_module,
            f"{async_pipeline_cls.__name__}.run_async",
            _AsyncPipelineWrapper(tracer=self._tracer),  # type: ignore[arg-type]
        )
        self._original_async_pipeline_run_async_generator = async_pipeline_cls.run_async_generator
        wrap_function_wrapper(
            async_pipeline_module,
            f"{async_pipeline_cls.__name__}.run_async_generator",
            _AsyncPipelineRunAsyncGeneratorWrapper(tracer=self._tracer),  # type: ignore[arg-type]
        )

        original = Pipeline.__dict__["_run_component"]
        self._original_pipeline_run_component = original.__func__
        self._original_component_run_methods: dict[type[Any], Callable[..., Any]] = {}
        self._original_component_run_async_methods: dict[type[Any], Callable[..., Any]] = {}

        def wrap_component_run_method(
            component_cls: type[Any], run_method: Callable[..., Any]
        ) -> None:
            method_name = getattr(run_method, "__name__", None)
            if method_name is None and hasattr(run_method, "__func__"):
                method_name = getattr(run_method.__func__, "__name__", None)

            if method_name not in ("run", "run_async"):
                return

            # Wrap the class that defines run/run_async in the MRO so subclasses that
            # inherit it (e.g. AzureOpenAIChatGenerator, SuperComponent, or user
            # subclasses) are traced once through their parent's wrapper and leave no
            # stale wrapper on the subclass after uninstrument().
            defining_cls = next(
                (cls for cls in component_cls.__mro__ if method_name in cls.__dict__),
                None,
            )
            if defining_cls is None:
                return

            if method_name == "run":
                if defining_cls in self._original_component_run_methods:
                    return
                self._original_component_run_methods[defining_cls] = defining_cls.__dict__["run"]
                wrap_function_wrapper(
                    defining_cls,
                    "run",
                    _ComponentRunWrapper(tracer=self._tracer),  # type: ignore[arg-type]
                )
            elif method_name == "run_async":
                if defining_cls in self._original_component_run_async_methods:
                    return
                self._original_component_run_async_methods[defining_cls] = defining_cls.__dict__[
                    "run_async"
                ]
                wrap_function_wrapper(
                    defining_cls,
                    "run_async",
                    _AsyncComponentRunWrapper(tracer=self._tracer),  # type: ignore[arg-type]
                )

        wrap_function_wrapper(
            Pipeline,
            "_run_component",
            _PipelineRunComponentWrapper(
                tracer=self._tracer,  # type: ignore[arg-type]
                wrap_component_run_method=wrap_component_run_method,
            ),
        )

        async_original = async_pipeline_cls.__dict__["_run_component_async"]
        self._original_async_pipeline_run_component_async = async_original.__func__

        wrap_function_wrapper(
            async_pipeline_cls,
            "_run_component_async",
            _AsyncPipelineRunComponentWrapper(
                tracer=self._tracer,  # type: ignore[arg-type]
                wrap_component_run_method=wrap_component_run_method,
            ),
        )

        # Patch Haystack extractor modules that dispatch LLM calls to ThreadPoolExecutor so
        # worker threads inherit suppress_tracing(), using_trace_config(), using_session(),
        # using_attributes(), and the active parent span.
        self._original_thread_pool_executors: dict[ModuleType, Any] = {}
        for module_name in _THREAD_POOL_MODULES:
            try:
                module = import_module(module_name)
            except ImportError:
                continue
            original_executor = getattr(module, "ThreadPoolExecutor", None)
            if original_executor is not None:
                self._original_thread_pool_executors[module] = original_executor
                setattr(
                    module,
                    "ThreadPoolExecutor",
                    _make_context_propagating_executor(original_executor),
                )

        from haystack.core.component.component import component

        for class_path, cls in component.registry.items():
            # Ensure the class looks like a Component (has run or run_async)
            if hasattr(cls, "run"):
                wrap_component_run_method(cls, cls.run)
            if hasattr(cls, "run_async"):
                wrap_component_run_method(cls, cls.run_async)

    def _uninstrument(self, **kwargs: Any) -> None:
        from haystack.core.pipeline.pipeline import Pipeline

        AsyncPipeline = self._async_pipeline_cls

        if self._original_pipeline_run is not None:
            setattr(Pipeline, "run", self._original_pipeline_run)

        if self._original_async_pipeline_run is not None:
            setattr(AsyncPipeline, "run", self._original_async_pipeline_run)

        if self._original_async_pipeline_run_async is not None:
            setattr(AsyncPipeline, "run_async", self._original_async_pipeline_run_async)

        if self._original_async_pipeline_run_async_generator is not None:
            setattr(
                AsyncPipeline,
                "run_async_generator",
                self._original_async_pipeline_run_async_generator,
            )

        if self._original_pipeline_run_component is not None:
            setattr(Pipeline, "_run_component", staticmethod(self._original_pipeline_run_component))

        for component_cls, original_run_method in self._original_component_run_methods.items():
            setattr(component_cls, "run", original_run_method)
        self._original_component_run_methods.clear()

        if self._original_async_pipeline_run_component_async is not None:
            setattr(
                AsyncPipeline,
                "_run_component_async",
                staticmethod(self._original_async_pipeline_run_component_async),
            )

        for component_cls, original_run_mt in self._original_component_run_async_methods.items():
            setattr(component_cls, "run_async", original_run_mt)
        self._original_component_run_async_methods.clear()

        for module, original_executor in self._original_thread_pool_executors.items():
            setattr(module, "ThreadPoolExecutor", original_executor)
        self._original_thread_pool_executors.clear()
