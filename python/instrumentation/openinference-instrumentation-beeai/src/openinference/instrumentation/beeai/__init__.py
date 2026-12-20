import contextlib
import logging
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, Callable, Collection, Generator, Optional, cast

from opentelemetry import context as context_api
from opentelemetry.trace import StatusCode

from openinference.instrumentation._spans import OpenInferenceSpan
from openinference.instrumentation.config import _HIDDEN_FIELDS_KEY

if TYPE_CHECKING:
    from beeai_framework.emitter import EventMeta

from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.instrumentor import (  # type: ignore[import-untyped,unused-ignore]
    BaseInstrumentor,
)

from openinference.instrumentation import (
    OITracer,
    TraceConfig,
)
from openinference.instrumentation.beeai._span import SpanWrapper
from openinference.instrumentation.beeai._utils import _datetime_to_span_time, exception_handler
from openinference.instrumentation.beeai.processors.base import Processor
from openinference.instrumentation.beeai.processors.locator import ProcessorLocator

logger = logging.getLogger(__name__)

_instruments = ("beeai-framework >= 0.1.51",)
try:
    __version__ = version("beeai-framework")
except PackageNotFoundError:
    __version__ = "unknown"


class BeeAIInstrumentor(BaseInstrumentor):  # type: ignore[misc,unused-ignore]
    __slots__ = ("_tracer", "_cleanup", "_processes", "_processes_deps", "_process_contexts")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cleanup: Callable[[], None] = lambda: None
        self._processes: dict[str, Processor] = {}
        self._processes_deps: dict[str, list[Processor]] = {}
        self._process_contexts: dict[str, context_api.Context] = {}

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        try:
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

            from beeai_framework.emitter import Emitter, EmitterOptions

            self._cleanup = Emitter.root().match(
                "*.*",
                self._handler,
                EmitterOptions(match_nested=True, is_blocking=True),
            )
        except Exception as e:
            logger.error("Instrumentation error", exc_info=e)

    def _uninstrument(self, **kwargs: Any) -> None:
        self._cleanup()
        self._processes.clear()
        self._processes_deps.clear()
        self._process_contexts.clear()

    def _build_tree(self, processor: Processor, *, is_child: bool = False) -> None:
        # Replay each run in the context captured when it started so scoped
        # masking, suppression, and session/user attributes survive deferred
        # tree emission. Keep the enclosing span as parent and keep masking
        # additive for nested runs.
        run_context = self._process_contexts.pop(processor.run_id, None)
        token = None
        if run_context is not None:
            if is_child:
                effective_context = trace_api.set_span_in_context(
                    trace_api.get_current_span(), run_context
                )
                parent_hidden = cast(
                    Optional[frozenset[str]], context_api.get_value(_HIDDEN_FIELDS_KEY)
                )
                run_hidden = cast(
                    Optional[frozenset[str]],
                    context_api.get_value(_HIDDEN_FIELDS_KEY, run_context),
                )
                if parent_hidden or run_hidden:
                    effective_context = context_api.set_value(
                        _HIDDEN_FIELDS_KEY,
                        (parent_hidden or frozenset()) | (run_hidden or frozenset()),
                        effective_context,
                    )
                if context_api.get_value(
                    context_api._SUPPRESS_INSTRUMENTATION_KEY
                ) or context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY, run_context):
                    effective_context = context_api.set_value(
                        context_api._SUPPRESS_INSTRUMENTATION_KEY,
                        True,
                        effective_context,
                    )
            else:
                effective_context = run_context
            token = context_api.attach(effective_context)
        try:
            with self._build_tree_for_span(processor.span):
                for child in self._processes_deps.pop(processor.run_id, ()):
                    self._build_tree(child, is_child=True)
        finally:
            if token is not None:
                context_api.detach(token)
            self._processes.pop(processor.run_id, None)

    @contextlib.contextmanager
    def _build_tree_for_span(self, node: SpanWrapper) -> Generator[OpenInferenceSpan, None, None]:
        with self._tracer.start_as_current_span(
            name=node.name,
            openinference_span_kind=node.kind,
            attributes=node.attributes,
            start_time=_datetime_to_span_time(node.started_at) if node.started_at else None,
            end_on_exit=False,  # we do it manually
        ) as current_span:
            yield current_span

            for event in node.events:
                current_span.add_event(
                    name=event.name, attributes=event.attributes, timestamp=event.timestamp
                )

            for children in node.children:
                with self._build_tree_for_span(children):
                    pass

            current_span.set_status(node.status)
            if node.error is not None and node.status == StatusCode.ERROR:
                current_span.record_exception(node.error)

            current_span.end(_datetime_to_span_time(node.ended_at) if node.ended_at else None)

    @exception_handler
    async def _handler(self, data: Any, event: "EventMeta") -> None:
        if event.trace is None:
            return

        if event.trace.run_id not in self._processes:
            parent = (
                self._processes.get(event.trace.parent_run_id)
                if event.trace.parent_run_id
                else None
            )
            if event.trace.parent_run_id and not parent:
                raise ValueError(f"Parent run with ID {event.trace.parent_run_id} was not found!")

            node = ProcessorLocator.locate(data, event)
            self._processes[event.trace.run_id] = node
            self._processes_deps[event.trace.run_id] = []
            self._process_contexts[event.trace.run_id] = context_api.get_current()
            if parent is not None:
                self._processes_deps[parent.run_id].append(node)
        else:
            node = self._processes[event.trace.run_id]

        from beeai_framework.context import RunContextFinishEvent

        if isinstance(data, RunContextFinishEvent):
            await node.end(data, event)
            if event.trace.parent_run_id is None:
                self._build_tree(node)
        else:
            if event.context.get("internal"):
                return

            await node.update(
                data,
                event,
            )
