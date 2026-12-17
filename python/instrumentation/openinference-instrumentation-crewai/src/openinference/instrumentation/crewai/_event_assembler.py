from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.context import Context

from openinference.instrumentation import (
    OITracer,
    get_attributes_from_context,
)
from openinference.instrumentation.crewai._wrappers import (
    _flatten,
    _get_output_attributes,
    _hides_inputs,
)
from openinference.semconv.trace import (
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_MAX_BUFFERED_EVENT_ENTRIES = 1024
_MAX_OPEN_ENTRY_AGE_SECONDS = 300.0

# Events that start a whole run. CrewAI takes their parent from a context-local
# scope stack, which keeps the started ids of a run that was cancelled
# (`asyncio.CancelledError` skips CrewAI's end events), so the next run in the
# same task names the cancelled run's still-open span as its parent.
_RUN_STARTING_EVENT_TYPES = frozenset(
    {"crew_kickoff_started", "flow_started", "lite_agent_execution_started"}
)


@dataclass(frozen=True)
class _SpanStartSpec:
    name: str
    span_kind: OpenInferenceSpanKindValues
    attributes: dict[str, Any] = field(default_factory=dict)
    remember_as_agent: bool = False


@dataclass(frozen=True)
class _SpanEndSpec:
    output: Any = None
    error: Optional[str] = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _AgentHintKeys:
    task_id: Optional[str] = None
    agent_id: Optional[str] = None
    agent_key: Optional[str] = None
    agent_role: Optional[str] = None


@dataclass(frozen=True)
class _ContextHint:
    event_id: str
    context: Context


@dataclass
class _SpanEntry:
    span: trace_api.Span
    context: Context
    context_attributes: dict[str, Any]
    opened_at_monotonic: float
    agent_hint_keys: Optional[_AgentHintKeys] = None
    hide_inputs: bool = False


@dataclass
class _PendingEnd:
    output: Any
    error: Optional[str]
    attributes: dict[str, Any]
    end_time_ns: Optional[int]


@dataclass
class _TransparentScopeEntry:
    context: Context
    opened_at_monotonic: float


class CrewAIEventAssembler:
    """Assembles CrewAI start/end events into OpenTelemetry spans."""

    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer
        self._spans: "OrderedDict[str, _SpanEntry]" = OrderedDict()
        self._transparent_contexts: "OrderedDict[str, _TransparentScopeEntry]" = OrderedDict()
        self._finished_contexts: "OrderedDict[str, Context]" = OrderedDict()
        self._task_contexts_by_task_id: "OrderedDict[str, _ContextHint]" = OrderedDict()
        self._task_scope_keys_by_event_id: dict[str, str] = {}
        self._agent_contexts_by_task_id: "OrderedDict[str, _ContextHint]" = OrderedDict()
        self._agent_contexts_by_agent_id: "OrderedDict[str, _ContextHint]" = OrderedDict()
        self._agent_contexts_by_agent_key: "OrderedDict[str, _ContextHint]" = OrderedDict()
        self._agent_contexts_by_agent_role: "OrderedDict[str, _ContextHint]" = OrderedDict()
        self._pending_ends: "OrderedDict[str, _PendingEnd]" = OrderedDict()
        self._pending_starts: "OrderedDict[str, list[Callable[[], None]]]" = OrderedDict()
        self._pending_start_event_ids: deque[str] = deque()
        self._pending_starts_draining = False
        self._closed_transparent_scopes: "OrderedDict[str, None]" = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def _now_monotonic() -> float:
        return time.monotonic()

    def start_span(self, event: Any, spec: _SpanStartSpec) -> None:
        context_attributes = dict(get_attributes_from_context())
        hide_inputs = _hides_inputs(self._tracer)

        def start(parent_context: Context) -> None:
            span_attributes = dict(
                _flatten({SpanAttributes.OPENINFERENCE_SPAN_KIND: spec.span_kind})
            )
            span_attributes.update(spec.attributes)

            span = self._tracer.start_span(
                name=spec.name,
                context=parent_context,
                attributes=span_attributes,
                start_time=self._get_start_time_ns(event),
                record_exception=False,
                set_status_on_exception=False,
            )
            span_context = trace_api.set_span_in_context(span, parent_context)

            event_id = getattr(event, "event_id", None)
            if not event_id:
                span.end()
                return

            with self._lock:
                self._evict_stale_live_state_locked()
                agent_hint_keys = None
                if spec.remember_as_agent:
                    agent_hint_keys = self._remember_agent_context_locked(
                        event, span_context, event_id
                    )
                span_entry = _SpanEntry(
                    span=span,
                    context=span_context,
                    context_attributes=context_attributes,
                    opened_at_monotonic=self._now_monotonic(),
                    agent_hint_keys=agent_hint_keys,
                    hide_inputs=hide_inputs,
                )
                self._spans[event_id] = span_entry
                pending_end = self._pending_ends.pop(event_id, None)
                if pending_end is not None:
                    self._spans.pop(event_id, None)
                    if span_entry.agent_hint_keys is not None:
                        self._forget_agent_context_locked(event_id, span_entry.agent_hint_keys)
                    self._remember_finished_context_locked(event_id, span_entry.context)
                else:
                    pending_end = None

            if pending_end is not None:
                self._finalize_span(
                    span_entry,
                    _SpanEndSpec(
                        output=pending_end.output,
                        error=pending_end.error,
                        attributes=pending_end.attributes,
                    ),
                    pending_end.end_time_ns,
                )

            self._drain_pending_starts(event_id)

        self._with_resolved_parent_context(event, start)

    def end_span(self, event: Any, spec: _SpanEndSpec) -> None:
        event_id = getattr(event, "started_event_id", None) or getattr(event, "event_id", None)
        if not event_id:
            return

        end_time_ns = self._get_end_time_ns(event)

        with self._lock:
            self._evict_stale_live_state_locked()
            entry = self._spans.pop(event_id, None)
            if entry is None:
                self._remember_pending_end_locked(
                    event_id,
                    _PendingEnd(
                        output=spec.output,
                        error=spec.error,
                        attributes=dict(spec.attributes),
                        end_time_ns=end_time_ns,
                    ),
                )
                return
            if entry.agent_hint_keys is not None:
                self._forget_agent_context_locked(event_id, entry.agent_hint_keys)
            self._remember_finished_context_locked(event_id, entry.context)

        self._finalize_span(entry, spec, end_time_ns)

    def open_scope(self, event: Any) -> None:
        def open_scope(parent_context: Context) -> None:
            event_id = getattr(event, "event_id", None)
            if not event_id:
                return

            with self._lock:
                self._evict_stale_live_state_locked()
                if event_id in self._closed_transparent_scopes:
                    self._closed_transparent_scopes.pop(event_id, None)
                    self._remember_finished_context_locked(event_id, parent_context)
                else:
                    self._transparent_contexts[event_id] = _TransparentScopeEntry(
                        context=parent_context,
                        opened_at_monotonic=self._now_monotonic(),
                    )
                    if (task_key := self._get_task_hint_key(event)) is not None:
                        self._task_scope_keys_by_event_id[event_id] = task_key
                        self._remember_context_hint_locked(
                            self._task_contexts_by_task_id,
                            task_key,
                            parent_context,
                            event_id,
                        )

            self._drain_pending_starts(event_id)

        self._with_resolved_parent_context(event, open_scope)

    def close_scope(self, event: Any) -> None:
        event_id = getattr(event, "started_event_id", None) or getattr(event, "event_id", None)
        if not event_id:
            return

        with self._lock:
            self._evict_stale_live_state_locked()
            scope_entry = self._transparent_contexts.pop(event_id, None)
            task_key = self._task_scope_keys_by_event_id.pop(event_id, None)
            if scope_entry is not None:
                if task_key is not None:
                    self._forget_context_hint_locked(
                        self._task_contexts_by_task_id, task_key, event_id
                    )
                self._remember_finished_context_locked(event_id, scope_entry.context)
                return
            if task_key is not None:
                self._forget_context_hint_locked(self._task_contexts_by_task_id, task_key, event_id)
            self._remember_closed_scope_locked(event_id)

    def shutdown(self) -> None:
        with self._lock:
            for entry in self._spans.values():
                try:
                    entry.span.set_status(trace_api.StatusCode.ERROR)
                    entry.span.end()
                except Exception:
                    logger.debug("Failed to end open span during shutdown", exc_info=True)

            self._spans.clear()
            self._transparent_contexts.clear()
            self._finished_contexts.clear()
            self._task_contexts_by_task_id.clear()
            self._task_scope_keys_by_event_id.clear()
            self._agent_contexts_by_task_id.clear()
            self._agent_contexts_by_agent_id.clear()
            self._agent_contexts_by_agent_key.clear()
            self._agent_contexts_by_agent_role.clear()
            self._pending_ends.clear()
            self._pending_starts.clear()
            self._pending_start_event_ids.clear()
            self._pending_starts_draining = False
            self._closed_transparent_scopes.clear()

    @staticmethod
    def _to_time_ns(value: Any) -> Optional[int]:
        if not isinstance(value, datetime):
            return None
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            return None
        value = value.astimezone(timezone.utc)
        return int(value.timestamp() * 1_000_000_000)

    def _get_start_time_ns(self, event: Any) -> Optional[int]:
        return self._to_time_ns(getattr(event, "timestamp", None))

    def _get_end_time_ns(self, event: Any) -> Optional[int]:
        for attr_name in ("finished_at", "timestamp"):
            if (time_ns := self._to_time_ns(getattr(event, attr_name, None))) is not None:
                return time_ns
        return None

    def _finalize_span(
        self,
        entry: _SpanEntry,
        spec: _SpanEndSpec,
        end_time_ns: Optional[int],
    ) -> None:
        span = entry.span
        try:
            if spec.error:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, spec.error))
            else:
                span.set_status(trace_api.StatusCode.OK)
                if spec.output is not None:
                    span.set_attributes(_get_output_attributes(spec.output, entry.hide_inputs))
            if spec.attributes:
                span.set_attributes(spec.attributes)
            if entry.context_attributes:
                span.set_attributes(entry.context_attributes)
        finally:
            span.end(end_time_ns)

    def _remember_finished_context_locked(self, event_id: str, context: Context) -> None:
        self._finished_contexts.pop(event_id, None)
        self._finished_contexts[event_id] = context
        self._trim_ordered_cache_locked("finished context", self._finished_contexts)

    def _remember_pending_end_locked(self, event_id: str, pending_end: _PendingEnd) -> None:
        self._pending_ends.pop(event_id, None)
        self._pending_ends[event_id] = pending_end
        self._trim_ordered_cache_locked("pending end", self._pending_ends)

    def _remember_closed_scope_locked(self, event_id: str) -> None:
        self._closed_transparent_scopes.pop(event_id, None)
        self._closed_transparent_scopes[event_id] = None
        self._trim_ordered_cache_locked("closed transparent scope", self._closed_transparent_scopes)

    def _trim_ordered_cache_locked(
        self,
        cache_name: str,
        cache: "OrderedDict[str, Any]",
    ) -> None:
        while len(cache) > _MAX_BUFFERED_EVENT_ENTRIES:
            evicted_key, evicted_value = cache.popitem(last=False)
            extra = ""
            if isinstance(evicted_value, list):
                extra = f" ({len(evicted_value)} buffered callbacks dropped)"
            logger.warning(
                "Evicting oldest %s entry for %s after reaching %d buffered entries%s",
                cache_name,
                evicted_key,
                _MAX_BUFFERED_EVENT_ENTRIES,
                extra,
            )

    def _evict_stale_live_state_locked(self) -> None:
        cutoff = self._now_monotonic() - _MAX_OPEN_ENTRY_AGE_SECONDS

        while self._spans:
            oldest_event_id, entry = next(iter(self._spans.items()))
            if entry.opened_at_monotonic > cutoff:
                break
            self._spans.popitem(last=False)
            if entry.agent_hint_keys is not None:
                self._forget_agent_context_locked(oldest_event_id, entry.agent_hint_keys)
            self._remember_finished_context_locked(oldest_event_id, entry.context)
            logger.warning(
                "Evicting stale open span for %s after %.1f seconds without a completion event",
                oldest_event_id,
                self._now_monotonic() - entry.opened_at_monotonic,
            )
            try:
                entry.span.set_status(
                    trace_api.Status(
                        trace_api.StatusCode.ERROR,
                        "Open span evicted after exceeding max age without a completion event",
                    )
                )
                entry.span.end()
            except Exception:
                logger.debug("Failed to end stale open span for %s", oldest_event_id, exc_info=True)

        while self._transparent_contexts:
            oldest_event_id, scope_entry = next(iter(self._transparent_contexts.items()))
            if scope_entry.opened_at_monotonic > cutoff:
                break
            self._transparent_contexts.popitem(last=False)
            if (
                task_key := self._task_scope_keys_by_event_id.pop(oldest_event_id, None)
            ) is not None:
                self._forget_context_hint_locked(
                    self._task_contexts_by_task_id,
                    task_key,
                    oldest_event_id,
                )
            self._remember_finished_context_locked(oldest_event_id, scope_entry.context)
            logger.warning(
                "Evicting stale transparent scope for %s after %.1f seconds without a close event",
                oldest_event_id,
                self._now_monotonic() - scope_entry.opened_at_monotonic,
            )

    @staticmethod
    def _normalize_hint_key(value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _get_task_hint_key(self, event: Any) -> Optional[str]:
        task = getattr(event, "task", None)
        return self._normalize_hint_key(
            getattr(task, "id", None) or getattr(event, "task_id", None)
        )

    def _remember_context_hint_locked(
        self,
        cache: "OrderedDict[str, _ContextHint]",
        value: Any,
        context: Context,
        event_id: str,
    ) -> None:
        if not (key := self._normalize_hint_key(value)):
            return
        cache.pop(key, None)
        cache[key] = _ContextHint(event_id=event_id, context=context)
        self._trim_ordered_cache_locked("context hint", cache)

    def _forget_context_hint_locked(
        self,
        cache: "OrderedDict[str, _ContextHint]",
        value: Any,
        event_id: str,
    ) -> None:
        if not (key := self._normalize_hint_key(value)):
            return
        if (hint := cache.get(key)) is not None and hint.event_id == event_id:
            cache.pop(key, None)

    def _remember_agent_context_locked(
        self,
        event: Any,
        context: Context,
        event_id: str,
    ) -> _AgentHintKeys:
        task = getattr(event, "task", None)
        agent = getattr(event, "agent", None)
        agent_info = getattr(event, "agent_info", None) or {}

        hint_keys = _AgentHintKeys(
            task_id=self._normalize_hint_key(
                getattr(task, "id", None) or getattr(event, "task_id", None)
            ),
            agent_id=self._normalize_hint_key(
                getattr(agent, "id", None)
                or getattr(event, "agent_id", None)
                or agent_info.get("id")
            ),
            agent_key=self._normalize_hint_key(
                getattr(agent, "key", None)
                or getattr(event, "agent_key", None)
                or agent_info.get("key")
            ),
            agent_role=self._normalize_hint_key(
                getattr(agent, "role", None)
                or getattr(event, "agent_role", None)
                or agent_info.get("role")
            ),
        )

        self._remember_context_hint_locked(
            self._agent_contexts_by_task_id,
            hint_keys.task_id,
            context,
            event_id,
        )
        self._remember_context_hint_locked(
            self._agent_contexts_by_agent_id,
            hint_keys.agent_id,
            context,
            event_id,
        )
        self._remember_context_hint_locked(
            self._agent_contexts_by_agent_key,
            hint_keys.agent_key,
            context,
            event_id,
        )
        self._remember_context_hint_locked(
            self._agent_contexts_by_agent_role,
            hint_keys.agent_role,
            context,
            event_id,
        )
        return hint_keys

    def _forget_agent_context_locked(self, event_id: str, hint_keys: _AgentHintKeys) -> None:
        self._forget_context_hint_locked(
            self._agent_contexts_by_task_id, hint_keys.task_id, event_id
        )
        self._forget_context_hint_locked(
            self._agent_contexts_by_agent_id, hint_keys.agent_id, event_id
        )
        self._forget_context_hint_locked(
            self._agent_contexts_by_agent_key, hint_keys.agent_key, event_id
        )
        self._forget_context_hint_locked(
            self._agent_contexts_by_agent_role, hint_keys.agent_role, event_id
        )

    def _get_context_hint(
        self, cache: "OrderedDict[str, _ContextHint]", value: Any
    ) -> Optional[Context]:
        if not (key := self._normalize_hint_key(value)):
            return None
        with self._lock:
            hint = cache.pop(key, None)
            if hint is not None:
                cache[key] = hint
                return hint.context
            return None

    def _get_fallback_parent_context(self, event: Any) -> Optional[Context]:
        event_type = str(getattr(event, "type", "") or "")
        if not (event_type.startswith("tool_usage_") or event_type.startswith("llm_call_")):
            return None

        task_id = getattr(event, "task_id", None)
        for cache in (self._agent_contexts_by_task_id, self._task_contexts_by_task_id):
            context = self._get_context_hint(cache, task_id)
            if context is not None:
                return context

        for cache, value in (
            (self._agent_contexts_by_agent_id, getattr(event, "agent_id", None)),
            (self._agent_contexts_by_agent_key, getattr(event, "agent_key", None)),
            (self._agent_contexts_by_agent_role, getattr(event, "agent_role", None)),
        ):
            context = self._get_context_hint(cache, value)
            if context is not None:
                return context
        return None

    def _get_context_for_event(self, event_id: Optional[str]) -> Optional[Context]:
        if not event_id:
            return None
        with self._lock:
            if (entry := self._spans.get(event_id)) is not None:
                return entry.context
            if (scope_entry := self._transparent_contexts.get(event_id)) is not None:
                return scope_entry.context
            context = self._finished_contexts.pop(event_id, None)
            if context is not None:
                self._finished_contexts[event_id] = context
            return context

    def _queue_pending_start(self, parent_event_id: str, callback: Callable[[], None]) -> None:
        with self._lock:
            callbacks = self._pending_starts.setdefault(parent_event_id, [])
            callbacks.append(callback)
            self._pending_starts.move_to_end(parent_event_id)
            self._trim_ordered_cache_locked("pending start", self._pending_starts)

    def _drain_pending_starts(self, event_id: str) -> None:
        with self._lock:
            self._pending_start_event_ids.append(event_id)
            if self._pending_starts_draining:
                return
            self._pending_starts_draining = True

        while True:
            with self._lock:
                if not self._pending_start_event_ids:
                    self._pending_starts_draining = False
                    return
                current_event_id = self._pending_start_event_ids.popleft()
                callbacks = self._pending_starts.pop(current_event_id, [])
            for callback in callbacks:
                try:
                    callback()
                except Exception:
                    logger.debug(
                        "Failed to start pending child span for parent %s",
                        current_event_id,
                        exc_info=True,
                    )

    @staticmethod
    def _is_from_another_trace(
        event: Any, parent_context: Context, caller_context: Context
    ) -> bool:
        """
        A run that starts under a span of the caller's stays in the caller's trace. If
        the parent CrewAI names for it sits in another trace, that parent is left over
        from an earlier run (see `_RUN_STARTING_EVENT_TYPES`).
        """
        if str(getattr(event, "type", "") or "") not in _RUN_STARTING_EVENT_TYPES:
            return False
        caller_span_context = trace_api.get_current_span(caller_context).get_span_context()
        if not caller_span_context.is_valid:
            return False
        parent_span_context = trace_api.get_current_span(parent_context).get_span_context()
        return parent_span_context.trace_id != caller_span_context.trace_id

    def _with_resolved_parent_context(
        self,
        event: Any,
        callback: Callable[[Context], None],
        caller_context: Optional[Context] = None,
    ) -> None:
        if caller_context is None:
            caller_context = context_api.get_current()
        parent_event_id = getattr(event, "parent_event_id", None)
        if not parent_event_id:
            if (fallback_context := self._get_fallback_parent_context(event)) is not None:
                callback(fallback_context)
                return
            callback(context_api.get_current())
            return

        if (parent_context := self._get_context_for_event(parent_event_id)) is not None:
            if self._is_from_another_trace(event, parent_context, caller_context):
                callback(caller_context)
                return
            callback(parent_context)
            return

        def retry() -> None:
            self._with_resolved_parent_context(event, callback, caller_context)

        self._queue_pending_start(parent_event_id, retry)
