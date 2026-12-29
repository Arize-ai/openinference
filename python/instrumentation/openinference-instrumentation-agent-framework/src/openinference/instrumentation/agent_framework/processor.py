"""Microsoft Agent Framework to OpenInference Span Processor.

This module provides a span processor that converts Microsoft Agent Framework's native
OpenTelemetry spans (using GenAI semantic conventions) to OpenInference format for
compatibility with OpenInference-compliant backends like Arize Phoenix.

The processor transforms:
- GenAI attributes (gen_ai.*) to OpenInference attributes (llm.*, tool.*, etc.)
- Span names to OpenInference span kinds (AGENT, CHAIN, TOOL, LLM)
- Message structures to OpenInference flattened format
- Token usage attributes to OpenInference format
"""

import logging
import threading
import weakref
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.trace import Status, StatusCode

from openinference.instrumentation import TraceConfig, get_current_trace_config
from openinference.instrumentation.agent_framework.semantic_conventions import (
    RAW_INPUT_MESSAGE_KEYS,
    RAW_INPUT_PREFIXES,
    RAW_INVOCATION_PARAMETER_KEYS,
    RAW_OUTPUT_MESSAGE_KEYS,
    RAW_OUTPUT_PREFIXES,
    TOOL_ARGUMENTS,
    TOOL_DEFINITIONS,
    TOOL_RESULT,
    get_attributes,
)
from openinference.instrumentation.agent_framework.utils import SpanFilter, should_export_span
from openinference.instrumentation.agent_framework.version import __version__
from openinference.semconv.trace import SpanAttributes

logger = logging.getLogger(__name__)

_INPUT_EVENTS: FrozenSet[str] = frozenset(
    {
        "gen_ai.system.message",
        "gen_ai.user.message",
        "gen_ai.assistant.message",
        "gen_ai.tool.message",
    }
)
_OUTPUT_EVENTS: FrozenSet[str] = frozenset({"gen_ai.choice"})
_RAW_TOOL_KEYS: FrozenSet[str] = frozenset({TOOL_DEFINITIONS})


class AgentFrameworkToOpenInferenceProcessor(SpanProcessor):
    """
    SpanProcessor that converts Microsoft Agent Framework telemetry attributes
    to OpenInference format for compatibility with OpenInference-compliant backends.

    This processor intercepts spans on completion and transforms their attributes
    from the GenAI semantic conventions used by Microsoft Agent Framework to the
    OpenInference semantic conventions.

    Usage:
        ```python
        from opentelemetry.sdk.trace import TracerProvider
        from openinference.instrumentation.agent_framework import (
            AgentFrameworkToOpenInferenceProcessor
        )

        provider = TracerProvider()
        provider.add_span_processor(
            AgentFrameworkToOpenInferenceProcessor(debug=False)
        )
        ```
    """

    def __init__(
        self,
        debug: bool = False,
        span_filter: Optional[SpanFilter] = None,
        config: Optional[TraceConfig] = None,
    ) -> None:
        """
        Initialize the processor.

        Args:
            debug: Whether to log debug information about transformations
            span_filter: Optional filter function to determine if a span should be processed
            config: Controls which inputs, outputs, tools, and parameters are masked or
                redacted on exported spans. Defaults to a ``TraceConfig`` built from the
                ``OPENINFERENCE_HIDE_*`` environment variables.
        """
        super().__init__()
        self.debug = debug
        self._span_filter = span_filter
        self._config = config or TraceConfig()
        # Configs resolved from an active using_trace_config at span start, keyed by
        # (trace_id, span_id). Only spans started under an override get an entry.
        self._span_configs: Dict[Tuple[int, int], TraceConfig] = {}
        self._span_finalizers: Dict[Tuple[int, int], weakref.finalize] = {}
        self._span_configs_lock = threading.RLock()

    @staticmethod
    def _span_key(span: Any) -> Optional[Tuple[int, int]]:
        get_ctx = getattr(span, "get_span_context", None)
        if not callable(get_ctx):
            return None
        span_context = get_ctx()
        if span_context is None:
            return None
        trace_id = getattr(span_context, "trace_id", None)
        span_id = getattr(span_context, "span_id", None)
        if trace_id is None or span_id is None:
            return None
        return (int(trace_id), int(span_id))

    def _discard_span_config(self, span_key: Tuple[int, int]) -> None:
        with self._span_configs_lock:
            self._span_configs.pop(span_key, None)
            self._span_finalizers.pop(span_key, None)

    def _pop_span_config(self, span: Any) -> TraceConfig:
        span_key = self._span_key(span)
        if span_key is None:
            return self._config
        with self._span_configs_lock:
            finalizer = self._span_finalizers.pop(span_key, None)
            if finalizer is not None:
                finalizer.detach()
            return self._span_configs.pop(span_key, self._config)

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        """Capture any active ``using_trace_config`` override for this span's lifetime."""
        config = get_current_trace_config(self._config)
        if config is self._config:
            return
        span_key = self._span_key(span)
        if span_key is None:
            return
        with self._span_configs_lock:
            previous_finalizer = self._span_finalizers.pop(span_key, None)
            if previous_finalizer is not None:
                previous_finalizer.detach()
            self._span_configs[span_key] = config
            try:
                finalizer = weakref.finalize(span, self._discard_span_config, span_key)
                finalizer.atexit = False
                self._span_finalizers[span_key] = finalizer
            except TypeError:
                pass

    @staticmethod
    def _mask_attributes(config: TraceConfig, attrs: Dict[str, Any]) -> Dict[str, Any]:
        """Apply ``TraceConfig`` to OpenInference attributes; ``None`` values are dropped."""
        masked: Dict[str, Any] = {}
        for key, value in attrs.items():
            if key == SpanAttributes.TOOL_PARAMETERS and config.hide_inputs:
                # _extract_tool_attributes places runtime tool argument values in tool.parameters.
                continue
            masked_value = config.mask(key, value)
            if masked_value is not None:
                masked[key] = masked_value
        return masked

    @staticmethod
    def _hidden_sides(config: TraceConfig) -> Tuple[bool, bool]:
        """Return whether ``config`` hides input messages or output messages."""
        return (
            bool(
                config.hide_inputs
                or config.hide_input_messages
                or config.hide_input_text
                or config.hide_input_images
                or config.hide_prompts
            ),
            bool(
                config.hide_outputs
                or config.hide_output_messages
                or config.hide_output_text
                or config.hide_choices
            ),
        )

    @staticmethod
    def _without_hidden_content(config: TraceConfig, attrs: Dict[str, Any]) -> Dict[str, Any]:
        """Drop raw GenAI attributes whose content is hidden by ``config``."""
        hide_input, hide_output = AgentFrameworkToOpenInferenceProcessor._hidden_sides(config)
        hide_tools = bool(config.hide_inputs or config.hide_llm_tools)
        hide_invocation_params = bool(config.hide_llm_invocation_parameters)
        if not (hide_input or hide_output or hide_tools or hide_invocation_params):
            return attrs

        hidden_exact: set[str] = set()
        hidden_prefixes: List[str] = []
        if hide_input:
            hidden_exact.update(RAW_INPUT_MESSAGE_KEYS)
            hidden_prefixes.extend(RAW_INPUT_PREFIXES)
        if config.hide_inputs:
            hidden_exact.add(TOOL_ARGUMENTS)
        if hide_output:
            hidden_exact.update(RAW_OUTPUT_MESSAGE_KEYS)
            hidden_prefixes.extend(RAW_OUTPUT_PREFIXES)
        if config.hide_outputs:
            hidden_exact.add(TOOL_RESULT)
        if hide_tools:
            hidden_exact.update(_RAW_TOOL_KEYS)
        if hide_invocation_params:
            hidden_exact.update(RAW_INVOCATION_PARAMETER_KEYS)

        prefixes = tuple(hidden_prefixes)
        return {
            key: value
            for key, value in attrs.items()
            if key not in hidden_exact and (not prefixes or not key.startswith(prefixes))
        }

    @staticmethod
    def _strip_hidden_events(config: TraceConfig, span: Any) -> None:
        """Drop ``gen_ai.*`` events whose content is hidden by ``config``."""
        hide_input, hide_output = AgentFrameworkToOpenInferenceProcessor._hidden_sides(config)
        hide_tools = bool(config.hide_inputs or config.hide_llm_tools)
        if not (hide_input or hide_output or hide_tools):
            return
        events = getattr(span, "_events", None)
        if not events:
            return

        input_keys = RAW_INPUT_MESSAGE_KEYS | ({TOOL_ARGUMENTS} if config.hide_inputs else set())
        output_keys = RAW_OUTPUT_MESSAGE_KEYS | ({TOOL_RESULT} if config.hide_outputs else set())

        def _is_hidden(event: Any) -> bool:
            name = getattr(event, "name", "")
            if name == "exception":
                return False
            keys = set(getattr(event, "attributes", None) or {})
            if hide_input and (
                name in _INPUT_EVENTS
                or bool(keys & input_keys)
                or any(k.startswith(RAW_INPUT_PREFIXES) for k in keys)
            ):
                return True
            if hide_output and (
                name in _OUTPUT_EVENTS
                or bool(keys & output_keys)
                or any(k.startswith(RAW_OUTPUT_PREFIXES) for k in keys)
            ):
                return True
            if hide_tools and bool(keys & _RAW_TOOL_KEYS):
                return True
            return False

        filtered = [event for event in events if not _is_hidden(event)]
        if len(filtered) != len(events):
            span._events = filtered

    def on_end(self, span: ReadableSpan) -> None:
        """
        Called when a span ends. Transform the span attributes from Microsoft Agent
        Framework GenAI format to OpenInference format.
        """
        config = self._pop_span_config(span)
        if not hasattr(span, "_attributes") or not span._attributes:
            return

        original_attrs = dict(span._attributes)
        try:
            # Get span context information
            span_context = span.get_span_context()
            if span_context is None:
                return
            span_id = span_context.span_id

            # Get OpenInference attributes from the transformation function
            openinference_attributes_iter = get_attributes(
                original_attrs, span.name, span_id, config=config
            )
            openinference_attributes = dict(openinference_attributes_iter)

            # Merge unhidden original attributes with masked OpenInference attributes
            span._attributes = {  # type: ignore[assignment,unused-ignore]
                **self._without_hidden_content(config, original_attrs),
                **self._mask_attributes(config, openinference_attributes),
            }
            self._strip_hidden_events(config, span)

            # MS Agent Framework only sets ERROR status, not OK - set OK for successful spans
            if not span.status.status_code == StatusCode.ERROR:
                span._status = Status(status_code=StatusCode.OK)

            # Determine if the span should be exported
            if should_export_span(span, self._span_filter):
                super().on_end(span)

            if self.debug:
                logger.info(
                    "span_name=<%s>, trans_attrs=<%d> | transformed span",
                    span.name,
                    len(openinference_attributes),
                )

        except Exception as e:
            span._attributes = self._without_hidden_content(config, original_attrs)  # type: ignore[assignment,unused-ignore]
            self._strip_hidden_events(config, span)
            span._status = Status(status_code=StatusCode.ERROR, description=str(e))
            logger.exception(e)
            logger.warning(f"Error processing span in AgentFrameworkToOpenInferenceProcessor: {e}")

    def shutdown(self) -> None:
        """Shutdown the processor."""
        with self._span_configs_lock:
            for finalizer in self._span_finalizers.values():
                finalizer.detach()
            self._span_finalizers.clear()
            self._span_configs.clear()

    def force_flush(self, timeout_millis: Optional[int] = None) -> bool:
        """Force flush any pending data."""
        return True

    def get_processor_info(self) -> Dict[str, Any]:
        """Get information about this processor's capabilities."""
        return {
            "processor_name": "AgentFrameworkToOpenInferenceProcessor",
            "version": __version__,
            "debug_enabled": self.debug,
            "supported_span_kinds": ["LLM", "AGENT", "CHAIN", "TOOL"],
            "supported_operations": [
                "chat",
                "execute_tool",
                "invoke_agent",
                "create_agent",
                "workflow.run",
                "executor.process",
            ],
            "features": [
                "Message extraction and transformation",
                "Token usage mapping",
                "Tool call processing",
                "Graph node hierarchy mapping",
                "Workflow/executor span support",
                "Invocation parameters mapping",
            ],
        }
