"""OpenInference instrumentation for AG2, which is imported as ``autogen``."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.dependencies import get_dependency_conflicts
from opentelemetry.instrumentation.instrumentor import (  # type: ignore[attr-defined, unused-ignore]
    BaseInstrumentor,
)
from wrapt import wrap_function_wrapper

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.ag2._wrappers import (
    _ChatWrapper,
    _ReplyWrapper,
    _ToolWrapper,
)
from openinference.instrumentation.ag2.version import __version__

_instruments = ("ag2 >= 0.14.0, < 1.0.0",)
# The AG2 runtime is also published under legacy distribution names.
_instruments_any = (*_instruments, "autogen >= 0.5.0, < 1.0.0", "pyautogen >= 0.5.0, < 1.0.0")


class AG2Instrumentor(BaseInstrumentor):  # type: ignore[misc, unused-ignore]
    """Traces the chat, reply, and tool execution methods of AG2's ``ConversableAgent``."""

    __slots__ = ("_original_methods", "_tracer")

    def __init__(self) -> None:
        # Gives the constructor a typed signature; BaseInstrumentor.__new__ is untyped.
        super().__init__()

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _check_dependency_conflicts(self) -> Any:
        """Report a conflict only when none of the AG2 distribution names is satisfied."""
        conflicts = [get_dependency_conflicts([dependency]) for dependency in _instruments_any]
        if any(conflict is None for conflict in conflicts):
            return None
        return conflicts[0]

    def _instrument(self, **kwargs: Any) -> None:
        """Patch the traced methods, accepting ``tracer_provider`` and ``config`` kwargs."""
        from autogen import ConversableAgent

        tracer_provider = kwargs.get("tracer_provider") or trace_api.get_tracer_provider()
        config = kwargs.get("config") or TraceConfig()
        if not isinstance(config, TraceConfig):
            raise TypeError("config must be an instance of TraceConfig")
        self._tracer = OITracer(
            trace_api.get_tracer(__name__, __version__, tracer_provider),
            config=config,
        )

        chat_wrapper = _ChatWrapper(self._tracer)  # type: ignore[arg-type]
        reply_wrapper = _ReplyWrapper(self._tracer)  # type: ignore[arg-type]
        tool_wrapper = _ToolWrapper(self._tracer)  # type: ignore[arg-type]
        wrappers: dict[str, Callable[..., Any]] = {
            "initiate_chat": chat_wrapper,
            "a_initiate_chat": chat_wrapper.async_call,
            "generate_reply": reply_wrapper,
            "a_generate_reply": reply_wrapper.async_call,
            "execute_function": tool_wrapper,
            "a_execute_function": tool_wrapper.async_call,
        }
        self._original_methods = {name: getattr(ConversableAgent, name) for name in wrappers}
        for name, wrapper in wrappers.items():
            wrap_function_wrapper(ConversableAgent, name, wrapper)

    def _uninstrument(self, **kwargs: Any) -> None:
        """Restore every method this instrumentor patched."""
        from autogen import ConversableAgent

        for name, method in getattr(self, "_original_methods", {}).items():
            setattr(ConversableAgent, name, method)
        self._original_methods = {}


# Alternate casing, accepted so either spelling resolves to the same instrumentor.
Ag2Instrumentor = AG2Instrumentor

__all__ = ["AG2Instrumentor", "Ag2Instrumentor"]
