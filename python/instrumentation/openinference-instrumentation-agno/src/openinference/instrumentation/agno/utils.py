import contextvars
import functools
import logging
from collections import OrderedDict
from enum import Enum
from inspect import signature
from secrets import token_hex
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, ParamSpec, Tuple, TypeVar

from opentelemetry import context as context_api
from opentelemetry.util.types import AttributeValue
from wrapt import ObjectProxy

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_P = ParamSpec("_P")
_T = TypeVar("_T")

_AGNO_PARENT_NODE_CONTEXT_KEY = context_api.create_key("agno_parent_node_id")
# Marks that the current async task is already covered by a Workflow.arun span,
# so _WorkflowExecuteWrapper should not create its own span.
_AGNO_ARUN_SPANNED_CONTEXT_KEY = context_api.create_key("agno_workflow_arun_spanned")


def _flatten(mapping: Optional[Mapping[str, Any]]) -> Iterator[Tuple[str, AttributeValue]]:
    if not mapping:
        return
    for key, value in mapping.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            for sub_key, sub_value in _flatten(value):
                yield f"{key}.{sub_key}", sub_value
        elif isinstance(value, list) and any(isinstance(item, Mapping) for item in value):
            for index, sub_mapping in enumerate(value):
                for sub_key, sub_value in _flatten(sub_mapping):
                    yield f"{key}.{index}.{sub_key}", sub_value
        else:
            if isinstance(value, Enum):
                value = value.value
            yield key, value


def _return_on_error(default: _T) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    """Log and return `default` when an attribute extractor raises, so that serializing
    application data for a span never raises into the instrumented call."""

    def decorator(extract: Callable[_P, _T]) -> Callable[_P, _T]:
        @functools.wraps(extract)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            try:
                return extract(*args, **kwargs)
            except Exception:
                logger.exception("Failed to extract %s", extract.__name__)
                return default

        return wrapper

    return decorator


class _ContextPropagatingExecutor(ObjectProxy):  # type: ignore[misc,type-arg,unused-ignore]
    """Runs submitted work in a copy of the submitter's context.

    ThreadPoolExecutor.submit does not copy contextvars, so without this the work agno hands
    to its background pool (memory, learning, cultural knowledge) would run without the
    caller's suppress_tracing(), parent span, trace config and session attributes.
    """

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        return self.__wrapped__.submit(contextvars.copy_context().run, fn, *args, **kwargs)


def _context_propagating_executor_property(
    original: property, getter: Callable[[Any], Any]
) -> property:
    def get_executor(self: Any) -> Any:
        return _ContextPropagatingExecutor(getter(self))

    return property(get_executor, original.fset, original.fdel, original.__doc__)


def _generate_node_id() -> str:
    return token_hex(8)  # Generates 16 hex characters (8 bytes)


def _bind_arguments(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
    method_signature = signature(method)
    bound_args = method_signature.bind(*args, **kwargs)
    bound_args.apply_defaults()
    arguments = bound_args.arguments
    arguments = OrderedDict(
        {key: value for key, value in arguments.items() if value is not None and value != {}}
    )
    return arguments
