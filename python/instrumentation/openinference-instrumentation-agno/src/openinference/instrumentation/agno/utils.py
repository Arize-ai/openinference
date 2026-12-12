import logging
from collections import OrderedDict
from enum import Enum
from inspect import signature
from secrets import token_hex
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple

from opentelemetry import context as context_api
from opentelemetry.util.types import AttributeValue

from openinference.semconv.trace import SpanAttributes

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_AGNO_PARENT_NODE_CONTEXT_KEY = context_api.create_key("agno_parent_node_id")
# Marks that the current async task is already covered by a Workflow.arun span,
# so _WorkflowExecuteWrapper should not create its own span.
_AGNO_ARUN_SPANNED_CONTEXT_KEY = context_api.create_key("agno_workflow_arun_spanned")


def _normalize_id(value: Any, name: str) -> Optional[str]:
    """Keep string IDs intact and never let a failed conversion interrupt a run."""
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    try:
        result = str(value)
    except Exception:
        logger.debug("Cannot convert %s of type %s to a string", name, type(value).__name__)
        return None
    logger.debug("Converted %s of type %s to a string", name, type(value).__name__)
    return result or None


def _run_arguments(arguments: Mapping[str, Any]) -> Iterator[Tuple[str, AttributeValue]]:
    # Agno v2 can supply the session object to the internal run method.
    session = arguments.get("session")
    session_id = getattr(session, "session_id", arguments.get("session_id"))
    if (normalized := _normalize_id(session_id, "session_id")) is not None:
        yield SpanAttributes.SESSION_ID, normalized
    if (normalized := _normalize_id(arguments.get("user_id"), "user_id")) is not None:
        yield SpanAttributes.USER_ID, normalized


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
