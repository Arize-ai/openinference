import json
from collections.abc import Mapping
from typing import Any

from opentelemetry.trace import Span

from .logging import logger


def get_span_id(span: Span) -> str:
    return span.get_span_context().span_id.to_bytes(8, "big").hex()


def get_trace_id(span: Span) -> str:
    return span.get_span_context().trace_id.to_bytes(16, "big").hex()


def safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    """
    A convenience wrapper around `json.dumps` that ensures that any object can
    be safely encoded without a `TypeError` and that non-ASCII Unicode
    characters are not escaped.
    """
    try:
        try:
            return json.dumps(obj, default=str, ensure_ascii=False, **kwargs)
        except TypeError:
            # json.dumps never routes mapping keys through `default`, so keys such as
            # tuples, bytes or enums raise. Normalize only on this fallback path.
            return json.dumps(
                _normalize_mapping_keys(obj), default=str, ensure_ascii=False, **kwargs
            )
    except (ValueError, RecursionError):
        # A self-referencing value has no JSON form: json.dumps raises ValueError,
        # and the key normalization above recurses without end. str() marks the
        # cycle as `{...}`, so encode that instead of raising into the caller.
        logger.exception("Failed to JSON-encode a value; recording str() instead.")
        return json.dumps(_fallback_text(obj), ensure_ascii=False, **kwargs)


def _fallback_text(obj: Any) -> str:
    # str() recurses too, so a deeply nested value raises RecursionError here as
    # well. A placeholder naming the type is the last fallback, and cannot raise.
    try:
        return str(obj)
    except Exception:
        return f"<unserializable {type(obj).__name__}>"


def _stringify_non_json_key(key: Any) -> Any:
    """JSON only accepts str, int, float, bool, and None as mapping keys."""
    return key if isinstance(key, (str, int, float, bool, type(None))) else str(key)


def _normalize_mapping_keys(obj: Any) -> Any:
    """Recursively stringify mapping keys that ``json.dumps`` cannot encode.

    ``json.dumps`` does not route mapping keys through ``default``, so the
    encoder cannot handle keys such as tuples, bytes, or enums. Normalizing
    before serialization keeps those keys instead of silently dropping them.
    """
    if isinstance(obj, Mapping):
        return {
            _stringify_non_json_key(key): _normalize_mapping_keys(value)
            for key, value in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_normalize_mapping_keys(value) for value in obj]
    return obj
