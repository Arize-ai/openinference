import copy
import inspect
import json
from typing import Any, Callable, Optional, Union

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.config import REDACTED_VALUE
from openinference.semconv.trace import MessageAttributes, SpanAttributes

# ADK's own telemetry writes its copy of the content onto the spans it gets from this
# instrumentor. Schema v1 writes the gcp.vertex.agent.* keys; schema v2 writes gen_ai.*.
_ADK_INPUT_MESSAGES_VALUE_KEYS = frozenset(
    {"gcp.vertex.agent.llm_request", "gcp.vertex.agent.data"}
)
_ADK_OUTPUT_MESSAGES_VALUE_KEYS = frozenset({"gcp.vertex.agent.llm_response"})
_ADK_TOOL_ARGUMENTS_KEYS = frozenset(
    {"gcp.vertex.agent.tool_call_args", "gen_ai.tool.call.arguments"}
)
_ADK_TOOL_RESULT_KEYS = frozenset({"gcp.vertex.agent.tool_response", "gen_ai.tool.call.result"})
_ADK_INPUT_MESSAGES_KEYS = frozenset({"gen_ai.input.messages", "gen_ai.system_instructions"})
_ADK_OUTPUT_MESSAGES_KEYS = frozenset({"gen_ai.output.messages"})
_ADK_TOOL_DEFINITIONS_KEY = "gen_ai.tool.definitions"

_MIME_TYPE_KEYS = ("mime_type", "mimeType")


class _ADKContentMasking(TraceConfig):
    """Extends `mask` to the content google-adk writes under its own keys, to the tool
    arguments recorded as `tool.parameters`, and to images serialized inside JSON input
    values and messages. Mixed into the class of the user's config by `with_adk_masking`."""

    _base_mask_supports_externalize = True

    def mask(
        self,
        key: str,
        value: Union[AttributeValue, Callable[[], AttributeValue]],
        *,
        externalize: bool = True,
    ) -> Optional[AttributeValue]:
        if key in _ADK_INPUT_MESSAGES_VALUE_KEYS:
            if self.hide_inputs or self.hide_input_messages or self.hide_input_text:
                return REDACTED_VALUE
        elif key in _ADK_OUTPUT_MESSAGES_VALUE_KEYS:
            if self.hide_outputs or self.hide_output_messages or self.hide_output_text:
                return REDACTED_VALUE
        elif key in _ADK_TOOL_ARGUMENTS_KEYS:
            if self.hide_inputs:
                return REDACTED_VALUE
        elif key in _ADK_TOOL_RESULT_KEYS:
            if self.hide_outputs:
                return REDACTED_VALUE
        elif key in _ADK_INPUT_MESSAGES_KEYS:
            if self.hide_inputs or self.hide_input_messages or self.hide_input_text:
                return None
        elif key in _ADK_OUTPUT_MESSAGES_KEYS:
            if self.hide_outputs or self.hide_output_messages or self.hide_output_text:
                return None
        elif key == _ADK_TOOL_DEFINITIONS_KEY:
            if self.hide_inputs or self.hide_llm_tools:
                return None
        elif key == SpanAttributes.TOOL_PARAMETERS:
            # The TOOL span records the call's arguments here.
            if self.hide_inputs:
                return None
        if self.hide_input_images and _may_hold_input_images(key):
            if callable(value) and not isinstance(value, str):
                value = value()
            if isinstance(value, str):
                value = _redact_images_in_json(value)
        if externalize or not self._base_mask_supports_externalize:
            return super().mask(key, value)
        return super().mask(key, value, externalize=False)


def with_adk_masking(config: TraceConfig) -> TraceConfig:
    """Returns a copy of `config` whose class adds `_ADKContentMasking` to its own,
    so a user's TraceConfig subclass keeps its masking rules."""
    if isinstance(config, _ADKContentMasking):
        return config
    config_class = type(config)
    try:
        supports_externalize = "externalize" in inspect.signature(config_class.mask).parameters
    except (TypeError, ValueError):
        supports_externalize = False
    adk_class = type(
        f"_ADK{config_class.__name__}",
        (_ADKContentMasking, config_class),
        {"_base_mask_supports_externalize": supports_externalize},
    )
    # Copy rather than construct, so __post_init__ does not re-read the environment or
    # reload the blob uploader.
    adk_config = copy.copy(config)
    object.__setattr__(adk_config, "__class__", adk_class)
    return adk_config


def _may_hold_input_images(key: str) -> bool:
    return (
        key == SpanAttributes.INPUT_VALUE
        or key in _ADK_INPUT_MESSAGES_VALUE_KEYS
        or key in _ADK_INPUT_MESSAGES_KEYS
        or (
            key.startswith(f"{SpanAttributes.LLM_INPUT_MESSAGES}.")
            and key.endswith(f".{MessageAttributes.MESSAGE_CONTENT}")
        )
    )


def _redact_images_in_json(value: str) -> str:
    try:
        obj = json.loads(value)
    except ValueError:
        return value
    redacted, changed = _redact_images(obj)
    return json.dumps(redacted, ensure_ascii=False) if changed else value


def _redact_images(obj: Any) -> tuple[Any, bool]:
    """Replaces the data of every image found in a parsed JSON value: a base64 image
    data URI, or the `data` of an object whose MIME type is image/* (a Gemini Blob or
    an MCP image content block)."""
    if isinstance(obj, str):
        if obj.startswith("data:image/") and ";base64," in obj:
            return REDACTED_VALUE, True
        return obj, False
    if isinstance(obj, list):
        changed = False
        items = []
        for item in obj:
            item, item_changed = _redact_images(item)
            items.append(item)
            changed = changed or item_changed
        return items, changed
    if isinstance(obj, dict):
        changed = False
        result = {}
        is_image = any(
            isinstance(mime_type := obj.get(k), str) and mime_type.startswith("image/")
            for k in _MIME_TYPE_KEYS
        )
        for k, v in obj.items():
            if is_image and k == "data" and isinstance(v, str) and v:
                result[k] = REDACTED_VALUE
                changed = True
                continue
            result[k], item_changed = _redact_images(v)
            changed = changed or item_changed
        return result, changed
    return obj, False
