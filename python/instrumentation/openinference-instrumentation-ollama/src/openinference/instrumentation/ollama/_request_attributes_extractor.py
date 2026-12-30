import logging
from enum import Enum
from typing import Any, Iterable, Iterator, Mapping, Sequence, Tuple, TypeGuard

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import get_input_attributes, safe_json_dumps
from openinference.instrumentation.ollama._utils import (
    _as_arguments_json,
    _get_attributes_from_message_text,
    _image_as_given,
)
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

__all__ = ("_RequestAttributesExtractor",)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _RequestAttributesExtractor:
    __slots__ = ()

    def get_attributes_from_request(
        self,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        yield SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.LLM.value
        try:
            yield from get_input_attributes(_as_input_value(request_parameters)).items()
        except Exception:
            logger.exception(
                f"Failed to get input attributes from request parameters of "
                f"type {type(request_parameters)}"
            )

    def get_extra_attributes_from_request(
        self,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if not isinstance(request_parameters, Mapping):
            return
        # Literal value of OpenInferenceLLMProviderValues.OLLAMA, inlined so the
        # package works against semconv releases that predate the enum member.
        yield SpanAttributes.LLM_PROVIDER, "ollama"
        invocation_params = dict(request_parameters)
        invocation_params.pop("messages", None)  # Captured separately as input messages
        if model := invocation_params.pop("model", None):
            # Capture the model on the request side too, so it is present on
            # spans for calls that error out before a response arrives.
            yield SpanAttributes.LLM_MODEL_NAME, model

        # Only iterate materialized sequences: a caller-supplied iterator would
        # be exhausted here before the real request is sent.
        if _is_sequence(tools := invocation_params.pop("tools", None)):
            for i, tool in enumerate(tools):
                yield (
                    f"{SpanAttributes.LLM_TOOLS}.{i}.{ToolAttributes.TOOL_JSON_SCHEMA}",
                    _tool_json_schema(tool),
                )

        yield (
            SpanAttributes.LLM_INVOCATION_PARAMETERS,
            safe_json_dumps({k: _as_dumpable(v) for k, v in invocation_params.items()}),
        )

        if (
            (input_messages := request_parameters.get("messages"))
            and isinstance(input_messages, Sequence)
            and not isinstance(input_messages, (str, bytes))
        ):
            for index, input_message in reversed(list(enumerate(input_messages))):
                # Use reversed() to get the last message first. This is because OTEL has a default
                # limit of 128 attributes per span, and flattening increases the number of
                # attributes very quickly.
                for key, value in self._get_attributes_from_message_param(input_message):
                    yield f"{SpanAttributes.LLM_INPUT_MESSAGES}.{index}.{key}", value

    def _get_attributes_from_message_param(
        self,
        message: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if role := get_attribute(message, "role"):
            yield (
                MessageAttributes.MESSAGE_ROLE,
                role.value if isinstance(role, Enum) else role,
            )
        yield from _get_attributes_from_message_text(
            get_attribute(message, "content"), get_attribute(message, "thinking")
        )
        # Ollama uses `tool_name` on tool-result messages to identify the tool.
        if tool_name := get_attribute(message, "tool_name"):
            yield MessageAttributes.MESSAGE_NAME, tool_name

        if (tool_calls := get_attribute(message, "tool_calls")) and isinstance(
            tool_calls, Iterable
        ):
            for index, tool_call in enumerate(tool_calls):
                if function := get_attribute(tool_call, "function"):
                    if name := get_attribute(function, "name"):
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}",
                            name,
                        )
                    if (arguments := get_attribute(function, "arguments")) is not None:
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                            _as_arguments_json(arguments),
                        )


def _is_sequence(value: Any) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _as_input_value(request_parameters: Mapping[str, Any]) -> Any:
    if not isinstance(request_parameters, Mapping):
        return request_parameters
    input_value = dict(request_parameters)
    if _is_sequence(messages := input_value.get("messages")):
        input_value["messages"] = [_as_input_message(message) for message in messages]
    if _is_sequence(tools := input_value.get("tools")):
        # Callable tools would otherwise be recorded by their str(), and a bound
        # method's str() includes the repr of its instance, secrets and all.
        # Record them as the schema ollama sends instead.
        input_value["tools"] = [
            _as_tool_schema(tool) if _is_callable_tool(tool) else tool for tool in tools
        ]
    return input_value


def _as_input_message(message: Any) -> Any:
    # Messages may carry images from an endpoint's earlier reply, e.g. after
    # ``messages.append(response.message)`` in a tool-calling loop, so record
    # them as given rather than let ollama.Image read the files they name.
    if not _is_sequence(images := get_attribute(message, "images")) or not images:
        return message
    if isinstance(message, Mapping):
        input_message = dict(message)
    elif hasattr(message, "model_dump"):
        input_message = message.model_dump(mode="json", exclude={"images"})
    else:
        return message
    input_message["images"] = [_image_as_given(image) for image in images]
    return input_message


def _is_callable_tool(tool: Any) -> bool:
    return callable(tool) and not isinstance(tool, Mapping)


def _as_dumpable(value: Any) -> Any:
    # ollama accepts a pydantic model wherever a mapping is also allowed, most
    # visibly `options=ollama.Options(...)`. safe_json_dumps falls back to
    # str(), which records the model's repr and drags in every unset field, so
    # dump it the way _tool_json_schema already dumps a Tool.
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(exclude_none=True)
        except Exception:
            logger.exception(f"Failed to dump invocation parameter of type {type(value)}")
    return value


def _as_tool_schema(tool: Any) -> Any:
    if _is_callable_tool(tool):
        # ollama >= 0.4 accepts plain Python functions as tools and converts
        # them to Tool schemas internally; mirror that conversion so the span
        # records the schema instead of the function's repr, which for a
        # bound method includes the repr of its instance.
        name = getattr(tool, "__qualname__", None) or type(tool).__qualname__
        try:
            from ollama._utils import convert_function_to_tool

            tool = convert_function_to_tool(tool)
        except Exception:
            logger.exception(f"Failed to convert callable tool {name} to a schema")
            return name
    if hasattr(tool, "model_dump"):
        try:
            return tool.model_dump(exclude_none=True)
        except Exception:
            logger.exception(f"Failed to dump tool of type {type(tool)}")
    return tool


def _tool_json_schema(tool: Any) -> str:
    return safe_json_dumps(_as_tool_schema(tool))


def get_attribute(obj: Any, attr_name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(attr_name, default)
    return getattr(obj, attr_name, default)
