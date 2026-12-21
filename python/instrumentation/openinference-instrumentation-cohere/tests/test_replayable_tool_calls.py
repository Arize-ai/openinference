from typing import Any, Dict

from openinference.instrumentation.cohere._request_attributes_extractor import (
    _RequestAttributesExtractor,
)


def _tool_call(name: str) -> Dict[str, Any]:
    return {"id": f"call_{name}", "type": "function", "function": {"name": name}}


def _extra_attributes(request_parameters: Dict[str, Any]) -> Dict[str, Any]:
    return dict(
        _RequestAttributesExtractor().get_extra_attributes_from_request(request_parameters)
    )


def test_message_tool_calls_generator_is_not_drained() -> None:
    tool_calls = (_tool_call(name) for name in ("get_weather", "get_time"))
    message = {"role": "assistant", "content": None, "tool_calls": tool_calls}

    _extra_attributes({"model": "command-r", "messages": [message]})

    # The extractor must not consume the caller's iterator: the SDK still has to
    # send these tool calls.
    remaining = list(tool_calls)
    assert [call["function"]["name"] for call in remaining] == ["get_weather", "get_time"]


def test_message_tool_calls_sequence_is_recorded() -> None:
    message = {"role": "assistant", "content": None, "tool_calls": [_tool_call("get_weather")]}

    attributes = _extra_attributes({"model": "command-r", "messages": [message]})

    recorded = {
        key: value
        for key, value in attributes.items()
        if key.startswith("llm.input_messages.0.message.tool_calls")
    }
    assert (
        recorded["llm.input_messages.0.message.tool_calls.0.tool_call.function.name"]
        == "get_weather"
    )
