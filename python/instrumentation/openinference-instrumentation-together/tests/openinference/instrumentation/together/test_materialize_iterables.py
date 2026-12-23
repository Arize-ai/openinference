from typing import Any, Dict, Iterator

from openinference.instrumentation.together._utils import _materialize_content_iterables


def _one_shot(items: list[Any]) -> Iterator[Any]:
    return (item for item in items)


def test_materializes_one_shot_tools() -> None:
    tool = {"type": "function", "function": {"name": "get_weather"}}

    materialized = _materialize_content_iterables({"model": "llama", "tools": _one_shot([tool])})

    assert materialized["tools"] == [tool]
    assert materialized["model"] == "llama"


def test_materializes_one_shot_tool_calls_in_messages() -> None:
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "get_weather"}}
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": None,
        "tool_calls": _one_shot([tool_call]),
    }

    materialized = _materialize_content_iterables({"messages": [message]})

    assert materialized["messages"][0]["tool_calls"] == [tool_call]


def test_leaves_reusable_arguments_untouched() -> None:
    kwargs: Dict[str, Any] = {
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "messages": [
            {
                "role": "assistant",
                "content": "hi",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f"}}],
            }
        ],
    }

    assert _materialize_content_iterables(kwargs) is kwargs
