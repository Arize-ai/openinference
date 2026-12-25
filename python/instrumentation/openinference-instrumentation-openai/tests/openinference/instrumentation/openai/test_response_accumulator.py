import json
from typing import Any, Dict, List, Optional

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from openinference.instrumentation.openai._response_accumulator import _ChatCompletionAccumulator
from openinference.semconv.trace import SpanAttributes


def _chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None) -> ChatCompletionChunk:
    choice: Dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [choice],
        }
    )


def _accumulated_message(chunks: List[ChatCompletionChunk]) -> Dict[str, Any]:
    accumulator = _ChatCompletionAccumulator(
        request_parameters={}, chat_completion_type=ChatCompletion
    )
    for chunk in chunks:
        accumulator.process_chunk(chunk)
    output = dict(accumulator.get_attributes())[SpanAttributes.OUTPUT_VALUE]
    assert isinstance(output, str)
    message: Dict[str, Any] = json.loads(output)["choices"][0]["message"]
    return message


@pytest.mark.parametrize("field", ["content", "refusal", "reasoning_content", "reasoning"])
def test_streamed_string_fields_are_concatenated(field: str) -> None:
    chunks = [
        _chunk({"role": "assistant", field: "I can"}),
        _chunk({field: "not help"}),
        _chunk({field: " with that."}, finish_reason="stop"),
    ]

    message = _accumulated_message(chunks)

    assert message[field] == "I cannot help with that."
    assert message["role"] == "assistant"


def test_reasoning_and_content_accumulate_independently() -> None:
    chunks = [
        _chunk({"role": "assistant", "reasoning_content": "First, "}),
        _chunk({"reasoning_content": "think."}),
        _chunk({"content": "The answer"}),
        _chunk({"content": " is 4."}, finish_reason="stop"),
    ]

    message = _accumulated_message(chunks)

    assert message["reasoning_content"] == "First, think."
    assert message["content"] == "The answer is 4."


def _unvalidated_chunk(
    delta: Dict[str, Any], finish_reason: Optional[str] = None
) -> ChatCompletionChunk:
    # The SDK builds stream chunks without validation, so a tool call delta that has no
    # `index` (as Gemini's OpenAI-compatible endpoint sends) reaches the accumulator as is.
    choice: Dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return ChatCompletionChunk.construct(
        id="chatcmpl-x",
        object="chat.completion.chunk",
        created=1,
        model="gemini-2.5-flash",
        choices=[choice],
    )


def _tool_call(call_id: Optional[str], name: Optional[str], arguments: str) -> Dict[str, Any]:
    function: Dict[str, Any] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    tool_call: Dict[str, Any] = {"type": "function", "function": function}
    if call_id is not None:
        tool_call["id"] = call_id
    return tool_call


def test_streamed_tool_calls_without_index_are_kept() -> None:
    chunks = [
        _unvalidated_chunk(
            {
                "role": "assistant",
                "tool_calls": [_tool_call("call_paris", "get_weather", '{"city":"Paris"}')],
            }
        ),
        _unvalidated_chunk(
            {
                "role": "assistant",
                "tool_calls": [_tool_call("call_tokyo", "get_weather", '{"city":"Tokyo"}')],
            },
            finish_reason="tool_calls",
        ),
    ]

    message = _accumulated_message(chunks)

    assert [
        (tool_call["index"], tool_call["id"], tool_call["function"])
        for tool_call in message["tool_calls"]
    ] == [
        (0, "call_paris", {"name": "get_weather", "arguments": '{"city":"Paris"}'}),
        (1, "call_tokyo", {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}),
    ]


def test_streamed_tool_call_arguments_without_index_join_the_latest_call() -> None:
    chunks = [
        _unvalidated_chunk(
            {"role": "assistant", "tool_calls": [_tool_call("call_1", "search", '{"q":')]}
        ),
        _unvalidated_chunk(
            {"tool_calls": [_tool_call(None, None, '"cats"}')]}, finish_reason="tool_calls"
        ),
    ]

    message = _accumulated_message(chunks)

    assert [(tool_call["id"], tool_call["function"]) for tool_call in message["tool_calls"]] == [
        ("call_1", {"name": "search", "arguments": '{"q":"cats"}'}),
    ]


def test_streamed_tool_calls_with_index_are_unchanged() -> None:
    chunks = [
        _chunk(
            {"role": "assistant", "tool_calls": [{"index": 1, **_tool_call("call_b", "b", "{}")}]}
        ),
        _chunk(
            {"tool_calls": [{"index": 0, **_tool_call("call_a", "a", "{}")}]},
            finish_reason="tool_calls",
        ),
    ]

    message = _accumulated_message(chunks)

    assert [(tool_call["index"], tool_call["id"]) for tool_call in message["tool_calls"]] == [
        (0, "call_a"),
        (1, "call_b"),
    ]


def test_streamed_tool_call_repeating_its_id_without_index_keeps_the_id_once() -> None:
    chunks = [
        _unvalidated_chunk(
            {"role": "assistant", "tool_calls": [_tool_call("call_1", "search", '{"q":')]}
        ),
        _unvalidated_chunk(
            {"tool_calls": [_tool_call("call_1", None, '"cats"}')]}, finish_reason="tool_calls"
        ),
    ]

    message = _accumulated_message(chunks)

    assert [(tool_call["id"], tool_call["function"]) for tool_call in message["tool_calls"]] == [
        ("call_1", {"name": "search", "arguments": '{"q":"cats"}'}),
    ]


def test_streamed_tool_call_continues_an_indexed_call_with_the_same_id() -> None:
    chunks = [
        _unvalidated_chunk(
            {
                "role": "assistant",
                "tool_calls": [{"index": 0, **_tool_call("call_1", "search", '{"q":')}],
            }
        ),
        _unvalidated_chunk(
            {"tool_calls": [_tool_call("call_1", None, '"cats"}')]}, finish_reason="tool_calls"
        ),
    ]

    message = _accumulated_message(chunks)

    assert [(tool_call["id"], tool_call["function"]) for tool_call in message["tool_calls"]] == [
        ("call_1", {"name": "search", "arguments": '{"q":"cats"}'}),
    ]


def test_streamed_tool_calls_without_index_or_id_are_split_by_function_name() -> None:
    chunks = [
        _unvalidated_chunk({"role": "assistant", "tool_calls": [_tool_call(None, "a", "{}")]}),
        _unvalidated_chunk(
            {"tool_calls": [_tool_call(None, "b", "{}")]}, finish_reason="tool_calls"
        ),
    ]

    message = _accumulated_message(chunks)

    assert [tool_call["function"] for tool_call in message["tool_calls"]] == [
        {"name": "a", "arguments": "{}"},
        {"name": "b", "arguments": "{}"},
    ]
