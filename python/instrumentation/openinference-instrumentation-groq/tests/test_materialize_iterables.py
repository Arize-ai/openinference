import json
from typing import Any, Dict, Iterator, List, Optional, Type, Union, cast

from groq import Groq
from groq._base_client import _StreamT
from groq._types import Body, RequestFiles, RequestOptions, ResponseT
from groq.types import CompletionUsage
from groq.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionToolParam
from groq.types.chat.chat_completion import Choice
from groq.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.groq._utils import _materialize_content_iterables


def _one_shot(items: List[Any]) -> Iterator[Any]:
    return (item for item in items)


def _completion() -> ChatCompletion:
    return ChatCompletion(
        id="chat_comp_0",
        choices=[
            Choice(
                finish_reason="tool_calls",
                index=0,
                logprobs=None,
                message=ChatCompletionMessage(
                    content="",
                    role="assistant",
                    function_call=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_62136357",
                            function=Function(
                                arguments='{"city": "San Francisco"}', name="get_weather"
                            ),
                            type="function",
                        )
                    ],
                ),
            )
        ],
        created=1722531851,
        model="test_groq_model",
        object="chat.completion",
        system_fingerprint="fp0",
        usage=CompletionUsage(
            completion_tokens=1,
            prompt_tokens=1,
            total_tokens=2,
            completion_time=0.1,
            prompt_time=0.1,
            queue_time=None,
            total_time=0.2,
        ),
    )


def _capturing_post(sent: List[Dict[str, Any]]) -> Any:
    def _mock_post(
        self: Any,
        path: str = "fake/url",
        *,
        cast_to: Type[ResponseT],
        body: Optional[Body] = None,
        options: RequestOptions = {},
        files: Optional[RequestFiles] = None,
        stream: bool = False,
        stream_cls: Optional[Type[_StreamT]] = None,
    ) -> Union[ResponseT, _StreamT]:
        sent.append(cast(Dict[str, Any], body))
        return cast(ResponseT, _completion())

    return _mock_post


def _tool() -> ChatCompletionToolParam:
    return ChatCompletionToolParam(
        type="function",
        function={
            "name": "get_weather",
            "description": "finds the weather for a given city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    )


def test_one_shot_tools_reach_the_sdk_and_the_span(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_groq_instrumentation: Any,
) -> None:
    sent: List[Dict[str, Any]] = []
    client = Groq(api_key="fake-api-key")
    client.chat.completions._post = _capturing_post(sent)

    tool = _tool()
    messages: List[Any] = [{"role": "user", "content": "What is the weather in San Francisco?"}]
    client.chat.completions.create(
        model="test_groq_model",
        tools=_one_shot([tool]),
        messages=messages,
    )

    # The SDK still sends the tools, even though the instrumentor read them.
    assert sent[0]["tools"] == [tool]
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    json_schema = attributes.get("llm.tools.0.tool.json_schema")
    assert isinstance(json_schema, str)
    assert json.loads(json_schema)["function"]["name"] == "get_weather"


def test_one_shot_tool_calls_in_a_message_reach_the_sdk_and_the_span(
    in_memory_span_exporter: InMemorySpanExporter,
    setup_groq_instrumentation: Any,
) -> None:
    sent: List[Dict[str, Any]] = []
    client = Groq(api_key="fake-api-key")
    client.chat.completions._post = _capturing_post(sent)

    tool_call = {
        "id": "call_62136355",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "New York"}'},
    }
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": None,
        "tool_calls": _one_shot([tool_call]),
    }
    conversation: List[Any] = [message, {"role": "user", "content": "and in New York?"}]
    client.chat.completions.create(
        model="test_groq_model",
        messages=conversation,
    )

    # The message's tool calls survive the instrumentor's read.
    assert sent[0]["messages"][0]["tool_calls"] == [tool_call]
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert attributes["llm.input_messages.0.message.tool_calls.0.tool_call.id"] == "call_62136355"
    assert (
        attributes["llm.input_messages.0.message.tool_calls.0.tool_call.function.name"]
        == "get_weather"
    )


def test_leaves_reusable_arguments_untouched() -> None:
    kwargs: Dict[str, Any] = {
        "tools": [_tool()],
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert _materialize_content_iterables(kwargs) is kwargs
