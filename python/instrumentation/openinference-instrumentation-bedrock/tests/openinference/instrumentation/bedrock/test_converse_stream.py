import copy
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, cast

import aioboto3
import boto3
import pytest
from aioresponses import aioresponses
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.bedrock._converse_stream_callback import (
    _ConverseStreamCallback,
)
from openinference.semconv.trace import (
    OpenInferenceLLMProviderValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

_CASSETTES_DIR = Path(__file__).parent / "cassettes"
_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
_CLIENT_KWARGS = {
    "region_name": "us-east-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}

# Shared message payloads for sync/async tests.
_TEXT_MESSAGES = [{"role": "user", "content": [{"text": "What is sum of 1 to 10?"}]}]
_TOOL_MESSAGES = [{"role": "user", "content": [{"text": "What is the most popular song on WZPZ?"}]}]
_TOOL_RESPONSE_MESSAGES = [
    {"role": "user", "content": [{"text": "What is the most popular song on WZPZ?"}]},
    {
        "role": "assistant",
        "content": [
            {
                "text": "Okay, let's find the most popular song played on radio station WZPZ",
            },
            {
                "toolUse": {
                    "toolUseId": "tooluse_ZQEZysOVRqitr-89GxHizA",
                    "name": "top_song",
                    "input": {"sign": "WZPZ"},
                }
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "toolResult": {
                    "toolUseId": "tooluse_ZQEZysOVRqitr-89GxHizA",
                    "content": [{"text": "Rock and Roll Hall"}],
                }
            }
        ],
    },
]

tool_config = {
    "tools": [
        {
            "toolSpec": {
                "name": "top_song",
                "description": "Get the most popular song played on a radio station.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "sign": {
                                "type": "string",
                                "description": "The call sign for the radio station",
                            }
                        },
                        "required": ["sign"],
                    }
                },
            }
        }
    ]
}

im = "llm.input_messages"
om = "llm.output_messages"


class TestConverseStream:
    @pytest.mark.vcr(
        before_record_request=lambda _: _.headers.clear() or _,
        before_record_response=lambda _: _["headers"].clear() or _,
    )
    def test_invoke_text_message(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        session = boto3.session.Session()
        client = session.client("bedrock-runtime", **_CLIENT_KWARGS)
        response = client.converse_stream(
            modelId=_MODEL_ID,
            messages=_TEXT_MESSAGES,
        )
        response = list(response["stream"])
        assert len(response) == 174
        _assert_single_converse_stream_span(
            in_memory_span_exporter, _assert_converse_stream_text_message_attrs
        )

    @pytest.mark.order(after="test_invoke_text_message")
    async def test_async_invoke_text_message(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        read_aio_cassette: Any,
    ) -> None:
        """Async version of test_invoke_text_message; same cassette and assertions."""
        with aioresponses() as m:
            read_aio_cassette(
                str(_CASSETTES_DIR / "TestConverseStream.test_invoke_text_message.yaml"),
                m,
            )
            session = aioboto3.session.Session()
            async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
                response = await client.converse_stream(
                    modelId=_MODEL_ID,
                    messages=_TEXT_MESSAGES,
                )
                events = []
                async for event in response["stream"]:
                    events.append(event)
        assert len(events) == 174
        _assert_single_converse_stream_span(
            in_memory_span_exporter, _assert_converse_stream_text_message_attrs
        )

    @pytest.mark.vcr(
        before_record_request=lambda _: _.headers.clear() or _,
        before_record_response=lambda _: _["headers"].clear() or _,
    )
    def test_invoke_tool_message(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        session = boto3.session.Session()
        client = session.client("bedrock-runtime", **_CLIENT_KWARGS)
        response = client.converse_stream(
            modelId=_MODEL_ID,
            messages=_TOOL_MESSAGES,
            toolConfig=tool_config,
        )
        response = list(response["stream"])
        assert len(response) == 9
        _assert_single_converse_stream_span(
            in_memory_span_exporter, _assert_converse_stream_tool_message_attrs
        )

    @pytest.mark.order(after="test_invoke_tool_message")
    async def test_async_invoke_tool_message(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        read_aio_cassette: Any,
    ) -> None:
        """Async version of test_invoke_tool_message; same cassette and assertions."""
        with aioresponses() as m:
            read_aio_cassette(
                str(_CASSETTES_DIR / "TestConverseStream.test_invoke_tool_message.yaml"),
                m,
            )
            session = aioboto3.session.Session()
            async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
                response = await client.converse_stream(
                    modelId=_MODEL_ID,
                    messages=_TOOL_MESSAGES,
                    toolConfig=tool_config,
                )
                events = []
                async for event in response["stream"]:
                    events.append(event)
        assert len(events) == 9
        _assert_single_converse_stream_span(
            in_memory_span_exporter, _assert_converse_stream_tool_message_attrs
        )

    @pytest.mark.vcr(
        before_record_request=lambda _: _.headers.clear() or _,
        before_record_response=lambda _: _["headers"].clear() or _,
    )
    def test_invoke_tool_response_message(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        session = boto3.session.Session()
        client = session.client("bedrock-runtime", **_CLIENT_KWARGS)
        response = client.converse_stream(
            modelId=_MODEL_ID,
            messages=_TOOL_RESPONSE_MESSAGES,
            toolConfig=tool_config,
        )
        response = list(response["stream"])
        assert len(response) > 0
        _assert_single_converse_stream_span(
            in_memory_span_exporter, _assert_converse_stream_tool_response_message_attrs
        )

    @pytest.mark.order(after="test_invoke_tool_response_message")
    async def test_async_invoke_tool_response_message(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        read_aio_cassette: Any,
    ) -> None:
        """Async version of test_invoke_tool_response_message; same cassette and assertions."""
        with aioresponses() as m:
            read_aio_cassette(
                str(_CASSETTES_DIR / "TestConverseStream.test_invoke_tool_response_message.yaml"),
                m,
            )
            session = aioboto3.session.Session()
            async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
                response = await client.converse_stream(
                    modelId=_MODEL_ID,
                    messages=_TOOL_RESPONSE_MESSAGES,
                    toolConfig=tool_config,
                )
                events = []
                async for event in response["stream"]:
                    events.append(event)
        assert len(events) > 0
        _assert_single_converse_stream_span(
            in_memory_span_exporter, _assert_converse_stream_tool_response_message_attrs
        )


def _assert_single_converse_stream_span(
    in_memory_span_exporter: InMemorySpanExporter,
    assert_attrs: Callable[[Dict[str, Any]], None],
) -> None:
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.is_ok
    assert_attrs(dict(spans[0].attributes or {}))


def _assert_converse_stream_text_message_attrs(attributes: Dict[str, Any]) -> None:
    assert attributes.pop(f"{im}.0.message.contents.0.message_content.type") == "text"
    assert attributes.pop("input.mime_type") == "application/json"
    assert attributes.pop(f"{im}.0.message.role") == "user"
    assert attributes.pop(f"{om}.0.message.contents.0.message_content.type") == "text"
    assert attributes.pop(f"{om}.0.message.role") == "assistant"
    assert attributes.pop("llm.token_count.completion") == 181
    assert attributes.pop("llm.token_count.prompt") == 18
    assert attributes.pop("llm.token_count.total") == 199
    assert attributes.pop("openinference.span.kind") == "LLM"
    assert attributes.pop("output.mime_type") == "application/json"
    assert attributes.pop("llm.provider") == OpenInferenceLLMProviderValues.AWS.value
    assert attributes.pop("input.value").startswith(
        '[{"role": "user", "content": [{"text": "What is sum of 1 to 10?"}]}]'
    )
    assert attributes.pop(f"{im}.0.message.contents.0.message_content.text").startswith(
        "What is sum of 1 to 10?"
    )
    assert "llm.invocation_parameters" not in attributes
    assert attributes.pop("llm.model_name").startswith("anthropic.claude-3-haiku-20240307-v1:0")
    assert attributes.pop(LLM_FINISH_REASON, None) == "end_turn"
    assert attributes.pop(f"{om}.0.message.contents.0.message_content.text").startswith(
        "The sum of the numbers from 1 to 10 is 55."
    )
    assert attributes.pop("output.value").startswith(
        '{"role": "assistant", "content": [{"text": "The sum of the numbers from 1 to 10 is 55.'
    )
    assert not attributes


def _assert_converse_stream_tool_message_attrs(attributes: Dict[str, Any]) -> None:
    assert attributes.pop("input.mime_type") == "application/json"
    assert attributes.pop(f"{im}.0.message.contents.0.message_content.type") == "text"
    assert attributes.pop(f"{im}.0.message.role") == "user"
    assert attributes.pop(f"{om}.0.message.role") == "assistant"
    assert attributes.pop(f"{om}.0.message.tool_calls.0.tool_call.function.name") == "top_song"
    assert attributes.pop("llm.token_count.completion") == 38
    assert attributes.pop("llm.token_count.prompt") == 353
    assert attributes.pop("llm.token_count.total") == 391
    assert attributes.pop("openinference.span.kind") == "LLM"
    assert attributes.pop("output.mime_type") == "application/json"
    assert attributes.pop("llm.provider") == OpenInferenceLLMProviderValues.AWS.value
    assert attributes.pop("input.value").startswith(
        '[{"role": "user", "content": [{"text": "What is the most popular song on WZPZ?"}]}]'
    )
    assert attributes.pop(
        "llm.input_messages.0.message.contents.0.message_content.text"
    ).startswith("What is the most popular song on WZPZ?")
    assert "llm.invocation_parameters" not in attributes
    assert attributes.pop("llm.model_name").startswith("anthropic.claude-3-haiku-20240307-v1:0")
    assert attributes.pop(LLM_FINISH_REASON, None) == "tool_use"
    assert attributes.pop(f"{om}.0.message.tool_calls.0.tool_call.function.arguments").startswith(
        '{"sign": "WZPZ"}'
    )
    assert attributes.pop(f"{om}.0.message.tool_calls.0.tool_call.id").startswith("tooluse_")
    assert attributes.pop("llm.tools.0.tool.json_schema").startswith(
        '{"toolSpec": {"name": "top_song", "description": "Get the most popular song played on a'
    )
    assert attributes.pop("output.value").startswith(
        '{"role": "assistant", "content": [{"toolUse": {"toolUseId": "tooluse_'
    )
    assert attributes == {}


def _assert_converse_stream_tool_response_message_attrs(
    attributes: Dict[str, Any],
) -> None:
    assert attributes.pop("input.mime_type") == "application/json"
    assert attributes.pop("llm.input_messages.0.message.contents.0.message_content.type") == "text"
    assert attributes.pop("llm.input_messages.0.message.role") == "user"
    assert attributes.pop("llm.input_messages.1.message.contents.0.message_content.type") == "text"
    assert attributes.pop("llm.input_messages.1.message.role") == "assistant"
    assert (
        attributes.pop("llm.input_messages.1.message.tool_calls.0.tool_call.function.name")
        == "top_song"
    )
    assert attributes.pop("llm.input_messages.2.message.content") == "Rock and Roll Hall"
    assert attributes.pop("llm.input_messages.2.message.role") == "tool"
    assert (
        attributes.pop("llm.input_messages.2.message.tool_call_id")
        == "tooluse_ZQEZysOVRqitr-89GxHizA"
    )
    assert attributes.pop("llm.output_messages.0.message.contents.0.message_content.type") == "text"
    assert attributes.pop("llm.output_messages.0.message.role") == "assistant"
    assert attributes.pop("llm.token_count.completion") == 23
    assert attributes.pop("llm.token_count.prompt") == 443
    assert attributes.pop("llm.token_count.total") == 466
    assert attributes.pop("openinference.span.kind") == "LLM"
    assert attributes.pop("output.mime_type") == "application/json"
    assert attributes.pop("llm.provider") == OpenInferenceLLMProviderValues.AWS.value
    assert "What is the most popular song on WZPZ?" in attributes.pop("input.value")
    assert attributes.pop(
        "llm.input_messages.0.message.contents.0.message_content.text"
    ).startswith("What is the most popular song on WZPZ?")
    assert attributes.pop(
        "llm.input_messages.1.message.contents.0.message_content.text"
    ).startswith("Okay, let's find the most popular song played on radio station WZPZ")
    assert attributes.pop(
        "llm.input_messages.1.message.tool_calls.0.tool_call.function.arguments"
    ).startswith('{"sign": "WZPZ"}')
    assert attributes.pop("llm.input_messages.1.message.tool_calls.0.tool_call.id").startswith(
        "tooluse_"
    )
    assert "llm.invocation_parameters" not in attributes
    assert "anthropic.claude-3-haiku-20240307" in attributes.pop("llm.model_name")
    assert attributes.pop(LLM_FINISH_REASON, None) == "end_turn"
    assert "song played on radio station WZPZ" in attributes.pop(
        "llm.output_messages.0.message.contents.0.message_content.text"
    )
    assert "Get the most popular song" in attributes.pop("llm.tools.0.tool.json_schema")
    assert "radio station WZPZ" in attributes.pop("output.value")
    assert attributes == {}


@pytest.mark.vcr(
    before_record_request=lambda _: _.headers.clear() or _,
    before_record_response=lambda _: _["headers"].clear() or _,
)
def test_converse_tool_use_message(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tool_config = {
        "tools": [
            {
                "toolSpec": {
                    "name": "top_song",
                    "description": "Get the most popular song played on a radio station.",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "sign": {
                                    "type": "string",
                                    "description": "The call sign for the radio station",
                                }
                            },
                            "required": ["sign"],
                        }
                    },
                }
            }
        ]
    }
    _CLIENT_KWARGS = {
        "aws_access_key_id": "123",
        "aws_secret_access_key": "321",
    }
    session = boto3.session.Session()
    client = session.client("bedrock-runtime", region_name="us-east-1", **_CLIENT_KWARGS)
    client.converse(
        modelId="mistral.devstral-2-123b",
        toolConfig=tool_config,
        messages=[
            {"role": "user", "content": [{"text": "What is the most popular song on Radio XYZ?"}]}
        ],
    )
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.is_ok
    attributes: Dict[str, Any] = dict(spans[0].attributes or {})

    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert attributes.pop(LLM_MODEL_NAME) == "mistral.devstral-2-123b"
    assert attributes.pop(LLM_FINISH_REASON, None) == "tool_use"
    assert attributes.pop(LLM_PROVIDER) == OpenInferenceLLMProviderValues.AWS.value
    assert isinstance(input_value_str := attributes.pop(INPUT_VALUE), str)
    assert "What is the most popular song on Radio XYZ?" in input_value_str
    assert attributes.pop(INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value

    assert attributes.pop("llm.input_messages.0.message.role") == "user"
    assert attributes.pop("llm.input_messages.0.message.contents.0.message_content.type") == "text"
    assert (
        attributes.pop("llm.input_messages.0.message.contents.0.message_content.text")
        == "What is the most popular song on Radio XYZ?"
    )

    assert LLM_INVOCATION_PARAMETERS not in attributes

    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 90
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 14
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 104

    assert attributes.pop(OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert isinstance(output_value_str := attributes.pop(OUTPUT_VALUE), str)
    output_value = json.loads(output_value_str)
    assert output_value["role"] == "assistant"
    assert output_value["content"][0]["toolUse"]

    assert attributes.pop("llm.output_messages.0.message.role") == "assistant"
    assert isinstance(
        tool_call_id := attributes.pop("llm.output_messages.0.message.tool_calls.0.tool_call.id"),
        str,
    )
    assert tool_call_id.startswith("tooluse_")
    assert (
        attributes.pop("llm.output_messages.0.message.tool_calls.0.tool_call.function.name")
        == "top_song"
    )
    assert isinstance(
        tool_args_str := attributes.pop(
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"
        ),
        str,
    )
    assert "sign" in json.loads(tool_args_str)

    assert isinstance(tools_schema := attributes.pop("llm.tools.0.tool.json_schema"), str)
    assert "top_song" in tools_schema

    assert attributes == {}


def test_converse_stream_does_not_mutate_tool_use_events(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Events are shared with the application, so accumulating them must not modify them."""
    span = tracer_provider.get_tracer(__name__).start_span("bedrock.converse_stream")
    request: Dict[str, Any] = {"modelId": _MODEL_ID, "messages": _TOOL_MESSAGES}
    callback = _ConverseStreamCallback(span, cast(Any, request))
    events: List[Dict[str, Any]] = [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockStart": {
                "contentBlockIndex": 0,
                "start": {"toolUse": {"toolUseId": "tool-1", "name": "top_song"}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"toolUse": {"input": '{"sign": '}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"toolUse": {"input": '"WZPZ"}'}},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]
    expected_events = copy.deepcopy(events)

    for event in events:
        assert callback(event) is event
    callback(StopIteration())

    assert events == expected_events
    (finished_span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished_span.attributes or {})
    tool_call = f"{om}.0.message.tool_calls.0.tool_call"
    assert attributes[f"{tool_call}.id"] == "tool-1"
    assert attributes[f"{tool_call}.function.name"] == "top_song"
    assert json.loads(str(attributes[f"{tool_call}.function.arguments"])) == {"sign": "WZPZ"}


OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
METADATA = SpanAttributes.METADATA
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
JSON = OpenInferenceMimeTypeValues.JSON
SESSION_ID = SpanAttributes.SESSION_ID
USER_ID = SpanAttributes.USER_ID
TAG_TAGS = SpanAttributes.TAG_TAGS
