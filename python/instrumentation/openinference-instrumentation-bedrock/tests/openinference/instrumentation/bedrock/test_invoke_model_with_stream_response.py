import json
from pathlib import Path
from typing import Any

import aioboto3
import boto3
import pytest
from aioresponses import aioresponses
from anthropic.types import (
    Base64ImageSourceParam,
    ImageBlockParam,
    MessageParam,
    TextBlock,
    TextBlockParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlock,
    ToolUseBlockParam,
)
from anthropic.types.message_create_params import MessageCreateParamsBase
from botocore.eventstream import EventStream
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typing_extensions import assert_never

from openinference.instrumentation.bedrock._wrappers import _InvokeModelWithResponseStream
from openinference.semconv.trace import (
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

_CASSETTES_DIR = Path(__file__).resolve().parent / "cassettes"

_CLIENT_KWARGS = {
    "region_name": "us-east-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}


def _invoke_stream_request_data() -> dict[str, Any]:
    """Shared request data for invoke_model_with_response_stream tests."""
    model_id = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    system_message = "You're super friendly"
    messages: list[MessageParam] = [
        {
            "role": "user",
            "content": [
                TextBlockParam(
                    type="text",
                    text="Hello! Here's a red pixel.",
                ),
                ImageBlockParam(
                    type="image",
                    source=Base64ImageSourceParam(
                        type="base64",
                        media_type="image/png",
                        data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==",
                    ),
                ),
            ],
        },
        {"role": "assistant", "content": "Thank you!"},
        {
            "role": "user",
            "content": [
                TextBlockParam(
                    type="text",
                    text="what's current temperature and population in Los Angeles?",
                )
            ],
        },
        {
            "role": "assistant",
            "content": [
                TextBlockParam(
                    type="text",
                    text="Certainly! I'd be happy to help you with "
                    "information about the current temperature and population for both Los "
                    "Angeles. Let's get that information for you using the available tools.",
                ),
                ToolUseBlockParam(
                    type="tool_use",
                    id="toolu_bdrk_01LzqVRttWAxkjdq19wmG2Cn",
                    name="get_current_weather_info",
                    input={"city": "Los Angeles"},
                ),
                ToolUseBlockParam(
                    type="tool_use",
                    id="toolu_bdrk_01EDzXjPQZSVnEzttRY98wyT",
                    name="get_current_population_info",
                    input={"city": "Los Angeles"},
                ),
            ],
        },
        {
            "role": "user",
            "content": [
                ToolResultBlockParam(
                    type="tool_result",
                    tool_use_id="toolu_bdrk_01LzqVRttWAxkjdq19wmG2Cn",
                    content="nice",
                ),
                ToolResultBlockParam(
                    type="tool_result",
                    tool_use_id="toolu_bdrk_01EDzXjPQZSVnEzttRY98wyT",
                    content=[TextBlockParam(type="text", text="large")],
                ),
            ],
        },
        {
            "role": "user",
            "content": "what's current temperature and population in San Francisco?",
        },
    ]
    tools: list[ToolParam] = [
        ToolParam(
            name="get_current_weather_info",
            description="Get the current weather for a city",
            input_schema={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city to find the weather for",
                    }
                },
                "required": ["city"],
            },
        ),
        ToolParam(
            name="get_current_population_info",
            description="Get the current population for a city",
            input_schema={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city to find the population for",
                    }
                },
                "required": ["city"],
            },
        ),
    ]
    invocation_parameters = {"max_tokens": 200}
    message_create_params = MessageCreateParamsBase(
        max_tokens=invocation_parameters["max_tokens"],
        model=model_id,
        system=system_message,
        messages=messages,
        tools=tools,
    )
    params = dict(message_create_params)
    params.pop("model")
    request_body = {"anthropic_version": "bedrock-2023-05-31", **params}
    return {
        "model_id": model_id,
        "system_message": system_message,
        "messages": messages,
        "tools": tools,
        "invocation_parameters": invocation_parameters,
        "request_body": request_body,
    }


class TestInvokeModelWithStreamResponse:
    @pytest.mark.vcr(
        before_record_request=lambda _: _.headers.clear() or _,
    )
    def test_invoke(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        data = _invoke_stream_request_data()
        client = boto3.client("bedrock-runtime", **_CLIENT_KWARGS)
        response = client.invoke_model_with_response_stream(
            modelId=data["model_id"],
            body=json.dumps(data["request_body"]),
        )
        assert isinstance(response["body"], EventStream)
        for event in response["body"]:
            chunk = json.loads(event["chunk"]["bytes"].decode())
            if "delta" in chunk and "text" in chunk["delta"]:
                print(chunk["delta"]["text"], end="")
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.is_ok
        _assert_invoke_stream_span(spans[0], data)

    @pytest.mark.order(after="test_invoke")
    async def test_async_invoke(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        read_aio_cassette: Any,
    ) -> None:
        """Async version of test_invoke; same cassette and assertions."""
        data = _invoke_stream_request_data()
        with aioresponses() as m:
            read_aio_cassette(
                str(_CASSETTES_DIR / "TestInvokeModelWithStreamResponse.test_invoke.yaml"),
                m,
            )
            session = aioboto3.session.Session()
            async with session.client("bedrock-runtime", **_CLIENT_KWARGS) as client:
                response = await client.invoke_model_with_response_stream(
                    modelId=data["model_id"],
                    body=json.dumps(data["request_body"]),
                )
                assert isinstance(response["body"], EventStream)
                async for event in response["body"]:
                    chunk = json.loads(event["chunk"]["bytes"].decode())
                    if "delta" in chunk and "text" in chunk["delta"]:
                        pass  # consume stream
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.is_ok
        _assert_invoke_stream_span(spans[0], data)


def _assert_invoke_stream_span(span: Any, data: dict[str, Any]) -> None:
    """Assert span attributes for invoke_model_with_response_stream (Claude Messages API)."""
    request_body = data["request_body"]
    system_message = data["system_message"]
    messages = data["messages"]
    tools = data["tools"]
    invocation_parameters = data["invocation_parameters"]
    attributes = dict(span.attributes or dict())
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
    assert (
        attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.{0}.{MESSAGE_CONTENT_TEXT}")
        == system_message
    )
    for i, message in enumerate(messages, 1):
        if (
            isinstance(message["content"], list)
            and message["content"]
            and any(block["type"] == "tool_result" for block in message["content"])
        ):
            assert attributes.pop(f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_ROLE}") == "tool"
        else:
            assert attributes.pop(f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_ROLE}") == message["role"]
        if isinstance(message["content"], str):
            assert (
                attributes.pop(
                    f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_CONTENTS}.{0}.{MESSAGE_CONTENT_TEXT}"
                )
                == message["content"]
            )
        elif isinstance(message["content"], list):
            k = 0
            for j, content in enumerate(message["content"], 0):
                assert not isinstance(content, (TextBlock, ToolUseBlock))
                if content["type"] == "text":
                    assert (
                        attributes.pop(
                            f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_CONTENTS}.{j}.{MESSAGE_CONTENT_TEXT}"
                        )
                        == content["text"]
                    )
                elif content["type"] == "tool_use":
                    assert (
                        attributes.pop(
                            f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{k}.{TOOL_CALL_ID}"
                        )
                        == content["id"]
                    )
                    assert (
                        attributes.pop(
                            f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{k}.{TOOL_CALL_FUNCTION_NAME}"
                        )
                        == content["name"]
                    )
                    assert attributes.pop(
                        f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_TOOL_CALLS}.{k}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
                    ) == json.dumps(content["input"])
                    k += 1
                elif content["type"] == "image":
                    assert (
                        attributes.pop(
                            f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_CONTENTS}.{j}.{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}"
                        )
                        == f"data:{content['source']['media_type']};"
                        f"{content['source']['type']},{content['source']['data']}"
                    )
                elif content["type"] == "tool_result":
                    if "content" in content:
                        assert attributes.pop(
                            f"{LLM_INPUT_MESSAGES}.{i}.{MESSAGE_CONTENTS}.{j}.{MESSAGE_CONTENT_TEXT}"
                        ) == (
                            content["content"]
                            if isinstance(content["content"], str)
                            else "\n\n".join(
                                b["text"] for b in content["content"] if b["type"] == "text"
                            )
                        )
                elif content["type"] == "document":
                    pass
                else:
                    assert_never(content)
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TEXT}")
    for i, tool in enumerate(tools):
        assert isinstance(
            tool_json_schema := attributes.pop(f"{LLM_TOOLS}.{i}.{TOOL_JSON_SCHEMA}"), str
        )
        assert json.loads(tool_json_schema) == tools[i]
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.{i}.{TOOL_CALL_ID}")
        assert (
            attributes.pop(
                f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.{i}.{TOOL_CALL_FUNCTION_NAME}"
            )
            == tool["name"]
        )
        assert (
            attributes.pop(
                f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.{i}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"
            )
            == '{"city": "San Francisco"}'
        )
    assert attributes.pop(OUTPUT_MIME_TYPE)
    assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
    assert json.loads(output_value)
    assert attributes.pop(INPUT_MIME_TYPE)
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    assert json.loads(input_value) == request_body
    assert isinstance(parameters := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    assert json.loads(parameters) == invocation_parameters
    assert isinstance(prompt_tokens := attributes.pop(LLM_TOKEN_COUNT_PROMPT), int)
    assert isinstance(completion_tokens := attributes.pop(LLM_TOKEN_COUNT_COMPLETION), int)
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == prompt_tokens + completion_tokens
    assert attributes.pop(LLM_MODEL_NAME) == json.loads(output_value)["model"]
    assert attributes.pop(SpanAttributes.LLM_PROVIDER) == "aws"
    assert attributes.pop(SpanAttributes.LLM_SYSTEM) == "anthropic"
    assert attributes.pop(LLM_FINISH_REASON) == "tool_use"
    assert not attributes


def test_unhandled_model_request_body_is_serialized(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Models without a stream callback still get their request body as JSON strings."""
    request_body = {"prompt": "Hello", "max_gen_len": 64}
    span = tracer_provider.get_tracer(__name__).start_span(
        "bedrock.invoke_model_with_response_stream"
    )
    _InvokeModelWithResponseStream.handle_response(
        {"body": None},
        {"modelId": "us.meta.llama3-3-70b-instruct-v1:0", "body": json.dumps(request_body)},
        span,
    )

    (span_data,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span_data.attributes or {})
    assert attributes.pop(INPUT_VALUE) == json.dumps(request_body)
    assert attributes.pop(INPUT_MIME_TYPE) == JSON.value
    assert attributes.pop(LLM_INVOCATION_PARAMETERS) == json.dumps(request_body)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.LLM.value
    assert not attributes


IMAGE_URL = ImageAttributes.IMAGE_URL
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
JSON = OpenInferenceMimeTypeValues.JSON
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
LLM_TOOLS = SpanAttributes.LLM_TOOLS
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_CONTENT_IMAGE = MessageContentAttributes.MESSAGE_CONTENT_IMAGE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
METADATA = SpanAttributes.METADATA
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
SESSION_ID = SpanAttributes.SESSION_ID
TAG_TAGS = SpanAttributes.TAG_TAGS
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
USER_ID = SpanAttributes.USER_ID


def test_system_message_block_attributes_include_message_prefix() -> None:
    from openinference.instrumentation.bedrock.utils.anthropic._messages import (
        _attributes_from_system_message,
    )

    attributes = dict(
        _attributes_from_system_message(
            [{"type": "text", "text": "SECRET-SYSTEM"}],
            "llm.input_messages.0.",
        )
    )
    assert attributes == {
        "llm.input_messages.0.message.role": "system",
        "llm.input_messages.0.message.contents.0.message_content.text": "SECRET-SYSTEM",
    }


def test_generic_text_model_stream_stays_open_until_consumed(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Meta/Mistral/Titan/Cohere streams must stay open until consumed (#4558)."""
    import base64
    import struct
    import zlib

    import boto3
    from botocore.awsrequest import AWSResponse
    from opentelemetry.trace import StatusCode

    def frame(payload: Dict[str, Any]) -> bytes:
        def header(name: str, value: str) -> bytes:
            n, v = name.encode(), value.encode()
            return struct.pack("B", len(n)) + n + b"\x07" + struct.pack(">H", len(v)) + v

        headers = (
            header(":event-type", "chunk")
            + header(":content-type", "application/json")
            + header(":message-type", "event")
        )
        body = json.dumps(
            {"bytes": base64.b64encode(json.dumps(payload).encode()).decode()}
        ).encode()
        prelude = struct.pack(">II", 12 + len(headers) + len(body) + 4, len(headers))
        prelude += struct.pack(">I", zlib.crc32(prelude))
        message = prelude + headers + body
        return message + struct.pack(">I", zlib.crc32(message))

    chunks = [
        {"generation": "Hello", "prompt_token_count": 3, "generation_token_count": 1, "stop_reason": None},
        {"generation": " world", "prompt_token_count": None, "generation_token_count": 2, "stop_reason": None},
        {
            "generation": "",
            "prompt_token_count": None,
            "generation_token_count": 2,
            "stop_reason": "stop",
            "amazon-bedrock-invocationMetrics": {"inputTokenCount": 3, "outputTokenCount": 2},
        },
    ]

    class Raw:
        def stream(self, *args: Any, **kwargs: Any) -> Any:
            yield from [frame(chunk) for chunk in chunks]

        def close(self) -> None:
            pass

        release_conn = close

    def before_send(request: Any, **_: Any) -> AWSResponse:
        return AWSResponse(
            request.url,
            200,
            {"content-type": "application/vnd.amazon.eventstream"},
            Raw(),
        )

    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="x",
        aws_secret_access_key="x",
    )
    client.meta.events.register("before-send.*", before_send)
    response = client.invoke_model_with_response_stream(
        modelId="meta.llama3-8b-instruct-v1:0",
        body=json.dumps({"prompt": "Say hello", "max_gen_len": 16}),
    )

    assert in_memory_span_exporter.get_finished_spans() == ()
    text = "".join(
        json.loads(event["chunk"]["bytes"])["generation"] for event in response["body"]
    )
    assert text == "Hello world"

    (span,) = in_memory_span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK
    attrs = dict(span.attributes or {})
    assert attrs[LLM_MODEL_NAME] == "meta.llama3-8b-instruct-v1:0"
    assert attrs[OUTPUT_VALUE] == "Hello world"
    assert attrs[LLM_TOKEN_COUNT_PROMPT] == 3
    assert attrs[LLM_TOKEN_COUNT_COMPLETION] == 2
    assert attrs[LLM_TOKEN_COUNT_TOTAL] == 5
    assert attrs[LLM_FINISH_REASON] == "stop"
