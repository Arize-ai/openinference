import json
from typing import Any, Dict, List

import boto3
from botocore.stub import Stubber
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"


def _pop_message(attributes: Dict[str, Any], prefix: str, role: str, texts: List[str]) -> None:
    assert attributes.pop(f"{prefix}.{MessageAttributes.MESSAGE_ROLE}") == role
    for index, text in enumerate(texts):
        content = f"{prefix}.{MessageAttributes.MESSAGE_CONTENTS}.{index}"
        content_type = attributes.pop(f"{content}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}")
        assert content_type == "text"
        assert attributes.pop(f"{content}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}") == text


def _pop_common_attributes(attributes: Dict[str, Any]) -> None:
    json_mime_type = OpenInferenceMimeTypeValues.JSON.value
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == json_mime_type
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == json_mime_type
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_PROMPT) == 10
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION) == 5
    assert attributes.pop(SpanAttributes.LLM_TOKEN_COUNT_TOTAL) == 15
    assert attributes.pop(SpanAttributes.LLM_FINISH_REASON) == "end_turn"
    assert attributes.pop(SpanAttributes.LLM_MODEL_NAME) == MODEL_ID
    llm_provider = attributes.pop(SpanAttributes.LLM_PROVIDER)
    assert llm_provider == OpenInferenceLLMProviderValues.AWS.value
    span_kind = attributes.pop(SpanAttributes.OPENINFERENCE_SPAN_KIND)
    assert span_kind == OpenInferenceSpanKindValues.LLM.value


def test_converse_records_text_generated_with_citations(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="123",
        aws_secret_access_key="321",
    )
    messages = [{"role": "user", "content": [{"text": "When did the bridge open?"}]}]
    content = [
        {"text": "According to the report, "},
        {
            "citationsContent": {
                "content": [{"text": "the bridge opened in 1932."}],
                "citations": [
                    {
                        "title": "report",
                        "sourceContent": [{"text": "Opened in 1932."}],
                        "location": {"documentPage": {"documentIndex": 0, "start": 1, "end": 2}},
                    }
                ],
            }
        },
    ]
    with Stubber(client) as stubber:
        stubber.add_response(
            "converse",
            {
                "output": {"message": {"role": "assistant", "content": content}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1},
            },
        )
        client.converse(modelId=MODEL_ID, messages=messages)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes: Dict[str, Any] = dict(span.attributes or {})
    _pop_message(
        attributes,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0",
        "user",
        ["When did the bridge open?"],
    )
    _pop_message(
        attributes,
        f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0",
        "assistant",
        ["According to the report, ", "the bridge opened in 1932."],
    )
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == messages
    output_value = json.loads(attributes.pop(SpanAttributes.OUTPUT_VALUE))
    assert output_value == {"role": "assistant", "content": content}
    _pop_common_attributes(attributes)
    assert not attributes


def test_converse_records_citations_text_sent_back_as_history(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="123",
        aws_secret_access_key="321",
    )
    messages = [
        {"role": "user", "content": [{"text": "When did the bridge open?"}]},
        {
            "role": "assistant",
            "content": [
                {"citationsContent": {"content": [{"text": "The bridge opened in 1932."}]}},
            ],
        },
        {"role": "user", "content": [{"text": "When did it close?"}]},
    ]
    output_message = {"role": "assistant", "content": [{"text": "In 1989."}]}
    with Stubber(client) as stubber:
        stubber.add_response(
            "converse",
            {
                "output": {"message": output_message},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1},
            },
        )
        client.converse(modelId=MODEL_ID, messages=messages)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes: Dict[str, Any] = dict(span.attributes or {})
    input_prefix = SpanAttributes.LLM_INPUT_MESSAGES
    _pop_message(attributes, f"{input_prefix}.0", "user", ["When did the bridge open?"])
    _pop_message(attributes, f"{input_prefix}.1", "assistant", ["The bridge opened in 1932."])
    _pop_message(attributes, f"{input_prefix}.2", "user", ["When did it close?"])
    _pop_message(attributes, f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0", "assistant", ["In 1989."])
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == messages
    assert json.loads(attributes.pop(SpanAttributes.OUTPUT_VALUE)) == output_message
    _pop_common_attributes(attributes)
    assert not attributes
