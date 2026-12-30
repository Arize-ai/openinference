import json

import boto3
from botocore.stub import Stubber
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import SpanAttributes


def test_converse_records_text_generated_with_citations(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="123",
        aws_secret_access_key="321",
    )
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
        client.converse(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",
            messages=[{"role": "user", "content": [{"text": "When did the bridge open?"}]}],
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.message"
    assert {k: v for k, v in attributes.items() if k.startswith(prefix)} == {
        f"{prefix}.role": "assistant",
        f"{prefix}.contents.0.message_content.type": "text",
        f"{prefix}.contents.0.message_content.text": "According to the report, ",
        f"{prefix}.contents.1.message_content.type": "text",
        f"{prefix}.contents.1.message_content.text": "the bridge opened in 1932.",
    }
    assert json.loads(str(attributes[SpanAttributes.OUTPUT_VALUE]))["content"] == content


def test_converse_records_citations_text_sent_back_as_history(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="123",
        aws_secret_access_key="321",
    )
    answer = {
        "role": "assistant",
        "content": [
            {"citationsContent": {"content": [{"text": "The bridge opened in 1932."}]}},
        ],
    }
    with Stubber(client) as stubber:
        stubber.add_response(
            "converse",
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "In 1989."}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1},
            },
        )
        client.converse(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",
            messages=[
                {"role": "user", "content": [{"text": "When did the bridge open?"}]},
                answer,
                {"role": "user", "content": [{"text": "When did it close?"}]},
            ],
        )

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.1.message"
    assert {k: v for k, v in attributes.items() if k.startswith(prefix)} == {
        f"{prefix}.role": "assistant",
        f"{prefix}.contents.0.message_content.type": "text",
        f"{prefix}.contents.0.message_content.text": "The bridge opened in 1932.",
    }
