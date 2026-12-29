import json
from pathlib import Path
from typing import Any, Dict

import boto3
import pytest
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import TraceConfig, using_metadata
from openinference.instrumentation.bedrock import BedrockInstrumentor

_CASSETTES_DIR = Path(__file__).parent / "cassettes"
_FOUNDATION_MODEL = "anthropic.claude-3-5-sonnet-20240620-v1:0"


@pytest.fixture(scope="module")
def vcr_cassette_dir() -> str:
    # Hand-written cassettes for this module live in their own directory.
    return str(_CASSETTES_DIR / Path(__file__).stem)


def _invoke_agent() -> None:
    client = boto3.client(
        "bedrock-agent-runtime",
        region_name="ap-south-1",
        aws_access_key_id="123",
        aws_secret_access_key="321",
    )
    response = client.invoke_agent(
        inputText="hi",
        agentId="FQBGXINMYT",
        agentAliasId="PPY9UTNXJL",
        sessionId="default_session_id",
        enableTrace=True,
    )
    for _ in response["completion"]:
        pass


def _llm_span_attributes(in_memory_span_exporter: InMemorySpanExporter) -> Dict[str, Any]:
    llm_spans = [s for s in in_memory_span_exporter.get_finished_spans() if s.name == "LLM"]
    assert len(llm_spans) == 1
    return dict(llm_spans[0].attributes or {})


@pytest.mark.vcr
def test_prompt_with_many_brace_groups_is_recorded_once(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _invoke_agent()
    attributes = _llm_span_attributes(in_memory_span_exporter)
    input_messages = {k: v for k, v in attributes.items() if k.startswith("llm.input_messages.")}
    # One system message and one user message, even though the user message
    # contains four "{}" groups.
    assert input_messages == {
        "llm.input_messages.0.message.role": "system",
        "llm.input_messages.0.message.content": "You are a helpful agent.",
        "llm.input_messages.1.message.role": "user",
        "llm.input_messages.1.message.content": "Fill in the templates {} and {} and {} and {}.",
    }


@pytest.mark.vcr
def test_agent_answer_json_model_key_does_not_override_model_name(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _invoke_agent()
    attributes = _llm_span_attributes(in_memory_span_exporter)
    # The agent's answer is a bare JSON object with a "model" key; it is not a
    # model response envelope and must not replace the known foundation model.
    assert attributes["llm.model_name"] == _FOUNDATION_MODEL


@pytest.mark.vcr
def test_agent_answer_json_model_key_not_leaked_with_hide_outputs(
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    BedrockInstrumentor().uninstrument()
    BedrockInstrumentor().instrument(
        tracer_provider=tracer_provider, config=TraceConfig(hide_outputs=True)
    )
    _invoke_agent()
    for span in in_memory_span_exporter.get_finished_spans():
        for key, value in (span.attributes or {}).items():
            assert "secret-model-from-answer" not in str(value), f"{span.name}: {key}"


def test_context_metadata_is_kept_on_child_spans(
    vcr: Any,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    cassette = _CASSETTES_DIR / "test_tool_calls_with_input_params.yaml"
    with vcr.use_cassette(str(cassette)):
        with using_metadata({"tenant": "acme"}):
            _invoke_agent()
    spans = in_memory_span_exporter.get_finished_spans()
    root = [s for s in spans if s.name == "bedrock_agent.invoke_agent"][0]
    assert json.loads(str((root.attributes or {})["metadata"])) == {"tenant": "acme"}
    children = [s for s in spans if s is not root and "metadata" in (s.attributes or {})]
    assert children
    for span in children:
        metadata = json.loads(str((span.attributes or {})["metadata"]))
        assert metadata.get("tenant") == "acme", span.name
        # The trace metadata is still recorded next to the context metadata.
        assert "clientRequestId" in metadata or "startTime" in metadata, span.name
