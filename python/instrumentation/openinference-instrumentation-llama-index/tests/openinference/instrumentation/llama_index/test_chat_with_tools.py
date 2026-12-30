from contextlib import suppress
from importlib.metadata import version
from json import dumps, loads
from random import randint
from typing import Iterator, cast

import pytest
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.tools import FunctionTool
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.openai import OpenAI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, TracerProvider
from packaging.version import Version

from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
)

llms = [OpenAI(max_retries=0), Anthropic(max_retries=0, model="claude-3-5-haiku-20241022")]

if Version(version("llama-index-llms-openai")) >= Version("0.3.30"):
    from llama_index.llms.openai import OpenAIResponses

    llms.append(OpenAIResponses(max_retries=0, api_key="sk-fake"))


@pytest.mark.disable_socket
@pytest.mark.parametrize("llm", llms)
def test_openai_chat_with_tools(
    llm: FunctionCallingLLM,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    n = randint(1, 5)
    tools = [FunctionTool.from_defaults(fn=lambda: None) for i in range(n)]
    with suppress(Exception):
        llm.chat_with_tools(tools, "")
    spans = in_memory_span_exporter.get_finished_spans()
    assert spans
    span = next(s for s in spans if s.name.endswith("chat"))
    attributes = dict(span.attributes or {})
    for i in range(len(tools)):
        assert attributes[f"llm.tools.{i}.tool.json_schema"]


def get_weather(location: str) -> str:
    """Useful for getting the weather for a given location."""
    raise NotImplementedError


@pytest.mark.disable_socket
@pytest.mark.parametrize("llm", llms)
def test_prepare_chat_with_tools_is_not_an_llm_span(
    llm: FunctionCallingLLM,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    # _prepare_chat_with_tools only builds the request; the chat call that follows is the
    # one LLM call, so a tool-calling chat must not count as two LLM spans.
    user_msg = "What's the weather in San Francisco?"
    with suppress(Exception):
        llm.chat_with_tools([FunctionTool.from_defaults(fn=get_weather)], user_msg)
    spans = {span.name: span for span in in_memory_span_exporter.get_finished_spans()}
    class_name = type(llm).__name__
    assert sorted(spans) == [f"{class_name}._prepare_chat_with_tools", f"{class_name}.chat"]
    vendor = "anthropic" if isinstance(llm, Anthropic) else "openai"
    # Both spans are on the LLM instance, so both carry its model and provider.
    llm_attributes = {
        LLM_MODEL_NAME: llm.metadata.model_name,
        LLM_INVOCATION_PARAMETERS: llm.metadata.model_dump_json(exclude_unset=True),
        LLM_PROVIDER: OpenInferenceLLMProviderValues(vendor).value,
        LLM_SYSTEM: OpenInferenceLLMSystemValues(vendor).value,
    }

    prepare_span = spans[f"{class_name}._prepare_chat_with_tools"]
    assert prepare_span.status.status_code == StatusCode.OK
    attributes = dict(prepare_span.attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == CHAIN
    for key, value in llm_attributes.items():
        assert attributes.pop(key, None) == value
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    prepare_input = loads(cast(str, attributes.pop(INPUT_VALUE, None)))
    assert prepare_input["user_msg"] == user_msg
    assert len(prepare_input["tools"]) == 1
    assert attributes.pop(OUTPUT_MIME_TYPE, None) == JSON
    # The output is the keyword arguments that the chat call below receives.
    prepare_output = loads(cast(str, attributes.pop(OUTPUT_VALUE, None)))
    # The encoder falls back to repr for ChatMessage, so each message is a string.
    (message,) = prepare_output["messages"]
    assert user_msg in message
    (tool_spec,) = prepare_output["tools"]
    assert "get_weather" in dumps(tool_spec)
    assert attributes == {}  # all attributes should be accounted for

    # Without a network the chat call fails, so its span has no output or token counts.
    chat_span = spans[f"{class_name}.chat"]
    assert chat_span.status.status_code == StatusCode.ERROR
    attributes = dict(chat_span.attributes or {})
    assert attributes.pop(OPENINFERENCE_SPAN_KIND, None) == LLM
    for key, value in llm_attributes.items():
        assert attributes.pop(key, None) == value
    assert loads(cast(str, attributes.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}", None))) == tool_spec
    assert attributes.pop(INPUT_MIME_TYPE, None) == JSON
    chat_input = loads(cast(str, attributes.pop(INPUT_VALUE, None)))
    assert chat_input["kwargs"]["tools"] == [tool_spec]
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}", None) == "user"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}", None) == user_msg
    assert attributes == {}  # all attributes should be accounted for


@pytest.fixture(autouse=True)
def instrument(
    tracer_provider: TracerProvider,
) -> Iterator[None]:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    yield


CHAIN = OpenInferenceSpanKindValues.CHAIN.value
LLM = OpenInferenceSpanKindValues.LLM.value
JSON = OpenInferenceMimeTypeValues.JSON.value
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_TOOLS = SpanAttributes.LLM_TOOLS
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
