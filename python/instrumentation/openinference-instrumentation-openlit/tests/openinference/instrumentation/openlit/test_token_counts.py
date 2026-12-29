import importlib
import json
from importlib.metadata import version
from typing import Any, Dict, Iterator, Mapping, Optional, cast

import anthropic
import openai
import openlit  # type: ignore[import-untyped]
import pytest
from anthropic import Anthropic
from openai import OpenAI
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from packaging.version import Version

from openinference.instrumentation.openlit import OpenInferenceSpanProcessor
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
)

OPENINFERENCE_KEY_PREFIXES = ("openinference.", "llm.", "input.", "output.")
INPUT_MESSAGE_0 = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0"
OUTPUT_MESSAGE_0 = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
CACHE_WRITE = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE
REASONING = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING
TOKEN_COUNTS = {
    value for name, value in vars(SpanAttributes).items() if name.startswith("LLM_TOKEN_COUNT_")
}
# openlit before 1.45.1 records default sampling parameters that the request didn't set,
# and reports Anthropic's input_tokens, which leave out cache reads and writes.
_OPENLIT_BEFORE_1_45_1 = Version(version("openlit")) < Version("1.45.1")
ANTHROPIC_CACHED_PROMPT = 50 if _OPENLIT_BEFORE_1_45_1 else 1200
# anthropic 2 traces its own calls through the global tracer provider. The processor
# turns those spans into a second LLM span: #4955.
SDK_SCOPES = {"com.anthropic.sdk.python"}


@pytest.fixture(scope="module")
def in_memory_span_exporter(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    # openlit's instrumentors trace through the global tracer provider, which can be set
    # only once per process. Stop here if another test set it first.
    trace_api.set_tracer_provider(tracer_provider)
    assert trace_api.get_tracer_provider() is tracer_provider, (
        "another tracer provider is already global; these tests need their own"
    )
    # openlit.init can't be undone: the OpenAI and Anthropic instrumentors' _uninstrument
    # is a no-op in openlit 1.44 and 1.45, so their wrappers stay for the session.
    # A local price list keeps openlit.init from downloading one.
    pricing_json = tmp_path_factory.mktemp("openlit") / "pricing.json"
    pricing_json.write_text("{}")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")
        openlit.init(
            disable_metrics=True,
            disable_events=True,
            disable_batch=True,
            pricing_json=str(pricing_json),
        )
    yield exporter


def _token_counts(attributes: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in attributes.items() if key in TOKEN_COUNTS}


def _mock_http_client(sdk: Any, body: Dict[str, Any]) -> Any:
    """Returns a client that answers every request with ``body``. It is built from the
    HTTP package the SDK uses: ``httpx``, or ``httpx2`` from openai 3 and anthropic 2."""
    httpx = importlib.import_module(sdk.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)))


def _openlit_span_attributes(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    """Returns the attributes of the one span openlit recorded. Any other span must come
    from an SDK's own tracing, in SDK_SCOPES."""
    spans = exporter.get_finished_spans()
    scopes = [
        span.instrumentation_scope.name if span.instrumentation_scope else "" for span in spans
    ]
    (span,) = [span for span, scope in zip(spans, scopes) if scope.startswith("openlit")]
    assert {scope for scope in scopes if not scope.startswith("openlit")} <= SDK_SCOPES, scopes
    return dict(cast(Mapping[str, Any], span.attributes))


def _call(api: str, body: Dict[str, Any]) -> None:
    http_client = _mock_http_client(anthropic if api == "anthropic" else openai, body)
    if api == "anthropic":
        Anthropic(api_key="sk-test", http_client=http_client).messages.create(
            model="claude-sonnet-4-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "hello"}],
        )
    elif api == "openai-responses":
        OpenAI(api_key="sk-test", http_client=http_client).responses.create(
            model="o4-mini", input="hello"
        )
    else:
        OpenAI(api_key="sk-test", http_client=http_client).chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hello"}]
        )


def _chat_completion() -> Dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"},
            }
        ],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 300,
            "total_tokens": 1500,
            "prompt_tokens_details": {"cached_tokens": 1000},
        },
    }


def _response() -> Dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "o4-mini",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 1200,
            "output_tokens": 300,
            "total_tokens": 1500,
            "input_tokens_details": {"cached_tokens": 1000},
            "output_tokens_details": {"reasoning_tokens": 120},
        },
    }


def _message(**cache_usage: int) -> Dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 50, "output_tokens": 300, **cache_usage},
    }


@pytest.mark.parametrize(
    "api, body, system, expected",
    [
        pytest.param(
            "openai-chat",
            _chat_completion(),
            OpenInferenceLLMSystemValues.OPENAI.value,
            {PROMPT: 1200, COMPLETION: 300, CACHE_READ: 1000},
            id="openai-chat-cache-read",
        ),
        pytest.param(
            "openai-responses",
            _response(),
            OpenInferenceLLMSystemValues.OPENAI.value,
            {PROMPT: 1200, COMPLETION: 300, CACHE_READ: 1000, REASONING: 120},
            id="openai-responses-reasoning",
        ),
        pytest.param(
            "anthropic",
            _message(cache_read_input_tokens=1000, cache_creation_input_tokens=150),
            OpenInferenceLLMSystemValues.ANTHROPIC.value,
            {PROMPT: ANTHROPIC_CACHED_PROMPT, COMPLETION: 300, CACHE_READ: 1000, CACHE_WRITE: 150},
            id="anthropic-cache-read-and-write",
        ),
        pytest.param(
            "anthropic",
            _message(cache_read_input_tokens=0, cache_creation_input_tokens=0),
            OpenInferenceLLMSystemValues.ANTHROPIC.value,
            {PROMPT: 50, COMPLETION: 300},
            id="anthropic-no-cache",
        ),
    ],
)
def test_openlit_llm_span_token_counts(
    in_memory_span_exporter: InMemorySpanExporter,
    api: str,
    body: Dict[str, Any],
    system: str,
    expected: Dict[str, int],
) -> None:
    in_memory_span_exporter.clear()
    _call(api, body)
    attributes = _openlit_span_attributes(in_memory_span_exporter)
    assert "gen_ai.system" not in attributes
    assert (
        attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.get(SpanAttributes.LLM_SYSTEM) == system
    assert _token_counts(attributes) == expected


JSON_ATTRIBUTES = {
    SpanAttributes.LLM_INVOCATION_PARAMETERS,
    SpanAttributes.INPUT_VALUE,
    SpanAttributes.OUTPUT_VALUE,
}
JSON = OpenInferenceMimeTypeValues.JSON.value
OPENAI_PARAMETERS = {
    "model": "gpt-4o-mini",
    **({"temperature": 1.0, "top_p": 1.0} if _OPENLIT_BEFORE_1_45_1 else {}),
}
ANTHROPIC_PARAMETERS = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 100,
    **({"temperature": 1.0, "top_p": 1.0, "top_k": 1.0} if _OPENLIT_BEFORE_1_45_1 else {}),
}


@pytest.mark.parametrize(
    "api, body, expected",
    [
        pytest.param(
            "openai-chat",
            _chat_completion(),
            {
                SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
                SpanAttributes.LLM_SYSTEM: OpenInferenceLLMSystemValues.OPENAI.value,
                SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini",
                SpanAttributes.LLM_FINISH_REASON: "stop",
                SpanAttributes.LLM_INVOCATION_PARAMETERS: OPENAI_PARAMETERS,
                SpanAttributes.INPUT_MIME_TYPE: JSON,
                SpanAttributes.INPUT_VALUE: {
                    "messages": [{"role": "user", "content": "hello"}],
                    **OPENAI_PARAMETERS,
                },
                SpanAttributes.OUTPUT_MIME_TYPE: JSON,
                SpanAttributes.OUTPUT_VALUE: {
                    "id": "chatcmpl-1",
                    "messages": [{"role": "assistant", "content": "hi"}],
                },
                f"{INPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_ROLE}": "user",
                f"{INPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_CONTENT}": "hello",
                f"{OUTPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_ROLE}": "assistant",
                f"{OUTPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_CONTENT}": "hi",
                PROMPT: 1200,
                COMPLETION: 300,
                CACHE_READ: 1000,
            },
            id="openai-chat",
        ),
        pytest.param(
            "anthropic",
            _message(cache_read_input_tokens=1000, cache_creation_input_tokens=150),
            {
                SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
                SpanAttributes.LLM_SYSTEM: OpenInferenceLLMSystemValues.ANTHROPIC.value,
                SpanAttributes.LLM_MODEL_NAME: "claude-sonnet-4-5",
                SpanAttributes.LLM_FINISH_REASON: "end_turn",
                SpanAttributes.LLM_INVOCATION_PARAMETERS: ANTHROPIC_PARAMETERS,
                SpanAttributes.INPUT_MIME_TYPE: JSON,
                SpanAttributes.INPUT_VALUE: {
                    "messages": [{"role": "user", "content": "hello"}],
                    **ANTHROPIC_PARAMETERS,
                },
                SpanAttributes.OUTPUT_MIME_TYPE: JSON,
                SpanAttributes.OUTPUT_VALUE: {
                    "id": "msg_1",
                    "messages": [{"role": "assistant", "content": "hi"}],
                },
                f"{INPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_ROLE}": "user",
                f"{INPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_CONTENT}": "hello",
                f"{OUTPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_ROLE}": "assistant",
                f"{OUTPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_CONTENT}": "hi",
                PROMPT: ANTHROPIC_CACHED_PROMPT,
                COMPLETION: 300,
                CACHE_READ: 1000,
                CACHE_WRITE: 150,
            },
            id="anthropic-cache-read-and-write",
        ),
    ],
)
def test_openlit_llm_span_attributes(
    in_memory_span_exporter: InMemorySpanExporter,
    api: str,
    body: Dict[str, Any],
    expected: Dict[str, Any],
) -> None:
    in_memory_span_exporter.clear()
    _call(api, body)
    attributes = _openlit_span_attributes(in_memory_span_exporter)
    for key, value in expected.items():
        assert key in attributes, key
        actual = attributes.pop(key)
        assert (json.loads(actual) if key in JSON_ATTRIBUTES else actual) == value, key
    assert [key for key in attributes if key.startswith(OPENINFERENCE_KEY_PREFIXES)] == []


def test_openlit_message_parts(in_memory_span_exporter: InMemorySpanExporter) -> None:
    in_memory_span_exporter.clear()
    http_client = _mock_http_client(anthropic, _message())
    Anthropic(api_key="sk-test", http_client=http_client).messages.create(
        model="claude-sonnet-4-5",
        max_tokens=100,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Weather in Paris?"},
                    {"type": "text", "text": "In Celsius."},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {"city": "Paris"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}],
            },
        ],
    )
    attributes = _openlit_span_attributes(in_memory_span_exporter)
    prefix = SpanAttributes.LLM_INPUT_MESSAGES
    tool_call = f"{prefix}.1.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    assert {key: value for key, value in attributes.items() if key.startswith(prefix)} == {
        f"{prefix}.0.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{prefix}.0.{MessageAttributes.MESSAGE_CONTENT}": "Weather in Paris?\nIn Celsius.",
        f"{prefix}.1.{MessageAttributes.MESSAGE_ROLE}": "assistant",
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_ID}": "toolu_1",
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_weather",
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}": '{"city": "Paris"}',
        f"{prefix}.2.{MessageAttributes.MESSAGE_ROLE}": "tool",
        f"{prefix}.2.{MessageAttributes.MESSAGE_TOOL_CALL_ID}": "toolu_1",
        f"{prefix}.2.{MessageAttributes.MESSAGE_CONTENT}": "sunny",
    }


@pytest.mark.parametrize(
    "api, tool_call_id, expected",
    [
        pytest.param(
            "openai-chat",
            "call_1",
            {
                SpanAttributes.LLM_SYSTEM: OpenInferenceLLMSystemValues.OPENAI.value,
                SpanAttributes.LLM_MODEL_NAME: "gpt-4o-mini",
                SpanAttributes.LLM_FINISH_REASON: "tool_calls",
                SpanAttributes.LLM_INVOCATION_PARAMETERS: OPENAI_PARAMETERS,
                SpanAttributes.INPUT_VALUE: {
                    "messages": [{"role": "user", "content": "Weather in Paris?"}],
                    **OPENAI_PARAMETERS,
                },
                PROMPT: 1200,
                COMPLETION: 300,
                CACHE_READ: 1000,
            },
            id="openai",
        ),
        pytest.param(
            "anthropic",
            "toolu_1",
            {
                SpanAttributes.LLM_SYSTEM: OpenInferenceLLMSystemValues.ANTHROPIC.value,
                SpanAttributes.LLM_MODEL_NAME: "claude-sonnet-4-5",
                SpanAttributes.LLM_FINISH_REASON: "tool_use",
                SpanAttributes.LLM_INVOCATION_PARAMETERS: ANTHROPIC_PARAMETERS,
                SpanAttributes.INPUT_VALUE: {
                    "messages": [{"role": "user", "content": "Weather in Paris?"}],
                    **ANTHROPIC_PARAMETERS,
                },
                PROMPT: 50,
                COMPLETION: 300,
            },
            id="anthropic",
        ),
    ],
)
def test_openlit_llm_span_with_tool_calls(
    in_memory_span_exporter: InMemorySpanExporter,
    api: str,
    tool_call_id: str,
    expected: Dict[str, Any],
) -> None:
    # When the reply has tool calls, openlit also writes gen_ai.tool.name on the model call's
    # span. That span is still the LLM span, not a tool execution, so it carries every
    # attribute of an LLM span.
    in_memory_span_exporter.clear()
    parameters: Dict[str, Any] = {"type": "object", "properties": {"city": {"type": "string"}}}
    if api == "anthropic":
        tool_use = {"type": "tool_use", "id": "toolu_1", "name": "get_weather"}
        body = {
            **_message(),
            "content": [{**tool_use, "input": {"city": "Paris"}}],
            "stop_reason": "tool_use",
        }
    else:
        function = {"name": "get_weather", "arguments": '{"city": "Paris"}'}
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": function}],
        }
        body = {
            **_chat_completion(),
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
        }
    http_client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    )
    if api == "anthropic":
        Anthropic(api_key="sk-test", http_client=http_client).messages.create(
            model="claude-sonnet-4-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[{"name": "get_weather", "input_schema": parameters}],
        )
    else:
        OpenAI(api_key="sk-test", http_client=http_client).chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[
                {"type": "function", "function": {"name": "get_weather", "parameters": parameters}}
            ],
        )
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(cast(Mapping[str, Any], spans[0].attributes))
    tool_call = f"{OUTPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
    expected = {
        **expected,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
        SpanAttributes.INPUT_MIME_TYPE: JSON,
        SpanAttributes.OUTPUT_MIME_TYPE: JSON,
        SpanAttributes.OUTPUT_VALUE: {
            "id": body["id"],
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": tool_call_id,
                            "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                        }
                    ],
                }
            ],
        },
        f"{INPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_ROLE}": "user",
        f"{INPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_CONTENT}": "Weather in Paris?",
        f"{OUTPUT_MESSAGE_0}.{MessageAttributes.MESSAGE_ROLE}": "assistant",
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_ID}": tool_call_id,
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}": "get_weather",
        f"{tool_call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}": '{"city": "Paris"}',
    }
    actual = {
        key: json.loads(value) if key in JSON_ATTRIBUTES else value
        for key, value in attributes.items()
        if key.startswith(OPENINFERENCE_KEY_PREFIXES)
    }
    assert actual == expected
    assert SpanAttributes.TOOL_NAME not in attributes


def _processed_attributes(openlit_attributes: Mapping[str, Any]) -> Dict[str, Any]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    with tracer_provider.get_tracer(__name__).start_as_current_span("chat") as span:
        span.set_attributes(openlit_attributes)
    return dict(cast(Mapping[str, Any], exporter.get_finished_spans()[0].attributes))


@pytest.mark.parametrize(
    "text",
    ["user: hello", "42", '["Paris", "Rome"]', '[{"role": "user", "parts": 5}, {"parts": ["hi"]}]'],
)
def test_plain_text_message_attributes(text: str) -> None:
    # openlit's Together module writes the prompt and the reply as plain text, which may also
    # parse as JSON; the span still gets its OpenInference attributes.
    attributes = _processed_attributes(
        {
            "gen_ai.provider.name": "together",
            "server.address": "api.together.xyz",
            "server.port": 443,
            "gen_ai.input.messages": text,
            "gen_ai.output.messages": text,
        }
    )
    assert (
        attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )


@pytest.mark.parametrize(
    "openlit_attributes, span_kind, system",
    [
        # openlit's LangChain module sets server.address only when it can resolve a host.
        pytest.param(
            {"gen_ai.provider.name": "openai", "gen_ai.operation.name": "chat"},
            OpenInferenceSpanKindValues.LLM.value,
            OpenInferenceLLMSystemValues.OPENAI.value,
            id="llm-provider-name-without-server-address",
        ),
        pytest.param(
            {"gen_ai.provider.name": "langchain", "gen_ai.operation.name": "invoke_workflow"},
            OpenInferenceSpanKindValues.CHAIN.value,
            None,
            id="framework-provider-name-without-server-address",
        ),
        pytest.param(
            {
                "gen_ai.system": "openai",
                "gen_ai.provider.name": "anthropic",
                "server.address": "api.openai.com",
                "server.port": 443,
            },
            OpenInferenceSpanKindValues.LLM.value,
            OpenInferenceLLMSystemValues.OPENAI.value,
            id="gen-ai-system-wins-over-provider-name",
        ),
        pytest.param(
            {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_weather"},
            OpenInferenceSpanKindValues.TOOL.value,
            None,
            id="tool-execution",
        ),
        pytest.param(
            {
                "gen_ai.provider.name": "ollama",
                "gen_ai.operation.name": "text_completion",
                "gen_ai.tool.name": "get_weather",
            },
            OpenInferenceSpanKindValues.LLM.value,
            None,
            id="text-completion-with-tool-name",
        ),
    ],
)
def test_span_kind_and_system_from_either_key(
    openlit_attributes: Dict[str, Any], span_kind: str, system: Optional[str]
) -> None:
    attributes = _processed_attributes(openlit_attributes)
    assert attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == span_kind
    assert attributes.get(SpanAttributes.LLM_SYSTEM) == system


@pytest.mark.parametrize("reasoning_tokens, expected", [(120, {REASONING: 120}), (0, {})])
@pytest.mark.parametrize("system_key", ["gen_ai.system", "gen_ai.provider.name"])
@pytest.mark.parametrize(
    "reasoning_key",
    [
        "gen_ai.usage.reasoning_tokens",
        "gen_ai.usage.completion_tokens_details.reasoning_tokens",
    ],
)
def test_reasoning_tokens_and_both_system_keys(
    system_key: str, reasoning_key: str, reasoning_tokens: int, expected: Dict[str, int]
) -> None:
    attributes = _processed_attributes(
        {
            system_key: "openai",
            "server.address": "api.openai.com",
            "server.port": 443,
            "gen_ai.usage.input_tokens": 1200,
            "gen_ai.usage.output_tokens": 300,
            reasoning_key: reasoning_tokens,
        }
    )
    assert (
        attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )
    assert attributes.get(SpanAttributes.LLM_SYSTEM) == OpenInferenceLLMSystemValues.OPENAI.value
    assert _token_counts(attributes) == {PROMPT: 1200, COMPLETION: 300, **expected}
