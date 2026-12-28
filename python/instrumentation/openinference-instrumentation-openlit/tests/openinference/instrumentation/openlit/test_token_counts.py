import json
import types
from importlib.metadata import version
from typing import Any, Dict, Iterator, Mapping, Optional, cast

import anthropic._base_client
import openai._base_client
import openlit  # type: ignore[import-untyped]
import pytest
from anthropic import Anthropic
from openai import OpenAI
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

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
# openlit 1.45 counts Anthropic's cache reads and writes into gen_ai.usage.input_tokens and
# stops recording the sampling parameters a request didn't set.
OPENLIT_1_45 = tuple(int(part) for part in version("openlit").split(".")[:2]) >= (1, 45)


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


def _openlit_span_attributes(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    # anthropic 2.x adds its own span under openlit's for the same call; the processor must
    # leave it alone so the call isn't recorded as two LLM spans.
    openlit_spans = []
    for span in exporter.get_finished_spans():
        attributes = dict(cast(Mapping[str, Any], span.attributes))
        scope = span.instrumentation_scope
        if scope is not None and scope.name == "com.anthropic.sdk.python":
            assert [key for key in attributes if key.startswith(OPENINFERENCE_KEY_PREFIXES)] == []
        else:
            openlit_spans.append(attributes)
    assert len(openlit_spans) == 1
    return openlit_spans[0]


def _mock_http_client(base_client: types.ModuleType, body: Dict[str, Any]) -> Any:
    # openai 3.x and anthropic 2.x send requests with httpx2, a fork of httpx, while older
    # releases use httpx, so the mock client has to come from whichever one the SDK uses.
    http = next(
        module
        for module in vars(base_client).values()
        if isinstance(module, types.ModuleType) and module.__name__ in ("httpx", "httpx2")
    )
    return http.Client(transport=http.MockTransport(lambda _: http.Response(200, json=body)))


def _call(api: str, body: Dict[str, Any]) -> None:
    if api == "anthropic":
        http_client = _mock_http_client(anthropic._base_client, body)
        Anthropic(api_key="sk-test", http_client=http_client).messages.create(
            model="claude-sonnet-4-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "hello"}],
        )
    elif api == "openai-responses":
        http_client = _mock_http_client(openai._base_client, body)
        OpenAI(api_key="sk-test", http_client=http_client).responses.create(
            model="o4-mini", input="hello"
        )
    else:
        http_client = _mock_http_client(openai._base_client, body)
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
            {
                PROMPT: 1200 if OPENLIT_1_45 else 50,
                COMPLETION: 300,
                CACHE_READ: 1000,
                CACHE_WRITE: 150,
            },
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
# The requests don't set the sampling parameters; openlit before 1.45 records their defaults.
OPENAI_PARAMETERS: Dict[str, Any] = {
    "model": "gpt-4o-mini",
    **({} if OPENLIT_1_45 else {"temperature": 1.0, "top_p": 1.0}),
}
ANTHROPIC_PARAMETERS: Dict[str, Any] = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 100,
    **({} if OPENLIT_1_45 else {"temperature": 1.0, "top_p": 1.0, "top_k": 1.0}),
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
                PROMPT: 1200 if OPENLIT_1_45 else 50,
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
    http_client = _mock_http_client(anthropic._base_client, _message())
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


def _processed_attributes(
    openlit_attributes: Mapping[str, Any], scope: str = __name__
) -> Dict[str, Any]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    with tracer_provider.get_tracer(scope).start_as_current_span("chat") as span:
        span.set_attributes(openlit_attributes)
    return dict(cast(Mapping[str, Any], exporter.get_finished_spans()[0].attributes))


def test_anthropic_sdk_span_is_left_alone() -> None:
    sdk_attributes = {
        "gen_ai.provider.name": "anthropic",
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "claude-sonnet-4-5",
        "gen_ai.usage.input_tokens": 50,
        "gen_ai.usage.output_tokens": 300,
    }
    assert _processed_attributes(sdk_attributes, scope="com.anthropic.sdk.python") == sdk_attributes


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
