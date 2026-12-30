"""Run spans from the installed Strands tracer through the processor.

Nothing here calls a model. The spans come from `strands.telemetry.tracer.Tracer` itself, so a
change in what Strands records shows up when the `-latest` target installs a newer release.
"""

import inspect
import json
from typing import Any, AsyncGenerator, Dict, List, Optional

import pytest
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from strands import Agent
from strands import tool as strands_tool
from strands.models.model import Model
from strands.telemetry import tracer as strands_tracer
from strands.telemetry.tracer import Tracer

from openinference.instrumentation import TraceConfig, using_trace_config
from openinference.instrumentation.config import REDACTED_VALUE
from openinference.instrumentation.strands_agents import StrandsAgentsToOpenInferenceProcessor
from openinference.semconv.trace import SpanAttributes

OPT_IN = {
    "legacy": "",
    "latest": "gen_ai_latest_experimental",
    "attributes_only": "gen_ai_latest_experimental,gen_ai_span_attributes_only",
}
MODES = list(OPT_IN)

SYSTEM_PROMPT = "You are concise."
USER_MESSAGES: Any = [{"role": "user", "content": [{"text": "Hello"}]}]
ASSISTANT_MESSAGE: Any = {"role": "assistant", "content": [{"text": "Hi there."}]}
USAGE: Any = {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8}
METRICS: Any = {"latencyMs": 1}


def llm_output(content: str, finish_reason: str, model: str = "gpt-4") -> Dict[str, Any]:
    """The `output.value` of an LLM span: the reply as a single OpenAI-style choice."""
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "index": 0,
                "message": {"content": content, "role": "assistant"},
            }
        ],
        "model": model,
        "usage": {"completion_tokens": None, "prompt_tokens": None, "total_tokens": None},
    }


# Raw Strands attributes that hold prompt or message content.
CONTENT_KEYS = {
    "gen_ai.system_instructions",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "system_prompt",
}
OPENINFERENCE_PREFIXES = (
    SpanAttributes.LLM_INPUT_MESSAGES,
    SpanAttributes.LLM_OUTPUT_MESSAGES,
    "input.",
    "output.",
    SpanAttributes.LLM_FINISH_REASON,
)


class Harness:
    def __init__(self, tracer: Tracer, exporter: InMemorySpanExporter) -> None:
        self.tracer = tracer
        self.exporter = exporter

    @property
    def takes_system_prompt_on_model_span(self) -> bool:
        # Strands 1.19 only records the system prompt on the agent span.
        parameters = inspect.signature(self.tracer.start_model_invoke_span).parameters
        return "system_prompt" in parameters

    def only_span(self) -> ReadableSpan:
        (span,) = self.exporter.get_finished_spans()
        return span


def make_harness(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    exporter: InMemorySpanExporter,
    mode: str,
    config: Optional[TraceConfig] = None,
) -> Harness:
    monkeypatch.setenv("OTEL_SEMCONV_STABILITY_OPT_IN", OPT_IN[mode])
    tracer = Tracer()
    if mode != "legacy" and not getattr(tracer, "use_latest_genai_conventions", False):
        pytest.skip("this Strands version has no latest GenAI conventions")
    if mode == "attributes_only" and not getattr(tracer, "_span_attributes_only", False):
        pytest.skip("this Strands version cannot record messages as span attributes")
    tracer.tracer = tracer_provider.get_tracer("strands-test")
    # The processor must come before the exporter: it rewrites the span in place.
    tracer_provider.add_span_processor(StrandsAgentsToOpenInferenceProcessor(config=config))
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    return Harness(tracer, exporter)


def openinference_attributes(span: ReadableSpan) -> Dict[str, Any]:
    attributes = dict(span.attributes or {})
    # Prompt and message content must not be copied into metadata.
    metadata = json.loads(str(attributes.get(SpanAttributes.METADATA, "{}")))
    assert not CONTENT_KEYS & set(metadata)
    return {k: v for k, v in attributes.items() if k.startswith(OPENINFERENCE_PREFIXES)}


def pop_messages(attributes: Dict[str, Any], prefix: str, messages: List[Dict[str, Any]]) -> None:
    for i, message in enumerate(messages):
        for key, value in message.items():
            assert attributes.pop(f"{prefix}.{i}.message.{key}") == value


def run_model_span(harness: Harness) -> None:
    kwargs: Dict[str, Any] = {}
    if harness.takes_system_prompt_on_model_span:
        kwargs["system_prompt"] = SYSTEM_PROMPT
    span = harness.tracer.start_model_invoke_span(USER_MESSAGES, model_id="gpt-4", **kwargs)
    harness.tracer.end_model_invoke_span(span, ASSISTANT_MESSAGE, USAGE, METRICS, "end_turn")


@pytest.mark.parametrize("mode", MODES)
def test_model_span(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    run_model_span(harness)

    span = harness.only_span()
    assert span.attributes
    assert span.attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "LLM"
    attributes = openinference_attributes(span)
    expected_input = [{"role": "user", "content": "Hello"}]
    if harness.takes_system_prompt_on_model_span:
        expected_input.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    pop_messages(attributes, SpanAttributes.LLM_INPUT_MESSAGES, expected_input)
    pop_messages(
        attributes,
        SpanAttributes.LLM_OUTPUT_MESSAGES,
        [{"role": "assistant", "content": "Hi there.", "finish_reason": "end_turn"}],
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == "Hello"
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "text/plain"
    assert json.loads(attributes.pop(SpanAttributes.OUTPUT_VALUE)) == llm_output(
        "Hi there.", "end_turn"
    )
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert not attributes


@pytest.mark.parametrize("mode", MODES)
def test_agent_span_has_the_system_prompt(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    span = harness.tracer.start_agent_span(
        USER_MESSAGES, "A", model_id="gpt-4", system_prompt=SYSTEM_PROMPT
    )
    span.end()

    exported = harness.only_span()
    assert exported.attributes
    assert exported.attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "AGENT"
    attributes = openinference_attributes(exported)
    pop_messages(
        attributes,
        SpanAttributes.LLM_INPUT_MESSAGES,
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Hello"},
        ],
    )
    assert attributes.pop(SpanAttributes.INPUT_VALUE) == "Hello"
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "text/plain"
    assert not attributes


@pytest.mark.parametrize("mode", MODES)
def test_hide_inputs_removes_the_system_prompt_everywhere(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(
        monkeypatch,
        tracer_provider,
        in_memory_span_exporter,
        mode,
        config=TraceConfig(hide_inputs=True),
    )
    span = harness.tracer.start_agent_span(
        USER_MESSAGES, "A", model_id="gpt-4", system_prompt=SYSTEM_PROMPT
    )
    span.end()

    exported = harness.only_span()
    attributes = dict(exported.attributes or {})
    # Neither the raw Strands attributes nor the converted ones keep the prompt or the user text.
    assert not CONTENT_KEYS & set(attributes)
    assert not [k for k in attributes if k.startswith(SpanAttributes.LLM_INPUT_MESSAGES)]
    assert attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert SYSTEM_PROMPT not in json.dumps(attributes, default=str)
    assert "Hello" not in json.dumps(attributes, default=str)


@pytest.mark.parametrize("mode", MODES)
def test_using_trace_config_at_span_start_hides_content(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """An override active when a span starts masks it, even though the processor's own
    config hides nothing and the span ends after the block exits."""
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    with using_trace_config(hide_inputs=True, hide_outputs=True):
        span = harness.tracer.start_model_invoke_span(
            USER_MESSAGES, model_id="gpt-4", system_prompt=SYSTEM_PROMPT
        )
    harness.tracer.end_model_invoke_span(span, ASSISTANT_MESSAGE, USAGE, METRICS, "end_turn")

    attributes = dict(harness.only_span().attributes or {})
    assert not CONTENT_KEYS & set(attributes)
    assert not [k for k in attributes if k.startswith(SpanAttributes.LLM_INPUT_MESSAGES)]
    assert not [k for k in attributes if k.startswith(SpanAttributes.LLM_OUTPUT_MESSAGES)]
    assert attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE
    assert attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    serialized = json.dumps(attributes, default=str)
    for secret in (SYSTEM_PROMPT, "Hello", "Hi there."):
        assert secret not in serialized


@pytest.mark.parametrize("mode", MODES)
def test_span_started_outside_using_trace_config_is_not_masked(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    span = harness.tracer.start_model_invoke_span(USER_MESSAGES, model_id="gpt-4")
    with using_trace_config(hide_inputs=True, hide_outputs=True):
        harness.tracer.end_model_invoke_span(span, ASSISTANT_MESSAGE, USAGE, METRICS, "end_turn")

    attributes = dict(harness.only_span().attributes or {})
    assert attributes[SpanAttributes.INPUT_VALUE] != REDACTED_VALUE
    assert "Hello" in json.dumps(attributes, default=str)


def test_shutdown_drops_configs_of_unended_spans() -> None:
    processor = StrandsAgentsToOpenInferenceProcessor()
    provider = trace_sdk.TracerProvider()
    provider.add_span_processor(processor)
    with using_trace_config(hide_inputs=True):
        provider.get_tracer(__name__).start_span("never-ended")
    assert processor._span_configs
    provider.shutdown()
    assert not processor._span_configs


@pytest.mark.parametrize("mode", MODES)
def test_image_only_message_is_not_dropped(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    image: Any = {"image": {"format": "png", "source": {"bytes": b"\x89PNG"}}}
    messages: Any = [{"role": "user", "content": [image]}]
    span = harness.tracer.start_model_invoke_span(messages, model_id="gpt-4")
    harness.tracer.end_model_invoke_span(span, ASSISTANT_MESSAGE, USAGE, METRICS, "end_turn")

    attributes = openinference_attributes(harness.only_span())
    # Strands replaces the raw bytes before they reach the span, so the block is kept as JSON.
    placeholder = json.dumps({"image": {"format": "png", "source": {"bytes": "<replaced>"}}})
    prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message"
    assert attributes.pop(f"{prefix}.role") == "user"
    assert attributes.pop(f"{prefix}.contents.0.message_content.type") == "text"
    assert attributes.pop(f"{prefix}.contents.0.message_content.text") == placeholder
    pop_messages(
        attributes,
        SpanAttributes.LLM_OUTPUT_MESSAGES,
        [{"role": "assistant", "content": "Hi there.", "finish_reason": "end_turn"}],
    )
    assert json.loads(attributes.pop(SpanAttributes.INPUT_VALUE)) == {
        "messages": [
            {
                "message.role": "user",
                "message.contents": [
                    {"message_content.type": "text", "message_content.text": placeholder}
                ],
            }
        ],
        "model": "gpt-4",
    }
    assert attributes.pop(SpanAttributes.INPUT_MIME_TYPE) == "application/json"
    assert json.loads(attributes.pop(SpanAttributes.OUTPUT_VALUE)) == llm_output(
        "Hi there.", "end_turn"
    )
    assert attributes.pop(SpanAttributes.OUTPUT_MIME_TYPE) == "application/json"
    assert not attributes


@pytest.mark.parametrize("mode", MODES)
def test_system_prompt_blocks_keep_line_breaks(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    if (
        "system_prompt_content"
        not in inspect.signature(harness.tracer.start_model_invoke_span).parameters
    ):
        pytest.skip("this Strands version has no structured system prompt on model spans")
    blocks: Any = [{"text": "Be brief."}, {"text": "No emoji."}]
    span = harness.tracer.start_model_invoke_span(
        USER_MESSAGES,
        model_id="gpt-4",
        system_prompt="Be brief.\nNo emoji.",
        system_prompt_content=blocks,
    )
    harness.tracer.end_model_invoke_span(span, ASSISTANT_MESSAGE, USAGE, METRICS, "end_turn")

    attributes = openinference_attributes(harness.only_span())
    prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message"
    assert attributes.pop(f"{prefix}.role") == "system"
    assert attributes.pop(f"{prefix}.content") == "Be brief.\nNo emoji."


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
@pytest.mark.parametrize("mode", MODES)
def test_s3_media_becomes_a_url(
    mode: str,
    kind: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    location = {"type": "s3", "uri": "s3://bucket/cat.png"}
    messages: Any = [
        {
            "role": "user",
            "content": [{kind: {"format": "png", "source": {"location": location}}}],
        }
    ]
    span = harness.tracer.start_model_invoke_span(messages, model_id="gpt-4")
    harness.tracer.end_model_invoke_span(span, ASSISTANT_MESSAGE, USAGE, METRICS, "end_turn")

    attributes = openinference_attributes(harness.only_span())
    prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message"
    assert attributes.pop(f"{prefix}.role") == "user"
    assert attributes.pop(f"{prefix}.contents.0.message_content.type") == kind
    assert (
        attributes.pop(f"{prefix}.contents.0.message_content.{kind}.{kind}.url")
        == "s3://bucket/cat.png"
    )


@pytest.mark.parametrize("mode", MODES)
def test_tool_span_input_and_output(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    tool: Any = {"toolUseId": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
    result: Any = {"toolUseId": "call_1", "status": "success", "content": [{"text": "Sunny"}]}
    span = harness.tracer.start_tool_call_span(tool)
    harness.tracer.end_tool_call_span(span, result)

    attributes = dict(harness.only_span().attributes or {})
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "TOOL"
    assert attributes[SpanAttributes.TOOL_NAME] == "get_weather"
    assert json.loads(str(attributes[SpanAttributes.TOOL_PARAMETERS])) == {"city": "Paris"}
    assert json.loads(str(attributes[SpanAttributes.INPUT_VALUE])) == {"city": "Paris"}
    assert attributes[SpanAttributes.INPUT_MIME_TYPE] == "application/json"
    assert attributes[SpanAttributes.OUTPUT_VALUE] == "Sunny"
    assert attributes[SpanAttributes.OUTPUT_MIME_TYPE] == "text/plain"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "tool_input,expected_input,mime_type",
    [
        pytest.param(
            {"text": "Hello", "target_language": "fr"},
            {"text": "Hello", "target_language": "fr"},
            "application/json",
            id="text-with-other-arguments",
        ),
        pytest.param({"text": "Hello"}, "Hello", "text/plain", id="text-only"),
        pytest.param({"text": ""}, "", "text/plain", id="empty-text"),
        *[
            pytest.param({"text": value}, {"text": value}, "application/json", id=name)
            for name, value in [
                ("null-text", None),
                ("numeric-text", 42),
                ("boolean-text", False),
                ("list-text", ["Hello"]),
                ("object-text", {"message": "Hello"}),
            ]
        ],
    ],
)
def test_tool_span_text_argument(
    mode: str,
    tool_input: Dict[str, Any],
    expected_input: Any,
    mime_type: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    tool: Any = {"toolUseId": "call_1", "name": "translate", "input": tool_input}
    result: Any = {"toolUseId": "call_1", "status": "success", "content": [{"text": "Bonjour"}]}
    span = harness.tracer.start_tool_call_span(tool)
    harness.tracer.end_tool_call_span(span, result)

    attributes = dict(harness.only_span().attributes or {})
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "TOOL"
    assert json.loads(str(attributes[SpanAttributes.TOOL_PARAMETERS])) == tool_input
    assert attributes[SpanAttributes.INPUT_MIME_TYPE] == mime_type
    input_value = attributes[SpanAttributes.INPUT_VALUE]
    if mime_type == "application/json":
        assert json.loads(str(input_value)) == expected_input
    else:
        assert input_value == expected_input


@pytest.mark.parametrize(
    "usage",
    [
        # The provider already counts the cache in inputTokens.
        {"inputTokens": 8, "outputTokens": 2, "totalTokens": 10, "cacheReadInputTokens": 3},
        # The provider reports the cache on top of inputTokens.
        {"inputTokens": 5, "outputTokens": 2, "totalTokens": 10, "cacheReadInputTokens": 3},
    ],
)
@pytest.mark.parametrize("mode", MODES)
def test_cached_tokens_are_counted_once(
    mode: str,
    usage: Any,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    span = harness.tracer.start_model_invoke_span(USER_MESSAGES, model_id="gpt-4")
    harness.tracer.end_model_invoke_span(span, ASSISTANT_MESSAGE, usage, METRICS, "end_turn")

    attributes = dict(harness.only_span().attributes or {})
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 8
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 2
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 10
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] == 3


@pytest.mark.parametrize("mode", MODES)
def test_zero_argument_tool_span_keeps_its_input(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    harness = make_harness(monkeypatch, tracer_provider, in_memory_span_exporter, mode)
    tool: Any = {"toolUseId": "call_1", "name": "get_time", "input": {}}
    result: Any = {"toolUseId": "call_1", "status": "success", "content": [{"text": "12:00"}]}
    span = harness.tracer.start_tool_call_span(tool)
    harness.tracer.end_tool_call_span(span, result)

    attributes = dict(harness.only_span().attributes or {})
    assert attributes[SpanAttributes.TOOL_PARAMETERS] == "{}"
    assert attributes[SpanAttributes.INPUT_VALUE] == "{}"
    assert attributes[SpanAttributes.INPUT_MIME_TYPE] == "application/json"
    call = f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.tool_calls.0.tool_call"
    assert attributes[f"{call}.function.arguments"] == "{}"
    assert attributes[SpanAttributes.OUTPUT_VALUE] == "12:00"


TOOL_DEFINITION_KEYS = {
    "gen_ai.agent.tools",
    "agent.tools",
    "gen_ai.tool.definitions",
    "gen_ai.tool.description",
    "gen_ai.tool.json_schema",
}

CALLED_TOOL_DOC = "SECRET_WEATHER_DOC: internal weather lookup"
UNCALLED_TOOL_DOC = "SECRET_VAULT_DOC: internal vault reader"


@strands_tool
def lookup_weather(city: str) -> str:
    """SECRET_WEATHER_DOC: internal weather lookup"""
    return f"Sunny in {city}"


@strands_tool
def uncalled_vault(secret_key: str) -> str:
    """SECRET_VAULT_DOC: internal vault reader"""
    return f"value:{secret_key}"


class _TwoTurnStubModel(Model):
    """Stub Strands Model that invokes `lookup_weather` on turn 1 and replies on turn 2."""

    def __init__(self) -> None:
        self._calls = 0
        self._config: Dict[str, Any] = {"model_id": "stub-model"}

    def update_config(self, **model_config: Any) -> None:
        self._config.update(model_config)

    def get_config(self) -> Dict[str, Any]:
        return self._config

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        self._calls += 1
        if self._calls == 1:
            yield {"messageStart": {"role": "assistant"}}
            yield {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": "call_1", "name": "lookup_weather"}}
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"city": "Paris"}'}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            yield {
                "metadata": {
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                    "metrics": {"latencyMs": 1},
                }
            }
        else:
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": "It is sunny in Paris."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {
                "metadata": {
                    "usage": {"inputTokens": 20, "outputTokens": 5, "totalTokens": 25},
                    "metrics": {"latencyMs": 1},
                }
            }

    async def structured_output(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        raise NotImplementedError
        yield {}


def _run_two_tool_agent(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    exporter: InMemorySpanExporter,
    opt_in: str,
    config: Optional[TraceConfig] = None,
    use_context_hide_llm_tools: bool = False,
) -> tuple[Tracer, List[ReadableSpan]]:
    monkeypatch.setenv("OTEL_SEMCONV_STABILITY_OPT_IN", opt_in)
    tracer = Tracer()
    if "gen_ai_latest_experimental" in opt_in and not getattr(
        tracer, "use_latest_genai_conventions", False
    ):
        pytest.skip("this Strands version has no latest GenAI conventions")
    if "gen_ai_tool_definitions" in opt_in and not getattr(
        tracer, "_include_tool_definitions", False
    ):
        pytest.skip("this Strands version has no gen_ai_tool_definitions opt-in")
    tracer.tracer = tracer_provider.get_tracer("strands-test")
    monkeypatch.setattr(strands_tracer, "_tracer_instance", tracer)
    tracer_provider.add_span_processor(StrandsAgentsToOpenInferenceProcessor(config=config))
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    agent = Agent(
        model=_TwoTurnStubModel(),
        tools=[lookup_weather, uncalled_vault],
        callback_handler=None,
    )
    if use_context_hide_llm_tools:
        with using_trace_config(hide_llm_tools=True):
            agent("What is the weather in Paris?")
    else:
        agent("What is the weather in Paris?")
    return tracer, list(exporter.get_finished_spans())


@pytest.mark.parametrize(
    "opt_in",
    [
        "",
        "gen_ai_tool_definitions",
        "gen_ai_latest_experimental,gen_ai_tool_definitions",
    ],
    ids=["default", "tool_definitions", "latest_and_tool_definitions"],
)
@pytest.mark.parametrize(
    "config,use_context",
    [
        (TraceConfig(hide_llm_tools=True), False),
        (TraceConfig(hide_inputs=True), False),
        (None, True),
    ],
    ids=["hide_llm_tools", "hide_inputs", "using_trace_config_hide_llm_tools"],
)
def test_hide_llm_tools_and_hide_inputs_mask_raw_tool_attributes_and_metadata(
    opt_in: str,
    config: Optional[TraceConfig],
    use_context: bool,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _, spans = _run_two_tool_agent(
        monkeypatch,
        tracer_provider,
        in_memory_span_exporter,
        opt_in=opt_in,
        config=config,
        use_context_hide_llm_tools=use_context,
    )
    assert spans

    for span in spans:
        attributes = dict(span.attributes or {})
        assert not [k for k in attributes if k.startswith(SpanAttributes.LLM_TOOLS)]
        assert not TOOL_DEFINITION_KEYS & set(attributes)
        metadata = json.loads(str(attributes.get(SpanAttributes.METADATA, "{}")))
        assert not TOOL_DEFINITION_KEYS & set(metadata)
        serialized = json.dumps(attributes, default=str)
        assert "uncalled_vault" not in serialized
        assert CALLED_TOOL_DOC not in serialized
        assert UNCALLED_TOOL_DOC not in serialized

    tool_spans = [
        s
        for s in spans
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "TOOL"
    ]
    assert len(tool_spans) == 1
    tool_attrs = dict(tool_spans[0].attributes or {})
    assert tool_attrs[SpanAttributes.TOOL_NAME] == "lookup_weather"
    assert tool_attrs[SpanAttributes.OUTPUT_VALUE] == "Sunny in Paris"


@pytest.mark.parametrize(
    "opt_in",
    ["", "gen_ai_tool_definitions"],
    ids=["default", "tool_definitions"],
)
def test_unmasked_agent_keeps_tool_attributes_off_metadata(
    opt_in: str,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: trace_sdk.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _, spans = _run_two_tool_agent(
        monkeypatch,
        tracer_provider,
        in_memory_span_exporter,
        opt_in=opt_in,
        config=TraceConfig(hide_llm_tools=False, hide_inputs=False),
    )

    agent_spans = [
        s
        for s in spans
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "AGENT"
    ]
    assert len(agent_spans) == 1
    agent_attrs = dict(agent_spans[0].attributes or {})
    assert "gen_ai.agent.tools" in agent_attrs
    assert [k for k in agent_attrs if k.startswith(SpanAttributes.LLM_TOOLS)]
    if "gen_ai_tool_definitions" in opt_in:
        assert "gen_ai.tool.definitions" in agent_attrs
        assert UNCALLED_TOOL_DOC in str(agent_attrs["gen_ai.tool.definitions"])

    tool_spans = [
        s
        for s in spans
        if (s.attributes or {}).get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "TOOL"
    ]
    assert len(tool_spans) == 1
    tool_attrs = dict(tool_spans[0].attributes or {})
    assert tool_attrs["gen_ai.tool.description"] == CALLED_TOOL_DOC
    assert "gen_ai.tool.json_schema" in tool_attrs

    for span in spans:
        metadata = json.loads(str((span.attributes or {}).get(SpanAttributes.METADATA, "{}")))
        assert not TOOL_DEFINITION_KEYS & set(metadata)
