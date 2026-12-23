import inspect
import json
from importlib import import_module
from importlib.metadata import version
from typing import Any, AsyncIterator, Dict, Generator, List, Mapping, Tuple, cast

import dspy
import pytest
from dspy.teleprompt import BootstrapFewShotWithRandomSearch
from opentelemetry import trace as trace_api
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._importlib_metadata import entry_points
from opentelemetry.util.types import AttributeValue
from pytest import MonkeyPatch

from openinference.instrumentation import OITracer, TraceConfig, suppress_tracing, using_attributes
from openinference.instrumentation.dspy import (
    LLM_MODEL_NAME,
    LLM_PROVIDER,
    DSPyInstrumentor,
)
from openinference.semconv.trace import (
    DocumentAttributes,
    EmbeddingAttributes,
    MessageAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

VERSION = cast(Tuple[int, int, int], tuple(map(int, version("dspy").split(".")[:3])))


def _litellm_kwargs(model_type: str = "chat") -> Dict[str, str]:
    # DSPy 3.5 defaults to model_type="auto", which routes OpenAI models to the
    # Responses API; the cassettes record the Chat Completions API.
    kwargs = {"model_type": model_type}
    # Older DSPy forwards unknown constructor kwargs to the provider.
    if "engine" in inspect.signature(dspy.LM).parameters:
        kwargs["engine"] = "litellm"
    return kwargs


# DSPy 3.5's ChainOfThought asks non-reasoning models for a `plan` field unless
# an explicit `reasoning` field type is given; the cassettes record `reasoning`.
COT_KWARGS: Dict[str, Any] = {"rationale_field_type": str}


def _expected_lm_input(prompt: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    # DSPy 3.5 removed the `messages` argument from `LM.__call__`.
    if VERSION < (3, 5, 0):
        return {"prompt": prompt, "messages": None, "kwargs": kwargs}
    return {"prompt": prompt, "kwargs": kwargs}


def _mock_chat_completion(
    monkeypatch: MonkeyPatch,
    *,
    message: Dict[str, Any],
    finish_reason: str,
    usage: Dict[str, Any],
) -> None:
    # lm15 is typed but DSPy is not; static imports make mypy lose DSPy's exports.
    transports = import_module("dspy._vendor.lm15.transports._types")
    body = {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage,
    }

    head: Dict[str, Any] = {
        "status": 200,
        "reason": "OK",
        "headers": [("content-type", "application/json")],
        "http_version": "HTTP/1.1",
    }

    def respond(_: Any, __: Any) -> Any:
        return transports.TransportResponse(
            **head, chunks=iter([json.dumps(body).encode()]), release=lambda consumed: None
        )

    async def arespond(_: Any, __: Any) -> Any:
        async def chunks() -> AsyncIterator[bytes]:
            yield json.dumps(body).encode()

        async def release(consumed: bool) -> None:
            pass

        return transports.AsyncTransportResponse(**head, chunks=chunks(), release=release)

    monkeypatch.setattr(
        import_module("dspy._vendor.lm15.transports._sync").StdlibTransport, "stream", respond
    )
    monkeypatch.setattr(
        import_module("dspy._vendor.lm15.transports._async").StdlibAsyncTransport,
        "_do_stream",
        arespond,
    )


def _span_attributes(span: trace_sdk.ReadableSpan) -> Dict[str, AttributeValue]:
    return dict(span.attributes or {})


@pytest.fixture()
def in_memory_span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture()
def tracer_provider(
    in_memory_span_exporter: InMemorySpanExporter,
) -> trace_api.TracerProvider:
    resource = Resource(attributes={})
    tracer_provider = trace_sdk.TracerProvider(resource=resource)
    span_processor = SimpleSpanProcessor(span_exporter=in_memory_span_exporter)
    tracer_provider.add_span_processor(span_processor=span_processor)
    return tracer_provider


@pytest.fixture(autouse=True)
def instrument(
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Generator[None, None, None]:
    DSPyInstrumentor().instrument(tracer_provider=tracer_provider)  # type: ignore[no-untyped-call,unused-ignore]
    yield
    DSPyInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    in_memory_span_exporter.clear()


class TestInstrumentor:
    def test_entrypoint_for_opentelemetry_instrument(self) -> None:
        (instrumentor_entrypoint,) = entry_points(
            group="opentelemetry_instrumentor",
            name="dspy",
        )
        instrumentor = instrumentor_entrypoint.load()()
        assert isinstance(instrumentor, DSPyInstrumentor)

    # Ensure we're using the common OITracer from common openinference-instrumentation pkg
    def test_oitracer(self) -> None:
        assert isinstance(DSPyInstrumentor()._tracer, OITracer)  # type: ignore[no-untyped-call,unused-ignore]


class TestLM:
    @pytest.mark.skipif(VERSION < (3, 4, 0), reason="Native lm15 requires DSPy 3.4")
    @pytest.mark.disable_socket
    @pytest.mark.parametrize("engine", ["auto", "lm15"])
    def test_native_chat_completion(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        monkeypatch: MonkeyPatch,
        engine: str,
    ) -> None:
        # lm15 is typed but DSPy is not; static imports make mypy lose DSPy's exports.
        StdlibTransport = import_module("dspy._vendor.lm15.transports._sync").StdlibTransport
        TransportResponse = import_module("dspy._vendor.lm15.transports._types").TransportResponse

        requests = []

        def respond(transport: Any, request: Any) -> Any:
            requests.append(request)
            return TransportResponse(
                status=200,
                reason="OK",
                headers=[("content-type", "application/json")],
                http_version="HTTP/1.1",
                chunks=iter(
                    [
                        json.dumps(
                            {
                                "id": "chatcmpl-local",
                                "object": "chat.completion",
                                "created": 0,
                                "model": "gpt-4",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": "France"},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": 10,
                                    "completion_tokens": 1,
                                    "total_tokens": 11,
                                },
                            }
                        ).encode()
                    ]
                ),
                release=lambda consumed: None,
            )

        monkeypatch.setattr(StdlibTransport, "stream", respond)
        lm = dspy.LM(
            "openai/gpt-4", model_type="chat", engine=engine, cache=False, api_key="sk-fake-key"
        )
        prompt = "Who won the World Cup in 2018?"
        assert lm(prompt) == ["France"]
        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert request.url == "https://api.openai.com/v1/chat/completions"
        body = json.loads(request.body)
        assert body["model"] == "gpt-4"
        assert body["messages"] == [{"role": "user", "content": prompt}]
        (span,) = in_memory_span_exporter.get_finished_spans()
        assert span.name == "LM.__call__"
        assert span.status.is_ok
        attributes = _span_attributes(span)
        assert attributes[OPENINFERENCE_SPAN_KIND] == LLM
        assert attributes[LLM_PROVIDER] == "openai"
        assert attributes[LLM_MODEL_NAME] == "gpt-4"
        assert attributes[f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}"] == prompt
        assert attributes[f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"] == "France"
        assert json.loads(str(attributes[OUTPUT_VALUE])) == ["France"]

    @pytest.mark.skipif(
        VERSION < (3, 5, 0), reason="lm15 Request/Response LM API requires DSPy 3.5"
    )
    # The event loop needs a local socketpair, so block outbound connections instead of sockets.
    @pytest.mark.allow_hosts([])
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_lm15_request_and_response_are_recorded(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        monkeypatch: MonkeyPatch,
        is_async: bool,
    ) -> None:
        lm15 = import_module("dspy.lm15")
        _mock_chat_completion(
            monkeypatch,
            message={
                "role": "assistant",
                "content": "Checking again.",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"city": "Lyon"}'},
                    }
                ],
            },
            finish_reason="tool_calls",
            usage={
                "prompt_tokens": 20,
                "completion_tokens": 7,
                "total_tokens": 27,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
        )
        lm = dspy.LM(
            "openai/gpt-4o", model_type="chat", cache=False, api_key="sk-fake-key", top_p=0.5
        )
        request = lm15.Request(
            model="openai/gpt-4o",
            system="Be terse.",
            messages=(
                lm15.Message(role="user", parts=(lm15.TextPart(text="Weather in Paris?"),)),
                lm15.Message(
                    role="assistant",
                    parts=(lm15.ToolCallPart(id="call_1", name="lookup", input={"city": "Paris"}),),
                ),
                lm15.Message(
                    role="tool",
                    parts=(
                        lm15.ToolResultPart(
                            id="call_1", name="lookup", content=(lm15.TextPart(text="Sunny"),)
                        ),
                    ),
                ),
            ),
            tools=(
                lm15.FunctionTool(
                    name="lookup",
                    description="Look up the weather",
                    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
                ),
            ),
            config=lm15.Config(max_tokens=50, temperature=0.2),
        )
        # Per-call client settings can carry secrets and must not reach invocation parameters.
        client_settings = {"api_base": "https://gateway.invalid/v1", "api_key": "sk-call-key"}

        if is_async:
            await lm.acall(request, **client_settings)
        else:
            lm(request, **client_settings)

        (span,) = in_memory_span_exporter.get_finished_spans()
        assert span.name == ("LM.acall" if is_async else "LM.__call__")
        attributes = _span_attributes(span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4o"
        assert attributes.pop(LLM_PROVIDER) == "openai"
        # Only the Request's config is sent; LM defaults (top_p=0.5) are not merged.
        assert json.loads(str(attributes.pop(LLM_INVOCATION_PARAMETERS))) == {
            "max_tokens": 50,
            "temperature": 0.2,
        }
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "Be terse."
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}") == "Weather in Paris?"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_ROLE}") == "assistant"
        prior_call = f"{LLM_INPUT_MESSAGES}.2.{MESSAGE_TOOL_CALLS}.0"
        assert attributes.pop(f"{prior_call}.{TOOL_CALL_ID}") == "call_1"
        assert attributes.pop(f"{prior_call}.{TOOL_CALL_FUNCTION_NAME}") == "lookup"
        assert json.loads(
            str(attributes.pop(f"{prior_call}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"))
        ) == {"city": "Paris"}
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_ROLE}") == "tool"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_NAME}") == "lookup"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_TOOL_CALL_ID}") == "call_1"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.3.{MESSAGE_CONTENT}") == "Sunny"
        assert json.loads(str(attributes.pop(f"{LLM_TOOLS}.0.{TOOL_JSON_SCHEMA}"))) == {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up the weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "Checking again."
        new_call = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_TOOL_CALLS}.0"
        assert attributes.pop(f"{new_call}.{TOOL_CALL_ID}") == "call_2"
        assert attributes.pop(f"{new_call}.{TOOL_CALL_FUNCTION_NAME}") == "lookup"
        assert json.loads(
            str(attributes.pop(f"{new_call}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"))
        ) == {"city": "Lyon"}
        assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 20
        assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 7
        assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 27
        assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 4
        assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 3
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        input_value = json.loads(str(attributes.pop(INPUT_VALUE)))
        assert input_value["prompt"]["system"] == "Be terse."
        assert [tool["name"] for tool in input_value["prompt"]["tools"]] == ["lookup"]
        assert "sk-call-key" not in json.dumps(input_value)
        assert input_value["prompt"]["config"] == {"max_tokens": 50, "temperature": 0.2}
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        output_value = json.loads(str(attributes.pop(OUTPUT_VALUE)))
        assert output_value["finish_reason"] == "tool_call"
        assert output_value["usage"]["input_tokens"] == 20
        assert not attributes

    @pytest.mark.skipif(
        VERSION < (3, 5, 0), reason="lm15 Request/Response LM API requires DSPy 3.5"
    )
    @pytest.mark.disable_socket
    def test_string_prompt_invocation_parameters_exclude_client_settings(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        monkeypatch: MonkeyPatch,
    ) -> None:
        _mock_chat_completion(
            monkeypatch,
            message={"role": "assistant", "content": "Paris"},
            finish_reason="stop",
            usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        )
        lm = dspy.LM(
            "openai/gpt-4o", model_type="chat", cache=False, api_key="sk-fake-key", temperature=0.9
        )

        lm(
            "Capital of France?",
            max_tokens=10,
            api_base="https://gateway.invalid/v1",
            api_key="sk-call-key",
            timeout=30,
        )

        (span,) = in_memory_span_exporter.get_finished_spans()
        invocation_parameters = json.loads(str(_span_attributes(span)[LLM_INVOCATION_PARAMETERS]))
        assert invocation_parameters.pop("temperature") == 0.9
        assert invocation_parameters.pop("max_tokens") == 10
        assert not invocation_parameters

    @pytest.mark.skipif(
        VERSION < (3, 5, 0), reason="lm15 Request/Response LM API requires DSPy 3.5"
    )
    @pytest.mark.disable_socket
    def test_predict_records_lm_messages_and_token_counts(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        monkeypatch: MonkeyPatch,
    ) -> None:
        _mock_chat_completion(
            monkeypatch,
            message={
                "role": "assistant",
                "content": "[[ ## answer ## ]]\nFrance\n\n[[ ## completed ## ]]",
            },
            finish_reason="stop",
            usage={"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
        )
        lm = dspy.LM("openai/gpt-4o", model_type="chat", cache=False, api_key="sk-fake-key")
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            prediction = dspy.Predict("question -> answer")(question="Who won the 2018 World Cup?")

        assert prediction.answer == "France"
        (span,) = [
            span
            for span in in_memory_span_exporter.get_finished_spans()
            if span.name == "LM.__call__"
        ]
        attributes = _span_attributes(span)
        assert attributes[f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}"] == "system"
        assert attributes[f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}"] == "user"
        assert "Who won the 2018 World Cup?" in str(
            attributes[f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}"]
        )
        assert "France" in str(attributes[f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"])
        assert attributes[LLM_TOKEN_COUNT_PROMPT] == 50
        assert attributes[LLM_TOKEN_COUNT_COMPLETION] == 12
        assert attributes[LLM_TOKEN_COUNT_TOTAL] == 62

    @pytest.mark.vcr
    def test_openai_chat_completions_api_invoked_via_prompt_positional_argument(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        openai_api_key: str,
    ) -> None:
        lm = dspy.LM(
            "openai/gpt-4",
            **_litellm_kwargs(),
            cache=False,
            temperature=0.1,  # non-default
            top_p=0.1,
            api_key=openai_api_key,  # explicitly set api key as an argument to ensure it is masked
        )
        prompt = "Who won the World Cup in 2018?"
        responses = lm(
            prompt,
            temperature=0.2,  # overrides temperature setting in init
        )  # invoked via positional prompt argument
        assert len(responses) == 1
        response = responses[0]
        assert "france" in response.lower()
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "LM.__call__"
        assert span.status.is_ok
        attributes = _span_attributes(span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert input_data == _expected_lm_input(prompt, {"temperature": 0.2})
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert isinstance(output_data := json.loads(output_value), list)
        assert len(output_data) == 1
        assert output_data[0] == response
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        invocation_params = json.loads(inv_params)
        assert "temperature" in invocation_params
        assert "max_tokens" in invocation_params
        assert "top_p" in invocation_params
        assert len(invocation_params.keys()) == 3

        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == prompt
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == response
        assert attributes.pop(LLM_PROVIDER) == "openai"
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4"
        assert not attributes

    @pytest.mark.skipif(VERSION >= (3, 5, 0), reason="DSPy 3.5 removed the messages argument")
    @pytest.mark.vcr
    def test_openai_chat_completions_api_invoked_via_messages_kwarg(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        openai_api_key: str,
    ) -> None:
        lm = dspy.LM("openai/gpt-4", **_litellm_kwargs(), cache=False)
        prompt = "Who won the World Cup in 2018?"
        messages = [{"role": "user", "content": prompt}]
        responses = lm(messages=messages)  # invoked via messages kwarg
        assert len(responses) == 1
        response = responses[0]
        assert "france" in response.lower()
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "LM.__call__"
        assert span.status.is_ok
        attributes = _span_attributes(span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert input_data == {
            "prompt": None,
            "messages": messages,
            "kwargs": {},
        }
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert isinstance(output_data := json.loads(output_value), list)
        assert len(output_data) == 1
        assert output_data[0] == response
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        invocation_params = json.loads(inv_params)
        assert "temperature" in invocation_params
        assert "max_tokens" in invocation_params
        assert len(invocation_params.keys()) == 2
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == prompt
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == response
        assert attributes.pop(LLM_PROVIDER) == "openai"
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4"
        assert not attributes

    @pytest.mark.vcr
    def test_openai_completions_api_invoked_via_prompt_positional_argument(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        openai_api_key: str,
    ) -> None:
        lm = dspy.LM(
            "text-completion-openai/gpt-3.5-turbo-instruct",
            **_litellm_kwargs(model_type="text"),
            cache=False,
        )
        prompt = "Who won the World Cup in 2018?"
        responses = lm(prompt)  # invoked via messages kwarg
        assert len(responses) == 1
        response = responses[0]
        assert "france" in response.lower()
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "LM.__call__"
        assert span.status.is_ok
        attributes = _span_attributes(span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert input_data == _expected_lm_input(prompt, {})
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert isinstance(output_data := json.loads(output_value), list)
        assert len(output_data) == 1
        assert output_data[0] == response
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        invocation_params = json.loads(inv_params)
        assert "temperature" in invocation_params
        assert "max_tokens" in invocation_params
        assert len(invocation_params.keys()) == 2
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == prompt
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == response
        assert attributes.pop(LLM_PROVIDER) == "openai"
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-3.5-turbo-instruct"
        assert not attributes

    @pytest.mark.vcr
    def test_exception_event_recorded_on_lm_error(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        openai_api_key: str,
        monkeypatch: MonkeyPatch,
    ) -> None:
        # Force an invalid key so the LM call reliably errors even when a real key is set.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-key")
        # DSPy retries three times by default; the cassette has one 401 interaction.
        lm = dspy.LM("openai/gpt-4", **_litellm_kwargs(), cache=False, num_retries=0)
        prompt = "Who won the World Cup in 2018?"
        with pytest.raises(Exception):
            lm(prompt)
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "LM.__call__"
        assert not span.status.is_ok
        assert len(span.events) == 1
        event = span.events[0]
        assert event.name == "exception"
        assert event.attributes is not None
        event_attributes = cast(Mapping[str, AttributeValue], event.attributes)
        assert isinstance(exception_type := event_attributes["exception.type"], str)
        # dspy < 3.3.0 propagates the raw litellm exception; dspy >= 3.3.0 wraps
        # it in an LMError subclass from dspy.utils.exceptions.
        assert exception_type.startswith(("litellm.exceptions", "dspy.utils.exceptions"))
        assert isinstance(exception_message := event_attributes["exception.message"], str)
        assert (
            "Connection error" in exception_message
            or "Incorrect API key provided" in exception_message
        )
        assert isinstance(exception_stacktrace := event_attributes["exception.stacktrace"], str)
        assert (
            "Connection error" in exception_stacktrace
            or "Incorrect API key provided" in exception_stacktrace
        )
        attributes = _span_attributes(span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert input_data == _expected_lm_input(prompt, {})
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == prompt
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        invocation_params = json.loads(inv_params)
        assert "temperature" in invocation_params
        assert "max_tokens" in invocation_params
        assert len(invocation_params.keys()) == 2
        assert attributes.pop(LLM_PROVIDER) == "openai"
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4"
        assert not attributes

    @pytest.mark.vcr
    def test_subclass(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        openai_api_key: str,
    ) -> None:
        class MyLM(dspy.LM):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__("openai/gpt-4", cache=False, **_litellm_kwargs())

            def __call__(
                self,
                question: str,
            ) -> List[str]:  # signature is different from superclass
                return cast(List[str], super().__call__(question))

        lm = MyLM()
        prompt = "Who won the World Cup in 2018?"
        responses = lm(prompt)
        assert len(responses) == 1
        response = responses[0]
        assert "france" in response.lower()
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "MyLM.__call__"
        assert span.status.is_ok
        attributes = _span_attributes(span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
        input_data = json.loads(input_value)
        assert input_data == _expected_lm_input(prompt, {})
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
        assert isinstance(output_data := json.loads(output_value), list)
        assert len(output_data) == 1
        assert output_data[0] == response
        assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
        invocation_params = json.loads(inv_params)
        assert "temperature" in invocation_params
        assert "max_tokens" in invocation_params
        assert len(invocation_params.keys()) == 2
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
        assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == prompt
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
        assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == response
        assert attributes.pop(LLM_PROVIDER) == "openai"
        assert attributes.pop(LLM_MODEL_NAME) == "gpt-4"
        assert not attributes


@pytest.mark.vcr
@pytest.mark.parametrize("is_async", [False, True])
async def test_rag_module(
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
    openai_api_key: str,
) -> None:
    K = 3

    class BasicQA(dspy.Signature):  # type: ignore
        """Answer questions with short factoid answers."""

        question = dspy.InputField()
        answer = dspy.OutputField(desc="often between 1 and 5 words")

    class RAG(dspy.Module):  # type: ignore
        """
        Performs RAG on a corpus of data.
        """

        def __init__(self) -> None:
            super().__init__()
            self.retrieve = dspy.Retrieve(k=K)
            self.generate_answer = dspy.ChainOfThought(BasicQA, **COT_KWARGS)

        def forward(self, question: str) -> dspy.Prediction:
            context = self.retrieve(question).passages
            prediction = self.generate_answer(context=context, question=question)
            return dspy.Prediction(context=context, answer=prediction.answer)

        async def aforward(self, question: str) -> dspy.Prediction:
            context = self.retrieve(question).passages
            prediction = await self.generate_answer.acall(context=context, question=question)

            return dspy.Prediction(context=context, answer=prediction.answer)

    with dspy.context(
        lm=dspy.LM("openai/gpt-4", **_litellm_kwargs(), cache=False),
        adapter=dspy.ChatAdapter(),
        rm=dspy.ColBERTv2(url="http://20.102.90.50:2017/wiki17_abstracts"),
    ):
        rag = RAG()
        question = "What's the capital of the United States?"

        if is_async:
            prediction = await rag.acall(question=question)
        else:
            prediction = rag(question=question)

        assert prediction.answer == "Washington, D.C."

    spans = list(in_memory_span_exporter.get_finished_spans())
    spans.sort(key=lambda span: span.start_time or 0)

    assert len(spans) == 8

    it = iter(spans)

    span = next(it)
    expected_span_name = "RAG.aforward" if is_async else "RAG.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value) == {
        "question": question,
    }
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert "Washington, D.C." in output_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert not attributes

    span = next(it)
    assert span.name == "Retrieve.forward"
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.RETRIEVER.value
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    assert json.loads(input_value) == {"query": "What's the capital of the United States?"}
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    for i in range(K):
        assert isinstance(attributes.pop(f"{RETRIEVAL_DOCUMENTS}.{i}.{DOCUMENT_CONTENT}"), str)
    assert not attributes

    span = next(it)
    attributes = _span_attributes(span)
    assert span.name == "ColBERTv2.__call__"
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == OpenInferenceSpanKindValues.RETRIEVER.value
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    assert json.loads(input_value) == {
        "k": K,
        "query": "What's the capital of the United States?",
    }
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    for i in range(K):
        assert isinstance(attributes.pop(f"{RETRIEVAL_DOCUMENTS}.{i}.{DOCUMENT_CONTENT}"), str)
        assert isinstance(attributes.pop(f"{RETRIEVAL_DOCUMENTS}.{i}.{DOCUMENT_ID}"), int)
        assert isinstance(attributes.pop(f"{RETRIEVAL_DOCUMENTS}.{i}.{DOCUMENT_SCORE}"), float)
    assert not attributes

    span = next(it)
    expected_span_name = "ChainOfThought.aforward" if is_async else "ChainOfThought.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value)["question"] == question
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert "Washington, D.C." in output_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert not attributes

    span = next(it)
    expected_span_name = "Predict.aforward" if is_async else "Predict.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    input_value_data = json.loads(input_value)
    assert set(input_value_data.keys()) == {"context", "question"}
    assert question == input_value_data["question"]
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    expected_output_value = (
        '{"reasoning": "The capital of a country is a well-established fact.'
        " The capital of the United States is a widely known piece of "
        'information.", "answer": "Washington, D.C."}'
    )

    assert output_value == expected_output_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert not attributes

    span = next(it)
    expected_span_name = "Predict(StringSignature).forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes

    span = next(it)
    expected_span_name = "ChatAdapter.acall" if is_async else "ChatAdapter.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(INPUT_VALUE), str)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(attributes.pop(OUTPUT_VALUE), str)
    assert not attributes

    span = next(it)
    expected_span_name = "LM.acall" if is_async else "LM.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
    assert attributes.pop(INPUT_MIME_TYPE) == JSON
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    input_data = json.loads(input_value)
    assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
    assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
    output_data = json.loads(output_value)
    if VERSION < (3, 5, 0):
        assert set(input_data.keys()) == {"prompt", "messages", "kwargs"}
        assert isinstance(output_data, list)
        assert len(output_data) == 1
        assert isinstance(output_data[0], str)
    else:
        # DSPy 3.5 adapters call the LM with a dspy.lm15.Request and get a Response.
        assert set(input_data.keys()) == {"prompt", "kwargs"}
        assert input_data["prompt"]["model"] == "openai/gpt-4"
        assert output_data["message"]["role"] == "assistant"
    assert isinstance(inv_params := attributes.pop(LLM_INVOCATION_PARAMETERS), str)
    invocation_params = json.loads(inv_params)
    if VERSION < (3, 5, 0):
        assert "temperature" in invocation_params
        assert "max_tokens" in invocation_params
        assert len(invocation_params.keys()) == 2
    else:
        # DSPy sends only the Request's config, so that is all that is recorded.
        assert invocation_params == input_data["prompt"].get("config", {})
        usage = output_data["usage"]
        assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == usage["input_tokens"]
        assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == usage["output_tokens"]
        assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == usage["total_tokens"]
        assert attributes.pop(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ) == 0
        assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING) == 0
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "system"
    assert isinstance(attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}"), str)
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_ROLE}") == "user"
    assert isinstance(
        message_content_1 := attributes.pop(f"{LLM_INPUT_MESSAGES}.1.{MESSAGE_CONTENT}"),
        str,
    )
    assert question in message_content_1
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "assistant"
    assert isinstance(
        message_content_0 := attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}"),
        str,
    )
    assert "Washington, D.C." in message_content_0
    assert attributes.pop(LLM_PROVIDER) == "openai"
    assert attributes.pop(LLM_MODEL_NAME) == "gpt-4"
    assert not attributes


@pytest.mark.skipif(
    VERSION >= (3, 5, 0),
    reason="DSPy 3.5 ReAct emits `tool_calls`; cassettes were recorded with `next_tool_name`",
)
@pytest.mark.vcr
@pytest.mark.parametrize("is_async", [False, True])
async def test_react(
    in_memory_span_exporter: InMemorySpanExporter,
    is_async: bool,
    openai_api_key: str,
) -> None:
    with dspy.context(lm=dspy.LM("openai/gpt-4o-mini", **_litellm_kwargs())):

        def add(x: int, y: int) -> int:
            return x + y

        react = dspy.ReAct("question -> answer", tools=[add])
        question = "What is 2 + 2?"

        if is_async:
            response = await react.acall(question=question)
        else:
            response = react(question=question)

        assert response.answer == "4"

    spans = list(in_memory_span_exporter.get_finished_spans())
    spans.sort(key=lambda span: span.start_time or 0)

    assert len(spans) == 16

    it = iter(spans)

    span = next(it)
    expected_span_name = "ReAct.aforward" if is_async else "ReAct.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value)["input_args"] == {
        "question": question,
    }
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert "4" in output_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert not attributes

    span = next(it)
    expected_span_name = "Predict.aforward" if is_async else "Predict.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value) == {"question": question, "trajectory": ""}
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    expected_output = (
        '{"next_thought": "I need to perform the addition of 2 and 2 to answer '
        'the question.", "next_tool_name": "add", "next_tool_args": {"x": 2, "y": 2}}'
    )
    assert output_value == expected_output
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert not attributes

    span = next(it)
    expected_span_name = "Predict(StringSignature).forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value) == {"question": question, "trajectory": ""}
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, dict)
    assert output_value == {
        "next_thought": "I need to perform the addition of 2 and 2 to answer the question.",
        "next_tool_name": "add",
        "next_tool_args": {
            "x": 2,
            "y": 2,
        },
    }
    assert not attributes

    span = next(it)
    expected_span_name = "ChatAdapter.acall" if is_async else "ChatAdapter.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        "Given the fields `question`, produce the fields `answer`."
        in json.loads(input_value)["signature"]
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, list)
    assert len(output_value) == 1
    # Handle both old format (next_tool_name/next_tool_args) and new format
    if "next_tool_name" in output_value[0]:
        # In newer DSPy versions, this might be "add" instead of "finish"
        assert (
            output_value[0].get("next_tool_name") in ["finish", "add"]
            and "next_tool_args" in output_value[0]
        )
    else:
        assert "answer" in output_value[0] or "reasoning" in output_value[0]
    assert not attributes

    span = next(it)
    expected_span_name = "LM.acall" if is_async else "LM.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert "Given the fields `question`, produce the fields `answer`." in input_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, list)
    assert len(output_value) == 1
    assert "I need to perform the addition of 2 and 2" in output_value[-1]

    span = next(it)
    expected_span_name = "add.acall" if is_async else "add.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == TOOL
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    input_value = json.loads(input_value)
    assert isinstance(input_value, dict)
    assert input_value == {"kwargs": {"x": 2, "y": 2}}
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert output_value == "4"
    assert not attributes

    span = next(it)
    expected_span_name = "Predict.aforward" if is_async else "Predict.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    input_value = json.loads(input_value)
    assert isinstance(input_value, dict)
    assert input_value.pop("question") == "What is 2 + 2?"
    assert input_value.pop("trajectory", "").endswith("[[ ## observation_0 ## ]]\n4")
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    expected_output = (
        '{"next_thought": "I have completed the addition and found that 2 + 2 equals 4. '
        "I can now finish the task as I have all the information needed to answer "
        'the question.", "next_tool_name": "finish", "next_tool_args": {}}'
    )
    assert output_value == expected_output
    assert not attributes

    span = next(it)
    expected_span_name = "Predict(StringSignature).forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    input_value = json.loads(input_value)
    assert isinstance(input_value, dict)
    assert input_value.pop("question") == "What is 2 + 2?"
    assert input_value.pop("trajectory", "").endswith("[[ ## observation_0 ## ]]\n4")
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, dict)
    assert output_value.pop("next_tool_name") == "finish"
    assert output_value.pop("next_tool_args") == {}
    assert not attributes

    span = next(it)
    expected_span_name = "ChatAdapter.acall" if is_async else "ChatAdapter.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        "Given the fields `question`, produce the fields `answer`."
        in json.loads(input_value)["signature"]
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, list)
    assert len(output_value) == 1
    # Handle both old format (next_tool_name/next_tool_args) and new format (answer/reasoning)
    if "next_tool_name" in output_value[0]:
        assert (
            output_value[0].get("next_tool_name") == "finish"
            and "next_tool_args" in output_value[0]
        )
    else:
        assert "answer" in output_value[0] and output_value[0]["answer"] == "4"
    assert not attributes

    span = next(it)
    expected_span_name = "LM.acall" if is_async else "LM.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert "Given the fields `question`, produce the fields `answer`." in input_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, list)
    assert len(output_value) == 1
    assert (
        "next_thought" in output_value[-1]
        and "next_tool_name" in output_value[-1]
        and "finish" in output_value[-1]
        and "completed" in output_value[-1]
    )

    span = next(it)
    expected_span_name = "finish.acall" if is_async else "finish.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == TOOL
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    input_value = json.loads(input_value)
    assert isinstance(input_value, dict)
    assert input_value == {"kwargs": {}}
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert output_value == '"Completed."'
    assert not attributes

    span = next(it)
    expected_span_name = "ChainOfThought.aforward" if is_async else "ChainOfThought.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value)["question"] == question
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert '"answer": "4"' in output_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert not attributes

    span = next(it)
    expected_span_name = "Predict.aforward" if is_async else "Predict.forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert json.loads(input_value)["question"] == question
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    assert '"answer": "4"' in output_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert not attributes

    span = next(it)
    expected_span_name = "Predict(StringSignature).forward"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    input_value = json.loads(input_value)
    assert isinstance(input_value, dict)
    assert input_value.pop("question") == "What is 2 + 2?"
    assert input_value.pop("trajectory").endswith("[[ ## observation_1 ## ]]\nCompleted.")
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, dict)
    assert output_value.pop("answer") == "4"
    assert not attributes

    span = next(it)
    expected_span_name = "ChatAdapter.acall" if is_async else "ChatAdapter.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert (
        "Given the fields `question`, produce the fields `answer`."
        in json.loads(input_value)["signature"]
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, list)
    assert len(output_value) == 1
    # Handle both old format (next_tool_name/next_tool_args) and new format (answer/reasoning)
    if "next_tool_name" in output_value[0]:
        assert (
            output_value[0].get("next_tool_name") == "finish"
            and "next_tool_args" in output_value[0]
        )
    else:
        assert "answer" in output_value[0] and output_value[0]["answer"] == "4"
    assert not attributes

    span = next(it)
    expected_span_name = "LM.acall" if is_async else "LM.__call__"
    assert span.name == expected_span_name
    attributes = _span_attributes(span)
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == LLM
    input_value = attributes.pop(INPUT_VALUE)
    assert isinstance(input_value, str)
    assert "Given the fields `question`, produce the fields `answer`." in input_value
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(INPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    assert (
        OpenInferenceMimeTypeValues(attributes.pop(OUTPUT_MIME_TYPE))
        == OpenInferenceMimeTypeValues.JSON
    )
    output_value = attributes.pop(OUTPUT_VALUE)
    assert isinstance(output_value, str)
    output_value = json.loads(output_value)
    assert isinstance(output_value, list)
    assert len(output_value) == 1
    assert "[[ ## answer ## ]]\n4\n\n[[ ## completed ## ]]" in output_value[-1]


@pytest.mark.vcr
@pytest.mark.skipif(VERSION >= (2, 6, 22), reason="requires dspy < 2.6.22")
def test_compilation(
    in_memory_span_exporter: InMemorySpanExporter,
    openai_api_key: str,
) -> None:
    from dspy.primitives.assertions import (
        assert_transform_module,
        backtrack_handler,
    )

    class AssertModule(dspy.Module):  # type: ignore
        def __init__(self) -> None:
            super().__init__()
            self.query = dspy.Predict("question -> answer")

        def forward(self, question: str) -> dspy.Prediction:
            response = self.query(question=question)
            dspy.Assert(
                response.answer != "I don't know",
                "I don't know is not a valid answer",
            )
            return response

    student = AssertModule()
    teacher = assert_transform_module(AssertModule(), backtrack_handler)

    def exact_match(example: dspy.Example, pred: dspy.Example, trace: Any = None) -> bool:
        return bool(example.answer.lower() == pred.answer.lower())

    with dspy.context(lm=dspy.LM("openai/gpt-4", **_litellm_kwargs(), cache=False)):
        teleprompter = BootstrapFewShotWithRandomSearch(
            metric=exact_match,
            max_bootstrapped_demos=1,
            max_labeled_demos=1,
            num_candidate_programs=1,
            num_threads=1,
        )
        teleprompter.compile(
            student=student,
            teacher=teacher,
            trainset=[
                dspy.Example(question="What is 2 + 2?", answer="4").with_inputs("question"),
                dspy.Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
            ],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    assert spans, "no spans were recorded"
    for span in spans:
        assert not span.events


@pytest.mark.vcr
def test_context_attributes_are_instrumented(
    in_memory_span_exporter: InMemorySpanExporter,
    openai_api_key: str,
) -> None:
    session_id = "my-test-session-id"
    user_id = "my-test-user-id"
    metadata = {
        "test-int": 1,
        "test-str": "string",
        "test-list": [1, 2, 3],
        "test-dict": {
            "key-1": "val-1",
            "key-2": "val-2",
        },
    }
    tags = ["tag-1", "tag-2"]
    prompt_template = (
        "This is a test prompt template with int {var_int}, "
        "string {var_string}, and list {var_list}"
    )
    prompt_template_version = "v1.0"
    prompt_template_variables = {
        "var_int": 1,
        "var_str": "2",
        "var_list": [1, 2, 3],
    }

    K = 3

    class BasicQA(dspy.Signature):  # type: ignore
        """Answer questions with short factoid answers."""

        question = dspy.InputField()
        answer = dspy.OutputField(desc="often between 1 and 5 words")

    class RAG(dspy.Module):  # type: ignore
        """
        Performs RAG on a corpus of data.
        """

        def __init__(self) -> None:
            super().__init__()
            self.retrieve = dspy.Retrieve(k=K)
            self.generate_answer = dspy.ChainOfThought(BasicQA, **COT_KWARGS)

        def forward(self, question: str) -> dspy.Prediction:
            context = self.retrieve(question).passages
            prediction = self.generate_answer(context=context, question=question)
            return dspy.Prediction(context=context, answer=prediction.answer)

    dspy.settings.configure(
        lm=dspy.LM("openai/gpt-4", **_litellm_kwargs(), cache=False),
        adapter=dspy.ChatAdapter(),
        rm=dspy.ColBERTv2(url="http://20.102.90.50:2017/wiki17_abstracts"),
    )
    rag = RAG()
    question = "What's the capital of the United States?"
    with using_attributes(
        session_id=session_id,
        user_id=user_id,
        metadata=metadata,
        tags=tags,
        prompt_template=prompt_template,
        prompt_template_version=prompt_template_version,
        prompt_template_variables=prompt_template_variables,
    ):
        prediction = rag(question=question)

    assert prediction.answer == "Washington, D.C."
    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 8
    for span in spans:
        attributes = _span_attributes(span)
        assert attributes.get(SESSION_ID) == session_id
        assert attributes.get(USER_ID) == user_id
        assert isinstance(metadata_str := attributes.get(METADATA), str)
        assert json.loads(metadata_str) == metadata
        assert attributes.get(TAG_TAGS) == tuple(tags)
        assert attributes.get(SpanAttributes.LLM_PROMPT_TEMPLATE) == prompt_template
        assert attributes.get(SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION) == prompt_template_version
        assert attributes.get(SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES) == json.dumps(
            prompt_template_variables
        )


def test_dummy_lm_instrumentation(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    lm = dspy.utils.DummyLM(answers=[{"answer": "dummy answer"}])
    # DSPy 3.5 changed the default adapter from ChatAdapter to XMLAdapter.
    dspy.settings.configure(lm=lm, adapter=dspy.ChatAdapter())

    predict = dspy.Predict("question -> answer")

    question = "What is the capital of France?"
    prediction = predict(question=question)

    assert prediction.answer == "dummy answer"

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 4

    it = iter(spans)

    span = next(it)
    assert span.name == "DummyLM.__call__"
    attributes = _span_attributes(span)
    assert isinstance(input_value := attributes.pop(INPUT_VALUE), str)
    assert question in input_value
    assert isinstance(output_value := attributes.pop(OUTPUT_VALUE), str)
    assert "dummy answer" in output_value
    assert (
        attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.LLM.value
    )

    span = next(it)

    assert span.name == "ChatAdapter.__call__"
    attributes = _span_attributes(span)
    assert attributes is not None
    assert attributes.get(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attributes.get(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert isinstance(input_value := attributes.pop(SpanAttributes.INPUT_VALUE), str)
    assert json.loads(input_value)["inputs"] == {"question": question}
    assert isinstance(output_value := attributes.pop(SpanAttributes.OUTPUT_VALUE), str)
    assert json.loads(output_value) == [
        {
            "answer": "dummy answer",
        }
    ]
    assert (
        attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.CHAIN.value
    )

    span = next(it)
    assert span.name == "Predict(StringSignature).forward"
    attributes = _span_attributes(span)
    assert attributes is not None
    assert attributes.get(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attributes.get(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert isinstance(input_value := attributes.pop(SpanAttributes.INPUT_VALUE), str)
    assert json.loads(input_value) == {
        "question": question,
    }
    assert isinstance(output_value := attributes.pop(SpanAttributes.OUTPUT_VALUE), str)
    assert json.loads(output_value) == {
        "answer": "dummy answer",
    }
    assert (
        attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.CHAIN.value
    )

    span = next(it)
    assert span.name == "Predict.forward"
    attributes = _span_attributes(span)
    assert attributes is not None
    assert attributes.get(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attributes.get(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert isinstance(input_value := attributes.pop(SpanAttributes.INPUT_VALUE), str)
    assert json.loads(input_value) == {
        "question": question,
    }
    assert isinstance(output_value := attributes.pop(SpanAttributes.OUTPUT_VALUE), str)
    assert json.loads(output_value) == {
        "answer": "dummy answer",
    }

    assert (
        attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        == OpenInferenceSpanKindValues.CHAIN.value
    )


def test_uninstrument() -> None:
    from dspy import LM, Adapter, ColBERTv2, Module, Predict, Retrieve, Tool
    from dspy.utils import DummyLM
    from dspy.utils.parallelizer import ParallelExecutor

    assert hasattr(Predict.forward, "__wrapped__")
    assert hasattr(Predict.aforward, "__wrapped__")
    assert hasattr(LM.acall, "__wrapped__")
    assert hasattr(LM.__call__, "__wrapped__")
    assert hasattr(DummyLM.__call__, "__wrapped__")
    assert hasattr(DummyLM.acall, "__wrapped__")
    predict_subclasses = Predict.__subclasses__()
    for predict_subclass in predict_subclasses:
        assert hasattr(predict_subclass.forward, "__wrapped__")
        assert hasattr(predict_subclass.aforward, "__wrapped__")

    assert hasattr(Retrieve.forward, "__wrapped__")
    assert hasattr(Module.__call__, "__wrapped__")
    assert hasattr(Module.acall, "__wrapped__")
    assert hasattr(ColBERTv2.__call__, "__wrapped__")
    assert hasattr(Adapter.__call__, "__wrapped__")
    assert hasattr(Adapter.acall, "__wrapped__")
    assert hasattr(Tool.__call__, "__wrapped__")
    assert hasattr(Tool.acall, "__wrapped__")
    assert hasattr(ParallelExecutor.execute, "__wrapped__")

    DSPyInstrumentor().uninstrument()  # type: ignore[no-untyped-call,unused-ignore]
    assert not hasattr(Predict.forward, "__wrapped__")
    assert not hasattr(Predict.aforward, "__wrapped__")
    assert not hasattr(LM.acall, "__wrapped__")
    assert not hasattr(LM.__call__, "__wrapped__")
    assert not hasattr(DummyLM.__call__, "__wrapped__")
    assert not hasattr(DummyLM.acall, "__wrapped__")
    for predict_subclass in predict_subclasses:
        assert not hasattr(predict_subclass.forward, "__wrapped__")
        assert not hasattr(predict_subclass.aforward, "__wrapped__")

    assert not hasattr(Retrieve.forward, "__wrapped__")
    assert not hasattr(Module.__call__, "__wrapped__")
    assert not hasattr(Module.acall, "__wrapped__")
    assert not hasattr(ColBERTv2.__call__, "__wrapped__")
    assert not hasattr(Adapter.__call__, "__wrapped__")
    assert not hasattr(Adapter.acall, "__wrapped__")
    assert not hasattr(Tool.__call__, "__wrapped__")
    assert not hasattr(Tool.acall, "__wrapped__")
    assert not hasattr(ParallelExecutor.execute, "__wrapped__")


@pytest.mark.parametrize("mode", ["batch", "parallel", "evaluate", "keyword_execute"])
def test_parallel_execution_propagates_trace_and_context_attributes(
    mode: str,
    tracer_provider: trace_api.TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from dspy.utils import DummyLM
    from dspy.utils.parallelizer import ParallelExecutor

    lm = DummyLM([{"answer": "paris"}, {"answer": "tokyo"}])
    predict = dspy.Predict("question -> answer")
    examples = [
        dspy.Example(question="capital of france?", answer="paris").with_inputs("question"),
        dspy.Example(question="capital of japan?", answer="tokyo").with_inputs("question"),
    ]
    oi_tracer = OITracer(tracer_provider.get_tracer(__name__), config=TraceConfig())

    with (
        dspy.context(lm=lm),
        using_attributes(
            session_id="session-parallel",
            user_id="user-parallel",
            metadata={"mode": mode},
            tags=["parallel-test"],
        ),
        oi_tracer.start_as_current_span("parallel-root"),
    ):
        if mode == "batch":
            results = predict.batch(examples, num_threads=2, disable_progress_bar=True)
            assert len(results) == 2
        elif mode == "parallel":
            runner = dspy.Parallel(num_threads=2, disable_progress_bar=True)
            results = runner([(predict, example) for example in examples])
            assert len(results) == 2
        elif mode == "evaluate":
            evaluator = dspy.Evaluate(
                devset=examples,
                metric=lambda ex, pred, trace=None: bool(pred.answer),
                num_threads=2,
                display_progress=False,
            )
            evaluator(predict)
        else:
            executor = ParallelExecutor(num_threads=2, disable_progress_bar=True)
            results = executor.execute(
                function=lambda example: predict(**example.inputs()),
                data=examples,
            )
            assert len(results) == 2

    spans = in_memory_span_exporter.get_finished_spans()
    root_spans = [span for span in spans if span.parent is None]
    assert [span.name for span in root_spans] == ["parallel-root"]
    root_span = root_spans[0]
    assert {span.context.trace_id for span in spans} == {root_span.context.trace_id}

    predict_spans = [span for span in spans if span.name == "Predict.forward"]
    assert len(predict_spans) == 2
    seen_questions = set()
    for span in predict_spans:
        assert span.parent is not None
        assert span.parent.span_id == root_span.context.span_id
        attributes = _span_attributes(span)
        assert attributes.pop(OPENINFERENCE_SPAN_KIND) == CHAIN
        assert attributes.pop(INPUT_MIME_TYPE) == JSON
        input_payload = json.loads(cast(str, attributes.pop(INPUT_VALUE)))
        seen_questions.add(input_payload["question"])
        assert attributes.pop(OUTPUT_MIME_TYPE) == JSON
        output_payload = json.loads(cast(str, attributes.pop(OUTPUT_VALUE)))
        assert output_payload["answer"] in {"paris", "tokyo"}
        assert attributes.pop(SESSION_ID) == "session-parallel"
        assert attributes.pop(USER_ID) == "user-parallel"
        assert json.loads(cast(str, attributes.pop(METADATA))) == {"mode": mode}
        assert attributes.pop(TAG_TAGS) == ("parallel-test",)
        assert not attributes
    assert seen_questions == {"capital of france?", "capital of japan?"}

    for span in spans:
        attributes = _span_attributes(span)
        assert attributes.get(SESSION_ID) == "session-parallel"
        assert attributes.get(USER_ID) == "user-parallel"


def test_parallel_execution_respects_suppress_tracing(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    from dspy.utils import DummyLM

    lm = DummyLM([{"answer": "paris"}, {"answer": "tokyo"}])
    predict = dspy.Predict("question -> answer")
    examples = [
        dspy.Example(question="q1").with_inputs("question"),
        dspy.Example(question="q2").with_inputs("question"),
    ]
    with dspy.context(lm=lm), suppress_tracing():
        results = predict.batch(examples, num_threads=2, disable_progress_bar=True)
    assert len(results) == 2
    assert in_memory_span_exporter.get_finished_spans() == ()


CHAIN = OpenInferenceSpanKindValues.CHAIN.value
LLM = OpenInferenceSpanKindValues.LLM.value
TEXT = OpenInferenceMimeTypeValues.TEXT.value
JSON = OpenInferenceMimeTypeValues.JSON.value
TOOL = OpenInferenceSpanKindValues.TOOL.value
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
INPUT_VALUE = SpanAttributes.INPUT_VALUE
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING = (
    SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING
)
LLM_TOOLS = SpanAttributes.LLM_TOOLS
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROMPTS = SpanAttributes.LLM_PROMPTS
RETRIEVAL_DOCUMENTS = SpanAttributes.RETRIEVAL_DOCUMENTS
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
MESSAGE_NAME = MessageAttributes.MESSAGE_NAME
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
EMBEDDING_EMBEDDINGS = SpanAttributes.EMBEDDING_EMBEDDINGS
EMBEDDING_MODEL_NAME = SpanAttributes.EMBEDDING_MODEL_NAME
EMBEDDING_VECTOR = EmbeddingAttributes.EMBEDDING_VECTOR
EMBEDDING_TEXT = EmbeddingAttributes.EMBEDDING_TEXT
SESSION_ID = SpanAttributes.SESSION_ID
USER_ID = SpanAttributes.USER_ID
METADATA = SpanAttributes.METADATA
TAG_TAGS = SpanAttributes.TAG_TAGS
DOCUMENT_ID = DocumentAttributes.DOCUMENT_ID
DOCUMENT_CONTENT = DocumentAttributes.DOCUMENT_CONTENT
DOCUMENT_SCORE = DocumentAttributes.DOCUMENT_SCORE
