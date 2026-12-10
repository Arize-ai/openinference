from __future__ import annotations

import inspect
import json
import logging
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, Tuple, cast

import wrapt
from opentelemetry import context as context_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.trace import Span, Status, StatusCode, Tracer
from typing_extensions import override

from openinference.instrumentation import (
    get_attributes_from_context,
    get_llm_attributes,
    get_llm_output_message_attributes,
    get_llm_tool_attributes,
    get_output_attributes,
    safe_json_dumps,
)
from openinference.instrumentation.bedrock._attribute_extractor import AttributeExtractor
from openinference.instrumentation.bedrock._converse_attributes import (
    get_attributes_from_request_data,
)
from openinference.instrumentation.bedrock.utils._extract_invoke_model_attributes import (
    _build_nova_input_messages,
    _build_nova_output_messages,
    _build_nova_tools,
    _nova_prompt_tokens,
    get_openai_output_attributes,
    set_input_attributes,
)

if TYPE_CHECKING:
    from mypy_boto3_bedrock_agent_runtime.type_defs import RetrieveAndGenerateRequestTypeDef
    from mypy_boto3_bedrock_runtime.type_defs import ConverseStreamRequestTypeDef
from openinference.instrumentation.bedrock._converse_stream_callback import _ConverseStreamCallback
from openinference.instrumentation.bedrock._rag_wrappers import _RagEventStream
from openinference.instrumentation.bedrock._response_accumulator import _ResponseAccumulator
from openinference.instrumentation.bedrock.utils import (
    _EventStream,
    _finish,
    _StreamClosed,
    _use_span,
)
from openinference.instrumentation.bedrock.utils.anthropic._messages import (
    _AnthropicMessagesCallback,
)
from openinference.instrumentation.bedrock.utils.json_utils import parse_invoke_model_body
from openinference.semconv.trace import (
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _end_span_on_stream_end(span: Span) -> Callable[[Any], Any]:
    def callback(obj: Any) -> Any:
        if isinstance(obj, (StopIteration, StopAsyncIteration)):
            _finish(span, None, {}, isinstance(obj, _StreamClosed))
        elif isinstance(obj, BaseException):
            _finish(span, obj, {})
        return obj

    return callback


class _NovaStreamCallback:
    """
    Processes Amazon Nova invoke_model_with_response_stream events.

    Nova streaming uses the same chunk envelope as Anthropic (``{chunk: {bytes: ...}}``)
    but a different payload schema. The events we care about are:
      - ``contentBlockStart``: ``{start: {toolUse: {toolUseId, name}}, contentBlockIndex: N}``
      - ``contentBlockDelta``: ``{delta: {text: "..."} | {toolUse: {input: "<partial json>"}},
        contentBlockIndex: N}``
      - ``contentBlockStop``: ``{contentBlockIndex: N}``
      - ``messageStop``: ``{stopReason: "..."}``
      - ``metadata``: ``{usage: {inputTokens, outputTokens, cacheReadInputTokenCount,
        cacheWriteInputTokenCount}, metrics: {...}}``

    Unlike the non-streaming response, Nova streaming usage does NOT include
    ``totalTokens``; we compute it from input + output when both are present.
    """

    def __init__(self, span: Span, request: Mapping[str, Any]) -> None:
        self._span = span
        # Track per-content-block state so streamed tool_use input fragments can be
        # reassembled in arrival order and not interleaved with text deltas.
        self._content_blocks: Dict[int, Dict[str, Any]] = {}
        self._stop_reason: str | None = None
        body = request.get("body", {})
        span.set_attribute(OPENINFERENCE_SPAN_KIND, LLM)
        span.set_attribute(LLM_PROVIDER, AWS)
        if model_id := request.get("modelId"):
            span.set_attribute(LLM_MODEL_NAME, str(model_id))
        if messages := body.get("messages"):
            span.set_attribute(INPUT_VALUE, safe_json_dumps(messages))
            span.set_attribute(INPUT_MIME_TYPE, JSON)
        if inference_config := body.get("inferenceConfig"):
            span.set_attribute(LLM_INVOCATION_PARAMETERS, safe_json_dumps(inference_config))
        input_messages = _build_nova_input_messages(body)
        if input_messages:
            span.set_attributes(get_llm_attributes(input_messages=input_messages))
        tools = _build_nova_tools(body)
        if tools:
            span.set_attributes(get_llm_tool_attributes(tools))

    def __call__(self, obj: Any) -> Any:
        span = self._span
        if isinstance(obj, dict):
            if "chunk" in obj and "bytes" in obj["chunk"]:
                try:
                    payload = json.loads(obj["chunk"]["bytes"])
                    self._process_payload(payload)
                except Exception:
                    pass
        elif isinstance(obj, (StopIteration, StopAsyncIteration)):
            self._finalize_output()
            _finish(span, None, {}, isinstance(obj, _StreamClosed))
        elif isinstance(obj, BaseException):
            _finish(span, obj, {})
        return obj

    def _content_block(self, index: int) -> Dict[str, Any]:
        return self._content_blocks.setdefault(index, {})

    def _process_payload(self, payload: Mapping[str, Any]) -> None:
        span = self._span
        if (start_event := payload.get("contentBlockStart")) and isinstance(start_event, dict):
            index = start_event.get("contentBlockIndex")
            tool_use = (start_event.get("start") or {}).get("toolUse")
            if isinstance(index, int) and isinstance(tool_use, dict):
                self._content_block(index)["toolUse"] = {
                    "toolUseId": tool_use.get("toolUseId", ""),
                    "name": tool_use.get("name", ""),
                    "input": "",
                }
        if (delta_event := payload.get("contentBlockDelta")) and isinstance(delta_event, dict):
            index = delta_event.get("contentBlockIndex")
            delta = delta_event.get("delta") or {}
            if isinstance(index, int):
                block = self._content_block(index)
                if text := delta.get("text"):
                    block["text"] = f"{block.get('text', '')}{text}"
                elif isinstance(tool_use_delta := delta.get("toolUse"), dict):
                    tool_use = block.setdefault(
                        "toolUse", {"toolUseId": "", "name": "", "input": ""}
                    )
                    if (fragment := tool_use_delta.get("input")) is not None:
                        tool_use["input"] += (
                            fragment if isinstance(fragment, str) else str(fragment)
                        )
        if (stop_event := payload.get("messageStop")) and isinstance(stop_event, dict):
            if stop_reason := stop_event.get("stopReason"):
                self._stop_reason = stop_reason
        if metadata := payload.get("metadata"):
            usage = metadata.get("usage", {}) if isinstance(metadata, dict) else {}
            prompt_tokens = _nova_prompt_tokens(usage) if isinstance(usage, dict) else None
            output_tokens = usage.get("outputTokens") if isinstance(usage, dict) else None
            if prompt_tokens is not None:
                span.set_attribute(LLM_TOKEN_COUNT_PROMPT, prompt_tokens)
            if output_tokens is not None:
                span.set_attribute(LLM_TOKEN_COUNT_COMPLETION, output_tokens)
            # Nova streaming metadata omits ``totalTokens``; derive it when possible
            # so consumers don't have to reconstruct the sum themselves.
            total = usage.get("totalTokens") if isinstance(usage, dict) else None
            if total is None and prompt_tokens is not None and output_tokens is not None:
                total = prompt_tokens + output_tokens
            if total is not None:
                span.set_attribute(LLM_TOKEN_COUNT_TOTAL, total)
            if isinstance(usage, dict):
                if (v := usage.get("cacheReadInputTokenCount")) is not None:
                    span.set_attribute(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, int(v))
                if (v := usage.get("cacheWriteInputTokenCount")) is not None:
                    span.set_attribute(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, int(v))

    def _finalize_output(self) -> None:
        span = self._span
        if self._stop_reason:
            span.set_attribute(LLM_FINISH_REASON, self._stop_reason)
        content_blocks: list[dict[str, Any]] = []
        for idx in sorted(self._content_blocks):
            block = self._content_blocks[idx]
            if text_output := block.get("text"):
                content_blocks.append({"text": text_output})
            if tool_use := block.get("toolUse"):
                raw_input = tool_use.get("input", "")
                tool_input: Any = raw_input
                if isinstance(raw_input, str) and raw_input:
                    try:
                        tool_input = json.loads(raw_input)
                    except Exception:
                        tool_input = raw_input
                content_blocks.append(
                    {
                        "toolUse": {
                            "toolUseId": tool_use.get("toolUseId", ""),
                            "name": tool_use.get("name", ""),
                            "input": tool_input,
                        }
                    }
                )

        if not content_blocks:
            return

        message: Dict[str, Any] = {"role": "assistant", "content": content_blocks}
        span.set_attributes(get_output_attributes(message))
        output_messages = _build_nova_output_messages({"output": {"message": message}})
        if output_messages:
            span.set_attributes(get_llm_output_message_attributes(output_messages))


class _OpenAIStreamCallback:
    """
    Processes OpenAI (gpt-oss, GPT-5.x, GPT-6) invoke_model_with_response_stream events.

    Each chunk is a Chat Completions ``chat.completion.chunk``. Every choice (keyed by
    ``choices[].index``) streams its text in ``delta.content``, a refusal in
    ``delta.refusal``, tool calls in ``delta.tool_calls`` (split into fragments keyed by
    their own ``index``) and ends with ``finish_reason``. GPT-5.x/GPT-6 send ``usage``
    with the finish reason (again in a trailing chunk with empty ``choices`` when
    ``stream_options.include_usage`` is set). gpt-oss sends ``usage`` only with
    ``include_usage``, so token counts fall back to the
    ``amazon-bedrock-invocationMetrics`` of the last chunk.
    """

    def __init__(self, span: Span) -> None:
        self._span = span
        # Accumulated message state per ``choice.index`` (more than one when ``n > 1``).
        self._choices: Dict[int, Dict[str, Any]] = {}
        self._usage: Dict[str, Any] = {}

    def __call__(self, obj: Any) -> Any:
        span = self._span
        if isinstance(obj, dict):
            if "chunk" in obj and "bytes" in obj["chunk"]:
                try:
                    payload = json.loads(obj["chunk"]["bytes"])
                    for choice in payload.get("choices") or []:
                        self._add_choice_delta(choice)
                    if isinstance(usage := payload.get("usage"), dict):
                        self._usage = usage
                    elif isinstance(
                        metrics := payload.get("amazon-bedrock-invocationMetrics"), dict
                    ):
                        prompt = metrics.get("inputTokenCount")
                        completion = metrics.get("outputTokenCount")
                        self._usage = {"prompt_tokens": prompt, "completion_tokens": completion}
                        if isinstance(prompt, int) and isinstance(completion, int):
                            self._usage["total_tokens"] = prompt + completion
                except Exception:
                    pass
        elif isinstance(obj, (StopIteration, StopAsyncIteration)):
            if self._choices and (
                finish_reason := self._choices[min(self._choices)]["finish_reason"]
            ):
                span.set_attribute(LLM_FINISH_REASON, finish_reason)
            for key, attribute in (
                ("prompt_tokens", LLM_TOKEN_COUNT_PROMPT),
                ("completion_tokens", LLM_TOKEN_COUNT_COMPLETION),
                ("total_tokens", LLM_TOKEN_COUNT_TOTAL),
            ):
                if isinstance(value := self._usage.get(key), int):
                    span.set_attribute(attribute, value)
            span.set_attributes(get_openai_output_attributes(self._output_messages()))
            _finish(span, None, {}, isinstance(obj, _StreamClosed))
        elif isinstance(obj, BaseException):
            _finish(span, obj, {})
        return obj

    def _add_choice_delta(self, choice: Any) -> None:
        if not isinstance(choice, dict):
            return
        index = choice.get("index")
        state = self._choices.setdefault(
            index if isinstance(index, int) else 0,
            {
                "role": "assistant",
                "content": "",
                "refusal": "",
                "tool_calls": {},
                "finish_reason": None,
            },
        )
        delta = choice.get("delta") or {}
        if role := delta.get("role"):
            state["role"] = role
        if content := delta.get("content"):
            state["content"] += content
        if refusal := delta.get("refusal"):
            state["refusal"] += refusal
        for tool_call in delta.get("tool_calls") or []:
            self._add_tool_call_delta(state["tool_calls"], tool_call)
        if finish_reason := choice.get("finish_reason"):
            state["finish_reason"] = finish_reason

    @staticmethod
    def _add_tool_call_delta(tool_calls: Dict[int, Dict[str, Any]], tool_call: Any) -> None:
        if not isinstance(tool_call, dict):
            return
        index = tool_call.get("index")
        if not isinstance(index, int):
            index = len(tool_calls)
        accumulated = tool_calls.setdefault(
            index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if tool_call_id := tool_call.get("id"):
            accumulated["id"] = tool_call_id
        function = tool_call.get("function") or {}
        if name := function.get("name"):
            accumulated["function"]["name"] = name
        if arguments := function.get("arguments"):
            accumulated["function"]["arguments"] += arguments

    def _output_messages(self) -> list[Dict[str, Any]]:
        messages: list[Dict[str, Any]] = []
        for index in sorted(self._choices):
            state = self._choices[index]
            if not (state["content"] or state["refusal"] or state["tool_calls"]):
                continue
            message: Dict[str, Any] = {"role": state["role"], "content": state["content"] or None}
            if state["refusal"]:
                message["refusal"] = state["refusal"]
            if state["tool_calls"]:
                tool_calls = state["tool_calls"]
                message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
            messages.append(message)
        return messages


def _is_async_at_decoration(wrapped: Callable[..., Any]) -> bool:
    """
    Decide sync vs async at decoration time (same heuristic as call-time check).

    Botocore builds client methods as sync def that return self._make_api_call(...).
    In aiobotocore, _make_api_call is async, so the method returns a coroutine but
    is not itself a coroutine function. We detect async by checking whether the
    bound instance's _make_api_call is a coroutine function.
    """
    if inspect.iscoroutinefunction(wrapped):
        return True
    instance = getattr(wrapped, "__self__", None)
    if instance is not None and hasattr(instance, "_make_api_call"):
        if inspect.iscoroutinefunction(instance._make_api_call):
            return True
    return False


class _WithTracer:
    def __init__(self, tracer: Tracer):
        self._tracer = tracer

    def __call__(self, wrapped: Callable[..., Any]) -> Any:
        """Route to sync or async wrapper at decoration time."""
        if _is_async_at_decoration(wrapped):
            return self._wrap_async(wrapped)
        return self._wrap_sync(wrapped)

    def _wrap_sync(self, wrapped: Callable[..., Any]) -> Any:
        raise NotImplementedError("Subclasses must implement _wrap_sync")

    def _wrap_async(self, wrapped: Callable[..., Any]) -> Any:
        raise NotImplementedError("Subclasses must implement _wrap_async")


class _TextStreamCallback:
    """Processes generic text-model invoke_model_with_response_stream events (Meta, Titan, Cohere, Mistral)."""

    def __init__(self, span: Span) -> None:
        self._span = span
        self._parts: list[str] = []
        self._finish_reason: Optional[str] = None
        self._prompt_tokens: Optional[int] = None
        self._completion_tokens: Optional[int] = None

    def __call__(self, obj: Any) -> Any:
        span = self._span
        if isinstance(obj, dict) and "chunk" in obj and "bytes" in obj["chunk"]:
            try:
                payload = json.loads(obj["chunk"]["bytes"])
                if isinstance(payload, dict):
                    self._consume_payload(payload)
            except Exception:
                pass
        elif isinstance(obj, (StopIteration, StopAsyncIteration)):
            if self._parts:
                span.set_attribute(OUTPUT_VALUE, "".join(self._parts))
                span.set_attribute(OUTPUT_MIME_TYPE, TEXT)
            if self._finish_reason is not None:
                span.set_attribute(LLM_FINISH_REASON, self._finish_reason)
            if isinstance(self._prompt_tokens, int):
                span.set_attribute(LLM_TOKEN_COUNT_PROMPT, self._prompt_tokens)
            if isinstance(self._completion_tokens, int):
                span.set_attribute(LLM_TOKEN_COUNT_COMPLETION, self._completion_tokens)
            if isinstance(self._prompt_tokens, int) and isinstance(self._completion_tokens, int):
                span.set_attribute(
                    LLM_TOKEN_COUNT_TOTAL, self._prompt_tokens + self._completion_tokens
                )
            _finish(span, None, {}, isinstance(obj, _StreamClosed))
        elif isinstance(obj, BaseException):
            _finish(span, obj, {})
        return obj

    def _consume_payload(self, payload: Dict[str, Any]) -> None:
        text: Any = None
        for key in ("generation", "outputText", "text"):
            if isinstance(payload.get(key), str):
                text = payload[key]
                break
        if text is None and isinstance(outputs := payload.get("outputs"), list) and outputs:
            first = outputs[0]
            if isinstance(first, dict):
                if isinstance(first.get("text"), str):
                    text = first["text"]
                if isinstance(first.get("stop_reason"), str) and first["stop_reason"]:
                    self._finish_reason = first["stop_reason"]
        if isinstance(text, str) and text:
            self._parts.append(text)

        for key in ("stop_reason", "completionReason", "finish_reason"):
            if isinstance(val := payload.get(key), str) and val:
                self._finish_reason = val
                break

        if isinstance(metrics := payload.get("amazon-bedrock-invocationMetrics"), dict):
            if isinstance(prompt := metrics.get("inputTokenCount"), int):
                self._prompt_tokens = prompt
            if isinstance(completion := metrics.get("outputTokenCount"), int):
                self._completion_tokens = completion
        else:
            if isinstance(prompt := payload.get("prompt_token_count"), int):
                self._prompt_tokens = prompt
            elif isinstance(prompt := payload.get("inputTextTokenCount"), int):
                self._prompt_tokens = prompt
            if isinstance(completion := payload.get("generation_token_count"), int):
                self._completion_tokens = completion
            elif isinstance(completion := payload.get("totalOutputTextTokenCount"), int):
                self._completion_tokens = completion


class _InvokeModelWithResponseStream(_WithTracer):
    _name = "bedrock.invoke_model_with_response_stream"

    @override
    def _wrap_sync(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return self._sync_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    @override
    def _wrap_async(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        async def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return await self._async_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    @staticmethod
    def handle_response(response: Any, kwargs: Mapping[str, Any], span: Span) -> Any:
        from botocore.eventstream import EventStream

        # Request body is InvokeModel payload (blob: str, bytes, or seekable
        # file-like object); parse without mutating kwargs in place. Telemetry
        # must never raise into the application after the request was sent.
        try:
            body = parse_invoke_model_body(kwargs["body"])
        except Exception:
            logger.warning("Failed to extract input attributes", exc_info=True)
            try:
                span.set_attribute(OPENINFERENCE_SPAN_KIND, LLM)
                if isinstance(response.get("body"), EventStream):
                    response["body"] = _EventStream(
                        response["body"],
                        _end_span_on_stream_end(span),
                        _use_span(span),
                    )
                    return response
                span.end()
                return response
            except Exception:
                logger.exception("Failed to finalize span after input parsing failure")
                try:
                    span.end()
                except Exception:
                    pass
                return response
        if isinstance(response["body"], EventStream):
            if "anthropic_version" in body:
                parsed_request: Mapping[str, Any] = {**kwargs, "body": body}
                response["body"] = _EventStream(
                    response["body"],
                    _AnthropicMessagesCallback(span, parsed_request),
                    _use_span(span),
                )
                return response
            model_id = str(kwargs.get("modelId", ""))
            if "amazon.nova" in model_id:
                parsed_request = {**kwargs, "body": body}
                response["body"] = _EventStream(
                    response["body"],
                    _NovaStreamCallback(span, parsed_request),
                    _use_span(span),
                )
                return response
            if "openai." in model_id:
                set_input_attributes(span, body, dict(kwargs))
                response["body"] = _EventStream(
                    response["body"],
                    _OpenAIStreamCallback(span),
                    _use_span(span),
                )
                return response
            set_input_attributes(span, body, dict(kwargs))
            response["body"] = _EventStream(
                response["body"],
                _TextStreamCallback(span),
                _use_span(span),
            )
            return response
        span.set_attribute(LLM_INVOCATION_PARAMETERS, safe_json_dumps(body))
        span.set_attribute(INPUT_MIME_TYPE, JSON)
        span.set_attribute(INPUT_VALUE, safe_json_dumps(body))
        span.set_attribute(OPENINFERENCE_SPAN_KIND, LLM)
        span.end()

    def _sync_call(
        self,
        wrapped: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            self._name,
            end_on_exit=False,
        ) as span:
            try:
                response = wrapped(*args, **kwargs)
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.end()
                raise
            try:
                self.handle_response(response, kwargs, span)
            except Exception:
                logger.exception("Failed to finalize streaming span")
                try:
                    span.end()
                except Exception:
                    pass
            return response

    async def _async_call(
        self,
        wrapped: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            self._name,
            end_on_exit=False,
        ) as span:
            try:
                response = await wrapped(*args, **kwargs)
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.end()
                raise
            try:
                self.handle_response(response, kwargs, span)
            except Exception:
                logger.exception("Failed to finalize streaming span")
                try:
                    span.end()
                except Exception:
                    pass
            return response


class _ConverseStream(_WithTracer):
    """
    A decorator class for tracing Bedrock 'converse_stream' API calls with OpenTelemetry.

    This class wraps the Bedrock converse_stream API, starting a tracing span for each invocation.
    It attaches request attributes to the span, and if the response contains a streaming
    EventStream, it wraps the stream to enable span-aware streaming instrumentation.
    The span is ended when the stream is fully consumed, closed, or dropped, or if the
    response is not a stream.
    """

    _name = "bedrock.converse_stream"

    @override
    def _wrap_sync(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return self._sync_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    @override
    def _wrap_async(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        async def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return await self._async_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    @staticmethod
    def handle_response(response: Any, kwargs: Mapping[str, Any], span: Span) -> Any:
        from botocore.eventstream import EventStream

        if isinstance(response["stream"], EventStream):
            response["stream"] = _EventStream(
                response["stream"],
                _ConverseStreamCallback(span, cast("ConverseStreamRequestTypeDef", kwargs)),
                _use_span(span),
            )
            return response
        span.set_attribute(OPENINFERENCE_SPAN_KIND, LLM)
        span.end()

    def _sync_call(
        self,
        wrapped: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            self._name,
            attributes=get_attributes_from_request_data(
                cast("ConverseStreamRequestTypeDef", kwargs)
            ),
            end_on_exit=False,
        ) as span:
            response = wrapped(*args, **kwargs)
            self.handle_response(response, kwargs, span)
            return response

    async def _async_call(
        self,
        wrapped: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            self._name,
            attributes=get_attributes_from_request_data(
                cast("ConverseStreamRequestTypeDef", kwargs)
            ),
            end_on_exit=False,
        ) as span:
            try:
                response = await wrapped(*args, **kwargs)
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.end()
                raise
            self.handle_response(response, kwargs, span)
            return response


class _InvokeAgentWithResponseStream(_WithTracer):
    _name = "bedrock_agent.invoke_agent"

    @override
    def _wrap_sync(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return self._sync_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    @override
    def _wrap_async(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        async def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return await self._async_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    @staticmethod
    def handle_request_attributes(span: Span, kwargs: Mapping[str, Any]) -> None:
        attributes = {
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value,
            SpanAttributes.LLM_PROVIDER: OpenInferenceLLMProviderValues.AWS.value,
        }
        if input_text := kwargs.get("inputText"):
            attributes[SpanAttributes.INPUT_VALUE] = input_text
        span.set_attributes({k: v for k, v in attributes.items() if v is not None})

    def _sync_call(
        self, wrapped: Callable[..., Any], args: Tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            f"bedrock_agent.{wrapped.__name__}",
            end_on_exit=False,
        ) as span:
            self.handle_request_attributes(span, kwargs)
            try:
                response = wrapped(*args, **kwargs)
                response["completion"] = _EventStream(
                    response["completion"],
                    _ResponseAccumulator(span, self._tracer, kwargs),
                    _use_span(span),
                )
                return response
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.end()
                raise

    async def _async_call(
        self, wrapped: Callable[..., Any], args: Tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            f"bedrock_agent.{wrapped.__name__}",
            end_on_exit=False,
        ) as span:
            self.handle_request_attributes(span, kwargs)
            try:
                response = await wrapped(*args, **kwargs)
                response["completion"] = _EventStream(
                    response["completion"],
                    _ResponseAccumulator(span, self._tracer, kwargs),
                    _use_span(span),
                )
                return response
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.end()
                raise


class _RetrieveAndGenerateStream(_WithTracer):
    _name = "bedrock_agent.retrieve_and_generate_stream"

    @override
    def _wrap_sync(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return self._sync_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    @override
    def _wrap_async(self, wrapped: Callable[..., Any]) -> Any:
        @wrapt.decorator  # type: ignore[misc,attr-defined,unused-ignore]
        async def _impl(
            wrapped_fn: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Mapping[str, Any],
        ) -> Any:
            return await self._async_call(wrapped_fn, args, kwargs)

        return _impl(wrapped)

    def _sync_call(
        self,
        wrapped: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            self._name,
            end_on_exit=False,
        ) as span:
            try:
                span.set_attributes(
                    AttributeExtractor.extract_bedrock_rag_input_attributes(
                        cast("RetrieveAndGenerateRequestTypeDef", kwargs)
                    )
                )
                response = wrapped(*args, **kwargs)
                response["stream"] = _EventStream(
                    response["stream"],
                    _RagEventStream(span, self._tracer, kwargs),
                    _use_span(span),
                )
                return response
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.end()
                raise

    async def _async_call(
        self,
        wrapped: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)
        with self._tracer.start_as_current_span(
            self._name,
            end_on_exit=False,
        ) as span:
            try:
                span.set_attributes(
                    AttributeExtractor.extract_bedrock_rag_input_attributes(
                        cast("RetrieveAndGenerateRequestTypeDef", kwargs)
                    )
                )
                response = await wrapped(*args, **kwargs)
                response["stream"] = _EventStream(
                    response["stream"],
                    _RagEventStream(span, self._tracer, kwargs),
                    _use_span(span),
                )
                return response
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.end()
                raise


def _apply_guardrail_wrapper(tracer: Tracer) -> Callable[[Any], Callable[..., Any]]:
    """
    Wraps bedrock-runtime apply_guardrail: one span per call with GUARDRAIL span kind.

    Captures:
    - input.value: selected requested params in json format
    - output.value: joined text from the outputs response field
    - metadata: guardrailIdentifier, guardrailVersion, source (from request),
                action and actionReason (from response, when present)
    """

    def _guardrail_wrapper(wrapped_client: Any) -> Callable[..., Any]:
        def _serialize_guardrail_content(record: Mapping[str, Any]) -> Dict[str, Any]:
            content_block: Dict[str, Any] = {}
            if "text" in record and record["text"] is not None:
                content_block["text"] = record["text"]
            if isinstance(image := record.get("image"), Mapping):
                image_block: Dict[str, Any] = {}
                if "format" in image and image["format"] is not None:
                    image_block["format"] = image["format"]
                if isinstance(source := image.get("source"), Mapping):
                    source_block: Dict[str, Any] = {}
                    for key, value in source.items():
                        if value is None:
                            continue
                        if key == "bytes":
                            try:
                                source_block["bytes"] = f"<{len(value)} bytes>"
                            except TypeError:
                                source_block["bytes"] = "<bytes>"
                        else:
                            source_block[key] = value
                    if source_block:
                        image_block["source"] = source_block
                if image_block:
                    content_block["image"] = image_block
            return content_block

        def _set_input_attributes(span: Span, kwargs: Mapping[str, Any]) -> None:
            span.set_attribute(
                SpanAttributes.OPENINFERENCE_SPAN_KIND,
                OpenInferenceSpanKindValues.GUARDRAIL.value,
            )
            input_values: Dict[str, Any] = {}
            if source := kwargs.get("source"):
                input_values["source"] = source
            if content := kwargs.get("content"):
                serialized_content = [
                    serialized_block
                    for record in content
                    if isinstance(record, Mapping)
                    if (serialized_block := _serialize_guardrail_content(record))
                ]
                if serialized_content:
                    input_values["content"] = serialized_content
            if output_scope := kwargs.get("outputScope"):
                input_values["outputScope"] = output_scope
            span.set_attribute(SpanAttributes.INPUT_VALUE, safe_json_dumps(input_values))
            span.set_attribute(SpanAttributes.INPUT_MIME_TYPE, JSON)

        def _response_is_blocked(response: Mapping[str, Any]) -> bool:
            assessments = response.get("assessments")
            if not isinstance(assessments, list):
                return False
            return AttributeExtractor.is_blocked_guardrail(
                cast(
                    Any,
                    [
                        {"inputAssessments": [assessment]}
                        for assessment in assessments
                        if isinstance(assessment, Mapping)
                    ],
                )
            )

        def _set_response_attributes(span: Span, kwargs: Mapping[str, Any], response: Any) -> None:
            metadata: Dict[str, Any] = {
                "guardrailIdentifier": kwargs.get("guardrailIdentifier"),
                "guardrailVersion": kwargs.get("guardrailVersion"),
            }
            output: Dict[str, Any] = {}
            if isinstance(response, Mapping):
                if action := response.get("action"):
                    output["action"] = action
                if action_reason := response.get("actionReason"):
                    output["actionReason"] = action_reason
                if outputs := response.get("outputs"):
                    output["outputs"] = outputs
                if guardrail_coverage := response.get("guardrailCoverage"):
                    metadata["guardrailCoverage"] = guardrail_coverage
                if usage := response.get("usage"):
                    metadata["usage"] = usage
            if metadata:
                span.set_attribute(SpanAttributes.METADATA, safe_json_dumps(metadata))
            if response is not None:
                span.set_attribute(SpanAttributes.OUTPUT_VALUE, safe_json_dumps(output))
                span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, JSON)
            span.set_attributes(dict(get_attributes_from_context()))
            if isinstance(response, Mapping) and _response_is_blocked(response):
                span.set_status(
                    Status(StatusCode.ERROR, cast(str, response.get("actionReason", "")))
                )
            else:
                span.set_status(Status(StatusCode.OK))

        if _is_async_at_decoration(wrapped_client.apply_guardrail):

            @wraps(wrapped_client.apply_guardrail)
            async def async_instrumented_response(*args: Any, **kwargs: Any) -> Any:
                if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
                    return await wrapped_client._unwrapped_apply_guardrail(*args, **kwargs)

                with tracer.start_as_current_span("bedrock.apply_guardrail") as span:
                    _set_input_attributes(span, kwargs)
                    try:
                        response = await wrapped_client._unwrapped_apply_guardrail(*args, **kwargs)
                        _set_response_attributes(span, kwargs, response)
                        return response
                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise

            return async_instrumented_response

        @wraps(wrapped_client.apply_guardrail)
        def sync_instrumented_response(*args: Any, **kwargs: Any) -> Any:
            if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
                return wrapped_client._unwrapped_apply_guardrail(*args, **kwargs)

            with tracer.start_as_current_span("bedrock.apply_guardrail") as span:
                _set_input_attributes(span, kwargs)
                try:
                    response = wrapped_client._unwrapped_apply_guardrail(*args, **kwargs)
                    _set_response_attributes(span, kwargs, response)
                    return response
                except Exception as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    raise

        return sync_instrumented_response

    return _guardrail_wrapper


AWS = OpenInferenceLLMProviderValues.AWS.value
IMAGE_URL = ImageAttributes.IMAGE_URL
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
JSON = OpenInferenceMimeTypeValues.JSON.value
TEXT = OpenInferenceMimeTypeValues.TEXT.value
LLM = OpenInferenceSpanKindValues.LLM.value
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE = (
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE
)
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENT_IMAGE = MessageContentAttributes.MESSAGE_CONTENT_IMAGE
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_NAME = MessageAttributes.MESSAGE_NAME
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
