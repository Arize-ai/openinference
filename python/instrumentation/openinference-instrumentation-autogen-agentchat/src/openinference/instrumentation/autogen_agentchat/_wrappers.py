from __future__ import annotations

import json
import logging
import uuid
from abc import ABC
from collections import OrderedDict
from collections.abc import AsyncGenerator as AsyncGeneratorABC
from enum import Enum
from inspect import signature
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)
from weakref import WeakKeyDictionary

from autogen_core.models import (
    CreateResult,
    LLMMessage,
)
from autogen_core.tools import Tool
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from autogen_agentchat.agents import AssistantAgent, BaseChatAgent
from autogen_agentchat.base import Response, TaskResult
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage
from autogen_agentchat.teams import BaseGroupChat
from openinference.instrumentation import (
    TokenCount,
    get_attributes_from_context,
    get_llm_token_count_attributes,
    get_output_attributes,
    safe_json_dumps,
)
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

if TYPE_CHECKING:
    from autogen_ext.models.openai import BaseOpenAIChatCompletionClient

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _WithTracer(ABC):
    def __init__(
        self,
        tracer: trace_api.Tracer,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._tracer = tracer


_MAX_BUFFERED_RUNTIME_MESSAGES = 1024
_runtime_envelope_contexts: "WeakKeyDictionary[Any, OrderedDict[str, context_api.Context]]" = (
    WeakKeyDictionary()
)


def _store_envelope_context(runtime: Any, message_id: str, ctx: context_api.Context) -> None:
    try:
        contexts = _runtime_envelope_contexts.get(runtime)
        if contexts is None:
            contexts = OrderedDict()
            _runtime_envelope_contexts[runtime] = contexts
        contexts[message_id] = ctx
        contexts.move_to_end(message_id)
        while len(contexts) > _MAX_BUFFERED_RUNTIME_MESSAGES:
            contexts.popitem(last=False)
    except TypeError:
        pass


def _pop_envelope_context(runtime: Any, message_id: Any) -> Optional[context_api.Context]:
    if not isinstance(message_id, str):
        return None
    try:
        contexts = _runtime_envelope_contexts.get(runtime)
    except TypeError:
        return None
    return contexts.pop(message_id, None) if contexts is not None else None


def _clear_runtime_contexts() -> None:
    _runtime_envelope_contexts.clear()


class _RuntimeSendMessageWrapper:
    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        message_id = kwargs.get("message_id")
        if message_id is None:
            message_id = str(uuid.uuid4())
            kwargs = {**kwargs, "message_id": message_id}
        _store_envelope_context(instance, message_id, context_api.get_current())
        try:
            return await wrapped(*args, **kwargs)
        finally:
            _pop_envelope_context(instance, message_id)


class _RuntimePublishMessageWrapper:
    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        message_id = kwargs.get("message_id")
        if message_id is None:
            message_id = str(uuid.uuid4())
            kwargs = {**kwargs, "message_id": message_id}
        _store_envelope_context(instance, message_id, context_api.get_current())
        try:
            return await wrapped(*args, **kwargs)
        except BaseException:
            _pop_envelope_context(instance, message_id)
            raise


class _RuntimeProcessEnvelopeWrapper:
    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        envelope = args[0] if args else kwargs.get("message_envelope")
        ctx = _pop_envelope_context(instance, getattr(envelope, "message_id", None))
        if ctx is None:
            return await wrapped(*args, **kwargs)
        token = context_api.attach(ctx)
        try:
            return await wrapped(*args, **kwargs)
        finally:
            context_api.detach(token)


class SafeJSONEncoder(json.JSONEncoder):
    """
    Safely encodes non-JSON-serializable objects.
    """

    def default(self, o: Any) -> Any:
        try:
            return super().default(o)
        except TypeError:
            if hasattr(o, "dict") and callable(o.dict):  # pydantic v1 models, e.g., from Cohere
                return o.dict()
            return repr(o)


def _flatten(mapping: Optional[Mapping[str, Any]]) -> Iterator[Tuple[str, AttributeValue]]:
    if not mapping:
        return
    for key, value in mapping.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            for sub_key, sub_value in _flatten(value):
                yield f"{key}.{sub_key}", sub_value
        elif isinstance(value, list) and any(isinstance(item, Mapping) for item in value):
            for index, sub_mapping in enumerate(value):
                for sub_key, sub_value in _flatten(sub_mapping):
                    yield f"{key}.{index}.{sub_key}", sub_value
        else:
            if isinstance(value, Enum):
                value = value.value
            yield key, value


def _get_input_value(method: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """
    Parses a method call's inputs into a JSON string. Ensures a consistent
    output regardless of whether those inputs are passed as positional or
    keyword arguments.
    """

    # For typical class methods, the corresponding instance of inspect.Signature
    # does not include the self parameter. However, the inspect.Signature
    # instance for __call__ does include the self parameter.
    method_signature = signature(method)
    first_parameter_name = next(iter(method_signature.parameters), None)
    signature_contains_self_parameter = first_parameter_name in ["self"]

    # Filter out kwargs that aren't in the method signature to prevent binding errors
    valid_kwargs = {}
    for param_name, param_value in kwargs.items():
        if param_name in method_signature.parameters:
            valid_kwargs[param_name] = param_value

    bound_arguments = method_signature.bind(
        *(
            [None]  # the value bound to the method's self argument is discarded below, so pass None
            if signature_contains_self_parameter
            else []  # no self parameter, so no need to pass a value
        ),
        *args,
        **valid_kwargs,
    )
    return safe_json_dumps(
        {
            **{
                argument_name: argument_value
                for argument_name, argument_value in bound_arguments.arguments.items()
                if argument_name not in ["self", "kwargs"]
            },
            **bound_arguments.arguments.get("kwargs", {}),
        },
        cls=SafeJSONEncoder,
    )


def _get_input_source(args: Tuple[Any, ...], kwargs: Mapping[str, Any]) -> Optional[str]:
    last_message = None
    if args:
        if (
            len(args) > 0
            and isinstance(args[0], list)
            and len(args[0]) > 0
            and isinstance(args[0][-1], BaseChatMessage)
        ):
            last_message = args[0][-1]

    if kwargs:
        if (
            "messages" in kwargs
            and isinstance(kwargs["messages"], list)
            and len(kwargs["messages"]) > 0
            and isinstance(kwargs["messages"][-1], BaseChatMessage)
        ):
            last_message = kwargs["messages"][-1]

    if last_message:
        if last_message.source == "user":
            return "start"
        else:
            return last_message.source

    return None


_StreamItem = TypeVar("_StreamItem")


def _iter_async_generator_in_context(
    generator: AsyncIterator[_StreamItem],
    ctx: context_api.Context,
) -> AsyncGenerator[_StreamItem, Any]:
    """Drive an async iterator/generator with ``ctx`` attached only per step.

    Never keeps an OTel ``attach`` token alive across ``yield``, so the
    consumer's own session, masking, and baggage remain active between items.
    """
    current_ctx = ctx

    async def _run_step(coro: Awaitable[Any]) -> Any:
        nonlocal current_ctx
        token = context_api.attach(current_ctx)
        try:
            result = await coro
            current_ctx = context_api.get_current()
            return result
        finally:
            context_api.detach(token)

    async def _drive() -> AsyncGenerator[_StreamItem, Any]:
        if isinstance(generator, AsyncGeneratorABC):
            try:
                item = await _run_step(generator.asend(None))
                while True:
                    try:
                        received = yield item
                    except GeneratorExit:
                        await _run_step(generator.aclose())
                        raise
                    except BaseException as exc:
                        item = await _run_step(generator.athrow(exc))
                    else:
                        item = await _run_step(generator.asend(received))
            except StopAsyncIteration:
                return
        else:
            aiter = generator.__aiter__()
            try:
                while True:
                    item = await _run_step(aiter.__anext__())
                    yield item
            except StopAsyncIteration:
                return

    return _drive()


class _AssistantAgentOnMessagesStreamWrapper(_WithTracer):
    def __call__(
        self,
        wrapped: Callable[..., AsyncGenerator[BaseAgentEvent | BaseChatMessage | Response, None]],
        instance: AssistantAgent,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        call_context = context_api.get_current()
        generator = wrapped(*args, **kwargs)
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY, call_context):
            return _iter_async_generator_in_context(generator, call_context)

        tracer = self._tracer
        agent_name = instance.name if instance else "AssistantAgent"
        parent_agent_name = _get_input_source(args, kwargs)

        span_name = f"{agent_name}.on_messages_stream"
        attributes = dict(get_attributes_from_context())
        attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] = OpenInferenceSpanKindValues.AGENT.value
        attributes[SpanAttributes.INPUT_VALUE] = _get_input_value(
            wrapped,
            *args,
            **kwargs,
        )
        attributes[SpanAttributes.GRAPH_NODE_ID] = agent_name
        if parent_agent_name:
            attributes[SpanAttributes.GRAPH_NODE_PARENT_ID] = parent_agent_name

        async def wrapped_generator() -> AsyncGenerator[
            BaseAgentEvent | BaseChatMessage | Response, None
        ]:
            # Start in the call-site context so masking and attributes apply
            # even when the returned stream is first iterated after the block exits.
            token = context_api.attach(call_context)
            try:
                span = tracer.start_span(
                    name=span_name,
                    context=call_context,
                    attributes=attributes,
                )
            finally:
                context_api.detach(token)
            span.set_status(trace_api.StatusCode.OK)
            span_context = trace_api.set_span_in_context(span, call_context)
            inner = _iter_async_generator_in_context(generator, span_context)
            try:
                async for event in inner:
                    yield event
            except GeneratorExit:
                raise
            except BaseException as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            finally:
                try:
                    await inner.aclose()
                finally:
                    span.end()

        return wrapped_generator()


class _BaseChatAgentOnMessagesStreamWrapper(_WithTracer):
    def __call__(
        self,
        wrapped: Callable[..., AsyncGenerator[BaseAgentEvent | BaseChatMessage | Response, None]],
        instance: BaseChatAgent,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        call_context = context_api.get_current()
        generator = wrapped(*args, **kwargs)
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY, call_context):
            return _iter_async_generator_in_context(generator, call_context)

        tracer = self._tracer
        agent_name = instance.name if instance else "BaseChatAgent"

        span_name = f"{agent_name}.on_messages_stream"
        attributes = dict(get_attributes_from_context())
        attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] = OpenInferenceSpanKindValues.AGENT.value
        attributes[SpanAttributes.INPUT_VALUE] = _get_input_value(
            wrapped,
            *args,
            **kwargs,
        )

        async def wrapped_generator() -> AsyncGenerator[
            BaseAgentEvent | BaseChatMessage | Response, None
        ]:
            # Start in the call-site context so masking and attributes apply
            # even when the returned stream is first iterated after the block exits.
            token = context_api.attach(call_context)
            try:
                span = tracer.start_span(
                    name=span_name,
                    context=call_context,
                    attributes=attributes,
                )
            finally:
                context_api.detach(token)
            span.set_status(trace_api.StatusCode.OK)
            span_context = trace_api.set_span_in_context(span, call_context)
            inner = _iter_async_generator_in_context(generator, span_context)
            try:
                async for event in inner:
                    yield event
            except GeneratorExit:
                raise
            except BaseException as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            finally:
                try:
                    await inner.aclose()
                finally:
                    span.end()

        return wrapped_generator()


class _BaseGroupChatRunStreamWrapper(_WithTracer):
    def __call__(
        self,
        wrapped: Callable[..., AsyncGenerator[BaseAgentEvent | BaseChatMessage | TaskResult, None]],
        instance: BaseGroupChat,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        # Capture call-site context before creating the async generator so
        # masking, suppression, and context attributes come from the call site
        # rather than the first __anext__() call.
        call_context = context_api.get_current()

        async def wrapped_generator() -> AsyncGenerator[
            BaseAgentEvent | BaseChatMessage | TaskResult, None
        ]:
            if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY, call_context):
                token = context_api.attach(call_context)
                try:
                    inner_stream = wrapped(*args, **kwargs)
                finally:
                    context_api.detach(token)
                inner = _iter_async_generator_in_context(inner_stream, call_context)
                try:
                    async for res in inner:
                        yield res
                finally:
                    await inner.aclose()
                return

            span_name = f"{instance.__class__.__name__}.run_stream"
            token = context_api.attach(call_context)
            try:
                span = self._tracer.start_span(
                    span_name,
                    context=call_context,
                    attributes=dict(
                        _flatten(
                            {
                                SpanAttributes.OPENINFERENCE_SPAN_KIND: (
                                    OpenInferenceSpanKindValues.CHAIN
                                ),
                                SpanAttributes.INPUT_VALUE: _get_input_value(
                                    wrapped,
                                    *args,
                                    **kwargs,
                                ),
                            }
                        )
                    ),
                    record_exception=False,
                    set_status_on_exception=False,
                )
            finally:
                context_api.detach(token)
            group_chat = instance
            team_id = getattr(group_chat, "_team_id", None)
            participant_names = getattr(group_chat, "_participant_names", None)
            participant_descriptions = getattr(group_chat, "_participant_descriptions", None)

            if team_id:
                span.set_attribute("team_id", team_id)
            if participant_names:
                span.set_attribute("participant_names", participant_names)
            if participant_descriptions:
                span.set_attribute("participant_descriptions", participant_descriptions)

            span_context = trace_api.set_span_in_context(span, call_context)
            inner_gen: Optional[
                AsyncGenerator[BaseAgentEvent | BaseChatMessage | TaskResult, Any]
            ] = None
            try:
                try:
                    token = context_api.attach(span_context)
                    try:
                        inner_stream = wrapped(*args, **kwargs)
                    finally:
                        context_api.detach(token)
                    inner_gen = _iter_async_generator_in_context(inner_stream, span_context)
                    async for res in inner_gen:
                        if isinstance(res, TaskResult):
                            span.set_attributes(dict(get_output_attributes(res)))
                        yield res
                except Exception as exception:
                    span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                    span.record_exception(exception)
                    raise
                span.set_status(trace_api.StatusCode.OK)
            finally:
                try:
                    if inner_gen is not None:
                        await inner_gen.aclose()
                finally:
                    span.end()

        return wrapped_generator()


class _AssistantAgentExecuteToolCallWrapper(_WithTracer):
    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)

        tool_call = kwargs.get("tool_call")
        agent_name = kwargs.get("agent_name", "unknown_agent")
        handoff_tools = kwargs.get("handoff_tools", [])

        if not tool_call or not hasattr(tool_call, "name"):
            return await wrapped(*args, **kwargs)

        tools = []
        if "tools" in kwargs:
            # Old signature (v0.5): tools parameter directly available
            tools = kwargs.get("tools", [])
        elif "workbench" in kwargs:
            # New signature (v0.7): extract tools from workbench
            workbench = kwargs.get("workbench", [])
            for wb in workbench:
                if hasattr(wb, "tools"):
                    tools.extend(wb.tools)
                elif hasattr(wb, "_tools"):
                    tools.extend(wb._tools)

        # Find the actual tool for additional attributes
        all_tools = list(tools) + list(handoff_tools)
        tool = next((t for t in all_tools if hasattr(t, "name") and t.name == tool_call.name), None)

        # If we still didn't find the tool, try to get it from the agent instance
        if tool is None and hasattr(instance, "_tools"):
            agent_tools = getattr(instance, "_tools", [])
            tool = next(
                (t for t in agent_tools if hasattr(t, "name") and t.name == tool_call.name), None
            )

        span_name = f"{agent_name}.{tool_call.name}"
        attributes = dict(get_attributes_from_context())
        attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] = OpenInferenceSpanKindValues.TOOL.value
        attributes[SpanAttributes.TOOL_NAME] = tool_call.name
        if tool_call_id := getattr(tool_call, "id", None):
            attributes[SpanAttributes.TOOL_ID] = tool_call_id

        # Add tool description if available
        if tool and hasattr(tool, "description"):
            attributes[SpanAttributes.TOOL_DESCRIPTION] = tool.description

        # Add input parameters (tool call arguments)
        if hasattr(tool_call, "arguments") and tool_call.arguments:
            attributes[SpanAttributes.TOOL_PARAMETERS] = tool_call.arguments
            attributes[SpanAttributes.INPUT_VALUE] = tool_call.arguments
            attributes[SpanAttributes.INPUT_MIME_TYPE] = OpenInferenceMimeTypeValues.JSON.value

        with self._tracer.start_as_current_span(
            span_name,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                tool_call_result, function_execution_result = await wrapped(*args, **kwargs)
                span.set_status(trace_api.StatusCode.OK)

                # Set output attributes
                if hasattr(function_execution_result, "content"):
                    output_content = function_execution_result.content
                    span.set_attribute(SpanAttributes.OUTPUT_VALUE, output_content)
                    # Determine output MIME type
                    try:
                        # Try to parse as JSON first (using already imported json module)
                        json.loads(output_content)
                        span.set_attribute(
                            SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value
                        )
                    except (json.JSONDecodeError, TypeError):
                        # Fallback to text
                        span.set_attribute(
                            SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.TEXT.value
                        )

                # Set error status if tool execution failed
                is_error = (
                    hasattr(function_execution_result, "is_error")
                    and function_execution_result.is_error
                )
                if is_error:
                    span.set_status(
                        trace_api.Status(trace_api.StatusCode.ERROR, "Tool execution failed")
                    )

                return tool_call_result, function_execution_result

            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise


class _BaseOpenAIChatCompletionClientCreateWrapper(_WithTracer):
    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: BaseOpenAIChatCompletionClient,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            # Filter kwargs even when instrumentation is suppressed to prevent API errors
            method_signature = signature(wrapped)
            valid_kwargs = {}
            for param_name, param_value in kwargs.items():
                if param_name in method_signature.parameters:
                    valid_kwargs[param_name] = param_value
            return await wrapped(*args, **valid_kwargs)

        arguments = _bind_arguments(wrapped, *args, **kwargs)
        span_name = f"{instance.__class__.__name__}.create"

        messages = arguments.get("messages")
        tools = arguments.get("tools")

        # Filter kwargs to only include valid parameters for the wrapped method
        method_signature = signature(wrapped)
        valid_kwargs = {}
        for param_name, param_value in kwargs.items():
            if param_name in method_signature.parameters:
                valid_kwargs[param_name] = param_value

        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: LLM,
                        **dict(_llm_model_name(instance)),
                        **dict(_llm_messages_attributes(messages, "input")),
                        **dict(_get_llm_tool_attributes(tools)),
                        **dict(get_attributes_from_context()),
                    }
                )
            ),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                result = await wrapped(*args, **valid_kwargs)

                span.set_status(trace_api.StatusCode.OK)

                # Extract output attributes and process tool calls in response
                output_attributes = dict(get_output_attributes(result))
                output_message_attributes = dict(_extract_output_message_attributes(result))
                tool_call_attributes = dict(_extract_output_tool_calls(result))
                token_attributes = dict(_extract_token_attributes(result))

                span.set_attributes(
                    dict(
                        _flatten(
                            {
                                **output_attributes,
                                **tool_call_attributes,
                                **token_attributes,
                                **output_message_attributes,
                            }
                        )
                    )
                )

            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
        return result


class _BaseOpenAIChatCompletionClientCreateStreamWrapper(_WithTracer):
    async def __call__(
        self,
        wrapped: Callable[..., AsyncGenerator[Union[str, CreateResult], None]],
        instance: BaseOpenAIChatCompletionClient,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            # Filter kwargs even when instrumentation is suppressed to prevent API errors
            method_signature = signature(wrapped)
            valid_kwargs = {}
            for param_name, param_value in kwargs.items():
                if param_name in method_signature.parameters:
                    valid_kwargs[param_name] = param_value
            async for res in wrapped(*args, **valid_kwargs):
                yield res
            return
        arguments = _bind_arguments(wrapped, *args, **kwargs)
        messages = arguments.get("messages", None)
        tools = arguments.get("tools", None)

        # Filter kwargs to only include valid parameters for the wrapped method
        method_signature = signature(wrapped)
        valid_kwargs = {}
        for param_name, param_value in kwargs.items():
            if param_name in method_signature.parameters:
                valid_kwargs[param_name] = param_value

        span_name = f"{instance.__class__.__name__}.create_stream"
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: LLM,
                        **dict(_llm_model_name(instance)),
                        **dict(_llm_messages_attributes(messages, "input")),
                        **dict(_get_llm_tool_attributes(tools)),
                        **dict(get_attributes_from_context()),
                    }
                )
            ),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                async for res in wrapped(*args, **valid_kwargs):
                    if isinstance(res, CreateResult):
                        # Extract output attributes and process tool calls in response
                        output_attributes = dict(get_output_attributes(res))
                        output_message_attributes = dict(_extract_output_message_attributes(res))
                        tool_call_attributes = dict(_extract_output_tool_calls(res))
                        token_attributes = dict(_extract_token_attributes(res))
                        span.set_attributes(
                            dict(
                                _flatten(
                                    {
                                        **output_attributes,
                                        **tool_call_attributes,
                                        **token_attributes,
                                        **output_message_attributes,
                                    }
                                )
                            )
                        )
                    yield res
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            span.set_status(trace_api.StatusCode.OK)


def _bind_arguments(method: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """
    Bind arguments to a method signature, filtering out invalid kwargs.

    This function is designed to be resilient against upstream API changes
    where parameters are added or removed. It filters out any keyword arguments
    that are not accepted by the method signature before attempting to bind.

    Args:
        method: The method whose signature to bind against
        *args: Positional arguments to bind
        **kwargs: Keyword arguments to bind (will be filtered)

    Returns:
        dict: Bound arguments with defaults applied
    """
    method_signature = signature(method)

    # Filter out kwargs that aren't in the method signature to prevent
    # "unexpected keyword argument" errors when upstream APIs change
    valid_kwargs = {}
    for param_name, param_value in kwargs.items():
        if param_name in method_signature.parameters:
            valid_kwargs[param_name] = param_value

    bound_args = method_signature.bind(*args, **valid_kwargs)
    bound_args.apply_defaults()
    return bound_args.arguments


def _extract_output_message_attributes(result: Any) -> Iterator[Tuple[str, AttributeValue]]:
    """
    Extract message attributes from CreateResult response content.
    """
    if not hasattr(result, "content"):
        return
    content = getattr(result, "content", None)
    # Tool Messages are handled separately
    if isinstance(content, list):
        return
    yield f"{LLM_OUTPUT_MESSAGES}.{0}.{MESSAGE_ROLE}", "assistant"
    yield f"{LLM_OUTPUT_MESSAGES}.{0}.{MESSAGE_CONTENT}", result.content


def _extract_output_tool_calls(result: Any) -> Iterator[Tuple[str, AttributeValue]]:
    """
    Extract tool call attributes from CreateResult response content.
    This handles tool calls that appear in the LLM response (output messages).
    """
    if not hasattr(result, "content"):
        return

    content = getattr(result, "content", None)
    if not isinstance(content, list):
        return

    # Check if content contains FunctionCall objects (tool calls from LLM response)
    tool_calls = []
    for item in content:
        # Check if item is a FunctionCall object by looking for common attributes
        if hasattr(item, "name") and hasattr(item, "arguments") and hasattr(item, "id"):
            tool_calls.append(item)

    if not tool_calls:
        return

    # Process as output message with tool calls (assistant role)
    message_index = 0  # First (and typically only) output message
    yield f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_ROLE}", "assistant"

    for tool_call_index, tool_call in enumerate(tool_calls):
        if hasattr(tool_call, "id") and tool_call.id is not None:
            yield (
                f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}."
                f"{TOOL_CALL_ID}",
                tool_call.id,
            )
        if hasattr(tool_call, "name") and tool_call.name is not None:
            yield (
                f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}."
                f"{TOOL_CALL_FUNCTION_NAME}",
                tool_call.name,
            )
        if hasattr(tool_call, "arguments") and tool_call.arguments is not None:
            # Arguments should be JSON string
            arguments_json = tool_call.arguments
            if not isinstance(arguments_json, str):
                arguments_json = safe_json_dumps(arguments_json)
            yield (
                f"{LLM_OUTPUT_MESSAGES}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}."
                f"{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                arguments_json,
            )


def _extract_token_attributes(res: Any) -> "Mapping[str, AttributeValue]":
    attributes: Dict[str, AttributeValue] = {}
    if not hasattr(res, "usage"):
        return attributes
    if usage := res.usage:
        token_count = TokenCount(
            prompt=usage.prompt_tokens,
            completion=usage.completion_tokens,
            total=usage.prompt_tokens + usage.completion_tokens,
        )
        return get_llm_token_count_attributes(token_count)
    return attributes


def _get_llm_tool_attributes(
    tools: Optional["Sequence[Tool]"],
) -> "Mapping[str, AttributeValue]":
    attributes: Dict[str, AttributeValue] = {}
    if not isinstance(tools, Sequence):
        return {}
    for tool_index, tool in enumerate(tools):
        if not isinstance(tool, Tool):
            continue

        # Extract tool schema
        if isinstance(tool_json_schema := getattr(tool, "schema"), str):
            attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}"] = tool_json_schema
        elif isinstance(tool_json_schema, dict):
            attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}"] = safe_json_dumps(
                tool_json_schema
            )
        elif tool_json_schema is not None:
            # Handle other schema formats by trying to serialize them
            try:
                attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}"] = safe_json_dumps(
                    tool_json_schema
                )
            except Exception:
                # If serialization fails, convert to string as fallback
                attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}"] = str(tool_json_schema)

    return attributes


def _llm_model_name(
    instance: BaseOpenAIChatCompletionClient,
) -> "Mapping[str, AttributeValue]":
    attributes: Dict[str, AttributeValue] = {}
    if not instance:
        return attributes
    if hasattr(instance, "_resolved_model"):
        model_name = getattr(instance, "_resolved_model", "")
        attributes[SpanAttributes.LLM_MODEL_NAME] = model_name
    elif model_info := getattr(instance, "model_info", None):
        if model_name := model_info.get("family"):
            attributes[SpanAttributes.LLM_MODEL_NAME] = model_name
    return attributes


def _llm_messages_attributes(
    messages: Optional["Sequence[LLMMessage]"],
    message_type: Literal["input", "output"],
) -> Iterator[Tuple[str, AttributeValue]]:
    base_key = LLM_INPUT_MESSAGES if message_type == "input" else LLM_OUTPUT_MESSAGES
    if not isinstance(messages, Sequence):
        return
    for message_index, message in enumerate(messages):
        # Determine role based on message type
        role = None
        if hasattr(message, "type"):
            if message.type == "SystemMessage":
                role = "developer"
            elif message.type == "UserMessage":
                role = "user"
            elif message.type == "AssistantMessage":
                role = "assistant"
            elif message.type == "FunctionExecutionResultMessage":
                role = "function"
        if role is None:
            continue
        yield f"{base_key}.{message_index}.{MESSAGE_ROLE}", role

        # SystemMessage and UserMessage: content is str or list
        if message.type in ("SystemMessage", "UserMessage"):
            content = getattr(message, "content", None)
            if content is not None:
                # If content is not a primitive, serialize it
                if not isinstance(content, (str, bool, int, float, bytes, type(None))):
                    content = safe_json_dumps(content)
                yield f"{base_key}.{message_index}.{MESSAGE_CONTENT}", content

        # AssistantMessage: content is str or list[FunctionCall], may have thought
        elif message.type == "AssistantMessage":
            content = getattr(message, "content", None)
            if content is not None:
                # If content is a list, check if it contains FunctionCall objects for tool calls
                if isinstance(content, list):
                    # Check if this is a list of FunctionCall objects (tool calls)
                    tool_calls = []
                    other_content = []

                    for item in content:
                        # Check if item is a FunctionCall object by looking for common attributes
                        if (
                            hasattr(item, "name")
                            and hasattr(item, "arguments")
                            and hasattr(item, "id")
                        ):
                            # This looks like a FunctionCall object
                            tool_calls.append(item)
                        else:
                            other_content.append(item)

                    # If we found tool calls, extract their attributes
                    if tool_calls:
                        for tool_call_index, tool_call in enumerate(tool_calls):
                            if hasattr(tool_call, "id") and tool_call.id is not None:
                                yield (
                                    f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}."
                                    f"{TOOL_CALL_ID}",
                                    tool_call.id,
                                )
                            if hasattr(tool_call, "name") and tool_call.name is not None:
                                yield (
                                    f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}."
                                    f"{TOOL_CALL_FUNCTION_NAME}",
                                    tool_call.name,
                                )
                            if hasattr(tool_call, "arguments") and tool_call.arguments is not None:
                                # Arguments should be JSON string
                                arguments_json = tool_call.arguments
                                if not isinstance(arguments_json, str):
                                    arguments_json = safe_json_dumps(arguments_json)
                                yield (
                                    f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}."
                                    f"{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                                    arguments_json,
                                )

                    # Handle any other content that's not tool calls
                    if other_content:
                        serialized_content = [
                            item
                            if isinstance(item, (str, bool, int, float, bytes, type(None)))
                            else safe_json_dumps(item)
                            for item in other_content
                        ]
                        if serialized_content:
                            yield (
                                f"{base_key}.{message_index}.{MESSAGE_CONTENT}",
                                safe_json_dumps(serialized_content),
                            )

                    # If no tool calls were found, serialize the entire list
                    elif not tool_calls:
                        serialized_content = [
                            item
                            if isinstance(item, (str, bool, int, float, bytes, type(None)))
                            else safe_json_dumps(item)
                            for item in content
                        ]
                        yield (
                            f"{base_key}.{message_index}.{MESSAGE_CONTENT}",
                            safe_json_dumps(serialized_content),
                        )
                else:
                    # Content is a single item
                    if not isinstance(content, (str, bool, int, float, bytes, type(None))):
                        content = safe_json_dumps(content)
                    yield f"{base_key}.{message_index}.{MESSAGE_CONTENT}", content

            # thought
            thought = getattr(message, "thought", None)
            if thought is not None:
                yield f"{base_key}.{message_index}.thought", thought

        # FunctionExecutionResultMessage: content is list[FunctionExecutionResult]
        elif message.type == "FunctionExecutionResultMessage":
            content = getattr(message, "content", None)
            if isinstance(content, list):
                # First yield the message role
                yield f"{base_key}.{message_index}.message.role", "function"

                # Then yield the function results
                for func_index, func_result in enumerate(content):
                    # Create a function object with all attributes
                    function_obj = {}

                    name = getattr(func_result, "name", None)
                    if name is not None:
                        function_obj["name"] = name

                    func_content = getattr(func_result, "content", None)
                    if func_content is not None:
                        if not isinstance(func_content, (str, bool, int, float, bytes, type(None))):
                            func_content = safe_json_dumps(func_content)
                        function_obj["content"] = func_content

                    call_id = getattr(func_result, "call_id", None)
                    if call_id is not None:
                        function_obj["call_id"] = call_id

                    is_error = getattr(func_result, "is_error", None)
                    if is_error is not None:
                        function_obj["is_error"] = is_error

                    # Yield the complete function object
                    yield (
                        f"{base_key}.{message_index}.function.{func_index}",
                        safe_json_dumps(function_obj),
                    )


def _get_attribute(obj: Any, attr_name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(attr_name, default)
    return getattr(obj, attr_name, default)


INPUT_VALUE = SpanAttributes.INPUT_VALUE
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
JSON = OpenInferenceMimeTypeValues.JSON.value
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
LLM = OpenInferenceSpanKindValues.LLM.value
LLM_TOOLS = SpanAttributes.LLM_TOOLS
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA
TOOL_NAME = SpanAttributes.TOOL_NAME
TOOL_DESCRIPTION = SpanAttributes.TOOL_DESCRIPTION
TOOL_PARAMETERS = SpanAttributes.TOOL_PARAMETERS
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
MESSAGE_CONTENT_IMAGE = MessageContentAttributes.MESSAGE_CONTENT_IMAGE
IMAGE_URL = ImageAttributes.IMAGE_URL
