from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum
from inspect import signature
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
)

from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import (
    REDACTED_VALUE,
    OITracer,
    TraceConfig,
    get_attributes_from_context,
    get_current_trace_config,
    get_input_attributes,
    get_output_attributes,
    safe_json_dumps,
)
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

if TYPE_CHECKING:
    from crewai import Flow

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Contextvar used to coordinate between the sync Flow.kickoff wrapper and the
# async Flow.kickoff_async wrapper.  When the sync wrapper creates the FLOW span
# BEFORE calling asyncio.run(), it stores the flow_id so that the async wrapper
# (which is called inside asyncio.run()) can skip creating a duplicate span for
# that specific flow while still creating spans for any nested flows.
_flow_span_in_progress: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "_oi_flow_span_in_progress", default=None
)

# Contextvar used to suppress the internal Flow span created by Agent.kickoff()
# when it internally spins up a Flow. Set to True while an _AgentKickoffWrapper
# span is active so that Flow spans don't double-wrap standalone agent calls.
_agent_kickoff_active: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_oi_agent_kickoff_active", default=False
)

# Holds the id() of the tool instance whose run span is currently open on this
# context. A tool's ``run`` may delegate to ``BaseTool.run`` (e.g. via
# ``super().run()``) and both are wrapped, which would emit two spans for the
# one invocation. The inner wrapper skips span creation only when re-entered for
# the *same* instance, so a tool whose body legitimately calls another tool's
# ``run`` still gets its own span.
#
# Being a ContextVar, the guard is scoped to the running task/thread. If a tool's
# run were dispatched to a different thread, the delegation would not be de-duped
# there; the fallout is at worst one duplicate span, never a dropped one.
_tool_run_instance: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "_oi_tool_run_instance", default=None
)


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


def _hides_inputs(tracer: Any) -> bool:
    config = getattr(tracer, "_self_config", None)
    if not isinstance(config, TraceConfig):
        return False
    return bool(get_current_trace_config(config).hide_inputs)


# Fields of CrewAI's result objects that repeat what went into the call: the
# interpolated task description and expected output, the task name (which falls back
# to the description), a summary of the description, the agent's interpolated role,
# and the LLM messages, which hold the system prompt and the user's input.
_RESULT_INPUT_FIELDS = (
    "description",
    "expected_output",
    "name",
    "summary",
    "agent",
    "agent_role",
    "messages",
)

_RESULT_TYPES = ("TaskOutput", "CrewOutput", "LiteAgentOutput")


def _is_crewai_result(value: Any) -> bool:
    value_type = type(value)
    return value_type.__name__ in _RESULT_TYPES and value_type.__module__.startswith("crewai.")


def _without_input_fields(result: Any) -> Any:
    # Only the result object's own fields and those of a crew's task outputs are
    # dropped; the application's structured output (`pydantic`, `json_dict`) is kept.
    if not isinstance(result, Mapping):
        return result
    trimmed = {key: value for key, value in result.items() if key not in _RESULT_INPUT_FIELDS}
    tasks_output = trimmed.get("tasks_output")
    if isinstance(tasks_output, list):
        trimmed["tasks_output"] = [_without_input_fields(task) for task in tasks_output]
    return trimmed


def _get_output_attributes(response: Any, hide_inputs: bool) -> Dict[str, AttributeValue]:
    """
    Output attributes for a CrewAI result. `TaskOutput`, `CrewOutput` and
    `LiteAgentOutput` repeat the call's inputs, so when inputs are hidden those
    fields are left out of `output.value`. Any other value is recorded as it is.
    """
    if hide_inputs and _is_crewai_result(response):
        try:
            dumped = response.model_dump(mode="json")
        except Exception:
            logger.debug("Failed to serialize CrewAI output", exc_info=True)
            return dict(get_output_attributes(REDACTED_VALUE))
        return dict(
            get_output_attributes(
                _without_input_fields(dumped), mime_type=OpenInferenceMimeTypeValues.JSON
            )
        )
    return dict(get_output_attributes(response))


def _get_agent_role(agent: Any, hide_inputs: bool = False) -> str:
    """
    The agent's role for span names and graph nodes. CrewAI interpolates kickoff inputs
    into the role, so when inputs are hidden the role template it started from is used.
    """
    role = getattr(agent, "role", None)
    if hide_inputs:
        original_role = getattr(agent, "_original_role", None)
        if isinstance(original_role, str) and original_role:
            role = original_role
    return str(role or "").strip()


def _serialize_tool_input(tool: Any) -> Any:
    # Record only what identifies the tool. `str(tool)` and `model_dump()` print every
    # field of the tool, including credentials such as an `api_key` held on the tool.
    name = getattr(tool, "name", None)
    if name is None:
        return type(tool).__name__
    serialized_tool: Dict[str, Any] = {"name": str(name)}
    description = getattr(tool, "description", None)
    if description:
        serialized_tool["description"] = str(description)
    return serialized_tool


def _serialize_agent_input(agent: Any) -> Dict[str, Any]:
    # An allowlist rather than `model_dump()`: agents carry credentials in fields such as
    # `mcps` (server headers and env), `embedder` (API keys) and fields that applications
    # add on their own Agent subclasses, none of which belongs in a span.
    serialized_agent: Dict[str, Any] = {
        "role": str(getattr(agent, "role", "") or ""),
        "goal": str(getattr(agent, "goal", "") or ""),
        "backstory": str(getattr(agent, "backstory", "") or ""),
        "verbose": bool(getattr(agent, "verbose", False)),
        "allow_delegation": bool(getattr(agent, "allow_delegation", False)),
        "max_iter": getattr(agent, "max_iter", None),
        "max_rpm": getattr(agent, "max_rpm", None),
    }

    agent_id = getattr(agent, "id", None)
    if agent_id is not None:
        serialized_agent["id"] = str(agent_id)

    agent_key = getattr(agent, "key", None)
    if agent_key is not None:
        serialized_agent["key"] = str(agent_key)

    tools = getattr(agent, "tools", None)
    if isinstance(tools, (list, tuple)):
        serialized_agent["tools"] = [_serialize_tool_input(tool) for tool in tools]

    return serialized_agent


def _serialize_input_argument(argument_name: str, argument_value: Any) -> Any:
    if argument_value is None:
        return argument_value

    if argument_name == "tools" and isinstance(argument_value, (list, tuple)):
        return [_serialize_tool_input(tool) for tool in argument_value]

    if argument_name != "agent":
        return argument_value

    if not all(hasattr(argument_value, attr) for attr in ("role", "goal", "backstory")):
        return argument_value

    try:
        return _serialize_agent_input(argument_value)
    except Exception:
        logger.debug("Failed to serialize CrewAI agent input", exc_info=True)
        return {"role": str(getattr(argument_value, "role", "") or "")}


def _flatten(mapping: Optional[Mapping[str, Any]]) -> Iterator[Tuple[str, AttributeValue]]:
    if not mapping:
        return
    for key, value in mapping.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            for sub_key, sub_value in _flatten(value):
                yield f"{key}.{sub_key}", sub_value
        elif isinstance(value, List) and any(isinstance(item, Mapping) for item in value):
            for index, sub_mapping in enumerate(value):
                for sub_key, sub_value in _flatten(sub_mapping):
                    yield f"{key}.{index}.{sub_key}", sub_value
        elif isinstance(value, List) and any(isinstance(item, str) for item in value):
            value = ", ".join(map(str, value))
        else:
            if isinstance(value, Enum):
                value = value.value
            yield key, value


def _get_input_value(method: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """
    Parses a method call's inputs into a JSON string. Ensures a consistent
    output regardless of whether the those inputs are passed as positional or
    keyword arguments.
    """

    # For typical class methods, the corresponding instance of inspect.Signature
    # does not include the self parameter. However, the inspect.Signature
    # instance for __call__ does include the self parameter.
    method_signature = signature(method)
    first_parameter_name = next(iter(method_signature.parameters), None)
    signature_contains_self_parameter = first_parameter_name in ["self"]
    bound_arguments = method_signature.bind(
        *(
            [None]  # the value bound to the method's self argument is discarded below, so pass None
            if signature_contains_self_parameter
            else []  # no self parameter, so no need to pass a value
        ),
        *args,
        **kwargs,
    )
    serialized_arguments = {
        argument_name: _serialize_input_argument(argument_name, argument_value)
        for argument_name, argument_value in bound_arguments.arguments.items()
        if argument_name not in ["self", "kwargs"]
    }
    return safe_json_dumps(
        {
            **serialized_arguments,
            **{
                argument_name: _serialize_input_argument(argument_name, argument_value)
                for argument_name, argument_value in (
                    bound_arguments.arguments.get("kwargs", {}).items()
                )
            },
        },
        cls=SafeJSONEncoder,
    )


def _get_crew_name(crew: Any) -> str:
    """Generate a meaningful crew name for span naming."""
    # First try to use crew.name attribute (user-friendly name)
    if hasattr(crew, "name") and crew.name and crew.name.strip():
        crew_name = str(crew.name).strip()
        # If it's not just the default "crew", use it
        if crew_name.lower() != "crew":
            return crew_name

    # Fallback to Crew with ID
    if hasattr(crew, "id") and crew.id is not None:
        return f"Crew_{str(crew.id)}"

    # Final fallback
    return "Crew"


def _get_flow_name(flow: Any, hide_inputs: bool = False) -> str:
    """Generate a meaningful flow name for span naming."""
    # First try to use flow.name attribute (user-friendly name)
    if hasattr(flow, "name") and flow.name and flow.name.strip():
        flow_name = str(flow.name).strip()
        # If it's not just the default "flow", use it
        if flow_name.lower() != "flow":
            return flow_name

    # CrewAI takes the flow id from an `id` kickoff input, so it names the span only
    # when inputs are recorded.
    if hide_inputs:
        return type(flow).__name__

    # Fallback to Flow with ID
    if hasattr(flow, "flow_id") and flow.flow_id is not None:
        return f"Flow_{str(flow.flow_id)}"

    # Final fallback
    return "Flow"


def _get_flow_method_type(flow: Any, method_name: Any) -> str:
    methods = getattr(flow, "_methods", None)
    if isinstance(methods, Mapping):
        method = methods.get(method_name)
        method_type = type(method).__name__
        if method_type == "StartMethod":
            return "start"
        if method_type == "RouterMethod":
            return "router"
        if method_type == "ListenMethod":
            return "listen"

    actual_method = getattr(flow, str(method_name), None)
    if actual_method is None:
        return "unknown"
    if getattr(actual_method, "__is_start_method__", False):
        return "start"
    if getattr(actual_method, "__is_router__", False):
        return "router"
    return "listen"


def _get_tool_span_name(instance: Any, wrapped: Callable[..., Any]) -> str:
    """Generate a meaningful tool span name including tool name."""
    base_method = wrapped.__name__

    # Try to get the tool name from instance
    if instance and hasattr(instance, "name"):
        tool_name = getattr(instance, "name", None)
        if tool_name:
            return f"{tool_name}.{str(base_method)}"

    # Fallback to original naming if no tool name available
    if instance:
        return f"{instance.__class__.__name__}.{str(base_method)}"
    else:
        return str(base_method)


def _get_execute_core_span_name(
    instance: Any, wrapped: Callable[..., Any], agent: Any, hide_inputs: bool = False
) -> str:
    """Generate a meaningful task span name using agent role."""
    base_method = wrapped.__name__

    if not instance:
        return str(base_method)

    agent_role = _get_agent_role(agent, hide_inputs)
    task_name = str(getattr(instance, "name", "") or "").strip()

    if agent_role and task_name:
        return f"{agent_role}.{task_name}.{base_method}"
    if agent_role:
        return f"{agent_role}.{base_method}"
    if instance:
        return f"{instance.__class__.__name__}.{base_method}"
    return base_method


def _find_parent_agent(
    current_role: str, agents: List[Any], hide_inputs: bool = False
) -> Optional[str]:
    for i, a in enumerate(agents):
        if a.role == current_role and i != 0:
            parent_agent = agents[i - 1]
            if parent_agent.role:
                return _get_agent_role(parent_agent, hide_inputs)
    return None


def _log_span_event(event_name: str, attributes: Dict[str, Any]) -> None:
    """Add a structured event with flattened attributes to the current active span."""
    span = trace_api.get_current_span()
    if not (span and span.is_recording()):
        return

    flattened_attributes = dict(_flatten(attributes))
    span.add_event(event_name, flattened_attributes)

    prefixed_attributes = {
        f"{event_name}.{key}": value for key, value in flattened_attributes.items()
    }
    span.set_attributes(prefixed_attributes)


class _ExecuteCoreWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        # Enhanced task naming - use meaningful agent role instead of generic "Task._execute_core"
        agent = args[0] if args else kwargs.get("agent")
        hide_inputs = _hides_inputs(self._tracer)
        span_name = _get_execute_core_span_name(instance, wrapped, agent, hide_inputs)
        input_value = _get_input_value(wrapped, *args, **kwargs)
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(_flatten({OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT})),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attributes(
                dict(get_input_attributes(input_value, mime_type=OpenInferenceMimeTypeValues.JSON))
            )
            span.set_attribute("task_key", instance.key)
            span.set_attribute("task_id", str(instance.id))
            task_name = getattr(instance, "name", None)
            if task_name is not None:
                span.set_attribute("task_name", task_name)

            agent = args[0] if args else None
            # Conditionally set attributes for the agent, crew, and task
            if agent:
                span.set_attribute(
                    SpanAttributes.GRAPH_NODE_ID, _get_agent_role(agent, hide_inputs)
                )
                crew = agent.crew
                if crew:
                    span.set_attribute("crew_key", crew.key)
                    span.set_attribute("crew_id", str(crew.id))

                    # Find the current agent, the previous agent is the parent node
                    parent_agent_role = _find_parent_agent(agent.role, crew.agents, hide_inputs)
                    if parent_agent_role:
                        span.set_attribute(SpanAttributes.GRAPH_NODE_PARENT_ID, parent_agent_role)

                    if crew.share_crew and not hide_inputs:
                        span.set_attribute("formatted_description", instance.description)
                        span.set_attribute("formatted_expected_output", instance.expected_output)

            # Run the wrapped function, and capture errors before re-raising
            try:
                response = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise

            span.set_status(trace_api.StatusCode.OK)
            span.set_attributes(_get_output_attributes(response, hide_inputs))
            span.set_attributes(dict(get_attributes_from_context()))
        return response


class _ExecuteWithoutTimeoutContextDescriptor:
    """Descriptor placed on Agent._execute_without_timeout (class patch, no instance mutation).

    Each access to self._execute_without_timeout (e.g. in executor.submit(...)) runs
    __get__ in the calling thread, captures contextvars, and returns a callable that
    runs the original method in that context when invoked in the worker thread.
    Concurrency-safe and aligned with wrapt's "patch the class with a descriptor"
    guidance (see wrap_object_attribute in wrapt/patches.py).
    """

    def __init__(self, original: Any) -> None:
        self._original = original

    def __get__(self, instance: Any, owner: Any) -> Any:
        if instance is None:
            return self
        ctx = contextvars.copy_context()
        caller_thread_id = threading.get_ident()
        bound = self._original.__get__(instance, owner)

        def run_in_context(*args: Any, **kwargs: Any) -> Any:
            # Called on the thread that looked the method up, the method runs in the
            # caller's own context, so ContextVar changes it makes stay visible to the
            # caller. Only a call on another thread needs the copied context.
            if threading.get_ident() == caller_thread_id:
                return bound(*args, **kwargs)
            return ctx.run(bound, *args, **kwargs)

        return run_in_context


class _ContextPropagatingThreadPoolExecutor(ThreadPoolExecutor):
    """
    Stands in for `ThreadPoolExecutor` in CrewAI modules whose pool threads run
    instrumented code (an in-loop `Flow.kickoff`, parallel native tool calls). Each
    submitted call runs in a copy of the submitting thread's context, so
    `suppress_tracing`, `using_trace_config` and the active span carry over.
    """

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> "Future[Any]":
        ctx = contextvars.copy_context()
        return super().submit(ctx.run, fn, *args, **kwargs)


def _create_chunk_generator_in_context(
    wrapped: Callable[..., Any],
    instance: Any,
    args: Tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    """
    Wraps CrewAI's `create_chunk_generator(state, run_func, output_holder)`, which runs
    `run_func` (the streaming `kickoff`) on a new thread once the caller starts
    iterating. `run_func` runs in the context of the `kickoff(stream=True)` call.
    """
    ctx = contextvars.copy_context()

    def in_context(run_func: Callable[..., Any]) -> Callable[..., Any]:
        def run_in_context(*run_args: Any, **run_kwargs: Any) -> Any:
            return ctx.run(run_func, *run_args, **run_kwargs)

        return run_in_context

    if len(args) >= 2 and callable(args[1]):
        args = (args[0], in_context(args[1]), *args[2:])
    elif callable(kwargs.get("run_func")):
        kwargs = {**kwargs, "run_func": in_context(kwargs["run_func"])}
    return wrapped(*args, **kwargs)


class _CrewKickoffWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        # Enhanced crew naming - use meaningful crew name instead of generic "Crew.kickoff"
        crew_name = _get_crew_name(instance)
        span_name = f"{crew_name}.kickoff"
        with self._tracer.start_as_current_span(
            span_name,
            record_exception=False,
            set_status_on_exception=False,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN,
                    }
                )
            ),
        ) as span:
            crew = instance
            inputs = kwargs.get("inputs", None) or (args[0] if args else None)
            hide_inputs = _hides_inputs(self._tracer)

            if inputs is not None:
                span.set_attributes(dict(get_input_attributes(inputs)))
                # Extract Kickoff ID (Only available when using CrewAI AMP API)
                if isinstance(inputs, dict) and "id" in inputs and not hide_inputs:
                    span.set_attribute("kickoff_id", str(inputs["id"]))

            span.set_attribute("crew_key", crew.key)
            span.set_attribute("crew_id", str(crew.id))
            if not hide_inputs:
                span.set_attribute("crew_inputs", json.dumps(inputs) if inputs else "")
            span.set_attribute(
                "crew_agents",
                json.dumps(
                    [
                        {
                            "key": agent.key,
                            "id": str(agent.id),
                            "role": _get_agent_role(agent, hide_inputs),
                            # CrewAI interpolates kickoff inputs into the goal and backstory.
                            **(
                                {}
                                if hide_inputs
                                else {"goal": agent.goal, "backstory": agent.backstory}
                            ),
                            "verbose?": agent.verbose,
                            "max_iter": agent.max_iter,
                            "max_rpm": agent.max_rpm,
                            "delegation_enabled": agent.allow_delegation,
                            "tools_names": [tool.name.casefold() for tool in agent.tools or []],
                        }
                        for agent in crew.agents
                    ]
                ),
            )
            span.set_attribute(
                "crew_tasks",
                json.dumps(
                    [
                        {
                            "id": str(task.id),
                            # CrewAI interpolates kickoff inputs into the task text.
                            **(
                                {}
                                if hide_inputs
                                else {
                                    "description": task.description,
                                    "expected_output": task.expected_output,
                                }
                            ),
                            "async_execution?": task.async_execution,
                            "human_input?": task.human_input,
                            "agent_role": _get_agent_role(task.agent, hide_inputs)
                            if task.agent
                            else "None",
                            "agent_key": task.agent.key if task.agent else None,
                            "context": None
                            if hide_inputs
                            else [task.description for task in task.context]
                            if isinstance(task.context, list)
                            else None,
                            "tools_names": [tool.name.casefold() for tool in task.tools or []],
                        }
                        for task in crew.tasks
                    ]
                ),
            )
            try:
                crew_output = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            span.set_status(trace_api.StatusCode.OK)

            span.set_attributes(_get_output_attributes(crew_output, hide_inputs))
            span.set_attributes(dict(get_attributes_from_context()))
        return crew_output


class _FlowKickoffWrapper:
    """Sync wrapper for Flow.kickoff().

    Creates the FLOW CHAIN span *before* ``asyncio.run()`` is invoked so that
    the span lives in the calling thread's context for the entire duration of
    the synchronous call.  It sets ``_flow_span_in_progress`` so the inner
    async wrapper (``_FlowKickoffAsyncWrapper``) knows to skip creating a
    duplicate span.
    """

    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Flow[Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        if _agent_kickoff_active.get():
            return wrapped(*args, **kwargs)
        # CrewAI 1.x AgentExecutor subclasses Flow internally to drive task
        # execution; it sets suppress_flow_events=True to opt out of CrewAI's
        # own event emission. Use the same signal to skip our spans so we don't
        # emit dozens of internal node CHAIN spans per task.
        if getattr(instance, "suppress_flow_events", False):
            return wrapped(*args, **kwargs)
        hide_inputs = _hides_inputs(self._tracer)
        flow_name = _get_flow_name(instance, hide_inputs)
        span_name = f"{flow_name}.kickoff"
        with self._tracer.start_as_current_span(
            span_name,
            record_exception=False,
            set_status_on_exception=False,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN,
                    }
                )
            ),
        ) as span:
            flow = instance
            inputs = kwargs.get("inputs", None) or (args[0] if args else None)

            if inputs is not None:
                span.set_attributes(dict(get_input_attributes(inputs)))
                if isinstance(inputs, dict) and "id" in inputs and not hide_inputs:
                    span.set_attribute("kickoff_id", str(inputs["id"]))

            if not hide_inputs:
                span.set_attribute("flow_id", str(flow.flow_id))
                span.set_attribute("flow_inputs", json.dumps(inputs) if inputs else "")

            # Signal to the async wrapper that the span already exists for this flow.
            # Store the flow_id (not a plain boolean) so that nested flows with different
            # flow_ids still get their own spans.
            token = _flow_span_in_progress.set(str(flow.flow_id))
            try:
                flow_output = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            finally:
                _flow_span_in_progress.reset(token)

            span.set_status(trace_api.StatusCode.OK)
            span.set_attributes(_get_output_attributes(flow_output, hide_inputs))
            span.set_attributes(dict(get_attributes_from_context()))
        return flow_output


class _FlowKickoffAsyncWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Flow[Any],
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)
        if _agent_kickoff_active.get():
            return await wrapped(*args, **kwargs)
        if getattr(instance, "suppress_flow_events", False):
            return await wrapped(*args, **kwargs)
        # When called from the sync Flow.kickoff() wrapper via asyncio.run(),
        # the FLOW span was already created in the calling thread's context and
        # propagated into this task via contextvars.  Skip creating a duplicate
        # only for this specific flow (matched by flow_id); nested flows with a
        # different flow_id still get their own span.
        if _flow_span_in_progress.get() == str(instance.flow_id):
            return await wrapped(*args, **kwargs)
        # Enhanced flow naming - use meaningful flow name instead of generic "Flow.kickoff"
        hide_inputs = _hides_inputs(self._tracer)
        flow_name = _get_flow_name(instance, hide_inputs)
        span_name = f"{flow_name}.kickoff"
        with self._tracer.start_as_current_span(
            span_name,
            record_exception=False,
            set_status_on_exception=False,
            attributes=dict(
                _flatten(
                    {
                        OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN,
                    }
                )
            ),
        ) as span:
            flow = instance
            inputs = kwargs.get("inputs", None) or (args[0] if args else None)

            if inputs is not None:
                span.set_attributes(dict(get_input_attributes(inputs)))
                # Extract Kickoff ID (Only available when using CrewAI AMP API)
                if isinstance(inputs, dict) and "id" in inputs and not hide_inputs:
                    span.set_attribute("kickoff_id", str(inputs["id"]))

            if not hide_inputs:
                span.set_attribute("flow_id", str(flow.flow_id))
                span.set_attribute("flow_inputs", json.dumps(inputs) if inputs else "")

            try:
                flow_output = await wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise
            span.set_status(trace_api.StatusCode.OK)

            span.set_attributes(_get_output_attributes(flow_output, hide_inputs))
            span.set_attributes(dict(get_attributes_from_context()))
        return flow_output


class _FlowExecuteMethodWrapper:
    """Async wrapper for Flow._execute_method().

    Creates a CHAIN span for each individual flow node (start, listen, router)
    so users can see which nodes ran, their outputs, and their timings.
    """

    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return await wrapped(*args, **kwargs)
        if _agent_kickoff_active.get():
            return await wrapped(*args, **kwargs)
        if getattr(instance, "suppress_flow_events", False):
            return await wrapped(*args, **kwargs)

        # args = (method_name, method, *original_method_args)
        method_name = args[0] if args else kwargs.get("method_name", "unknown")
        node_type = _get_flow_method_type(instance, method_name)

        hide_inputs = _hides_inputs(self._tracer)
        flow_name = _get_flow_name(instance, hide_inputs)
        span_name = f"{flow_name}.{method_name}"
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(_flatten({OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN})),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("flow.node.name", str(method_name))
            span.set_attribute("flow.node.type", node_type)
            try:
                response = await wrapped(*args, **kwargs)
            except Exception as exc:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exc)))
                span.record_exception(exc)
                raise
            span.set_status(trace_api.StatusCode.OK)
            # response is tuple[Any, str | None] — first element is the actual result
            node_result = response[0] if isinstance(response, tuple) else response
            if node_result is not None:
                span.set_attributes(_get_output_attributes(node_result, hide_inputs))
            span.set_attributes(dict(get_attributes_from_context()))
        return response


class _AgentKickoffWrapper:
    """Sync wrapper for Agent.kickoff().

    Creates an AGENT span for standalone agent invocations (outside a Crew).
    """

    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        hide_inputs = _hides_inputs(self._tracer)
        role = _get_agent_role(instance, hide_inputs)
        span_name = f"{role}.kickoff" if role else "Agent.kickoff"
        input_value = _get_input_value(wrapped, *args, **kwargs)
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(_flatten({OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT})),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attributes(
                dict(get_input_attributes(input_value, mime_type=OpenInferenceMimeTypeValues.JSON))
            )
            if role:
                span.set_attribute(SpanAttributes.GRAPH_NODE_ID, role)
            if getattr(instance, "goal", None) and not hide_inputs:
                span.set_attribute("agent.goal", str(instance.goal))
            if getattr(instance, "backstory", None) and not hide_inputs:
                span.set_attribute("agent.backstory", str(instance.backstory))
            if getattr(instance, "tools", None):
                try:
                    span.set_attribute(
                        "agent.tools",
                        json.dumps([t.name for t in instance.tools if hasattr(t, "name")]),
                    )
                except Exception:
                    pass
            token = _agent_kickoff_active.set(True)
            try:
                response = wrapped(*args, **kwargs)
            except Exception as exc:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exc)))
                span.record_exception(exc)
                raise
            finally:
                _agent_kickoff_active.reset(token)
            span.set_status(trace_api.StatusCode.OK)
            span.set_attributes(_get_output_attributes(response, hide_inputs))
            span.set_attributes(dict(get_attributes_from_context()))
        return response


class _LongTermMemorySaveWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        attributes: Dict[str, Any] = {}
        try:
            start_time = time.time()
            response = wrapped(*args, **kwargs)
            save_time_ms = (time.time() - start_time) * 1000

            if args is not None:
                item = args[0]
                attributes.update(
                    {
                        "agent_role": getattr(item, "agent", None),
                        "value": getattr(item, "task", None),
                        "expected_output": getattr(item, "expected_output", None),
                        "datetime": getattr(item, "datetime", None),
                        "quality": getattr(item, "quality", None),
                        "metadata": getattr(item, "metadata", None),
                        "source_type": "long_term_memory",
                        "save_time_ms": save_time_ms,
                    }
                )
        except Exception as exception:
            attributes.update(
                {
                    "agent_role": getattr(item, "agent", None),
                    "value": getattr(item, "task", None),
                    "metadata": getattr(item, "metadata", None),
                    "error": str(exception),
                    "source_type": "long_term_memory",
                }
            )
            raise

        _log_span_event("long_term_memory.save", attributes)
        return response


class _LongTermMemorySearchWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        attributes: Dict[str, Any] = {}
        try:
            start_time = time.time()
            response = wrapped(*args, **kwargs)
            query_time_ms = (time.time() - start_time) * 1000

            if args is not None:
                query = args[0]
                limit = kwargs.get("latest_n", 3)
                attributes.update(
                    {
                        "task": query,
                        "latest_n": limit,
                        "results": response,
                        "source_type": "long_term_memory",
                        "query_time_ms": query_time_ms,
                    }
                )
        except Exception as exception:
            attributes.update(
                {
                    "task": query,
                    "latest_n": limit,
                    "error": str(exception),
                    "source_type": "long_term_memory",
                }
            )
            raise

        _log_span_event("long_term_memory.search", attributes)
        return response


class _ShortTermMemorySaveWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        attributes: Dict[str, Any] = {}
        try:
            start_time = time.time()
            response = wrapped(*args, **kwargs)
            save_time_ms = (time.time() - start_time) * 1000

            if kwargs is not None:
                attributes.update(
                    {
                        **kwargs,
                        "source_type": "short_term_memory",
                        "save_time_ms": save_time_ms,
                    }
                )
        except Exception as exception:
            attributes.update(
                {
                    **kwargs,
                    "error": str(exception),
                    "source_type": "short_term_memory",
                }
            )
            raise

        _log_span_event("short_term_memory.save", attributes)
        return response


class _ShortTermMemorySearchWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)

        attributes: Dict[str, Any] = {}
        try:
            start_time = time.time()
            response = wrapped(*args, **kwargs)
            query_time_ms = (time.time() - start_time) * 1000

            if args is not None:
                try:
                    query = args[0]
                except IndexError:
                    query = ""
                try:
                    limit = args[1]
                except IndexError:
                    limit = 5
                try:
                    score_threshold = args[2]
                except IndexError:
                    score_threshold = 0.6
                attributes.update(
                    {
                        "query": query,
                        "limit": limit,
                        "score_threshold": score_threshold,
                        "results": response,
                        "source_type": "short_term_memory",
                        "query_time_ms": query_time_ms,
                    }
                )
        except Exception as exception:
            attributes.update(
                {
                    "query": query,
                    "limit": limit,
                    "score_threshold": score_threshold,
                    "error": str(exception),
                    "source_type": "short_term_memory",
                }
            )
            raise

        _log_span_event("short_term_memory.search", attributes)
        return response


class _BaseToolRunWrapper:
    def __init__(self, tracer: OITracer | trace_api.Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
            return wrapped(*args, **kwargs)
        # Skip only a re-entrant run on the SAME instance (Tool.run delegating to
        # a wrapped BaseTool.run), which would otherwise emit a duplicate span. A
        # nested run on a different tool instance still gets its own span.
        if _tool_run_instance.get() == id(instance):
            return wrapped(*args, **kwargs)
        token = _tool_run_instance.set(id(instance))
        try:
            return self._run_with_span(wrapped, instance, args, kwargs)
        finally:
            _tool_run_instance.reset(token)

    def _run_with_span(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        # Enhanced tool naming - use meaningful tool name instead of generic "BaseTool.run"
        span_name = _get_tool_span_name(instance, wrapped)
        input_value = _get_input_value(wrapped, *args, **kwargs)
        with self._tracer.start_as_current_span(
            span_name,
            attributes=dict(_flatten({OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL})),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attributes(
                dict(get_input_attributes(input_value, mime_type=OpenInferenceMimeTypeValues.JSON))
            )
            # See https://github.com/crewAIInc/crewAI/blob/main/lib/crewai/src/crewai/tools/base_tool.py#L55
            # The unique name of the tool that clearly communicates its purpose.
            if hasattr(instance, "name") and instance.name:
                span.set_attribute(SpanAttributes.TOOL_NAME, str(instance.name))
            # Used to tell the model how/when/why to use the tool.
            # crewai >= 1.15 preserves the authored ``description`` verbatim and
            # exposes the LLM-facing composite (tool name + argument schema +
            # description) via the new ``formatted_description`` property. Older
            # versions rewrote ``description`` into that composite at construction
            # time. Prefer the composite when available so the recorded value stays
            # consistent across crewai versions.
            tool_description = getattr(instance, "formatted_description", None) or getattr(
                instance, "description", None
            )
            if tool_description:
                span.set_attribute(SpanAttributes.TOOL_DESCRIPTION, str(tool_description))
            # The schema for the arguments that the tool accepts.
            if hasattr(instance, "args_schema") and instance.args_schema is not None:
                try:
                    if hasattr(instance.args_schema, "model_json_schema"):
                        span.set_attribute(
                            SpanAttributes.TOOL_PARAMETERS,
                            safe_json_dumps(instance.args_schema.model_json_schema()),
                        )
                except Exception:
                    logger.exception("Failed to extract the tool parameters schema.")
            # Flag to check if the description has been updated.
            if hasattr(instance, "description_updated"):
                span.set_attribute("tool.description_updated", bool(instance.description_updated))
            # Function that will be used to determine if the tool should be cached.
            if hasattr(instance, "cache_function") and instance.cache_function is not None:
                try:
                    span.set_attribute("tool.cache_function", str(instance.cache_function.__name__))
                except Exception:
                    logger.exception("Failed to get the cache function name.")
            # Flag to check if the tool should be the final agent answer.
            if hasattr(instance, "result_as_answer"):
                span.set_attribute("tool.result_as_answer", bool(instance.result_as_answer))
            # Maximum number of times this tool can be used.
            if hasattr(instance, "max_usage_count") and instance.max_usage_count is not None:
                span.set_attribute("tool.max_usage_count", int(instance.max_usage_count))
            # Current number of times this tool has been used.
            if (
                hasattr(instance, "current_usage_count")
                and instance.current_usage_count is not None
            ):
                span.set_attribute("tool.current_usage_count", int(instance.current_usage_count))

            try:
                response = wrapped(*args, **kwargs)
            except Exception as exception:
                span.set_status(trace_api.Status(trace_api.StatusCode.ERROR, str(exception)))
                span.record_exception(exception)
                raise

            span.set_status(trace_api.StatusCode.OK)
            span.set_attributes(dict(get_output_attributes(response)))
            span.set_attributes(dict(get_attributes_from_context()))
        return response


INPUT_VALUE = SpanAttributes.INPUT_VALUE
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
