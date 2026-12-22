from __future__ import annotations

import json
import logging
import sys
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Optional, Union
from urllib.parse import urlparse

from agents import MCPListToolsSpanData
from agents.tracing import Span, Trace, TracingProcessor
from agents.tracing.span_data import (
    AgentSpanData,
    CustomSpanData,
    FunctionSpanData,
    GenerationSpanData,
    GuardrailSpanData,
    HandoffSpanData,
    ResponseSpanData,
    SpanData,
)
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionTool,
    Response,
    ResponseComputerToolCall,
    ResponseComputerToolCallParam,
    ResponseCustomToolCall,
    ResponseCustomToolCallOutputParam,
    ResponseCustomToolCallParam,
    ResponseFileSearchToolCall,
    ResponseFileSearchToolCallParam,
    ResponseFunctionToolCall,
    ResponseFunctionToolCallParam,
    ResponseFunctionWebSearch,
    ResponseFunctionWebSearchParam,
    ResponseInputContentParam,
    ResponseInputItemParam,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputMessageParam,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseReasoningItemParam,
    ResponseUsage,
    Tool,
)
from openai.types.responses.response_input_item_param import (
    ComputerCallOutput,
    FunctionCallOutput,
    Message,
)
from openai.types.responses.response_output_message_param import Content
from opentelemetry.context import attach, detach, get_value
from opentelemetry.trace import Span as OtelSpan
from opentelemetry.trace import (
    Status,
    StatusCode,
    Tracer,
    set_span_in_context,
)
from opentelemetry.util.types import AttributeValue
from typing_extensions import assert_never

from openinference.instrumentation import infer_llm_provider_from_host, safe_json_dumps
from openinference.instrumentation.openai_agents._tool_schemas import get_tool_schema
from openinference.semconv.trace import (
    DocumentAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

logger = logging.getLogger(__name__)

# Responses API status to OpenInference finish reason mapping.
_STATUS_TO_FINISH_REASON = {
    "completed": "stop",
    "failed": "error",
    "cancelled": "cancelled",
    "incomplete": "incomplete",
}

# Responses API incomplete reason to OpenInference finish reason mapping.
_INCOMPLETE_REASON_TO_FINISH_REASON = {
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}


class OpenInferenceTracingProcessor(TracingProcessor):
    _MAX_HANDOFFS_IN_FLIGHT = 1000

    def __init__(
        self,
        tracer: Tracer,
        tool_span_kinds: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._tracer = tracer
        self._tool_span_kinds = _normalize_tool_span_kinds(tool_span_kinds)
        # Guards the capped insert into _reverse_handoffs_dict below and the draining
        # state (see drain()), the only read-modify-writes here: every other access to
        # the dicts on this object is a single subscript, pop or get. Those are atomic
        # because every key here is a str, so the operation never re-enters the
        # interpreter to hash or compare -- a key with a Python-level __hash__ or __eq__
        # would not get that. The SDK invokes these callbacks on whichever thread is
        # running the agent, so a process driving Runner.run_sync from several threads
        # reaches them concurrently.
        self._lock = threading.Lock()
        # Spans and traces still in flight, deliberately unbounded. The number of
        # simultaneously open spans scales with how many runs are in flight, so any cap
        # large enough to be safe under load is too large to bound anything, and evicting
        # an open span is far more damaging than leaking a dict entry: the span would be
        # ended early with only its start attributes, its real end would be dropped, and
        # its children would reparent to the trace root. Entries for spans that never end
        # (a hard cancellation) are therefore accepted as a leak rather than reaped.
        self._root_spans: dict[str, OtelSpan] = {}
        self._otel_spans: dict[str, OtelSpan] = {}
        self._tokens: dict[str, object] = {}
        # The exception already being handled when each trace started, if any. It belongs
        # to the caller (a run started inside an ``except`` block), not to the run, so
        # on_trace_end must not take it as the run failing.
        self._trace_start_exceptions: dict[str, Optional[BaseException]] = {}
        # This captures in flight handoff. Once the handoff is complete, the entry is deleted
        # If the handoff does not complete, the entry stays in the dict.
        # Use an OrderedDict and _MAX_HANDOFFS_IN_FLIGHT to cap the size of the dict
        # in case there are large numbers of orphaned handoffs
        self._reverse_handoffs_dict: OrderedDict[str, str] = OrderedDict()
        # Set by drain(): no new traces are started, and on_drained is called once the
        # traces and spans already in flight have all ended.
        self._draining = False
        self._on_drained: Optional[Callable[[], None]] = None

    @property
    def draining(self) -> bool:
        return self._draining

    def drain(self, on_drained: Optional[Callable[[], None]] = None) -> None:
        """Stop tracing new runs, but keep ending the traces and spans already started, so
        that a run in flight when the instrumentor is removed is still exported whole.

        ``on_drained`` is called once nothing is left in flight -- right away if nothing is
        -- and is where the caller unregisters this processor, which has to keep receiving
        the end events until then.
        """
        with self._lock:
            self._draining = True
            self._on_drained = on_drained
        self._notify_if_drained()

    def _notify_if_drained(self) -> None:
        if not self._draining:
            return
        with self._lock:
            if self._root_spans or self._otel_spans or (on_drained := self._on_drained) is None:
                return
            self._on_drained = None
        on_drained()

    def _get_span_kind(self, data: SpanData) -> str:
        if isinstance(data, FunctionSpanData) and (kind := self._tool_span_kinds.get(data.name)):
            return kind
        return _get_span_kind(data)

    def on_trace_start(self, trace: Trace) -> None:
        """Called when a trace is started.

        Args:
            trace: The trace that started.
        """
        # Under the lock so that drain() cannot find this processor idle, and have it
        # unregistered, between the check and the insert -- the trace would never end.
        with self._lock:
            if self._draining:
                return
            attributes: dict[str, AttributeValue] = {
                OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value,
            }
            # The SDK's Trace.group_id carries the conversation/thread grouping
            # (e.g. set via trace(group_id=...)). Map it to session.id so multiple
            # traces in one conversation correlate. A using_session() value wins; skip
            # group_id then so the sampler sees the same session.id the span exports.
            group_id = getattr(trace, "group_id", None)
            if group_id and get_value(SESSION_ID) is None:
                attributes[SESSION_ID] = str(group_id)
            otel_span = self._tracer.start_span(
                name=trace.name,
                attributes=attributes,
            )
            self._root_spans[trace.trace_id] = otel_span
            self._trace_start_exceptions[trace.trace_id] = sys.exc_info()[1]

    def on_trace_end(self, trace: Trace) -> None:
        """Called when a trace is finished.

        Args:
            trace: The trace that started.
        """
        root_span = self._root_spans.pop(trace.trace_id, None)
        start_exception = self._trace_start_exceptions.pop(trace.trace_id, None)
        if root_span:
            root_span.set_status(_get_trace_status(start_exception))
            root_span.end()
        self._notify_if_drained()

    def on_span_start(self, span: Span[Any]) -> None:
        """Called when a span is started.

        Args:
            span: The span that started.
        """
        if not span.started_at:
            return
        # Only trace spans of traces this processor started. A processor registered while
        # a run is in flight (re-instrumenting mid-run) would otherwise record the rest of
        # that run as orphaned root spans, duplicating what the previous processor, still
        # draining, records for it.
        if span.trace_id not in self._root_spans:
            return
        start_time = datetime.fromisoformat(span.started_at)
        parent_span = (
            self._otel_spans.get(span.parent_id)
            if span.parent_id
            else self._root_spans.get(span.trace_id)
        )
        context = set_span_in_context(parent_span) if parent_span else None
        span_name = _get_span_name(span)
        span_kind = self._get_span_kind(span.span_data)
        attributes: dict[str, AttributeValue] = {OPENINFERENCE_SPAN_KIND: span_kind}
        # llm.system describes the LLM being called, so it belongs on LLM spans only
        # rather than on every agent, tool, and handoff span in the trace.
        if span_kind == OpenInferenceSpanKindValues.LLM.value:
            attributes[LLM_SYSTEM] = OpenInferenceLLMSystemValues.OPENAI.value
        otel_span = self._tracer.start_span(
            name=span_name,
            context=context,
            start_time=_as_utc_nano(start_time),
            attributes=attributes,
        )
        self._otel_spans[span.span_id] = otel_span
        self._tokens[span.span_id] = attach(set_span_in_context(otel_span))

    def on_span_end(self, span: Span[Any]) -> None:
        """Called when a span is finished. Should not block or raise exceptions.

        Args:
            span: The span that finished.
        """
        token = self._tokens.pop(span.span_id, None)
        otel_span = self._otel_spans.pop(span.span_id, None)
        if token:
            detach(token)  # type: ignore[arg-type]
        # Safe before the span is ended below: unregistering only affects later events.
        self._notify_if_drained()
        if otel_span is None:
            return
        otel_span.update_name(_get_span_name(span))
        data = span.span_data
        if isinstance(data, ResponseSpanData):
            _set_attributes_within_limit(otel_span, _get_attributes_from_response_span_data(data))
        elif isinstance(data, GenerationSpanData):
            _set_attributes_within_limit(otel_span, _get_attributes_from_generation_span_data(data))
        elif isinstance(data, FunctionSpanData):
            for k, v in _get_attributes_from_function_span_data(data):
                otel_span.set_attribute(k, v)
            if self._get_span_kind(data) == OpenInferenceSpanKindValues.RETRIEVER.value:
                for k, v in _get_retrieval_document_attributes(data.output):
                    otel_span.set_attribute(k, v)
            # Function spans carry no schema of their own, so read it off the live tool
            # object being invoked. See _tool_schemas for how that is made available.
            if (schema := get_tool_schema(data.name)) is not None:
                description, parameters = schema
                if description is not None:
                    otel_span.set_attribute(TOOL_DESCRIPTION, description)
                if parameters is not None:
                    otel_span.set_attribute(TOOL_PARAMETERS, parameters)
        elif isinstance(data, MCPListToolsSpanData):
            for k, v in _get_attributes_from_mcp_list_tool_span_data(data):
                otel_span.set_attribute(k, v)
        elif isinstance(data, HandoffSpanData):
            # Handoffs surface as TOOL spans but the SDK leaves them without input or
            # output, so record the agents the handoff moved between. Note that
            # HandoffSpanData carries only these names -- the name of the tool the model
            # called is deliberately not reconstructed here, since a handoff created
            # with tool_name_override would not match a reconstructed value.
            if data.from_agent is not None:
                otel_span.set_attribute(INPUT_VALUE, data.from_agent)
            if data.to_agent is not None:
                otel_span.set_attribute(OUTPUT_VALUE, data.to_agent)
            # Set this dict to find the parent node when the agent span starts
            if data.to_agent and data.from_agent:
                key = f"{data.to_agent}:{span.trace_id}"
                with self._lock:
                    self._reverse_handoffs_dict[key] = data.from_agent
                    # Cap the size of the dict
                    while len(self._reverse_handoffs_dict) > self._MAX_HANDOFFS_IN_FLIGHT:
                        self._reverse_handoffs_dict.popitem(last=False)
        elif isinstance(data, AgentSpanData):
            otel_span.set_attribute(GRAPH_NODE_ID, data.name)
            otel_span.set_attribute(AGENT_NAME, data.name)
            # Lookup the parent node if exists
            key = f"{data.name}:{span.trace_id}"
            parent_node = self._reverse_handoffs_dict.pop(key, None)
            if parent_node:
                otel_span.set_attribute(GRAPH_NODE_PARENT_ID, parent_node)

        end_time: Optional[int] = None
        if span.ended_at:
            try:
                end_time = _as_utc_nano(datetime.fromisoformat(span.ended_at))
            except ValueError:
                pass
        otel_span.set_status(status=_get_span_status(span))
        otel_span.end(end_time)

    def force_flush(self) -> None:
        """Forces an immediate flush of all queued spans/traces."""
        # TODO
        pass

    def shutdown(self) -> None:
        """Called when the application stops."""
        # TODO
        pass


def _set_attributes_within_limit(
    otel_span: OtelSpan,
    attributes: Iterable[tuple[str, AttributeValue]],
) -> None:
    """Set ``attributes`` on ``otel_span``, leaving out the earliest ones when they would
    not all fit under the span attribute count limit (OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT,
    128 by default).

    Callers put the attributes whose count grows with the request (input messages, offered
    tools) first and the fixed-size ones (model name, token counts, output) last. Once a
    span is full, older OTel SDKs evict its oldest attribute while newer ones (API 1.46+)
    drop the new one instead, so leaving the excess to the SDK keeps the fixed-size
    attributes under one policy only. Leaving it out here keeps them under both, and
    input.value still holds the whole conversation.
    """
    items = dict(attributes)
    excess = 0
    try:
        limit = getattr(getattr(otel_span, "_limits", None), "max_span_attributes", None)
        if isinstance(limit, int):
            # Keys already on the span are overwritten in place and take no extra room.
            others = sum(1 for k in getattr(otel_span, "attributes", None) or () if k not in items)
            excess = max(0, len(items) - max(0, limit - others))
    except Exception:
        logger.debug("could not read the span attribute limit", exc_info=True)
    for k, v in list(items.items())[excess:]:
        otel_span.set_attribute(k, v)


def _as_utc_nano(dt: datetime) -> int:
    return int(dt.astimezone(timezone.utc).timestamp() * 1_000_000_000)


def _get_span_name(obj: Span[Any]) -> str:
    if hasattr(data := obj.span_data, "name") and isinstance(name := data.name, str):
        return name
    if isinstance(obj.span_data, HandoffSpanData) and obj.span_data.to_agent:
        return f"handoff to {obj.span_data.to_agent}"
    return obj.span_data.type  # type: ignore[no-any-return]


# Span kinds a function tool can be mapped to with `tool_span_kinds`.
_SUPPORTED_TOOL_SPAN_KINDS = (OpenInferenceSpanKindValues.RETRIEVER.value,)


def _normalize_tool_span_kinds(tool_span_kinds: Optional[Mapping[str, str]]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for tool_name, kind in (tool_span_kinds or {}).items():
        if not isinstance(kind, str) or kind.upper() not in _SUPPORTED_TOOL_SPAN_KINDS:
            raise ValueError(
                f"Unsupported span kind {kind!r} for tool {tool_name!r} in tool_span_kinds. "
                f"Supported kinds: {', '.join(_SUPPORTED_TOOL_SPAN_KINDS)}"
            )
        normalized[tool_name] = kind.upper()
    return normalized


def _get_span_kind(obj: SpanData) -> str:
    if isinstance(obj, AgentSpanData):
        return OpenInferenceSpanKindValues.AGENT.value
    if isinstance(obj, FunctionSpanData):
        return OpenInferenceSpanKindValues.TOOL.value
    if isinstance(obj, GenerationSpanData):
        return OpenInferenceSpanKindValues.LLM.value
    if isinstance(obj, ResponseSpanData):
        return OpenInferenceSpanKindValues.LLM.value
    if isinstance(obj, HandoffSpanData):
        return OpenInferenceSpanKindValues.TOOL.value
    if isinstance(obj, CustomSpanData):
        return OpenInferenceSpanKindValues.CHAIN.value
    if isinstance(obj, GuardrailSpanData):
        return OpenInferenceSpanKindValues.GUARDRAIL.value
    return OpenInferenceSpanKindValues.CHAIN.value


def _get_attributes_from_input(
    obj: Iterable[ResponseInputItemParam],
    msg_idx: int = 1,
) -> Iterator[tuple[str, AttributeValue]]:
    # Some items expand to more than one message (a file search that carries its results);
    # `offset` keeps later message indices contiguous when that happens.
    offset = 0
    for i, item in enumerate(obj, msg_idx):
        prefix = f"{LLM_INPUT_MESSAGES}.{i + offset}."
        if "type" not in item:
            if "role" in item and "content" in item:
                yield from _get_attributes_from_message_param(
                    {  # type: ignore[misc, arg-type]
                        "type": "message",
                        "role": item["role"],  # type: ignore[typeddict-item]
                        "content": item["content"],  # type: ignore[typeddict-item]
                    },
                    prefix,
                )
        elif item["type"] == "message":
            # openai 3.68.0 adds ResponseMediaUserMessageParam (role + content parts) to the
            # message union; it is absent from older releases, so it can't be named here.
            yield from _get_attributes_from_message_param(item, prefix)  # type: ignore[arg-type,unused-ignore]
        elif item["type"] == "file_search_call":
            yield f"{prefix}{MESSAGE_ROLE}", "assistant"
            yield from _get_attributes_from_response_file_search_tool_call(
                item,
                f"{prefix}{MESSAGE_TOOL_CALLS}.0.",
            )
            if item.get("results"):
                offset += 1
                yield from _get_attributes_from_file_search_results(
                    item,
                    f"{LLM_INPUT_MESSAGES}.{i + offset}.",
                )
        elif item["type"] == "computer_call":
            yield f"{prefix}{MESSAGE_ROLE}", "assistant"
            yield from _get_attributes_from_response_computer_tool_call_param(
                item,
                f"{prefix}{MESSAGE_TOOL_CALLS}.0.",
            )
        elif item["type"] == "computer_call_output":
            yield from _get_attributes_from_computer_call_output(item, prefix)
        elif item["type"] == "web_search_call":
            yield f"{prefix}{MESSAGE_ROLE}", "assistant"
            yield from _get_attributes_from_response_function_web_search(
                item,
                f"{prefix}{MESSAGE_TOOL_CALLS}.0.",
            )
        elif item["type"] == "function_call":
            yield f"{prefix}{MESSAGE_ROLE}", "assistant"
            yield from _get_attributes_from_response_function_tool_call_param(
                item,
                f"{prefix}{MESSAGE_TOOL_CALLS}.0.",
            )
        elif item["type"] == "function_call_output":
            yield from _get_attributes_from_function_call_output(item, prefix)
        elif item["type"] == "custom_tool_call":
            yield f"{prefix}{MessageAttributes.MESSAGE_ROLE}", "assistant"
            yield from _get_attributes_from_response_custom_tool_call_param(
                item,
                f"{prefix}{MessageAttributes.MESSAGE_TOOL_CALLS}.0.",
            )
        elif item["type"] == "custom_tool_call_output":
            # openai 3.74.0 adds ResponsesCustomToolCallOutputItemParam (same call_id/output
            # keys) to the union; it is absent from older releases, so it can't be named here.
            yield from _get_attributes_from_response_custom_tool_call_output_param(item, prefix)  # type: ignore[arg-type,unused-ignore]
        elif item["type"] == "reasoning":
            yield from _get_attributes_from_reasoning_item_param(item, prefix)
        elif item["type"] == "item_reference":
            continue  # TODO
        elif item["type"] == "image_generation_call":
            continue  # TODO
        elif item["type"] == "code_interpreter_call":
            continue  # TODO
        elif item["type"] == "local_shell_call":
            continue  # TODO
        elif item["type"] == "local_shell_call_output":
            continue  # TODO
        elif item["type"] == "mcp_list_tools":
            continue  # TODO
        elif item["type"] == "mcp_approval_request":
            continue  # TODO
        elif item["type"] == "mcp_approval_response":
            continue  # TODO
        elif item["type"] == "mcp_call":
            continue  # TODO
        elif item["type"] == "shell_call":
            # TODO: Handle shell call
            continue
        elif item["type"] == "shell_call_output":
            # TODO: Handle shell call output
            continue
        elif item["type"] == "apply_patch_call":
            # TODO: Handle patch call
            continue
        elif item["type"] == "apply_patch_call_output":
            # TODO: Handle patch call output
            continue
        elif item["type"] == "compaction":
            # TODO: Handle compaction response
            continue
        elif item["type"] == "tool_search_call":
            # TODO: Handle tool search call response
            continue
        elif item["type"] == "tool_search_output":
            # TODO: Handle tool search output response
            continue
        elif item["type"] == "compaction_trigger":
            # TODO: Handle compaction trigger response
            continue
        elif item["type"] == "additional_tools":
            # TODO: Handle additional tools
            continue
        elif item["type"] == "program":
            # TODO: Handle program
            continue
        elif item["type"] == "program_output":
            # TODO: Handle program output
            continue
        elif item["type"] == "configuration_update":
            # TODO: Handle configuration update
            continue
        elif item["type"] == "reasoning_deadline":
            # TODO: Handle reasoning deadline
            continue
        elif item["type"] == "current_time_reminder":
            # TODO: Handle current time reminder
            continue
        elif item["type"] == "clock_call":
            # TODO: Handle clock call
            continue
        elif item["type"] == "clock_call_output":
            # TODO: Handle clock call output
            continue
        elif item["type"] == "video_metadata_call":
            # TODO: Handle video metadata call
            continue
        elif item["type"] == "video_metadata_call_output":
            # TODO: Handle video metadata call output
            continue
        elif item["type"] == "video_read_call":
            # TODO: Handle video read call
            continue
        elif item["type"] == "video_read_call_output":
            # TODO: Handle video read call output
            continue
        elif TYPE_CHECKING and item["type"] is not None:
            assert_never(item["type"])


def _get_attributes_from_reasoning_item_param(
    obj: ResponseReasoningItemParam,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    # Continuation turns with reasoning models replay reasoning items as input;
    # mirror _get_attributes_from_reasoning_item so the follow-up LLM span records
    # the same reasoning context the output side already does.
    summary_texts = [part["text"] for part in (obj.get("summary") or []) if part.get("text")]
    content_texts = [part["text"] for part in (obj.get("content") or []) if part.get("text")]
    texts = summary_texts or content_texts
    encrypted_content = obj.get("encrypted_content")
    if not texts and not encrypted_content:
        return

    yield f"{prefix}{MESSAGE_ROLE}", "assistant"
    content_prefix = f"{prefix}{MESSAGE_CONTENTS}.0."
    yield f"{content_prefix}{MESSAGE_CONTENT_TYPE}", "reasoning"
    if texts:
        yield f"{content_prefix}{MESSAGE_CONTENT_TEXT}", "\n\n".join(texts)
    if encrypted_content:
        yield f"{content_prefix}{MESSAGE_CONTENT_ENCRYPTED_CONTENT}", encrypted_content
    if item_id := obj.get("id"):
        yield f"{content_prefix}{MESSAGE_CONTENT_ID}", item_id


def _get_attributes_from_message_param(
    obj: Union[
        EasyInputMessageParam,
        Message,
        ResponseOutputMessageParam,
    ],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    yield f"{prefix}{MESSAGE_ROLE}", obj["role"]
    if content := obj.get("content"):
        if isinstance(content, str):
            yield f"{prefix}{MESSAGE_CONTENT}", content
        elif isinstance(content, list):
            yield from _get_attributes_from_message_content_list(content, prefix)


def _get_attributes_from_response_function_tool_call_param(
    obj: ResponseFunctionToolCallParam,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    yield f"{prefix}{TOOL_CALL_ID}", obj["call_id"]
    yield f"{prefix}{TOOL_CALL_FUNCTION_NAME}", obj["name"]
    if obj["arguments"] != "{}":
        yield f"{prefix}{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}", obj["arguments"]


def _get_attributes_from_response_custom_tool_call_param(
    obj: ResponseCustomToolCallParam,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    if (call_id := obj.get("call_id")) is not None:
        yield f"{prefix}{ToolCallAttributes.TOOL_CALL_ID}", call_id
    if (name := obj.get("name")) is not None:
        yield f"{prefix}{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}", name
    if (input_data := obj.get("input")) is not None:
        yield (
            f"{prefix}{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
            safe_json_dumps({"input": input_data}),
        )


def _get_attributes_from_response_custom_tool_call_output_param(
    obj: ResponseCustomToolCallOutputParam,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    yield f"{prefix}{MessageAttributes.MESSAGE_ROLE}", "tool"
    if (call_id := obj.get("call_id")) is not None:
        yield f"{prefix}{MessageAttributes.MESSAGE_TOOL_CALL_ID}", call_id
    if "output" in obj:
        output = obj["output"]
        if output is not None:
            yield from _get_attributes_from_tool_call_output_value(output, prefix)


def _get_attributes_from_function_call_output(
    obj: FunctionCallOutput,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    yield f"{prefix}{MESSAGE_ROLE}", "tool"
    if (call_id := obj.get("call_id")) is not None:
        yield f"{prefix}{MESSAGE_TOOL_CALL_ID}", call_id
    output = obj["output"]
    if output is not None:
        yield from _get_attributes_from_tool_call_output_value(output, prefix)


def _get_attributes_from_tool_call_output_value(
    output: Any,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    """Message attributes for the output a function or custom tool returned to the model.

    Images in a list output are recorded as structured image content, where the image
    masking settings apply, and their data URLs are left out of `message.content`.
    """
    if isinstance(output, str):
        yield f"{prefix}{MESSAGE_CONTENT}", output
        return
    if isinstance(output, list):
        for i, part in enumerate(output):
            part = _dump_model(part) if _is_image_part(part) else part
            if (
                isinstance(part, Mapping)
                and part.get("type") == "input_image"
                and isinstance(image_url := part.get("image_url"), str)
                and image_url
            ):
                yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TYPE}", "image"
                yield (
                    f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}",
                    image_url,
                )
        output = _without_image_urls_in_parts(output)
    yield f"{prefix}{MESSAGE_CONTENT}", safe_json_dumps(output)


def _dump_model(value: Any) -> Any:
    """Convert pydantic models (including those inside lists) to JSON-compatible data.

    Other values are returned unchanged. Never raises: a model that cannot be dumped is
    returned as-is so `safe_json_dumps` can still fall back to `str()`.
    """
    if isinstance(value, list):
        return [_dump_model(item) for item in value]
    if callable(dump_fn := getattr(value, "model_dump", None)):
        try:
            # The SDK builds response objects without validating them, so a value that
            # doesn't match the installed types would make pydantic warn, quoting it.
            return dump_fn(mode="json", exclude_unset=True, warnings=False)
        except Exception:
            logger.exception("Failed to dump %s", type(value).__name__)
    return value


def _without_image_urls(items: list[Any]) -> list[Any]:
    """Keep image data exclusively in maskable structured image attributes.

    Leaves the data URLs of computer screenshots, of images in message content and of
    images returned by tools out of the Responses input items (and Chat Completions
    messages) recorded in `input.value`. Items without an image are passed through by
    reference, so the common (no image) case costs a single pass over the list.
    """
    result: list[Any] = []
    for item in items:
        if isinstance(item, dict):
            type_ = item.get("type")
            if type_ == "computer_call_output":
                output = _dump_model(item.get("output"))
                if isinstance(output, dict) and output.get("type") == "computer_screenshot":
                    item = {
                        **item,
                        "output": {k: v for k, v in output.items() if k != "image_url"},
                    }
            elif type_ in ("function_call_output", "custom_tool_call_output"):
                output = item.get("output")
                if (stripped := _without_image_urls_in_parts(output)) is not output:
                    item = {**item, "output": stripped}
            elif type_ in (None, "message"):
                content = item.get("content")
                if (stripped := _without_image_urls_in_parts(content)) is not content:
                    item = {**item, "content": stripped}
        result.append(item)
    return result


def _is_image_part(part: Any) -> bool:
    type_ = part.get("type") if isinstance(part, Mapping) else getattr(part, "type", None)
    return type_ in ("input_image", "image_url")


def _without_image_urls_in_parts(parts: Any) -> Any:
    """`parts` with the data URLs of its image content parts left out, or `parts` itself
    when it is not a list or holds no image URL."""
    if not isinstance(parts, list) or not any(_is_image_part(part) for part in parts):
        return parts
    changed = False
    result: list[Any] = []
    for part in parts:
        if _is_image_part(part) and isinstance(dumped := _dump_model(part), Mapping):
            if dumped.get("type") == "input_image" and "image_url" in dumped:
                part = {k: v for k, v in dumped.items() if k != "image_url"}
                changed = True
            elif isinstance(image := dumped.get("image_url"), Mapping) and "url" in image:
                part = {**dumped, "image_url": {k: v for k, v in image.items() if k != "url"}}
                changed = True
        result.append(part)
    return result if changed else parts


def _get_computer_action_arguments(
    obj: Any,
    prefix: str,
) -> Iterator[tuple[str, AttributeValue]]:
    obj = _dump_model(obj)
    if not isinstance(obj, dict):
        return
    arguments = {
        key: _dump_model(value)
        for key in ("action", "actions")
        if (value := obj.get(key)) is not None
    }
    if arguments:
        yield f"{prefix}{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}", safe_json_dumps(arguments)


def _get_attributes_from_response_computer_tool_call_param(
    obj: ResponseComputerToolCallParam,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    call_id = obj.get("call_id") if isinstance(obj, dict) else getattr(obj, "call_id", None)
    id_ = obj.get("id") if isinstance(obj, dict) else getattr(obj, "id", None)
    if (tool_call_id := call_id or id_) is not None:
        yield f"{prefix}{TOOL_CALL_ID}", tool_call_id
    type_ = obj.get("type") if isinstance(obj, dict) else getattr(obj, "type", None)
    if type_ is not None:
        yield f"{prefix}{TOOL_CALL_FUNCTION_NAME}", type_

    yield from _get_computer_action_arguments(obj, prefix)


def _get_attributes_from_computer_call_output(
    obj: ComputerCallOutput,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    yield f"{prefix}{MESSAGE_ROLE}", "tool"
    call_id = obj.get("call_id") if isinstance(obj, dict) else getattr(obj, "call_id", None)
    if call_id is not None:
        yield f"{prefix}{MESSAGE_TOOL_CALL_ID}", call_id
    output: Any = obj.get("output") if isinstance(obj, dict) else getattr(obj, "output", None)
    if output is None:
        return
    output = _dump_model(output)
    if (
        isinstance(output, dict)
        and output.get("type") == "computer_screenshot"
        and "image_url" in output
    ):
        # Preserve file references without duplicating image data in text attributes.
        output = dict(output)
        if image_url := output.pop("image_url"):
            yield f"{prefix}{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_TYPE}", "image"
            yield (
                f"{prefix}{MESSAGE_CONTENTS}.0.{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}",
                image_url,
            )
    yield (
        f"{prefix}{MESSAGE_CONTENT}",
        output if isinstance(output, str) else safe_json_dumps(output),
    )


def _get_attributes_from_response_span_data(
    obj: ResponseSpanData,
) -> Iterator[tuple[str, AttributeValue]]:
    # The attributes whose count grows with the request (input messages, then the
    # response's tools) come before the fixed-size ones (token counts, model name,
    # output.value), so that _set_attributes_within_limit leaves out the former.
    if input := obj.input:
        if isinstance(input, str):
            yield INPUT_VALUE, input
        elif isinstance(input, list):
            yield from _get_attributes_from_input(input)
            yield INPUT_MIME_TYPE, JSON
            yield INPUT_VALUE, safe_json_dumps(_without_image_urls(input))
        elif TYPE_CHECKING:
            assert_never(input)
    if isinstance(response := obj.response, Response):
        yield from _get_attributes_from_response(response)
        yield OUTPUT_MIME_TYPE, JSON
        yield OUTPUT_VALUE, response.model_dump_json(warnings=False)


def _get_attributes_from_generation_span_data(
    obj: GenerationSpanData,
) -> Iterator[tuple[str, AttributeValue]]:
    # The attributes whose count grows with the request come first and the fixed-count
    # ones last, so that _set_attributes_within_limit sheds a long conversation's oldest
    # input messages rather than the model name, invocation parameters and token counts.
    yield from _get_attributes_from_chat_completions_input(obj.input)
    # openai-agents >= 0.25.0 records the tools sent with the request; older versions don't.
    yield from _get_attributes_from_chat_completions_tools(getattr(obj, "tools", None))
    yield from _get_attributes_from_chat_completions_output(obj.output)
    if isinstance(model := obj.model, str):
        yield LLM_MODEL_NAME, model
    if isinstance(obj.model_config, dict) and (
        param := {k: v for k, v in obj.model_config.items() if v is not None}
    ):
        yield LLM_INVOCATION_PARAMETERS, safe_json_dumps(param)
        if isinstance(base_url := param.get("base_url"), str) and (
            host := urlparse(base_url).hostname
        ):
            if provider := infer_llm_provider_from_host(host):
                yield LLM_PROVIDER, provider.value
    yield from _get_attributes_from_chat_completions_usage(obj.usage)


def _get_attributes_from_mcp_list_tool_span_data(
    obj: MCPListToolsSpanData,
) -> Iterator[tuple[str, AttributeValue]]:
    yield OUTPUT_VALUE, safe_json_dumps(obj.result)
    yield OUTPUT_MIME_TYPE, JSON


def _get_attributes_from_chat_completions_input(
    obj: Optional[Iterable[Mapping[str, Any]]],
) -> Iterator[tuple[str, AttributeValue]]:
    if not obj:
        return
    # The per-message attributes come first: under the span attribute limit they are
    # left out oldest-first, while input.value still holds the whole conversation.
    yield from _get_attributes_from_chat_completions_message_dicts(
        obj,
        f"{LLM_INPUT_MESSAGES}.",
    )
    try:
        messages = obj if isinstance(obj, list) else list(obj)
        yield INPUT_VALUE, safe_json_dumps(_without_image_urls(messages))
        yield INPUT_MIME_TYPE, JSON
    except Exception:
        pass


def _get_attributes_from_chat_completions_output(
    obj: Optional[Iterable[Mapping[str, Any]]],
) -> Iterator[tuple[str, AttributeValue]]:
    if not obj:
        return
    try:
        yield OUTPUT_VALUE, safe_json_dumps(obj)
        yield OUTPUT_MIME_TYPE, JSON
    except Exception:
        pass
    yield from _get_attributes_from_chat_completions_message_dicts(
        obj,
        f"{LLM_OUTPUT_MESSAGES}.",
    )


def _get_attributes_from_chat_completions_message_dicts(
    obj: Iterable[Mapping[str, Any]],
    prefix: str = "",
    msg_idx: int = 0,
) -> Iterator[tuple[str, AttributeValue]]:
    if not isinstance(obj, Iterable):
        return
    for msg in obj:
        if isinstance(role := msg.get("role"), str):
            yield f"{prefix}{msg_idx}.{MESSAGE_ROLE}", role
        if content := msg.get("content"):
            yield from _get_attributes_from_chat_completions_message_content(
                content,
                f"{prefix}{msg_idx}.",
            )
        if isinstance(tool_call_id := msg.get("tool_call_id"), str):
            yield f"{prefix}{msg_idx}.{MESSAGE_TOOL_CALL_ID}", tool_call_id
        if isinstance(tool_calls := msg.get("tool_calls"), Iterable):
            for tool_call_idx, tc in enumerate(tool_calls):
                yield from _get_attributes_from_chat_completions_tool_call_dict(
                    tc,
                    f"{prefix}{msg_idx}.{MESSAGE_TOOL_CALLS}.{tool_call_idx}.",
                )
        msg_idx += 1


def _get_attributes_from_chat_completions_message_content(
    obj: Union[str, Iterable[Mapping[str, Any]]],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    if isinstance(obj, str):
        yield f"{prefix}{MESSAGE_CONTENT}", obj
    elif isinstance(obj, Iterable):
        for i, item in enumerate(obj):
            if not isinstance(item, Mapping):
                continue
            yield from _get_attributes_from_chat_completions_message_content_item(
                item,
                f"{prefix}{MESSAGE_CONTENTS}.{i}.",
            )


def _get_attributes_from_chat_completions_message_content_item(
    obj: Mapping[str, Any],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    if obj.get("type") == "text" and (text := obj.get("text")):
        yield f"{prefix}{MESSAGE_CONTENT_TYPE}", "text"
        yield f"{prefix}{MESSAGE_CONTENT_TEXT}", text
    elif (
        obj.get("type") == "image_url"
        and isinstance(image := obj.get("image_url"), Mapping)
        and isinstance(url := image.get("url"), str)
        and url
    ):
        yield f"{prefix}{MESSAGE_CONTENT_TYPE}", "image"
        yield f"{prefix}{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}", url


def _get_attributes_from_chat_completions_tool_call_dict(
    obj: Mapping[str, Any],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    if id_ := obj.get("id"):
        yield f"{prefix}{TOOL_CALL_ID}", id_
    if function := obj.get("function"):
        if name := function.get("name"):
            yield f"{prefix}{TOOL_CALL_FUNCTION_NAME}", name
        if arguments := function.get("arguments"):
            if arguments != "{}":
                yield f"{prefix}{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}", arguments


def _get_attributes_from_chat_completions_tools(
    tools: Optional[Iterable[Mapping[str, Any]]],
) -> Iterator[tuple[str, AttributeValue]]:
    if not tools:
        return
    for i, tool in enumerate(tools):
        if isinstance(tool, Mapping):
            yield f"{LLM_TOOLS}.{i}.{TOOL_JSON_SCHEMA}", safe_json_dumps(tool)


def _get_attributes_from_chat_completions_usage(
    obj: Optional[Mapping[str, Any]],
) -> Iterator[tuple[str, AttributeValue]]:
    if not obj:
        return
    # When the provider returns no usage, the Agents SDK still records a default
    # Usage() here: every count is 0 and so is "requests". Those zeros weren't
    # reported by anyone, so skip them rather than putting fake counts on the span.
    if obj.get("requests") == 0:
        return
    # A count of 0 is a real value (e.g. no cache hit), so emit it the same way
    # _get_attributes_from_usage does on the Responses path.
    if (input_tokens := obj.get("input_tokens")) is not None:
        yield LLM_TOKEN_COUNT_PROMPT, input_tokens
    if (output_tokens := obj.get("output_tokens")) is not None:
        yield LLM_TOKEN_COUNT_COMPLETION, output_tokens
    if (total_tokens := obj.get("total_tokens")) is not None:
        yield LLM_TOKEN_COUNT_TOTAL, total_tokens
    if isinstance(input_tokens_details := obj.get("input_tokens_details"), Mapping):
        if (cached_tokens := input_tokens_details.get("cached_tokens")) is not None:
            yield LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, cached_tokens
        if (cache_write_tokens := input_tokens_details.get("cache_write_tokens")) is not None:
            yield LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, cache_write_tokens
    if isinstance(output_tokens_details := obj.get("output_tokens_details"), Mapping):
        if (reasoning_tokens := output_tokens_details.get("reasoning_tokens")) is not None:
            yield LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING, reasoning_tokens


# convert dict, tuple, etc into one of these types ['bool', 'str', 'bytes', 'int', 'float']
def _convert_to_primitive(value: Any) -> Union[bool, str, bytes, int, float]:
    if isinstance(value, (bool, str, bytes, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return safe_json_dumps(value)
    if isinstance(value, dict):
        return safe_json_dumps(value)
    return str(value)


def _get_attributes_from_function_span_data(
    obj: FunctionSpanData,
) -> Iterator[tuple[str, AttributeValue]]:
    yield TOOL_NAME, obj.name
    if obj.input:
        yield INPUT_VALUE, obj.input
        yield INPUT_MIME_TYPE, JSON
    if (
        # ComputerTool spans are named "computer" (SDK >= 0.14, `trace_name`) or
        # "computer_use_preview" (older releases, `name`).
        obj.name in ("computer", "computer_use_preview")
        and isinstance(obj.output, str)
        and obj.output.startswith("data:image/")
    ):
        # The following response span records this screenshot as maskable image content.
        # Do not duplicate it in the tool span's unstructured output.
        yield OUTPUT_VALUE, safe_json_dumps({"type": "computer_screenshot"})
        yield OUTPUT_MIME_TYPE, JSON
    elif obj.output is not None:
        yield OUTPUT_VALUE, _convert_to_primitive(obj.output)
        # Lists and dicts are serialized to JSON above.
        if isinstance(obj.output, (list, tuple, dict)) or _is_json_object_or_array(obj.output):
            yield OUTPUT_MIME_TYPE, JSON


def _is_json_object_or_array(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    # json.loads allows whitespace around the value, so the quick check skips it too.
    stripped = value.strip()
    if (stripped[:1], stripped[-1:]) not in (("{", "}"), ("[", "]")):
        return False
    try:
        return isinstance(json.loads(value), (dict, list))
    except (ValueError, RecursionError):
        return False


def _get_retrieval_document_attributes(output: Any) -> Iterator[tuple[str, AttributeValue]]:
    """Documents from a retriever tool's output, when it is a list of objects.

    The output is the tool's return value: a list of dicts or pydantic models, or a JSON
    string of one. `id`, `content` and `score` are read from keys of the same name and
    every other key goes into the document metadata. Any other output is left to
    `output.value` alone.
    """
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            return
    output = _dump_model(output)
    if not isinstance(output, list) or not all(isinstance(doc, dict) for doc in output):
        return
    for i, doc in enumerate(output):
        prefix = f"{RETRIEVAL_DOCUMENTS}.{i}."
        doc = dict(doc)
        if (id_ := doc.pop("id", None)) is not None:
            yield f"{prefix}{DOCUMENT_ID}", str(id_)
        if (content := doc.pop("content", None)) is not None:
            if not isinstance(content, str):
                content = safe_json_dumps(content)
            yield f"{prefix}{DOCUMENT_CONTENT}", content
        score = doc.pop("score", None)
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            yield f"{prefix}{DOCUMENT_SCORE}", float(score)
        if doc:
            yield f"{prefix}{DOCUMENT_METADATA}", safe_json_dumps(doc)


def _get_attributes_from_message_content_list(
    obj: Iterable[Union[ResponseInputContentParam, Content]],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    for i, item in enumerate(obj):
        if item["type"] == "input_text" or item["type"] == "output_text":
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TYPE}", "text"
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TEXT}", item["text"]
        elif item["type"] == "input_image":
            if image_url := item.get("image_url"):
                yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TYPE}", "image"
                yield (
                    f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}",
                    image_url,
                )
        elif item["type"] == "input_file":
            # TODO
            ...
        elif item["type"] == "refusal":
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TYPE}", "text"
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TEXT}", item["refusal"]
        elif item["type"] == "input_audio":
            # TODO: Handle input audio (OpenAI 1.105.0+)
            ...
        elif TYPE_CHECKING:
            assert_never(item["type"])


def _get_attributes_from_response(obj: Response) -> Iterator[tuple[str, AttributeValue]]:
    yield from _get_attributes_from_tools(obj.tools)
    yield from _get_attributes_from_usage(obj.usage)
    yield from _get_attributes_from_response_output(obj.output)
    if isinstance(obj.instructions, str):
        yield from _get_attributes_from_response_instruction(obj.instructions)
    else:
        pass  # TODO: handle list instructions
    yield LLM_MODEL_NAME, obj.model
    incomplete_reason = None
    if (incomplete_details := getattr(obj, "incomplete_details", None)) is not None:
        incomplete_reason = getattr(incomplete_details, "reason", None)
    if finish_reason := _map_finish_reason(getattr(obj, "status", None), incomplete_reason):
        yield LLM_FINISH_REASON, finish_reason
    param = obj.model_dump(
        exclude_none=True,
        exclude={"object", "tools", "usage", "output", "error", "status"},
        warnings=False,
    )
    yield LLM_INVOCATION_PARAMETERS, safe_json_dumps(param)


def _get_attributes_from_tools(
    tools: Optional[Iterable[Tool]],
) -> Iterator[tuple[str, AttributeValue]]:
    if not tools:
        return
    for i, tool in enumerate(tools):
        if isinstance(tool, FunctionTool):
            yield (
                f"{LLM_TOOLS}.{i}.{TOOL_JSON_SCHEMA}",
                safe_json_dumps(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.parameters,
                            "strict": tool.strict,
                        },
                    }
                ),
            )
        else:
            pass


def _get_attributes_from_response_output(
    obj: Iterable[ResponseOutputItem],
    msg_idx: int = 0,
) -> Iterator[tuple[str, AttributeValue]]:
    tool_call_idx = 0
    for item in obj:
        if item.type == "message":
            prefix = f"{LLM_OUTPUT_MESSAGES}.{msg_idx}."
            yield from _get_attributes_from_message(item, prefix)
            msg_idx += 1
            tool_call_idx = 0
        elif item.type == "function_call":
            yield f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_ROLE}", "assistant"
            prefix = f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_TOOL_CALLS}.{tool_call_idx}."
            yield from _get_attributes_from_function_tool_call(item, prefix)
            tool_call_idx += 1
        elif item.type == "custom_tool_call":
            yield f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_ROLE}", "assistant"
            prefix = f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_TOOL_CALLS}.{tool_call_idx}."
            yield from _get_attributes_from_response_custom_tool_call(item, prefix)
            tool_call_idx += 1
        elif item.type == "file_search_call":
            yield f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_ROLE}", "assistant"
            prefix = f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_TOOL_CALLS}.{tool_call_idx}."
            yield from _get_attributes_from_response_file_search_tool_call(item, prefix)
            tool_call_idx += 1
            if item.results:
                # Close the assistant message and record the retrieved chunks as a tool message.
                msg_idx += 1
                tool_call_idx = 0
                yield from _get_attributes_from_file_search_results(
                    item, f"{LLM_OUTPUT_MESSAGES}.{msg_idx}."
                )
                msg_idx += 1
        elif item.type == "web_search_call":
            yield f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_ROLE}", "assistant"
            prefix = f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_TOOL_CALLS}.{tool_call_idx}."
            yield from _get_attributes_from_response_function_web_search(item, prefix)
            tool_call_idx += 1
        elif item.type == "computer_call":
            yield f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_ROLE}", "assistant"
            prefix = f"{LLM_OUTPUT_MESSAGES}.{msg_idx}.{MESSAGE_TOOL_CALLS}.{tool_call_idx}."
            yield from _get_attributes_from_response_computer_tool_call(item, prefix)
            tool_call_idx += 1
        elif item.type == "reasoning":
            prefix = f"{LLM_OUTPUT_MESSAGES}.{msg_idx}."
            attrs = list(_get_attributes_from_reasoning_item(item, prefix))
            if attrs:
                for k, v in attrs:
                    yield k, v
                msg_idx += 1
                tool_call_idx = 0
        elif item.type == "image_generation_call":
            ...  # TODO
        elif item.type == "code_interpreter_call":
            ...  # TODO
        elif item.type == "local_shell_call":
            ...  # TODO
        elif item.type == "mcp_call":
            ...  # TODO
        elif item.type == "mcp_list_tools":
            ...  # TODO
        elif item.type == "mcp_approval_request":
            ...  # TODO
        elif item.type == "shell_call":
            ...  # TODO
        elif item.type == "shell_call_output":
            ...  # TODO
        elif item.type == "apply_patch_call":
            ...  # TODO
        elif item.type == "apply_patch_call_output":
            ...  # TODO
        elif item.type == "compaction":
            ...  # TODO
        elif item.type == "tool_search_call":
            ...  # TODO
        elif item.type == "tool_search_output":
            ...  # TODO
        elif item.type == "function_call_output":
            ...  # TODO
        elif item.type == "computer_call_output":
            ...  # TODO
        elif item.type == "local_shell_call_output":
            ...  # TODO
        elif item.type == "mcp_approval_response":
            ...  # TODO
        elif item.type == "custom_tool_call_output":
            ...  # TODO
        elif item.type == "additional_tools":
            ...  # TODO
        elif item.type == "program":
            ...  # TODO
        elif item.type == "program_output":
            ...  # TODO
        elif item.type == "reasoning_deadline":
            ...  # TODO
        elif item.type == "current_time_reminder":
            ...  # TODO
        elif item.type == "clock_call":
            ...  # TODO
        elif item.type == "clock_call_output":
            ...  # TODO
        elif item.type == "video_metadata_call":
            ...  # TODO
        elif item.type == "video_metadata_call_output":
            ...  # TODO
        elif item.type == "video_read_call":
            ...  # TODO
        elif item.type == "video_read_call_output":
            ...  # TODO
        elif item.type == "configuration_update":
            ...  # TODO
        elif TYPE_CHECKING:
            assert_never(item)


def _get_attributes_from_response_instruction(
    instructions: Optional[str],
) -> Iterator[tuple[str, AttributeValue]]:
    if not instructions:
        return
    yield f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}", "system"
    yield f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}", instructions


def _get_attributes_from_function_tool_call(
    obj: ResponseFunctionToolCall,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    yield f"{prefix}{TOOL_CALL_ID}", obj.call_id
    yield f"{prefix}{TOOL_CALL_FUNCTION_NAME}", obj.name
    if obj.arguments != "{}":
        yield f"{prefix}{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}", obj.arguments


def _get_attributes_from_response_custom_tool_call(
    obj: ResponseCustomToolCall,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    if (call_id := obj.call_id) is not None:
        yield f"{prefix}{ToolCallAttributes.TOOL_CALL_ID}", call_id
    if (name := obj.name) is not None:
        yield f"{prefix}{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}", name
    if (input_data := obj.input) is not None:
        yield (
            f"{prefix}{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
            safe_json_dumps({"input": input_data}),
        )


def _get_attributes_from_response_file_search_tool_call(
    obj: Union[ResponseFileSearchToolCall, ResponseFileSearchToolCallParam],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    """Tool call attributes for a hosted file search (output item or replayed input item)."""
    data = _dump_model(obj)
    if not isinstance(data, Mapping):
        return
    if (id_ := data.get("id")) is not None:
        yield f"{prefix}{TOOL_CALL_ID}", id_
    yield f"{prefix}{TOOL_CALL_FUNCTION_NAME}", "file_search_call"
    if queries := data.get("queries"):
        yield f"{prefix}{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}", safe_json_dumps({"queries": queries})


def _get_attributes_from_file_search_results(
    obj: Union[ResponseFileSearchToolCall, ResponseFileSearchToolCallParam],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    """A tool message carrying the retrieved chunks of a file search.

    Results are only present when the tool was configured with `include_search_results=True`.
    """
    data = _dump_model(obj)
    if not isinstance(data, Mapping) or not (results := data.get("results")):
        return
    yield f"{prefix}{MESSAGE_ROLE}", "tool"
    if (id_ := data.get("id")) is not None:
        yield f"{prefix}{MESSAGE_TOOL_CALL_ID}", id_
    yield f"{prefix}{MESSAGE_CONTENT}", safe_json_dumps(_dump_model(results))


def _get_attributes_from_response_function_web_search(
    obj: Union[ResponseFunctionWebSearch, ResponseFunctionWebSearchParam],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    """Tool call attributes for a hosted web search (output item or replayed input item)."""
    data = _dump_model(obj)
    if not isinstance(data, Mapping):
        return
    if (id_ := data.get("id")) is not None:
        yield f"{prefix}{TOOL_CALL_ID}", id_
    yield f"{prefix}{TOOL_CALL_FUNCTION_NAME}", "web_search_call"
    if (action := _dump_model(data.get("action"))) is not None:
        if isinstance(action, Mapping):
            # Field order differs across openai SDK versions; keep the attribute deterministic.
            action = dict(sorted(action.items()))
        yield f"{prefix}{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}", safe_json_dumps(action)


def _get_attributes_from_response_computer_tool_call(
    obj: Union[ResponseComputerToolCall, dict[str, Any]],
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    call_id = obj.get("call_id") if isinstance(obj, dict) else getattr(obj, "call_id", None)
    id_ = obj.get("id") if isinstance(obj, dict) else getattr(obj, "id", None)
    if (tool_call_id := call_id or id_) is not None:
        yield f"{prefix}{TOOL_CALL_ID}", tool_call_id
    type_ = (
        obj.get("type") if isinstance(obj, dict) else getattr(obj, "type", None)
    ) or "computer_call"
    if type_ is not None:
        yield f"{prefix}{TOOL_CALL_FUNCTION_NAME}", type_

    yield from _get_computer_action_arguments(obj, prefix)


def _get_attributes_from_message(
    obj: ResponseOutputMessage,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    yield f"{prefix}{MESSAGE_ROLE}", obj.role
    text_parts: list[str] = []
    for i, item in enumerate(obj.content):
        if isinstance(item, ResponseOutputText):
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TYPE}", "text"
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TEXT}", item.text
            text_parts.append(item.text)
        elif isinstance(item, ResponseOutputRefusal):
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TYPE}", "text"
            yield f"{prefix}{MESSAGE_CONTENTS}.{i}.{MESSAGE_CONTENT_TEXT}", item.refusal
            text_parts.append(item.refusal)
        elif TYPE_CHECKING:
            assert_never(item)
    # Emit a flat message.content for consumers that don't read the multi-part form.
    if text_parts:
        yield f"{prefix}{MESSAGE_CONTENT}", "\n".join(text_parts)


def _get_attributes_from_usage(
    obj: Optional[ResponseUsage],
) -> Iterator[tuple[str, AttributeValue]]:
    if not obj:
        return
    yield LLM_TOKEN_COUNT_COMPLETION, obj.output_tokens
    yield LLM_TOKEN_COUNT_PROMPT, obj.input_tokens
    yield LLM_TOKEN_COUNT_TOTAL, obj.total_tokens
    if obj.input_tokens_details:
        yield LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, obj.input_tokens_details.cached_tokens
        if (
            cache_write_tokens := getattr(obj.input_tokens_details, "cache_write_tokens", None)
        ) is not None:
            yield LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, cache_write_tokens
    if obj.output_tokens_details:
        yield (
            LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING,
            obj.output_tokens_details.reasoning_tokens,
        )


def _get_attributes_from_reasoning_item(
    obj: ResponseReasoningItem,
    prefix: str = "",
) -> Iterator[tuple[str, AttributeValue]]:
    summary_texts = [s.text for s in obj.summary if getattr(s, "text", None)]
    content_texts = [c.text for c in (obj.content or []) if getattr(c, "text", None)]
    texts = summary_texts or content_texts
    if not texts and not obj.encrypted_content:
        return

    yield f"{prefix}{MESSAGE_ROLE}", "assistant"
    content_prefix = f"{prefix}{MESSAGE_CONTENTS}.0."
    yield f"{content_prefix}{MESSAGE_CONTENT_TYPE}", "reasoning"
    if texts:
        yield f"{content_prefix}{MESSAGE_CONTENT_TEXT}", "\n\n".join(texts)
    if obj.encrypted_content:
        yield f"{content_prefix}{MESSAGE_CONTENT_ENCRYPTED_CONTENT}", obj.encrypted_content
    if obj.id:
        yield f"{content_prefix}{MESSAGE_CONTENT_ID}", obj.id


def _map_finish_reason(status: Optional[str], incomplete_reason: Optional[str]) -> Optional[str]:
    """
    Map a Responses API status and incomplete reason to a single OpenInference finish reason.

    The more specific ``incomplete_details.reason`` (e.g. ``max_output_tokens``) takes
    precedence over the coarse ``status`` so that truncation is reported as ``length``
    rather than ``incomplete``.
    """
    if incomplete_reason:
        return _INCOMPLETE_REASON_TO_FINISH_REASON.get(incomplete_reason, incomplete_reason)
    if status:
        return _STATUS_TO_FINISH_REASON.get(status, status)
    return None


def _get_trace_status(start_exception: Optional[BaseException]) -> Status:
    """Status for the root span of a trace that is ending: ERROR if the run raised.

    The SDK ends a run's trace while the exception the run raised is still being handled:
    ``Runner.run`` ends it in the ``__exit__`` of the context manager around the run, and a
    streamed run ends it in an ``except`` or ``finally`` block. So that exception is the
    active one here. A trace opened with ``with trace(...)`` ends the same way, so its root
    is ERROR when an exception leaves the ``with`` block.

    Errors recorded on child spans don't decide it. The SDK records some before it knows
    whether the run recovers (a tool error handed back to the model, a failed agent run as
    a tool, extra handoffs, a ``max_turns`` error handler, a model retry), and some failed
    runs record none.

    Only ``Exception`` counts: a cancelled or interrupted run (``CancelledError``,
    ``GeneratorExit``, ``KeyboardInterrupt``) did not fail, so it stays OK as before. That
    includes a run timed out with ``asyncio.wait_for``: the caller gets ``TimeoutError``, but
    the run itself only sees ``CancelledError``.

    A streamed run can also fail after its trace has ended: the SDK raises some errors only
    when the caller reads the stream (``max_turns`` exceeded without a handler, and on older
    SDK versions a guardrail tripwire). Those roots stay OK, as before.
    """
    exception = sys.exc_info()[1]
    if not isinstance(exception, Exception) or exception is start_exception:
        return Status(StatusCode.OK)
    try:
        description = f"{type(exception).__name__}: {exception}"
    except Exception:
        description = type(exception).__name__
    return Status(StatusCode.ERROR, description)


def _get_span_status(obj: Span[Any]) -> Status:
    if error := getattr(obj, "error", None):
        return Status(
            status_code=StatusCode.ERROR, description=f"{error.get('message')}: {error.get('data')}"
        )
    else:
        return Status(StatusCode.OK)


INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE = (
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE
)
LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING = (
    SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING
)
LLM_TOOLS = SpanAttributes.LLM_TOOLS
METADATA = SpanAttributes.METADATA
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
RETRIEVAL_DOCUMENTS = SpanAttributes.RETRIEVAL_DOCUMENTS
TOOL_DESCRIPTION = SpanAttributes.TOOL_DESCRIPTION
TOOL_NAME = SpanAttributes.TOOL_NAME
TOOL_PARAMETERS = SpanAttributes.TOOL_PARAMETERS
GRAPH_NODE_ID = SpanAttributes.GRAPH_NODE_ID
GRAPH_NODE_PARENT_ID = SpanAttributes.GRAPH_NODE_PARENT_ID
AGENT_NAME = SpanAttributes.AGENT_NAME
SESSION_ID = SpanAttributes.SESSION_ID

DOCUMENT_CONTENT = DocumentAttributes.DOCUMENT_CONTENT
DOCUMENT_ID = DocumentAttributes.DOCUMENT_ID
DOCUMENT_METADATA = DocumentAttributes.DOCUMENT_METADATA
DOCUMENT_SCORE = DocumentAttributes.DOCUMENT_SCORE

IMAGE_URL = ImageAttributes.IMAGE_URL

MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_CONTENT_ID = MessageContentAttributes.MESSAGE_CONTENT_ID
MESSAGE_CONTENT_ENCRYPTED_CONTENT = MessageContentAttributes.MESSAGE_CONTENT_ENCRYPTED_CONTENT
MESSAGE_CONTENT_IMAGE = MessageContentAttributes.MESSAGE_CONTENT_IMAGE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON = MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON
MESSAGE_FUNCTION_CALL_NAME = MessageAttributes.MESSAGE_FUNCTION_CALL_NAME
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID

TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID

TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA

JSON = OpenInferenceMimeTypeValues.JSON.value
