import ast
import json
import re
import threading
import weakref
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

import openinference.instrumentation as oi
import openinference.semconv.trace as sc
from openinference.instrumentation import (
    TraceConfig,
    get_current_trace_config,
    get_input_attributes,
    get_llm_attributes,
    get_output_attributes,
    get_span_kind_attributes,
)

__all__ = ["OpenInferenceSpanProcessor"]

_RAW_INPUT_MESSAGE_KEYS: FrozenSet[str] = frozenset(
    {
        "gen_ai.input.messages",
        "gen_ai.system_instructions",
        "gen_ai.prompt",
        "gen_ai.workflow.input",
        "gen_ai.retrieval.query.text",
        "gen_ai.vectordb.search.query",
        "gen_ai.memory.search.query",
        "gen_ai.framework.pipeline.input_data",
        "gen_ai.agent.action.tool_input",
        "gen_ai.agent.context",
        "gen_ai.agent.instructions",
        "gen_ai.agno.memory.input",
        "gen_ai.request.speech.prompt",
    }
)
_RAW_INPUT_PREFIXES: Tuple[str, ...] = ("gen_ai.prompt.",)

_RAW_OUTPUT_MESSAGE_KEYS: FrozenSet[str] = frozenset(
    {
        "gen_ai.output.messages",
        "gen_ai.completion",
        "gen_ai.response.tool_calls",
        "gen_ai.tool.args",
        "gen_ai.content.reasoning",
        "gen_ai.content.revised_prompt",
        "gen_ai.workflow.output",
        "gen_ai.response.image",
        "gen_ai.retrieval.documents",
        "gen_ai.response.speech.diarized_transcript",
        "gen_ai.framework.pipeline.output_data",
        "gen_ai.agent.final_result",
        "gen_ai.agent.finish.output",
        "gen_ai.agent.thinking",
        "gen_ai.agent.step_messages",
    }
)
_RAW_OUTPUT_PREFIXES: Tuple[str, ...] = (
    "gen_ai.completion.",
    "gen_ai.response.image.",
)

_RAW_TOOL_KEYS: FrozenSet[str] = frozenset({"gen_ai.tool.definitions"})


def _is_indexed_tool_call_arguments(key: str) -> bool:
    return key.startswith("gen_ai.tool_call.") and key.endswith(".arguments")


_RAW_INVOCATION_PARAMETER_KEYS: FrozenSet[str] = frozenset(
    {
        "gen_ai.request.temperature",
        "gen_ai.request.max_tokens",
        "gen_ai.request.top_p",
        "gen_ai.request.top_k",
        "gen_ai.request.stop_sequences",
        "gen_ai.request.frequency_penalty",
        "gen_ai.request.presence_penalty",
        "gen_ai.request.seed",
    }
)

_INPUT_EVENTS: FrozenSet[str] = frozenset({"gen_ai.content.prompt"})
_OUTPUT_EVENTS: FrozenSet[str] = frozenset({"gen_ai.content.completion"})


def _hides_input_messages(config: Optional[TraceConfig]) -> bool:
    if config is None:
        return False
    return bool(config.hide_input_messages or config.hide_input_text)


def _hides_output_messages(config: Optional[TraceConfig]) -> bool:
    if config is None:
        return False
    return bool(config.hide_output_messages or config.hide_output_text)


_LLM_PROVIDERS = {
    "ai21",
    "amazon_bedrock",
    "anthropic",
    "assembly_ai",
    "azure_ai_inference",
    "azure_openai",
    "cohere",
    "elevenlabs",
    "featherless",
    "github_models",
    "google_ai_studio",
    "gpt4all",
    "groq",
    "huggingface",
    "mistral",
    "nvidia_nim",
    "ola_krutrim",
    "ollama",
    "openai",
    "prem_ai",
    "reka_ai",
    "titan_ml",
    "together",
    "vector_dbs",
    "vertex_ai",
    "vllm",
    "xai",
}


class OpenInferenceSpanProcessor(SpanProcessor):
    """
    Augments OpenLIT GenAI spans with the corresponding OpenInference attributes.
    Add to your tracer-provider:
        provider.add_span_processor(OpenInferenceSpanProcessor())
    """

    def __init__(self, config: Optional[TraceConfig] = None) -> None:
        """
        Initialize the processor.

        Args:
            config: Controls which inputs, outputs, tools, and parameters are masked or
                redacted on exported spans. Defaults to a ``TraceConfig`` built from the
                ``OPENINFERENCE_HIDE_*`` environment variables.
        """
        super().__init__()
        self._config = config or TraceConfig()
        self._span_configs: Dict[Tuple[int, int], TraceConfig] = {}
        self._span_finalizers: Dict[Tuple[int, int], weakref.finalize] = {}
        self._span_configs_lock = threading.RLock()

    @staticmethod
    def _span_key(span: Any) -> Optional[Tuple[int, int]]:
        get_ctx = getattr(span, "get_span_context", None)
        if not callable(get_ctx):
            return None
        span_context = get_ctx()
        if span_context is None:
            return None
        trace_id = getattr(span_context, "trace_id", None)
        span_id = getattr(span_context, "span_id", None)
        if trace_id is None or span_id is None:
            return None
        return (int(trace_id), int(span_id))

    def _discard_span_config(self, span_key: Tuple[int, int]) -> None:
        with self._span_configs_lock:
            self._span_configs.pop(span_key, None)
            self._span_finalizers.pop(span_key, None)

    def _pop_span_config(self, span: Any) -> TraceConfig:
        span_key = self._span_key(span)
        if span_key is None:
            return self._config
        with self._span_configs_lock:
            finalizer = self._span_finalizers.pop(span_key, None)
            if finalizer is not None:
                finalizer.detach()
            return self._span_configs.pop(span_key, self._config)

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        """Capture any active ``using_trace_config`` override for this span's lifetime."""
        config = get_current_trace_config(self._config)
        if config is self._config:
            return
        span_key = self._span_key(span)
        if span_key is None:
            return
        with self._span_configs_lock:
            previous_finalizer = self._span_finalizers.pop(span_key, None)
            if previous_finalizer is not None:
                previous_finalizer.detach()
            self._span_configs[span_key] = config
            try:
                finalizer = weakref.finalize(span, self._discard_span_config, span_key)
                finalizer.atexit = False
                self._span_finalizers[span_key] = finalizer
            except TypeError:
                pass

    def shutdown(self) -> None:
        with self._span_configs_lock:
            for finalizer in self._span_finalizers.values():
                finalizer.detach()
            self._span_finalizers.clear()
            self._span_configs.clear()

    @staticmethod
    def _mask_attributes(config: TraceConfig, attrs: Dict[str, Any]) -> Dict[str, Any]:
        """Apply ``TraceConfig`` to OpenInference attributes; ``None`` values are dropped."""
        masked: Dict[str, Any] = {}
        for key, value in attrs.items():
            masked_value = config.mask(key, value)
            if masked_value is not None:
                masked[key] = masked_value
        return masked

    @staticmethod
    def _hidden_sides(config: TraceConfig) -> Tuple[bool, bool]:
        return (
            bool(config.hide_inputs or _hides_input_messages(config)),
            bool(config.hide_outputs or _hides_output_messages(config)),
        )

    @staticmethod
    def _without_hidden_content(config: TraceConfig, attrs: Dict[str, Any]) -> Dict[str, Any]:
        """Drop raw OpenLIT / GenAI attributes hidden by ``config``."""
        hide_input, hide_output = OpenInferenceSpanProcessor._hidden_sides(config)
        hide_tools = bool(config.hide_inputs or config.hide_llm_tools)
        hide_invocation_params = bool(config.hide_llm_invocation_parameters)
        hide_input_images = bool(config.hide_input_images)
        hide_reasoning = bool(config.hide_reasoning)
        hide_retrieval_documents = bool(config.hide_retrieval_documents)
        if not (
            hide_input
            or hide_output
            or hide_tools
            or hide_invocation_params
            or hide_input_images
            or hide_reasoning
            or hide_retrieval_documents
        ):
            return attrs

        hidden_exact: set[str] = set()
        hidden_prefixes: List[str] = []
        hide_tool_call_args = bool(config.hide_inputs or hide_output)
        if hide_input:
            hidden_exact.update(_RAW_INPUT_MESSAGE_KEYS)
            hidden_prefixes.extend(_RAW_INPUT_PREFIXES)
        if hide_input_images:
            hidden_exact.add("gen_ai.input.messages")
        if hide_tool_call_args:
            hidden_exact.add("gen_ai.tool.call.arguments")
        if hide_output:
            hidden_exact.update(_RAW_OUTPUT_MESSAGE_KEYS)
            hidden_prefixes.extend(_RAW_OUTPUT_PREFIXES)
        if hide_reasoning:
            hidden_exact.update({"gen_ai.content.reasoning", "gen_ai.agent.thinking"})
        if hide_retrieval_documents:
            hidden_exact.add("gen_ai.retrieval.documents")
        if config.hide_outputs:
            hidden_exact.add("gen_ai.tool.call.result")
        if hide_tools:
            hidden_exact.update(_RAW_TOOL_KEYS)
        if hide_invocation_params:
            hidden_exact.update(_RAW_INVOCATION_PARAMETER_KEYS)

        prefixes = tuple(hidden_prefixes)
        return {
            key: value
            for key, value in attrs.items()
            if key not in hidden_exact
            and (not prefixes or not key.startswith(prefixes))
            and not (hide_tool_call_args and _is_indexed_tool_call_arguments(key))
        }

    @staticmethod
    def _strip_hidden_events(config: TraceConfig, span: Any) -> None:
        """Drop OpenLIT / GenAI content events hidden by ``config``."""
        hide_input, hide_output = OpenInferenceSpanProcessor._hidden_sides(config)
        hide_tools = bool(config.hide_inputs or config.hide_llm_tools)
        if not (hide_input or hide_output or hide_tools):
            return
        events = getattr(span, "_events", None)
        if not events:
            return

        hide_tool_call_args = bool(config.hide_inputs or hide_output)
        input_keys = _RAW_INPUT_MESSAGE_KEYS | (
            {"gen_ai.tool.call.arguments"} if config.hide_inputs else set()
        )
        output_keys = (
            _RAW_OUTPUT_MESSAGE_KEYS
            | {"gen_ai.tool.call.arguments"}
            | ({"gen_ai.tool.call.result"} if config.hide_outputs else set())
        )

        def _is_hidden(event: Any) -> bool:
            name = getattr(event, "name", "")
            if name == "exception":
                return False
            keys = set(getattr(event, "attributes", None) or {})
            if hide_input and (
                name in _INPUT_EVENTS
                or bool(keys & input_keys)
                or any(k.startswith(_RAW_INPUT_PREFIXES) for k in keys)
            ):
                return True
            if hide_output and (
                name in _OUTPUT_EVENTS
                or bool(keys & output_keys)
                or any(k.startswith(_RAW_OUTPUT_PREFIXES) for k in keys)
            ):
                return True
            if hide_tool_call_args and any(_is_indexed_tool_call_arguments(k) for k in keys):
                return True
            if hide_tools and bool(keys & _RAW_TOOL_KEYS):
                return True
            return False

        filtered = [event for event in events if not _is_hidden(event)]
        if len(filtered) != len(events):
            span._events = filtered

    def on_end(self, span: ReadableSpan) -> None:
        config = self._pop_span_config(span)
        attrs: Dict[str, Any] = dict(getattr(span, "_attributes", None) or {})
        oi_attrs: Dict[str, Any] = {}

        if _is_tool_span(attrs):
            oi_attrs = _get_oi_tool_attributes(span)
        elif _is_chain_span(attrs):
            oi_attrs = _get_oi_chain_attributes(span)
        elif _is_llm_span(attrs):
            oi_attrs = _get_llm_attributes(span, config=config)

        if oi_attrs and span._attributes:
            span._attributes = {  # type: ignore[assignment,unused-ignore]
                **self._without_hidden_content(config, attrs),
                **self._mask_attributes(config, oi_attrs),
            }
            self._strip_hidden_events(config, span)


def _is_chain_span(attrs: Dict[str, Any]) -> bool:
    """
    Heuristic:
    True = a framework / chain / tool span.
    False: LLM span.
    """
    sys_name = str(_get_gen_ai_system(attrs, "")).lower()
    addr = attrs.get("server.address")
    port = attrs.get("server.port")

    if sys_name in _LLM_PROVIDERS:
        return False

    if addr in (None, "", "NOT_FOUND") or port in (None, "", "NOT_FOUND"):
        return True

    return False


def _is_tool_span(attrs: dict[str, Any]) -> bool:
    operation_name = attrs.get("gen_ai.operation.name")
    tool_name = attrs.get("gen_ai.tool.name")
    return operation_name == "execute_tool" or tool_name is not None


def _is_llm_span(attrs: dict[str, Any]) -> bool:
    return "gen_ai.system" in attrs or "gen_ai.provider.name" in attrs


def _get_gen_ai_system(attrs: Dict[str, Any], default: Any = None) -> Any:
    # OpenLIT 1.37.0 and later write gen_ai.provider.name instead of gen_ai.system.
    return attrs.get("gen_ai.system", attrs.get("gen_ai.provider.name", default))


def _int_safe(v: Any) -> int | None:
    try:
        return int(v)
    except Exception:
        return None


def _parse_prompt_from_events(events: Any) -> str | None:
    for ev in events or []:
        if ev.name == "gen_ai.content.prompt":
            result = ev.attributes.get("gen_ai.prompt")
            return str(result) if result is not None else None
    return None


def _parse_completion_from_events(events: Any) -> str | None:
    for ev in events or []:
        if ev.name == "gen_ai.content.completion":
            result = ev.attributes.get("gen_ai.completion")
            return str(result) if result is not None else None
    return None


_ROLE_LINE_RE = re.compile(r"^(user|assistant|system|tool):\s*(.*)$", re.IGNORECASE)


def _unflatten_prompt(flat: str) -> list[Dict[str, str]]:
    """
    Turn the newline-joined OpenLIT prompt back into a list of
    {'role': str, 'content': str} dictionaries.
    """
    msgs: list[Dict[str, str]] = []
    for line in flat.splitlines():
        m = _ROLE_LINE_RE.match(line.strip())
        if not m:
            if msgs:
                msgs[-1]["content"] += "\n" + line
            continue
        role, content = m.groups()
        msgs.append({"role": role.lower(), "content": content})
    return msgs


def _load_tool_calls(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []

    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return result
        return []
    except Exception:
        # python literal – OpenLIT sometimes dumps repr(list)
        try:
            result = ast.literal_eval(raw)
            if isinstance(result, list):
                return result
            return []
        except Exception:
            return []


def _build_messages(
    prompt: str | None,
    completion: str | None,
    tool_calls_json: Any | None,
) -> Tuple[list[oi.Message], list[oi.Message]]:
    """
    Convert OpenLIT's plain-text fields into OpenInference message objects.
    Returns (input_messages, output_messages).
    """

    input_msgs: list[oi.Message] = []
    if prompt:
        for m in _unflatten_prompt(prompt):
            content = m.get("content", "")
            if content != "" and content is not None:
                input_msgs.append(oi.Message(role=m["role"], content=str(content)))

    assistant = oi.Message(role="assistant")
    if completion == "None":
        assistant["content"] = ""
    else:
        assistant["content"] = str(completion) if completion is not None else ""
    tc_list = _load_tool_calls(tool_calls_json)
    if tc_list:
        assistant["tool_calls"] = tc_list  # type: ignore

    output_msgs = [assistant]
    return input_msgs, output_msgs


def _parse_genai_messages(raw: Any) -> list[oi.Message]:
    """Convert a JSON list of OTel GenAI {"role", "parts"} messages to OpenInference messages."""
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return []
    messages: list[oi.Message] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        texts: list[str] = []
        tool_calls: list[oi.ToolCall] = []
        parts = item.get("parts")
        for part in parts if isinstance(parts, list) else []:
            part_type = part.get("type") if isinstance(part, dict) else None
            if part_type == "text":
                texts.append(str(part.get("content", "")))
            elif part_type == "tool_call":
                function = oi.ToolCallFunction(
                    name=part.get("name", ""), arguments=part.get("arguments", {})
                )
                tool_calls.append(oi.ToolCall(id=part.get("id", ""), function=function))
            elif part_type == "tool_call_response":
                # Each tool result becomes its own tool message; openlit's Anthropic module writes
                # the results inside a user message.
                response = str(part.get("response", ""))
                messages.append(
                    oi.Message(role="tool", tool_call_id=part.get("id", ""), content=response)
                )
        if texts or tool_calls:
            message = oi.Message(role=item.get("role", ""))
            if texts:
                message["content"] = "\n".join(texts)
            if tool_calls:
                message["tool_calls"] = tool_calls
            messages.append(message)
    return messages


def parse_messages(events: Any, attrs: Dict[str, Any]) -> Tuple[list[oi.Message], list[oi.Message]]:
    # openlit 1.37+ writes the messages as these attributes instead of gen_ai.content.* events.
    if "gen_ai.input.messages" in attrs or "gen_ai.output.messages" in attrs:
        return (
            _parse_genai_messages(attrs.get("gen_ai.input.messages")),
            _parse_genai_messages(attrs.get("gen_ai.output.messages")),
        )
    prompt_text = _parse_prompt_from_events(events)
    completion_text = _parse_completion_from_events(events)
    tool_calls_json = attrs.get("gen_ai.response.tool_calls")
    return _build_messages(prompt_text, completion_text, tool_calls_json)


def _get_oi_tool_attributes(span: ReadableSpan) -> dict[str, Any]:
    openlit_attrs = dict(getattr(span, "_attributes", {}))
    oi_attrs: dict[str, Any] = {
        sc.SpanAttributes.OPENINFERENCE_SPAN_KIND: sc.OpenInferenceSpanKindValues.TOOL.value,
    }

    tool_name = openlit_attrs.get("gen_ai.tool.name")
    tool_description = openlit_attrs.get("gen_ai.tool.description")

    if tool_name:
        oi_attrs[sc.SpanAttributes.TOOL_NAME] = tool_name
    if tool_description:
        oi_attrs[sc.SpanAttributes.TOOL_DESCRIPTION] = tool_description

    prompt_txt = _parse_prompt_from_events(span.events)
    completion_txt = _parse_completion_from_events(span.events)
    if prompt_txt:
        oi_attrs.update(
            {
                sc.SpanAttributes.INPUT_MIME_TYPE: sc.OpenInferenceMimeTypeValues.TEXT.value,
                sc.SpanAttributes.INPUT_VALUE: prompt_txt,
            }
        )
    if completion_txt:
        oi_attrs.update(
            {
                sc.SpanAttributes.OUTPUT_MIME_TYPE: sc.OpenInferenceMimeTypeValues.TEXT.value,
                sc.SpanAttributes.OUTPUT_VALUE: completion_txt,
            }
        )

    oi_attrs.update(get_span_kind_attributes("tool"))
    return oi_attrs


def find_invocation_parameters(attrs: Dict[str, Any]) -> Dict[str, Any]:
    invocation: Dict[str, Any] = {}
    for parameter in ("model", "temperature", "max_tokens", "top_p", "top_k"):
        val = attrs.get(f"gen_ai.request.{parameter}")
        if val not in (None, ""):
            invocation[parameter] = val
    return invocation


def _get_oi_chain_attributes(span: ReadableSpan) -> Dict[str, Any]:
    oi_attrs: Dict[str, Any] = {}
    prompt_txt = _parse_prompt_from_events(span.events)
    completion_txt = _parse_completion_from_events(span.events)
    if prompt_txt:
        oi_attrs.update(
            get_input_attributes(prompt_txt, mime_type=sc.OpenInferenceMimeTypeValues.TEXT.value)
        )
    if completion_txt:
        oi_attrs.update(
            get_output_attributes(
                completion_txt, mime_type=sc.OpenInferenceMimeTypeValues.TEXT.value
            )
        )
    oi_attrs.update(get_span_kind_attributes("chain"))

    return oi_attrs


def _get_llm_attributes(span: ReadableSpan, config: Optional[TraceConfig] = None) -> dict[str, Any]:
    attrs = dict(getattr(span, "_attributes", {}))
    input_msgs, output_msgs = parse_messages(span.events, attrs)
    prompt_tokens = _int_safe(attrs.get("gen_ai.usage.input_tokens"))
    completion_tokens = _int_safe(attrs.get("gen_ai.usage.output_tokens"))
    total_tokens = _int_safe(attrs.get("gen_ai.usage.total_tokens"))

    token_count = oi.TokenCount()
    if prompt_tokens:
        token_count["prompt"] = prompt_tokens
    if completion_tokens:
        token_count["completion"] = completion_tokens
    if total_tokens:
        token_count["total"] = total_tokens
    # The cache counts are not folded into the prompt count. Before openlit 1.45.1, its
    # Anthropic module writes Anthropic's input_tokens, which leaves the cache out, but its
    # LangChain module writes the same gen_ai.provider.name with a count that includes it
    # (streamed ChatAnthropic), and nothing on the span tells the two apart. See the README.
    prompt_details = oi.PromptDetails()
    if cache_read := _int_safe(attrs.get("gen_ai.usage.cache_read.input_tokens")):
        prompt_details["cache_read"] = cache_read
    if cache_write := _int_safe(attrs.get("gen_ai.usage.cache_creation.input_tokens")):
        prompt_details["cache_write"] = cache_write
    if prompt_details:
        token_count["prompt_details"] = prompt_details
    reasoning_tokens = _int_safe(
        attrs.get(
            "gen_ai.usage.reasoning_tokens",
            attrs.get("gen_ai.usage.completion_tokens_details.reasoning_tokens"),
        )
    )

    invocation_params = find_invocation_parameters(attrs)
    provider_val, system_val = _extract_llm_provider_and_system(attrs)
    response_finish_reasons = attrs.get("gen_ai.response.finish_reasons")
    finish_reason = response_finish_reasons[0] if response_finish_reasons else None

    hide_input_msgs = _hides_input_messages(config)
    hide_output_msgs = _hides_output_messages(config)
    hide_invocation_params = bool(config and config.hide_llm_invocation_parameters)

    input_body: Dict[str, Any] = {}
    if not hide_input_msgs:
        input_body["messages"] = [
            {"role": m.get("role"), "content": m.get("content", "")} for m in input_msgs
        ]
    input_body["model"] = attrs.get("gen_ai.request.model")
    if not hide_invocation_params:
        input_body.update(invocation_params)

    output_body: Dict[str, Any] = {"id": attrs.get("gen_ai.response.id")}
    if not hide_output_msgs:
        output_body["messages"] = output_msgs

    oi_attrs = {
        **(
            {sc.SpanAttributes.LLM_FINISH_REASON: finish_reason}
            if finish_reason is not None
            else {}
        ),
        **(
            {sc.SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: reasoning_tokens}
            if reasoning_tokens
            else {}
        ),
        **get_llm_attributes(
            provider=provider_val,
            system=system_val,
            model_name=(
                attrs.get("gen_ai.llm.model")
                or attrs.get("gen_ai.request.model")
                or attrs.get("gen_ai.response.model")
            ),
            input_messages=input_msgs,
            output_messages=output_msgs,
            token_count=token_count,
            invocation_parameters=invocation_params or None,
        ),
        **get_input_attributes(input_body),
        **get_output_attributes(output_body),
        **get_span_kind_attributes("llm"),
    }
    return oi_attrs


def _extract_llm_provider_and_system(
    attrs: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str]]:
    """Extract validated OpenInference LLM provider and system values from span attributes."""
    provider_val: Optional[str] = str(attrs.get("gen_ai.llm.provider", "unknown")).lower()
    if provider_val not in {v.value for v in sc.OpenInferenceLLMProviderValues}:
        provider_val = None

    system_val: Optional[str] = str(_get_gen_ai_system(attrs, "unknown")).lower()
    if system_val not in {v.value for v in sc.OpenInferenceLLMSystemValues}:
        system_val = None

    return provider_val, system_val
