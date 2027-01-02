import hashlib
import itertools
import json
import logging
import uuid
import weakref
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple, Union

from opentelemetry import context as context_api
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.trace import Event as OtelSdkEvent
from opentelemetry.sdk.trace import Resource as OtelSdkResource  # type: ignore
from opentelemetry.sdk.trace import Span as OtelSdkSpan
from opentelemetry.sdk.trace import SpanContext as OtelSdkSpanContext  # type: ignore
from opentelemetry.sdk.trace import SpanLimits as OtelSdkSpanLimits
from opentelemetry.sdk.trace import sampling as otel_sdk_sampling
from opentelemetry.sdk.trace.export import BatchSpanProcessor as OtelSdkBatchSpanProcessor
from opentelemetry.sdk.trace.export import SimpleSpanProcessor as OtelSdkSimpleSpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter as OtelSdkSpanExporter
from opentelemetry.sdk.trace.export import SpanProcessor as OtelSdkSpanProcessor  # type: ignore
from opentelemetry.trace import TraceFlags as OtelSdkTraceFlags
from opentelemetry.util.types import Attributes
from pyagentspec.component import Component as AgentSpecComponent
from pyagentspec.tracing.events.event import Event as AgentSpecEvent
from pyagentspec.tracing.spanprocessor import SpanProcessor as AgentSpecSpanProcessor
from pyagentspec.tracing.spans.span import Span as AgentSpecSpan

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


_MAX_UNSIGNED_LONG_LONG = 18446744073709551615

# Nested values deeper than this are exported as a single JSON string instead of being flattened
_MAX_FLATTENED_DEPTH = 16

_TOO_DEEPLY_NESTED_VALUE = "<value too deeply nested to serialize>"


def _try_id_to_int_conversion(id_: Optional[str]) -> int:
    """
    Convert the string ID into an integer ID as per OpenTelemetry requirement

    https://github.com/open-telemetry/opentelemetry-specification/blob/main/specification/trace/api.md#spancontext
    """
    if id_ is None:
        return id(id_)
    # We convert the id to int modulo 2**64 (unsigned long long, due to otel limitations).
    # Note also the 0 is not a valid ID, so we reduce the modulo by 1 (2**64-1)
    # and add 1 to the result
    try:
        # First we try to get the original UUID, if the id is a compliant string
        return (int(uuid.UUID(id_)) % _MAX_UNSIGNED_LONG_LONG) + 1
    except ValueError:
        pass
    try:
        # If it is not, we try to convert the id as it is
        return (int(id_) % _MAX_UNSIGNED_LONG_LONG) + 1
    except ValueError:
        pass
    # Otherwise we derive the integer from a digest of the id,
    # so that the same id always gives the same integer
    digest = hashlib.sha256(id_.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") % _MAX_UNSIGNED_LONG_LONG) + 1


def _try_json_serialization(value: Any) -> str:
    """
    Serialize the given object into the corresponding JSON string.
    If it is not JSON serializable, we simply stringify it
    """
    if isinstance(value, str):
        # Avoid quoting strings with json dump
        return str(value)
    try:
        return json.dumps(value)
    except TypeError:
        pass
    except RecursionError:
        return _TOO_DEEPLY_NESTED_VALUE
    try:
        return str(value)
    except RecursionError:
        return _TOO_DEEPLY_NESTED_VALUE


def _iter_flattened_attributes(
    attribute: Mapping[Any, Any], prefix: str = "", depth: int = 0
) -> Iterator[Tuple[str, Any]]:
    """Flatten the complex types using OpenTelemetry conventions"""
    for key, value in attribute.items():
        name = f"{prefix}{key}"
        nested_value = value
        if isinstance(value, (tuple, set, list)):
            # List-like values become dictionaries with the index as the key
            # (e.g., attribute_name.0, attribute_name.1, ...)
            nested_value = dict(enumerate(value))
        if not isinstance(nested_value, dict):
            yield name, value
        elif depth < _MAX_FLATTENED_DEPTH:
            # Dictionary attributes are flattened by adding each dict entry
            # as a separate entry with name `attribute_name.key`
            yield from _iter_flattened_attributes(nested_value, f"{name}.", depth + 1)
        else:
            yield name, _try_json_serialization(value)


def _serialize_attribute_values(
    attributes: Dict[str, Any], max_attributes: Optional[int] = None
) -> Dict[str, Any]:
    """
    Serialize the attributes dictionary using types that OpenTelemetry supports.

    At most ``max_attributes`` attributes are returned. Top-level values that need no flattening
    come first, so that they are the ones kept when the limit is reached.
    """
    allowed_types = (str, int, float, bool, bytes)
    complex_types = (dict, tuple, set, list)
    flat_attributes = {k: v for k, v in attributes.items() if not isinstance(v, complex_types)}
    nested_attributes = {k: v for k, v in attributes.items() if isinstance(v, complex_types)}
    serialized_attributes: Dict[str, Any] = {}
    for key, value in itertools.chain(
        _iter_flattened_attributes(flat_attributes), _iter_flattened_attributes(nested_attributes)
    ):
        if max_attributes is not None and len(serialized_attributes) >= max_attributes:
            break
        serialized_attributes[key] = (
            value if isinstance(value, allowed_types) else _try_json_serialization(value)
        )
    return serialized_attributes


def _summarize_component(component: AgentSpecComponent) -> Dict[str, Any]:
    return {"id": component.id, "name": component.name, "type": component.__class__.__name__}


def _dump_agentspec_model(
    model: Union[AgentSpecSpan, AgentSpecEvent], mask_sensitive_information: bool
) -> Dict[str, Any]:
    """
    Dump an Agent Spec span or event into a dictionary.

    The Agent Spec components it holds (agents, tools, LLM configs, ...) are reduced to their
    id, name and type: their configuration can hold credentials (e.g., headers, query parameters,
    or the environment of an MCP server) that must not end up in the traces.
    """
    component_fields: Dict[str, Any] = {}
    for field_name in type(model).model_fields:
        value = getattr(model, field_name, None)
        if isinstance(value, AgentSpecComponent):
            component_fields[field_name] = _summarize_component(value)
        elif (
            isinstance(value, (list, tuple))
            and len(value) > 0
            and all(isinstance(inner_value, AgentSpecComponent) for inner_value in value)
        ):
            component_fields[field_name] = [_summarize_component(c) for c in value]
    dump: Dict[str, Any] = model.model_dump(
        mask_sensitive_information=mask_sensitive_information, exclude=set(component_fields)
    )
    dump.update(component_fields)
    return dump


class _OtelSdkEvent(OtelSdkEvent):
    """Protected implementation of `opentelemetry.trace.Event`.

    Contains an ID that uniquely identifies the event.
    """

    def __init__(
        self,
        id: str,
        name: str,
        attributes: Attributes = None,
        timestamp: Optional[int] = None,
    ) -> None:
        super().__init__(name=name, attributes=attributes, timestamp=timestamp)
        self.id = id


class _OtelSdkSpan(OtelSdkSpan):
    """Protected implementation of `opentelemetry.trace.Span`.

    As Spans cannot be directly instantiated in the opentelemetry SDK,
    we create a materialization of the interface that we use internally.
    This is the same solution that opentelemetry uses to prevent anyone
    from creating a span without a tracer provider, but we need more flexibility.
    """

    def __init__(
        self,
        *args: Any,
        context_attributes: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Attributes taken from the OpenInference context when the span was created.
        # They take precedence over the attributes converted from the Agent Spec Span.
        self.context_attributes: Dict[str, Any] = dict(context_attributes or {})
        # Releases the span from the span processor's registry
        # if the Agent Spec Span is garbage collected before it ends
        self.release_on_gc: Optional[weakref.finalize] = None
        # Keys of the attributes converted from the Agent Spec Span
        self._converted_attribute_keys = set(self.attributes or {})

    def replace_converted_attributes(self, attributes: Dict[str, Any]) -> None:
        # The attributes converted from the Agent Spec Span are replaced rather than merged,
        # so that the span limits keep the ones the conversion put first, whatever the SDK
        # does once the attributes are full. Attributes set by others are kept.
        with self._lock:
            if self.end_time is not None:
                logger.warning("Setting attributes on ended span.")
                return
            other_attributes = {
                key: value
                for key, value in (self.attributes or {}).items()
                if key not in self._converted_attribute_keys
            }
            self._attributes = BoundedAttributes(
                self._limits.max_span_attributes,
                {**other_attributes, **attributes},
                immutable=False,
                max_value_len=self._limits.max_span_attribute_length,
            )
            self._converted_attribute_keys = set(attributes)

    def update_events(self, events: list[AgentSpecEvent], mask_sensitive_information: bool) -> None:
        # We update the events list by adding the missing ones
        # These events should all be _OtelSdkEvent that contain an ID
        # If they are not, we can ignore them because they don't come from us
        current_event_ids = {event.id for event in self.events if hasattr(event, "id")}
        for event in events:
            if event.id not in current_event_ids:
                self._add_event(
                    convert_agentspec_event_into_otel_event(
                        event, mask_sensitive_information, limits=self._limits
                    )
                )


def convert_agentspec_event_into_otel_event(
    event: AgentSpecEvent,
    mask_sensitive_information: bool = True,
    limits: Optional[OtelSdkSpanLimits] = None,
) -> _OtelSdkEvent:
    """
    Convert an AgentSpec Event into the equivalent OpenTelemetry Event object.

    Parameters
    ----------
    event:
        the event to convert
    mask_sensitive_information
        Whether to mask potentially sensitive information from the event attributes
    limits
        The OpenTelemetry SpanLimits to apply to the event attributes.
        If None, the limits are read from the environment.

    Returns
    -------
    opentelemetry.sdk.trace.Event
        The converted event
    """
    limits = limits or OtelSdkSpanLimits()
    try:
        event_dump = _dump_agentspec_model(event, mask_sensitive_information)
    except Exception as e:
        # If anything goes wrong, we log it, and we go on without event attributes
        logger.warning(f"Error during the dump of an event: {e}")
        event_dump = {}
    return _OtelSdkEvent(
        id=event.id,
        name=event.name or event.__class__.__name__,
        timestamp=event.timestamp,
        attributes=BoundedAttributes(
            limits.max_event_attributes,
            _serialize_attribute_values(event_dump, limits.max_event_attributes),
            immutable=True,
            max_value_len=limits.max_attribute_length,
        ),
    )


def convert_agentspec_span_into_otel_span(
    span: AgentSpecSpan,
    resource: Optional[OtelSdkResource] = None,
    mask_sensitive_information: bool = True,
    span_model_dump: Optional[Callable[[AgentSpecSpan, bool], Dict[str, Any]]] = None,
    span_to_update: Optional[_OtelSdkSpan] = None,
    limits: Optional[OtelSdkSpanLimits] = None,
    context_attributes: Optional[Dict[str, Any]] = None,
) -> _OtelSdkSpan:
    """
    Convert a AgentSpec Span into the equivalent OpenTelemetry Span object.

    Parameters
    ----------
    span:
        the span to convert
    resource:
        the OpenTelemetry Resource object to use
    mask_sensitive_information
        Whether to mask potentially sensitive information from the span and its events
    span_model_dump
        Function to dump the span model to a dictionary.
        If None, the pydantic model_dump function will be used.
    span_to_update
        OpenTelemetry Span object to be updated with new information from Agent Spec Span.
        If None, a new OpenTelemetry Span object will be created.
    limits
        The OpenTelemetry SpanLimits to apply to the span, its attributes and its events.
        If None, the limits are read from the environment.
        Ignored if ``span_to_update`` is given, as it already has its own limits.
    context_attributes
        Attributes taken from the OpenInference context (e.g., session and user ids).
        They take precedence over the attributes converted from the Agent Spec Span.
        Ignored if ``span_to_update`` is given, as it keeps the ones it was created with.

    Returns
    -------
    _OtelSdkSpan
        The converted span
    """
    try:
        if span_model_dump:
            span_attributes = span_model_dump(span, mask_sensitive_information)
        else:
            span_attributes = _dump_agentspec_model(span, mask_sensitive_information)
    except Exception as e:
        # If anything goes wrong, we log it, and we go on without span attributes
        logger.warning(f"Error during the dump of a span: {e}")
        span_attributes = {}
    # We remove the tracing information we don't want to appear in the attributes,
    # as they will be handled separately
    for attribute_to_pop in (
        "events",
        "id",
        "type",
        "name",
        "start_time",
        "end_time",
    ):
        span_attributes.pop(attribute_to_pop, None)
    # We create the objects required by OpenTelemetry with the expected information
    sampling_result = otel_sdk_sampling.SamplingResult(
        otel_sdk_sampling.Decision.RECORD_AND_SAMPLE,
        span_attributes,
    )
    trace_flags = (
        OtelSdkTraceFlags(OtelSdkTraceFlags.SAMPLED)
        if sampling_result.decision.is_sampled()  # type: ignore
        else OtelSdkTraceFlags(OtelSdkTraceFlags.DEFAULT)
    )
    # The IDs in otel are required to be integers, so we try to transform them
    trace_id = _try_id_to_int_conversion(span._trace.id if span._trace else None)
    span_id = _try_id_to_int_conversion(span.id)
    span_name = span.name or span.__class__.__name__
    if span_to_update:
        limits = span_to_update._limits
        context_attributes = span_to_update.context_attributes
    limits = limits or OtelSdkSpanLimits()
    context_attributes = context_attributes or {}
    max_span_attributes = limits.max_span_attributes
    span_attributes = _serialize_attribute_values(
        span_attributes,
        max_attributes=(
            max(max_span_attributes - len(context_attributes), 0)
            if max_span_attributes is not None
            else None
        ),
    )
    span_attributes.update(context_attributes)
    if span_to_update:
        span_to_update.replace_converted_attributes(span_attributes)
        span_to_update.update_events(span.events, mask_sensitive_information)
        return span_to_update
    else:
        return _OtelSdkSpan(
            name=span_name,
            context=OtelSdkSpanContext(
                trace_id=trace_id,
                span_id=span_id,
                is_remote=False,
                trace_flags=trace_flags,
                trace_state=sampling_result.trace_state,
            ),
            parent=(
                OtelSdkSpanContext(
                    trace_id=trace_id,
                    span_id=_try_id_to_int_conversion(span._parent_span.id),
                    is_remote=False,
                )
                if span._parent_span
                else None
            ),
            resource=resource,
            attributes=span_attributes,
            events=[
                convert_agentspec_event_into_otel_event(
                    event, mask_sensitive_information=mask_sensitive_information, limits=limits
                )
                for event in span.events
            ],
            limits=limits,
            context_attributes=context_attributes,
        )


class _OtelSpanProcessor(AgentSpecSpanProcessor, ABC):
    """AgentSpec wrapper for the OpenTelemetry SpanProcessor"""

    def __init__(
        self,
        otel_span_processor: Optional[OtelSdkSpanProcessor] = None,
        span_exporter: Optional[OtelSdkSpanExporter] = None,
        resource: Optional[OtelSdkResource] = None,
        mask_sensitive_information: bool = True,
        span_model_dump_func: Optional[Callable[[AgentSpecSpan, bool], Dict[str, Any]]] = None,
        span_limits: Optional[OtelSdkSpanLimits] = None,
    ) -> None:
        """
        AgentSpec wrapper for the OpenTelemetry SpanProcessor.

        This class forwards the calls to AgentSpec's span processors to an OpenTelemetry one.

        Parameters
        ----------
        otel_span_processor:
            The OpenTelemetry SpanProcessor to use to process spans.
            If None is given, a new instance is created.
        span_exporter:
            The OpenTelemetry SpanExporter to use to export spans.
            This parameter is ignored if an ``otel_span_processor`` is provided.
        resource:
            The OpenTelemetry Resource to use in Spans.
        mask_sensitive_information
            Whether to mask potentially sensitive information from the span and its events
        span_model_dump_func
            Function to dump the span model to a dictionary, used to get attributes in the
            transformation to OTel Span. The function accepts two parameters: the Agent Spec Span,
            and the mask_sensitive_information boolean flag.
            If None, the pydantic model_dump function on the Agent Spec Span will be used.
        span_limits:
            The OpenTelemetry SpanLimits to apply to spans and events.
            If None, the limits are read from the environment.
        """
        super().__init__(mask_sensitive_information=mask_sensitive_information)
        self.span_exporter = span_exporter
        self.resource = resource
        self.span_model_dump_func = span_model_dump_func
        self.span_limits = span_limits or OtelSdkSpanLimits()
        if otel_span_processor is not None:
            self.span_processor = otel_span_processor
        elif span_exporter is not None:
            self.span_processor = self._create_otel_span_processor(span_exporter=span_exporter)
        else:
            raise ValueError("Span exporter must be provided when no span processor is given")
        # We keep a registry of spans that we already created
        # The idea is to reuse and update the same span at start and end
        self._span_registry: Dict[str, _OtelSdkSpan] = {}

    @abstractmethod
    def _create_otel_span_processor(
        self, span_exporter: OtelSdkSpanExporter
    ) -> OtelSdkSpanProcessor:
        pass

    def _get_context_attributes(self) -> Dict[str, Any]:
        """Attributes to take from the current context when a span is created"""
        return {}

    def _create_otel_span_from_agentspec_span(self, span: AgentSpecSpan) -> _OtelSdkSpan:
        # We retrieve the span from the registry, and we update it with the new information.
        # If there's no otel span in the registry with this ID, it is created
        span_from_registry = self._span_registry.get(span.id, None)
        otel_span = convert_agentspec_span_into_otel_span(
            span=span,
            resource=self.resource,
            mask_sensitive_information=self.mask_sensitive_information,
            span_model_dump=self.span_model_dump_func,
            span_to_update=span_from_registry,
            limits=self.span_limits,
            context_attributes=(
                self._get_context_attributes() if span_from_registry is None else None
            ),
        )
        if span_from_registry is None:
            # Record the new span in the registry. If the Agent Spec Span is never ended,
            # its entry is released when the Agent Spec Span is garbage collected
            self._span_registry[span.id] = otel_span
            otel_span.release_on_gc = weakref.finalize(span, self._span_registry.pop, span.id, None)
        return otel_span

    def _release_otel_span(self, span: AgentSpecSpan) -> None:
        otel_span = self._span_registry.pop(span.id, None)
        if otel_span is not None and otel_span.release_on_gc is not None:
            otel_span.release_on_gc.detach()

    def on_start(self, span: AgentSpecSpan) -> None:
        """
        Method called at the start of a Span.

        Parameters
        ----------
        span:
            The AgentSpec span that is starting
        """
        try:
            otel_span = self._create_otel_span_from_agentspec_span(span=span)
            # If instrumentation is suppressed, we still convert the span,
            # but we don't emit anything
            if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
                return
            otel_span.start(start_time=span.start_time)
            self.span_processor.on_start(span=otel_span)
        except Exception as e:
            # Whatever happens we do not crash the execution of the assistant,
            # but we warn the user
            logger.warning(f"Exception raised during SpanProcessor `on_start`: {e}")

    def on_end(self, span: AgentSpecSpan) -> None:
        """
        Method called at the end of a Span.

        Parameters
        ----------
        span:
            The AgentSpec span that is ending
        """
        try:
            # We re-create the span because we might need to re-format
            # the changes happened in the span
            otel_span = self._create_otel_span_from_agentspec_span(span=span)
            # If instrumentation is suppressed, we manage the converted spans statuses,
            # but we don't emit anything
            if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
                return
            if otel_span.start_time is None:
                # If the span was not started for some reason, we start it manually here
                otel_span.start(start_time=span.start_time)
            otel_span.end(end_time=span.end_time)
            self.span_processor.on_end(span=otel_span)
        except Exception as e:
            # Whatever happens we do not crash the execution of the assistant,
            # but we warn the user
            logger.warning(f"Exception raised during SpanProcessor `on_end`: {e}")
        finally:
            # We remove the span from the registry, since now it's closed
            self._release_otel_span(span)

    def on_event(self, event: AgentSpecEvent, span: AgentSpecSpan) -> None:
        # No need to do anything on events occurring, everything is handled at span closure
        pass

    def startup(self) -> None:
        pass

    def shutdown(self) -> None:
        try:
            self.span_processor.shutdown()
            # Cleared in place, as the registry's `pop` is bound to the spans' finalizers
            self._span_registry.clear()
        except Exception as e:
            # Whatever happens we do not crash the execution of the assistant,
            # but we warn the user
            logger.warning(f"Exception raised during SpanProcessor `shutdown`: {e}")

    # Agent Spec calls the async variants for spans opened with `async with` (e.g. the LangGraph
    # adapter's async runs). The wrapped OpenTelemetry span processor is synchronous, so they share
    # the sync implementations.
    async def on_start_async(self, span: AgentSpecSpan) -> None:
        self.on_start(span)

    async def on_end_async(self, span: AgentSpecSpan) -> None:
        self.on_end(span)

    async def on_event_async(self, event: AgentSpecEvent, span: AgentSpecSpan) -> None:
        self.on_event(event, span)

    async def startup_async(self) -> None:
        self.startup()

    async def shutdown_async(self) -> None:
        self.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """
        Export all ended spans to the configured Exporter that have not yet been exported.

        Forwards the call to the internal OpenTelemetry span processor.
        """
        try:
            return self.span_processor.force_flush(timeout_millis=timeout_millis)
        except Exception as e:
            # Whatever happens we do not crash the execution of the assistant, but we warn the user
            logger.warning(f"Exception raised during SpanProcessor `force_flush`: {e}")
            return True


class OtelSimpleSpanProcessor(_OtelSpanProcessor):
    """AgentSpec wrapper for the OpenTelemetry SimpleSpanProcessor"""

    def _create_otel_span_processor(
        self, span_exporter: OtelSdkSpanExporter
    ) -> OtelSdkSpanProcessor:
        return OtelSdkSimpleSpanProcessor(span_exporter=span_exporter)


class OtelBatchSpanProcessor(_OtelSpanProcessor):
    """AgentSpec wrapper for the OpenTelemetry BatchSpanProcessor"""

    def _create_otel_span_processor(
        self, span_exporter: OtelSdkSpanExporter
    ) -> OtelSdkSpanProcessor:
        return OtelSdkBatchSpanProcessor(span_exporter=span_exporter)
