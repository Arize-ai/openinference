"""Response accumulator module for processing Bedrock service responses."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple, TypeVar, Union, cast

from opentelemetry import trace as trace_api
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from openinference.instrumentation import (
    get_attributes_from_context,
    get_input_attributes,
    get_output_attributes,
    get_span_kind_attributes,
)
from openinference.instrumentation.bedrock._attribute_extractor import (
    AttributeExtractor,
)
from openinference.instrumentation.bedrock._trace_collector import (
    TraceCollector,
    TraceNode,
    TraceSpan,
)
from openinference.instrumentation.bedrock.utils import _finish, _StreamClosed
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

if TYPE_CHECKING:
    from mypy_boto3_bedrock_agent_runtime.type_defs import (
        FailureTraceTypeDef,
        GuardrailTraceTypeDef,
        InvocationInputTypeDef,
        ModelInvocationInputTypeDef,
        ObservationTypeDef,
        OrchestrationModelInvocationOutputTypeDef,
        PostProcessingModelInvocationOutputTypeDef,
        PreProcessingModelInvocationOutputTypeDef,
        RationaleTypeDef,
        ResponseStreamTypeDef,
        RoutingClassifierModelInvocationOutputTypeDef,
    )

    ModelInvocationOutputTypeDef = Union[
        OrchestrationModelInvocationOutputTypeDef,
        PreProcessingModelInvocationOutputTypeDef,
        PostProcessingModelInvocationOutputTypeDef,
        RoutingClassifierModelInvocationOutputTypeDef,
    ]

_AnyT = TypeVar("_AnyT")  # Type variable for generic return type

logger = logging.getLogger(__name__)


def _get_context_metadata() -> Dict[str, Any]:
    """The metadata set with using_metadata() or using_attributes(), if any."""
    for key, value in get_attributes_from_context():
        if key == METADATA and isinstance(value, str):
            try:
                metadata = json.loads(value)
            except ValueError:
                return {}
            return metadata if isinstance(metadata, dict) else {}
    return {}


class _Attributes:
    """
    Container for span attributes and metadata.

    This class stores various attributes related to a span, including name,
    type, request and output attributes, metadata, and span kind.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        span_kind: OpenInferenceSpanKindValues = OpenInferenceSpanKindValues.LLM,
    ) -> None:
        """
        Initialize an _Attributes instance.

        Args:
            name: Optional name for the span
            span_kind: Kind of span (LLM, CHAIN, AGENT, etc.)
        """
        self.name: Optional[str] = name
        self.span_type: str = ""
        self.request_attributes: Dict[str, Any] = {}
        self.output_attributes: Dict[str, Any] = {}
        self.metadata: Dict[str, Any] = {}
        self.span_kind: OpenInferenceSpanKindValues = span_kind
        self.requires_agent_span: bool = False


class _ResponseAccumulator:
    """
    Accumulates and processes responses from BedrockAgent service.

    This class handles the processing of trace events, creating spans for different
    types of events, and managing the lifecycle of these spans. It acts as a callback
    for processing streaming responses from BedrockAgent and extracting telemetry data.
    """

    def __init__(
        self, span: Span, tracer: Tracer, request: Mapping[str, Any], idx: int = 0
    ) -> None:
        """
        Initialize the ResponseAccumulator.

        Args:
            span: The parent span for tracing
            tracer: The tracer instance for creating new spans
            request: The request parameters sent to Bedrock
            idx: Index for the accumulator, useful when handling multiple responses
        """
        self._span = span
        # Joined once when the stream ends, so a chunk never copies the text before it.
        self._final_response_chunks: List[str] = []
        self._request_parameters = request
        self.tracer = tracer
        self._is_finished: bool = False
        self.trace_collector = TraceCollector()

        # Track model invocation inputs for matching with outputs
        self.model_inputs: Dict[str, Dict[str, Any]] = {}

        # What each trace node's subtree yields, so nested nodes are searched once each
        # rather than once per ancestor.
        self._input_attributes_cache: Dict[TraceNode, Optional[Dict[str, Any]]] = {}
        self._output_attributes_cache: Dict[TraceNode, Dict[str, Any]] = {}
        self._span_time_cache: Dict[Tuple[TraceNode, str, bool], Optional[int]] = {}

    def __call__(self, obj: _AnyT) -> _AnyT:
        """
        Process an object received from the Bedrock service.

        This method is called for each chunk of data received from Bedrock.
        It handles different types of responses:
        - Dictionary responses with chunks (containing output text)
        - Dictionary responses with traces (containing telemetry data)
        - StopIteration/StopAsyncIteration signals (end of stream)
        - Exception objects (error handling)

        Args:
            obj: The object to process from the Bedrock service response

        Returns:
            The same object, allowing for pass-through processing

        Raises:
            Exception: Re-raises any exception after recording it in the span
        """
        if isinstance(obj, dict):
            try:
                stream_event = cast("ResponseStreamTypeDef", obj)
                if "chunk" in stream_event:
                    chunk = stream_event["chunk"]
                    if "bytes" in chunk:
                        self._final_response_chunks.append(chunk["bytes"].decode("utf-8"))
                elif "trace" in stream_event:
                    self.trace_collector.collect(stream_event)
            except Exception:
                logger.warning("Failed to process agent response event", exc_info=True)
        elif isinstance(obj, (StopIteration, StopAsyncIteration)):
            try:
                self._set_output_attributes()
                self._process_traces()
                self._finish_tracing(closed=isinstance(obj, _StreamClosed))
            except Exception:
                logger.warning("Failed to finish agent tracing", exc_info=True)
                self._span.end()
        elif isinstance(obj, BaseException):
            try:
                self._set_output_attributes()
                self._process_traces()
                self._handle_exception(obj)
            except Exception:
                logger.warning("Failed to handle agent exception", exc_info=True)
                self._span.end()
        return obj

    def _set_output_attributes(self) -> None:
        if self._final_response_chunks:
            self._span.set_attributes(get_output_attributes("".join(self._final_response_chunks)))

    def _process_traces(self) -> None:
        """
        Process the collected traces and create spans.

        This method is called when all traces have been collected and need to be
        processed into OpenTelemetry spans. It starts the recursive span creation
        process using the initial trace node as the root.
        """
        self._create_spans(self._span, self.trace_collector.initial_node)

    def _create_chain_span(
        self,
        parent_span: Optional[Span],
        attributes: _Attributes,
        start_time: Optional[int] = None,
    ) -> Span:
        """
        Create a new span with the given attributes.

        This method creates a new OpenTelemetry span as a child of the parent span,
        with attributes derived from the provided _Attributes object. It handles
        setting span attributes, extracting and merging metadata, and setting the
        appropriate start time.

        Args:
            parent_span: The parent span for this new span
            attributes: The attributes object containing span properties
            start_time: Optional explicit start time for the span (nanoseconds)

        Returns:
            The newly created span
        """
        # Extract start time from attributes metadata if available
        start_time = (
            attributes.metadata.get("startTime", None) if attributes.metadata else start_time
        )

        # Create the span with appropriate context
        span = self.tracer.start_span(
            name=attributes.name or "LLM",
            context=trace_api.set_span_in_context(parent_span if parent_span else self._span),
            start_time=int(start_time) if start_time else None,
            attributes=get_span_kind_attributes(attributes.span_kind),
        )

        # Collect and merge metadata from various sources
        metadata = attributes.metadata or {}

        # Set request attributes and extract any metadata
        if attributes.request_attributes:
            if "metadata" in attributes.request_attributes:
                metadata.update(attributes.request_attributes.pop("metadata"))
            span.set_attributes(attributes.request_attributes)

        # Set output attributes and extract any metadata
        if attributes.output_attributes:
            if "metadata" in attributes.output_attributes:
                metadata.update(attributes.output_attributes.pop("metadata"))
            span.set_attributes(attributes.output_attributes)

        # Add collected metadata as a JSON string, keeping the metadata that start_span
        # took from the context. The application's entries win on a shared key.
        if metadata:
            span.set_attribute(METADATA, json.dumps({**metadata, **_get_context_metadata()}))

        return span

    def _fetch_span_time(
        self,
        attributes: _Attributes,
        trace_span: Union[TraceNode, TraceSpan],
        time_key: str,
        reverse: bool = False,
    ) -> Optional[int]:
        """
        Fetch span time (start or end) from attributes or trace span.

        This method recursively searches for timestamp information in the trace data.
        It first checks the attributes metadata, then searches through the trace span
        data structure, looking in both model invocation outputs and observations.

        Args:
            attributes: The attributes object that may contain timing metadata
            trace_span: The trace span to extract time from
            time_key: The key to look for ('startTime' or 'endTime')
            reverse: Whether to traverse spans and chunks in reverse order
                     (useful for finding end times which are typically at the end)

        Returns:
            The timestamp in nanoseconds if found, None otherwise
        """
        # First check if time is already in attributes metadata
        if attributes.metadata and (time_value := attributes.metadata.get(time_key)):
            return int(time_value)

        if not isinstance(trace_span, TraceNode):
            return None

        cache_key = (trace_span, time_key, reverse)
        if cache_key not in self._span_time_cache:
            self._span_time_cache[cache_key] = self._find_span_time(trace_span, time_key, reverse)
        return self._span_time_cache[cache_key]

    def _find_span_time(
        self,
        trace_span: TraceNode,
        time_key: str,
        reverse: bool,
    ) -> Optional[int]:
        """Search a trace node's subtree for a timestamp; see _fetch_span_time."""
        spans = trace_span.spans[::-1] if reverse else trace_span.spans

        for span in spans:
            chunks = span.chunks[::-1] if reverse else span.chunks

            for trace_data in chunks:
                if "orchestrationTrace" in trace_data:
                    orch_data = trace_data["orchestrationTrace"]
                    if "modelInvocationOutput" in orch_data:
                        orch_mo = orch_data["modelInvocationOutput"]
                        metadata = AttributeExtractor.get_metadata_attributes(
                            orch_mo["metadata"] if "metadata" in orch_mo else None
                        )
                        if time_value := metadata.get(time_key):
                            return int(time_value)
                    if "observation" in orch_data:
                        obs = orch_data["observation"]
                        if "finalResponse" in obs:
                            final_response = obs["finalResponse"]
                            if "metadata" in final_response:
                                metadata = AttributeExtractor.get_metadata_attributes(
                                    final_response["metadata"]
                                )
                                if time_value := metadata.get(time_key):
                                    return int(time_value)
                elif "preProcessingTrace" in trace_data:
                    pre_data = trace_data["preProcessingTrace"]
                    if "modelInvocationOutput" in pre_data:
                        pre_mo = pre_data["modelInvocationOutput"]
                        metadata = AttributeExtractor.get_metadata_attributes(
                            pre_mo["metadata"] if "metadata" in pre_mo else None
                        )
                        if time_value := metadata.get(time_key):
                            return int(time_value)
                elif "postProcessingTrace" in trace_data:
                    post_data = trace_data["postProcessingTrace"]
                    if "modelInvocationOutput" in post_data:
                        post_mo = post_data["modelInvocationOutput"]
                        metadata = AttributeExtractor.get_metadata_attributes(
                            post_mo["metadata"] if "metadata" in post_mo else None
                        )
                        if time_value := metadata.get(time_key):
                            return int(time_value)
                elif "guardrailTrace" in trace_data:
                    guardrail_data = trace_data["guardrailTrace"]
                    if "metadata" in guardrail_data:
                        metadata = AttributeExtractor.get_metadata_attributes(
                            guardrail_data["metadata"]
                        )
                        if time_value := metadata.get(time_key):
                            return int(time_value)
                elif "failureTrace" in trace_data:
                    failure_data = trace_data["failureTrace"]
                    if "metadata" in failure_data:
                        metadata = AttributeExtractor.get_metadata_attributes(
                            failure_data["metadata"]
                        )
                        if time_value := metadata.get(time_key):
                            return int(time_value)
                elif "routingClassifierTrace" in trace_data:
                    routing_data = trace_data["routingClassifierTrace"]
                    if "modelInvocationOutput" in routing_data:
                        routing_mo = routing_data["modelInvocationOutput"]
                        metadata = AttributeExtractor.get_metadata_attributes(
                            routing_mo["metadata"] if "metadata" in routing_mo else None
                        )
                        if time_value := metadata.get(time_key):
                            return int(time_value)
                    if "observation" in routing_data:
                        obs = routing_data["observation"]
                        if "finalResponse" in obs:
                            final_response = obs["finalResponse"]
                            if "metadata" in final_response:
                                metadata = AttributeExtractor.get_metadata_attributes(
                                    final_response["metadata"]
                                )
                                if time_value := metadata.get(time_key):
                                    return int(time_value)

            # Recursively check nested nodes
            if isinstance(span, TraceNode):
                if time_value := self._fetch_span_time(_Attributes(), span, time_key, reverse):
                    return int(time_value)

        return None

    def _fetch_span_start_time(
        self, attributes: _Attributes, trace_span: Union[TraceSpan, TraceNode]
    ) -> Optional[int]:
        """
        Fetch the start time for a span.

        Args:
            attributes: The attributes object that may contain timing metadata
            trace_span: The trace span to extract time from

        Returns:
            The start timestamp in nanoseconds if found, None otherwise
        """
        return self._fetch_span_time(attributes, trace_span, "startTime", reverse=False)

    def _fetch_span_end_time(
        self, attributes: _Attributes, trace_span: Union[TraceSpan, TraceNode]
    ) -> Optional[int]:
        """
        Fetch the end time for a span.

        Args:
            attributes: The attributes object that may contain timing metadata
            trace_span: The trace span to extract time from

        Returns:
            The end timestamp in nanoseconds if found, None otherwise
        """
        return self._fetch_span_time(attributes, trace_span, "endTime", reverse=True)

    def _set_parent_span_input_attributes(
        self, attributes: _Attributes, trace_span: Union[TraceSpan, TraceNode]
    ) -> None:
        """
        Set input attributes for the parent span from trace data.

        Args:
            attributes (_Attributes): The attributes object to update
            trace_span (TraceSpan): The trace span to extract attributes from
        """
        if not isinstance(trace_span, TraceNode):
            return
        if input_attributes := self._get_input_attributes(trace_span):
            attributes.request_attributes = {**input_attributes, **attributes.request_attributes}

    def _get_input_attributes(self, trace_span: TraceNode) -> Optional[Dict[str, Any]]:
        """Memoized _find_input_attributes."""
        if trace_span not in self._input_attributes_cache:
            self._input_attributes_cache[trace_span] = self._find_input_attributes(trace_span)
        return self._input_attributes_cache[trace_span]

    def _find_input_attributes(self, trace_span: TraceNode) -> Optional[Dict[str, Any]]:
        """Search a trace node's subtree for the input attributes of its span."""
        # First check the node's own chunks (for agent-collaborator nodes)
        for trace_data in trace_span.chunks:
            if "orchestrationTrace" in trace_data:
                orch_data = trace_data["orchestrationTrace"]
                if "invocationInput" in orch_data:
                    invocation_input = orch_data["invocationInput"]
                    if trace_span.node_type == "agent-collaborator":
                        attrs = AttributeExtractor.get_attributes_from_invocation_input(
                            invocation_input
                        )
                    else:
                        attrs = (
                            AttributeExtractor.get_parent_input_attributes_from_invocation_input(
                                invocation_input
                            )
                        )
                    if attrs:
                        return dict(attrs)
            elif "routingClassifierTrace" in trace_data:
                routing_data = trace_data["routingClassifierTrace"]
                if (
                    "invocationInput" in routing_data
                    and trace_span.node_type == "agent-collaborator"
                ):
                    invocation_input = routing_data["invocationInput"]
                    attrs = AttributeExtractor.get_attributes_from_invocation_input(
                        invocation_input
                    )
                    if attrs:
                        return dict(attrs)

        # Then check spans
        for span in trace_span.spans:
            for trace_data in span.chunks:
                if "orchestrationTrace" in trace_data:
                    orch_data = trace_data["orchestrationTrace"]
                    if "modelInvocationInput" in orch_data:
                        mi = orch_data["modelInvocationInput"]
                        text = mi["text"] if "text" in mi else ""
                        for message in AttributeExtractor.get_messages_object(text):
                            if message.get("role") == "user" and (
                                input_value := message.get("content")
                            ):
                                return dict(get_input_attributes(input_value))
                    if "invocationInput" in orch_data:
                        attrs = (
                            AttributeExtractor.get_parent_input_attributes_from_invocation_input(
                                orch_data["invocationInput"]
                            )
                        )
                        if attrs:
                            return dict(attrs)
                elif "preProcessingTrace" in trace_data:
                    pre_data = trace_data["preProcessingTrace"]
                    if "modelInvocationInput" in pre_data:
                        mi = pre_data["modelInvocationInput"]
                        text = mi["text"] if "text" in mi else ""
                        for message in AttributeExtractor.get_messages_object(text):
                            if message.get("role") == "user" and (
                                input_value := message.get("content")
                            ):
                                return dict(get_input_attributes(input_value))
                elif "postProcessingTrace" in trace_data:
                    post_data = trace_data["postProcessingTrace"]
                    if "modelInvocationInput" in post_data:
                        mi = post_data["modelInvocationInput"]
                        text = mi["text"] if "text" in mi else ""
                        for message in AttributeExtractor.get_messages_object(text):
                            if message.get("role") == "user" and (
                                input_value := message.get("content")
                            ):
                                return dict(get_input_attributes(input_value))
                elif "routingClassifierTrace" in trace_data:
                    routing_data = trace_data["routingClassifierTrace"]
                    if "modelInvocationInput" in routing_data:
                        mi = routing_data["modelInvocationInput"]
                        text = mi["text"] if "text" in mi else ""
                        for message in AttributeExtractor.get_messages_object(text):
                            if message.get("role") == "user" and (
                                input_value := message.get("content")
                            ):
                                return dict(get_input_attributes(input_value))

            # Recursively check nested nodes
            if isinstance(span, TraceNode):
                return self._get_input_attributes(span)
        return None

    def _set_parent_span_output_attributes(
        self, attributes: _Attributes, trace_span: Union[TraceSpan, TraceNode]
    ) -> None:
        """
        Set output attributes for the parent span from trace data.

        Args:
            attributes (_Attributes): The attributes object to update
            trace_span (TraceSpan): The trace span to extract attributes from
        """
        if not isinstance(trace_span, TraceNode):
            return
        attributes.request_attributes.update(self._get_output_attributes(trace_span))

    def _get_output_attributes(self, trace_span: TraceNode) -> Dict[str, Any]:
        """Memoized _find_output_attributes."""
        if (output_attributes := self._output_attributes_cache.get(trace_span)) is None:
            output_attributes = self._find_output_attributes(trace_span)
            self._output_attributes_cache[trace_span] = output_attributes
        return output_attributes

    def _find_output_attributes(self, trace_span: TraceNode) -> Dict[str, Any]:
        """Search a trace node's subtree for the output attributes of its span."""
        # First check the node's own chunks (for agent-collaborator nodes)
        for trace_data in trace_span.chunks[::-1]:
            if "orchestrationTrace" in trace_data:
                orch_data = trace_data["orchestrationTrace"]
                if "observation" in orch_data:
                    observation = orch_data["observation"]
                    if trace_span.node_type == "agent-collaborator":
                        return dict(AttributeExtractor.get_attributes_from_observation(observation))
                    elif "finalResponse" in observation:
                        final_response = observation["finalResponse"]
                        if "text" in final_response and (text := final_response["text"]):
                            return dict(get_output_attributes(text))
                        return {}
            elif "routingClassifierTrace" in trace_data:
                routing_data = trace_data["routingClassifierTrace"]
                if "observation" in routing_data:
                    observation = routing_data["observation"]
                    if trace_span.node_type == "agent-collaborator":
                        return dict(AttributeExtractor.get_attributes_from_observation(observation))
                    elif "finalResponse" in observation:
                        final_response = observation["finalResponse"]
                        if "text" in final_response and (text := final_response["text"]):
                            return dict(get_output_attributes(text))
                        return {}

        # Then check spans
        for span in trace_span.spans[::-1]:
            for trace_data in span.chunks[::-1]:
                if "preProcessingTrace" in trace_data:
                    pre_data = trace_data["preProcessingTrace"]
                    if "modelInvocationOutput" in pre_data:
                        pre_output = pre_data["modelInvocationOutput"]
                        if "parsedResponse" in pre_output:
                            pre_parsed = pre_output["parsedResponse"]
                            if "rationale" in pre_parsed and (
                                output_text := pre_parsed["rationale"]
                            ):
                                return dict(get_output_attributes(output_text))
                elif "postProcessingTrace" in trace_data:
                    post_data = trace_data["postProcessingTrace"]
                    if "modelInvocationOutput" in post_data:
                        post_output = post_data["modelInvocationOutput"]
                        if "parsedResponse" in post_output:
                            post_parsed = post_output["parsedResponse"]
                            if "text" in post_parsed and (output_text := post_parsed["text"]):
                                return dict(get_output_attributes(output_text))
                elif "orchestrationTrace" in trace_data:
                    orch_data = trace_data["orchestrationTrace"]
                    if "observation" in orch_data:
                        observation = orch_data["observation"]
                        if "finalResponse" in observation:
                            final_response = observation["finalResponse"]
                            if "text" in final_response and (text := final_response["text"]):
                                return dict(get_output_attributes(text))
                            return {}
                elif "routingClassifierTrace" in trace_data:
                    routing_data = trace_data["routingClassifierTrace"]
                    if "modelInvocationOutput" in routing_data:
                        routing_output = routing_data["modelInvocationOutput"]
                        if output_value := AttributeExtractor.get_output_value(routing_output):
                            return dict(get_output_attributes(output_value))

            # Recursively check nested nodes
            if isinstance(span, TraceNode):
                return self._get_output_attributes(span)
        return {}

    def _create_spans(self, parent_span: Span, trace_node: TraceNode) -> None:
        """
        Create spans recursively from trace nodes.

        This method processes each trace span in the trace node, creating OpenTelemetry
        spans for each one. It handles setting span attributes, determining span kind,
        and recursively processing child spans. It also manages span timing by fetching
        start and end times from the trace data.

        Args:
            parent_span: The parent span to attach new spans to
            trace_node: The trace node containing spans to process
        """
        for trace_span in trace_node.spans:
            attributes = self._prepare_span_attributes(trace_span)

            # Set span kind based on trace span type
            if isinstance(trace_span, TraceNode):
                attributes.span_kind = OpenInferenceSpanKindValues.CHAIN
                if trace_span.node_type == "agent-collaborator":
                    attributes.span_kind = OpenInferenceSpanKindValues.AGENT
                self._set_parent_span_input_attributes(attributes, trace_span)
                self._set_parent_span_output_attributes(attributes, trace_span)

            # Create span with appropriate timing
            start_time = self._fetch_span_start_time(attributes, trace_span)

            span = self._create_chain_span(parent_span, attributes, start_time)
            status_code = StatusCode.OK
            if attributes.span_kind == OpenInferenceSpanKindValues.GUARDRAIL:
                intervening_guardrails = attributes.metadata.get("intervening_guardrails", [])
                if AttributeExtractor.is_blocked_guardrail(intervening_guardrails):
                    status_code = StatusCode.ERROR
            span.set_status(Status(status_code))

            # Process child spans recursively
            if isinstance(trace_span, TraceNode):
                self._create_spans(span, trace_span)

            # End span with appropriate timing
            end_time = self._fetch_span_end_time(attributes, trace_span)
            span.end(end_time=int(end_time) if end_time else None)

    def _handle_exception(self, obj: BaseException) -> None:
        """
        Handle an exception object.

        Args:
            obj (BaseException): The exception to handle.
        """
        self._span.record_exception(obj)
        self._span.set_status(Status(StatusCode.ERROR, str(obj)))
        self._span.end()

    @classmethod
    def _prepare_span_attributes(cls, trace_span_data: Union[TraceSpan, TraceNode]) -> _Attributes:
        """
        Extract attributes from a TraceSpan.

        This method analyzes a TraceSpan and extracts relevant attributes for creating
        an OpenTelemetry span. It processes each chunk in the trace span and delegates
        to specialized processing methods based on the event type found in the chunk.

        Args:
            trace_span_data: The TraceSpan to extract attributes from

        Returns:
            An _Attributes object containing the extracted attributes
        """
        _attributes = _Attributes()

        # Set name from node type if it's a TraceNode
        if isinstance(trace_span_data, TraceNode):
            if trace_span_data.node_type == "guardrailTrace":
                pre_or_post = trace_span_data.node_trace_id.split("-")[-1]
                _attributes.name = pre_or_post + "GuardrailTrace"
            else:
                _attributes.name = trace_span_data.node_type
            cls._process_trace_node(trace_span_data, _attributes)
            return _attributes

        # Process each chunk in the trace span
        for trace_data in trace_span_data.chunks:
            if "orchestrationTrace" in trace_data:
                orch_data = trace_data["orchestrationTrace"]
                if "modelInvocationInput" in orch_data:
                    cls._process_model_invocation_input(
                        orch_data["modelInvocationInput"], _attributes
                    )
                if "modelInvocationOutput" in orch_data:
                    cls._process_model_invocation_output(
                        orch_data["modelInvocationOutput"], _attributes
                    )
                if "invocationInput" in orch_data:
                    cls._process_invocation_input(orch_data["invocationInput"], _attributes)
                if "observation" in orch_data:
                    cls._process_observation(orch_data["observation"], _attributes)
                if "rationale" in orch_data:
                    cls._process_rationale(orch_data["rationale"], _attributes)
            elif "preProcessingTrace" in trace_data:
                pre_data = trace_data["preProcessingTrace"]
                if "modelInvocationInput" in pre_data:
                    cls._process_model_invocation_input(
                        pre_data["modelInvocationInput"], _attributes
                    )
                if "modelInvocationOutput" in pre_data:
                    cls._process_model_invocation_output(
                        pre_data["modelInvocationOutput"], _attributes
                    )
            elif "postProcessingTrace" in trace_data:
                post_data = trace_data["postProcessingTrace"]
                if "modelInvocationInput" in post_data:
                    cls._process_model_invocation_input(
                        post_data["modelInvocationInput"], _attributes
                    )
                if "modelInvocationOutput" in post_data:
                    cls._process_model_invocation_output(
                        post_data["modelInvocationOutput"], _attributes
                    )
            elif "guardrailTrace" in trace_data:
                cls._process_guardrail_trace(trace_data["guardrailTrace"], _attributes)
            elif "failureTrace" in trace_data:
                cls._process_failure_trace(trace_data["failureTrace"], _attributes)
            elif "routingClassifierTrace" in trace_data:
                routing_data = trace_data["routingClassifierTrace"]
                if "modelInvocationInput" in routing_data:
                    cls._process_model_invocation_input(
                        routing_data["modelInvocationInput"], _attributes
                    )
                if "modelInvocationOutput" in routing_data:
                    cls._process_model_invocation_output(
                        routing_data["modelInvocationOutput"], _attributes
                    )
                if "invocationInput" in routing_data:
                    cls._process_invocation_input(routing_data["invocationInput"], _attributes)
                if "observation" in routing_data:
                    cls._process_observation(routing_data["observation"], _attributes)
        return _attributes

    @classmethod
    def _process_trace_node(cls, trace_node: TraceNode, attributes: _Attributes) -> None:
        """
        Process trace node data. This extracts metadata attributes and adds them
        to the trace node span. This includes routingClassifierTrace, orchestrationTrace,
        guardrailTrace, etc.
        """
        for trace_data in trace_node.chunks:
            if "orchestrationTrace" in trace_data:
                orch_data = trace_data["orchestrationTrace"]
                if trace_node.node_type == "agent-collaborator" and "invocationInput" in orch_data:
                    invocation_input = orch_data["invocationInput"]
                    if "agentCollaboratorInvocationInput" in invocation_input:
                        agent_collab_info = invocation_input["agentCollaboratorInvocationInput"]
                        agent_collaborator_name = (
                            agent_collab_info["agentCollaboratorName"]
                            if "agentCollaboratorName" in agent_collab_info
                            else ""
                        )
                        invocation_type = (
                            invocation_input["invocationType"]
                            if "invocationType" in invocation_input
                            else ""
                        )
                        if agent_collaborator_name:
                            attributes.name = (
                                f"{invocation_type.lower()}[{agent_collaborator_name}]"
                            )
                if "modelInvocationOutput" in orch_data:
                    orch_mo = orch_data["modelInvocationOutput"]
                    attributes.metadata.update(
                        AttributeExtractor.get_metadata_attributes(
                            orch_mo["metadata"] if "metadata" in orch_mo else None
                        )
                    )
                if "observation" in orch_data:
                    orch_obs = orch_data["observation"]
                    if "finalResponse" in orch_obs:
                        final_response = orch_obs["finalResponse"]
                        if "metadata" in final_response:
                            attributes.metadata.update(
                                AttributeExtractor.get_metadata_attributes(
                                    final_response["metadata"]
                                )
                            )
            elif "preProcessingTrace" in trace_data:
                pre_data = trace_data["preProcessingTrace"]
                if "modelInvocationOutput" in pre_data:
                    pre_mo = pre_data["modelInvocationOutput"]
                    attributes.metadata.update(
                        AttributeExtractor.get_metadata_attributes(
                            pre_mo["metadata"] if "metadata" in pre_mo else None
                        )
                    )
            elif "postProcessingTrace" in trace_data:
                post_data = trace_data["postProcessingTrace"]
                if "modelInvocationOutput" in post_data:
                    post_mo = post_data["modelInvocationOutput"]
                    attributes.metadata.update(
                        AttributeExtractor.get_metadata_attributes(
                            post_mo["metadata"] if "metadata" in post_mo else None
                        )
                    )
            elif "guardrailTrace" in trace_data:
                guardrail_data = trace_data["guardrailTrace"]
                if "metadata" in guardrail_data:
                    attributes.metadata.update(
                        AttributeExtractor.get_metadata_attributes(guardrail_data["metadata"])
                    )
            elif "failureTrace" in trace_data:
                failure_data = trace_data["failureTrace"]
                if "metadata" in failure_data:
                    attributes.metadata.update(
                        AttributeExtractor.get_metadata_attributes(failure_data["metadata"])
                    )
            elif "routingClassifierTrace" in trace_data:
                routing_data = trace_data["routingClassifierTrace"]
                if (
                    trace_node.node_type == "agent-collaborator"
                    and "invocationInput" in routing_data
                ):
                    invocation_input = routing_data["invocationInput"]
                    if "agentCollaboratorInvocationInput" in invocation_input:
                        agent_collab_info = invocation_input["agentCollaboratorInvocationInput"]
                        agent_collaborator_name = (
                            agent_collab_info["agentCollaboratorName"]
                            if "agentCollaboratorName" in agent_collab_info
                            else ""
                        )
                        invocation_type = (
                            invocation_input["invocationType"]
                            if "invocationType" in invocation_input
                            else ""
                        )
                        if agent_collaborator_name:
                            attributes.name = (
                                f"{invocation_type.lower()}[{agent_collaborator_name}]"
                            )
                if "modelInvocationOutput" in routing_data:
                    routing_mo = routing_data["modelInvocationOutput"]
                    attributes.metadata.update(
                        AttributeExtractor.get_metadata_attributes(
                            routing_mo["metadata"] if "metadata" in routing_mo else None
                        )
                    )
                if "observation" in routing_data:
                    routing_obs = routing_data["observation"]
                    if "finalResponse" in routing_obs:
                        final_response = routing_obs["finalResponse"]
                        if "metadata" in final_response:
                            attributes.metadata.update(
                                AttributeExtractor.get_metadata_attributes(
                                    final_response["metadata"]
                                )
                            )

    @classmethod
    def _process_model_invocation_input(
        cls, model_invocation_input: ModelInvocationInputTypeDef, attributes: _Attributes
    ) -> None:
        """
        Process model invocation input data.

        Extracts attributes from model invocation input events and updates the
        attributes object with request attributes. Also sets the span name to "LLM"
        and the span kind to LLM.

        Args:
            model_invocation_input: The ModelInvocationInputTypeDef to process
            attributes: The attributes object to update
        """
        attributes.request_attributes.update(
            AttributeExtractor.get_attributes_from_model_invocation_input(model_invocation_input)
        )
        attributes.name = "LLM"
        attributes.span_kind = OpenInferenceSpanKindValues.LLM

    @classmethod
    def _process_model_invocation_output(
        cls, model_invocation_output: ModelInvocationOutputTypeDef, attributes: _Attributes
    ) -> None:
        """
        Process model invocation output data.

        Extracts attributes from model invocation output events and updates the
        attributes object with output attributes and metadata.

        Args:
            model_invocation_output: The model invocation output TypedDict to process
            attributes: The attributes object to update
        """
        attributes.output_attributes.update(
            AttributeExtractor.get_attributes_from_model_invocation_output(model_invocation_output)
        )
        attributes.metadata.update(
            AttributeExtractor.get_metadata_attributes(
                model_invocation_output["metadata"]
                if "metadata" in model_invocation_output
                else None
            )
        )

    @classmethod
    def _process_invocation_input(
        cls, invocation_input: InvocationInputTypeDef, attributes: _Attributes
    ) -> None:
        """
        Process invocation input data.

        Extracts attributes from invocation input events and updates the attributes
        object with request attributes. Also sets the span name and kind based on
        the invocation type, handling special cases for agent collaborator invocations.

        Args:
            invocation_input: The InvocationInputTypeDef to process
            attributes: The attributes object to update
        """
        invocation_type = (
            invocation_input["invocationType"] if "invocationType" in invocation_input else ""
        )

        if "agentCollaboratorInvocationInput" in invocation_input:
            agent_collab_info = invocation_input["agentCollaboratorInvocationInput"]
            agent_collaborator_name = (
                agent_collab_info["agentCollaboratorName"]
                if "agentCollaboratorName" in agent_collab_info
                else ""
            )
            attributes.name = f"{invocation_type.lower()}[{agent_collaborator_name}]"
            attributes.span_kind = OpenInferenceSpanKindValues.AGENT
            attributes.span_type = "agent_collaborator"
        else:
            attributes.name = invocation_type.lower()
            attributes.span_kind = OpenInferenceSpanKindValues.TOOL

        attributes.request_attributes.update(
            AttributeExtractor.get_attributes_from_invocation_input(invocation_input)
        )

    @classmethod
    def _process_observation(cls, observation: ObservationTypeDef, attributes: _Attributes) -> None:
        """
        Process observation data.

        Extracts attributes from observation events and updates the attributes
        object with output attributes and metadata.

        Args:
            observation: The ObservationTypeDef to process
            attributes: The attributes object to update
        """
        attributes.output_attributes.update(
            AttributeExtractor.get_attributes_from_observation(observation)
        )
        attributes.metadata.update(AttributeExtractor.get_metadata_from_observation(observation))

    @classmethod
    def _process_guardrail_trace(
        cls, guardrail: GuardrailTraceTypeDef, attributes: _Attributes
    ) -> None:
        """
        Process guardrail trace data.
        """
        attributes.span_kind = OpenInferenceSpanKindValues.GUARDRAIL
        attributes.name = "Guardrails"

        guardrail_attributes = AttributeExtractor.get_attributes_from_guardrail_trace(guardrail)

        if "intervening_guardrails" not in attributes.metadata:
            attributes.metadata["intervening_guardrails"] = []

        if "non_intervening_guardrails" not in attributes.metadata:
            attributes.metadata["non_intervening_guardrails"] = []

        if guardrail_attributes.get("action") == "INTERVENED":
            attributes.metadata["intervening_guardrails"].append(guardrail_attributes)
        else:
            attributes.metadata["non_intervening_guardrails"].append(guardrail_attributes)

    @classmethod
    def _process_failure_trace(cls, failure: FailureTraceTypeDef, attributes: _Attributes) -> None:
        """
        Process failure trace data.

        Extracts attributes from failure trace and updates the attributes
        object with output attributes and metadata.

        Args:
            failure: The FailureTraceTypeDef to process
            attributes: The attributes object to update
        """
        attributes.output_attributes.update(
            AttributeExtractor.get_failure_trace_attributes(failure)
        )
        attributes.metadata.update(
            AttributeExtractor.get_metadata_attributes(
                failure["metadata"] if "metadata" in failure else {}
            )
        )

    @classmethod
    def _process_rationale(cls, rationale: RationaleTypeDef, attributes: _Attributes) -> None:
        """
        Process rationale data.

        Extracts rationale text from event data and updates the attributes
        object with output attributes.

        Args:
            rationale: The RationaleTypeDef to process
            attributes: The attributes object to update
        """
        if rationale_text := rationale.get("text", ""):
            attributes.output_attributes.update(get_output_attributes(rationale_text))

    def _finish_tracing(self, closed: bool = False) -> None:
        """
        Finish tracing by ending all spans.

        This method is called when all trace data has been collected and processed.
        It ensures that all spans are properly ended and prevents duplicate ending
        of spans by checking the _is_finished flag.
        """
        if self._is_finished:
            return

        # Use span manager to finish tracing
        # These attributes are removed as these are input values of the request.
        # these are not required to be added to the span.
        _finish(span=self._span, result=None, request_attributes={}, closed=closed)
        self._is_finished = True


# Constants for document and retrieval attributes
DOCUMENT_ID = DocumentAttributes.DOCUMENT_ID
DOCUMENT_CONTENT = DocumentAttributes.DOCUMENT_CONTENT
DOCUMENT_SCORE = DocumentAttributes.DOCUMENT_SCORE
DOCUMENT_METADATA = DocumentAttributes.DOCUMENT_METADATA
RETRIEVAL_DOCUMENTS = SpanAttributes.RETRIEVAL_DOCUMENTS
METADATA = SpanAttributes.METADATA
