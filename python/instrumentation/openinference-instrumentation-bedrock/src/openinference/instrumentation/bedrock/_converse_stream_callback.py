from __future__ import annotations

import copy
import json
import logging
from typing import TYPE_CHECKING, Any, Dict, List, TypeVar, cast

from opentelemetry.trace import Span, Status, StatusCode

from openinference.instrumentation.bedrock._converse_attributes import (
    get_attributes_from_response_data,
)
from openinference.instrumentation.bedrock.utils import _StreamClosed

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime.type_defs import (
        ConverseResponseTypeDef,
        ConverseStreamOutputTypeDef,
        ConverseStreamRequestTypeDef,
    )

_AnyT = TypeVar("_AnyT")

logger = logging.getLogger(__name__)


class _ContentBlock:
    """
    One streamed content block. Deltas are kept as fragments and joined once, when the
    final message is built, so a delta never copies the text received before it.
    """

    def __init__(self) -> None:
        self.start: Dict[str, Any] = {}
        self.text: List[str] = []
        self.tool_input: List[str] = []
        self.reasoning_text: List[str] = []
        self.reasoning_signature: List[str] = []
        self.redacted_content: List[bytes] = []
        self.stopped = False

    def to_dict(self) -> Dict[str, Any]:
        block = dict(self.start)
        if self.text:
            block["text"] = "".join(self.text)
        if self.tool_input:
            tool_use = block["toolUse"] = dict(block.get("toolUse") or {})
            tool_input: Any = "".join(self.tool_input)
            if self.stopped:
                try:
                    tool_input = json.loads(tool_input)
                except Exception as e:
                    logger.warning(f"Failed to parse toolUse input as JSON: {e}")
            tool_use["input"] = tool_input
        if self.reasoning_text or self.reasoning_signature or self.redacted_content:
            reasoning = block["reasoningContent"] = dict(block.get("reasoningContent") or {})
            if self.reasoning_text or self.reasoning_signature:
                reasoning_text = reasoning["reasoningText"] = dict(
                    reasoning.get("reasoningText") or {}
                )
                if self.reasoning_text:
                    reasoning_text["text"] = "".join(self.reasoning_text)
                if self.reasoning_signature:
                    reasoning_text["signature"] = "".join(self.reasoning_signature)
            if self.redacted_content:
                reasoning["redactedContent"] = b"".join(self.redacted_content)
        return block


class _ConverseStreamCallback:
    """
    Callback for handling streaming Bedrock responses, accumulating message content, usage,
    metrics, and errors.
    """

    def __init__(
        self,
        span: Span,
        request: ConverseStreamRequestTypeDef,
    ) -> None:
        self._span = span
        self.role: str = ""
        self.request: ConverseStreamRequestTypeDef = request
        # Keyed by contentBlockIndex. The index comes from the response stream, so the
        # blocks are kept sparse rather than in a list padded up to the index.
        self._content_blocks: Dict[int, _ContentBlock] = {}
        self._has_events = False
        self.stop_reason: str = ""
        self.usage: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        self.error: Dict[str, Any] = {}

    def _handle_message_start(self, obj: ConverseStreamOutputTypeDef) -> None:
        """Extracts the role from a message start event."""
        if "messageStart" in obj:
            self.role = obj["messageStart"]["role"]

    def _handle_message_stop(self, obj: ConverseStreamOutputTypeDef) -> None:
        """Extracts the stop reason from a message stop event."""
        if "messageStop" in obj:
            self.stop_reason = obj["messageStop"]["stopReason"]

    def _content_block(self, index: Any) -> _ContentBlock:
        if not isinstance(index, int):
            index = len(self._content_blocks)
        if (block := self._content_blocks.get(index)) is None:
            block = self._content_blocks[index] = _ContentBlock()
        return block

    def _handle_content_block(self, obj: ConverseStreamOutputTypeDef) -> None:
        """Accumulates content block starts and deltas."""
        if "contentBlockDelta" in obj:
            content_block_delta = obj["contentBlockDelta"]
            block = self._content_block(content_block_delta.get("contentBlockIndex"))
            delta = content_block_delta["delta"]
            # Type-checked here, inside the per-event guard, so one malformed delta is
            # dropped instead of breaking the join at the end of the stream.
            if isinstance(text := delta.get("text"), str):
                block.text.append(text)
            if "toolUse" in delta and isinstance(tool_input := delta["toolUse"].get("input"), str):
                block.tool_input.append(tool_input)
            if "reasoningContent" in delta:
                reasoning_delta = delta["reasoningContent"]
                if isinstance(reasoning_text := reasoning_delta.get("text"), str):
                    block.reasoning_text.append(reasoning_text)
                if isinstance(signature := reasoning_delta.get("signature"), str):
                    block.reasoning_signature.append(signature)
                if isinstance(redacted := reasoning_delta.get("redactedContent"), bytes):
                    block.redacted_content.append(redacted)
        if "contentBlockStart" in obj:
            content_block_start = obj["contentBlockStart"]
            block = self._content_block(content_block_start.get("contentBlockIndex"))
            # A deep copy, so the application's own event is never written to.
            block.start = copy.deepcopy(dict(content_block_start["start"]))
        if "contentBlockStop" in obj:
            index = obj["contentBlockStop"]["contentBlockIndex"]
            if (stopped_block := self._content_blocks.get(index)) is not None:
                stopped_block.stopped = True

    def _handle_metadata(self, obj: ConverseStreamOutputTypeDef) -> None:
        """Extracts usage, metrics, and error information from metadata."""
        if "metadata" in obj:
            metadata = obj["metadata"]
            if "usage" in metadata:
                self.usage = dict(metadata["usage"])
            if "metrics" in metadata:
                self.metrics = dict(metadata["metrics"])
        for key, value in obj.items():
            if "exception" in key:
                self.error[key] = value

    def _construct_final_message(self) -> Dict[str, Any]:
        """Constructs the final output message with all accumulated data."""
        message: Dict[str, Any] = {"role": self.role}
        message["content"] = [
            self._content_blocks[index].to_dict() for index in sorted(self._content_blocks)
        ]
        final_output: Dict[str, Any] = {"output": {"message": message}}
        if self.stop_reason:
            final_output["stopReason"] = self.stop_reason
        if self.usage:
            final_output["usage"] = self.usage
        if self.metrics:
            final_output["metrics"] = self.metrics
        if self.error:
            final_output["output"].update(self.error)
        return final_output

    def __call__(self, obj: _AnyT) -> _AnyT:
        """Processes a streaming event object."""
        if isinstance(obj, dict):
            try:
                self._has_events = True
                event = cast("ConverseStreamOutputTypeDef", obj)
                self._handle_content_block(event)
                self._handle_metadata(event)
                self._handle_message_start(event)
                self._handle_message_stop(event)
            except Exception:
                logger.warning("Failed to process converse stream event", exc_info=True)
        elif isinstance(obj, (StopIteration, StopAsyncIteration)):
            try:
                # Nothing to record when the stream ended before its first event.
                if self._has_events:
                    self._span.set_attributes(
                        get_attributes_from_response_data(
                            self.request,
                            cast("ConverseResponseTypeDef", self._construct_final_message()),
                        )
                    )
                if not isinstance(obj, _StreamClosed):
                    self._span.set_status(Status(StatusCode.OK))
            except Exception:
                logger.warning("Failed to set response attributes on span", exc_info=True)
            finally:
                self._span.end()
        elif isinstance(obj, BaseException):
            try:
                self._span.record_exception(obj)
                self._span.set_status(Status(StatusCode.ERROR, str(obj)))
            except Exception:
                logger.warning("Failed to record exception on span", exc_info=True)
            finally:
                self._span.end()
        return obj
