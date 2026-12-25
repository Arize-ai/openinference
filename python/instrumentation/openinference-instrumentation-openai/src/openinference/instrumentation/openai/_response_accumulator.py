import warnings
from collections import defaultdict
from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    DefaultDict,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Type,
    Union,
)

from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.openai._image_utils import image_b64_to_data_url
from openinference.instrumentation.openai._response_attributes_extractor import (
    _get_attributes_from_image_usage,
)
from openinference.instrumentation.openai._utils import (
    _as_output_attributes,
    _get_error_status,
    _get_failed_response_status,
    _io_value_and_type,
    _ValueAndType,
)
from openinference.semconv.trace import (
    ImageAttributes,
    OpenInferenceMimeTypeValues,
    SpanAttributes,
)

if TYPE_CHECKING:
    from openai.types import Completion
    from openai.types.chat import ChatCompletion, ChatCompletionChunk
    from openai.types.responses.response import Response
    from openai.types.responses.response_completed_event import ResponseCompletedEvent
    from openai.types.responses.response_failed_event import ResponseFailedEvent
    from openai.types.responses.response_incomplete_event import ResponseIncompleteEvent

__all__ = (
    "_CompletionAccumulator",
    "_ChatCompletionAccumulator",
    "_ResponsesAccumulator",
    "_ImagesAccumulator",
)


class _CanGetAttributesFromResponse(Protocol):
    def get_attributes_from_response(
        self,
        response: Any,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]: ...


_TERMINAL_EVENT_NAMES = frozenset(
    ("ResponseCompletedEvent", "ResponseIncompleteEvent", "ResponseFailedEvent")
)


class _ResponsesAccumulator:
    __slots__ = (
        "_is_null",
        "_values",
        "_cached_result",
        "_request_parameters",
        "_response_attributes_extractor",
        "_chat_completion_type",
        "_status",
    )

    def __init__(
        self,
        request_parameters: Mapping[str, Any],
        chat_completion_type: Type["Response"],
        response_attributes_extractor: Optional[_CanGetAttributesFromResponse] = None,
    ) -> None:
        self._chat_completion_type = chat_completion_type
        self._request_parameters = request_parameters
        self._response_attributes_extractor = response_attributes_extractor
        self._status: Optional[trace_api.Status] = None
        self._is_null = True
        self._cached_result: Optional[Dict[str, Any]] = None
        self._values: Optional[
            Union["ResponseCompletedEvent", "ResponseIncompleteEvent", "ResponseFailedEvent"]
        ] = None

    def process_chunk(self, chunk: Any) -> None:
        # A stream can end on any of these terminal events; the incomplete (e.g. max output
        # tokens, content filter) and failed ones still carry the partial output and usage.
        if type(chunk).__name__ in _TERMINAL_EVENT_NAMES:
            self._is_null = False
            self._cached_result = None
            self._values = chunk
        # The stream says how the response ended with an event. A failure is reported that way
        # too, and the stream then ends without an exception.
        event_type = getattr(chunk, "type", None)
        if event_type in ("response.completed", "response.incomplete"):
            self._status = trace_api.Status(status_code=trace_api.StatusCode.OK)
        elif event_type == "response.failed":
            self._status = _get_failed_response_status(getattr(chunk, "response", None))
        elif event_type == "error":
            self._status = _get_error_status(chunk)

    def get_status(self) -> Optional[trace_api.Status]:
        """How the stream said the response ended: an error status if it reported a failure, OK if
        the response completed or is incomplete, and None until the stream says either."""
        return self._status

    def _result(self) -> Any:
        if self._is_null:
            return None
        if self._values:
            return self._values.response

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if not (result := self._result()):
            return
        yield from _as_output_attributes(
            _io_value_and_type(result),
        )

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if not (result := self._result()):
            return
        if self._response_attributes_extractor:
            yield from self._response_attributes_extractor.get_attributes_from_response(
                response=result,
                request_parameters=self._request_parameters,
            )


class _ImagesAccumulator:
    __slots__ = ("_completed_event",)

    def __init__(self) -> None:
        self._completed_event: Any = None

    def process_chunk(self, chunk: Any) -> None:
        if getattr(chunk, "type", "") in (
            "image_generation.completed",
            "image_edit.completed",
        ):
            self._completed_event = chunk

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if self._completed_event is not None:
            yield from _as_output_attributes(_io_value_and_type(self._completed_event))

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if self._completed_event is None:
            return
        yield from _get_attributes_from_image_usage(getattr(self._completed_event, "usage", None))
        if b64_json := getattr(self._completed_event, "b64_json", None):
            yield (
                f"{SpanAttributes.OUTPUT_IMAGES}.0.{ImageAttributes.IMAGE_URL}",
                image_b64_to_data_url(
                    b64_json,
                    getattr(self._completed_event, "output_format", None),
                ),
            )


class _ChatCompletionAccumulator:
    __slots__ = (
        "_is_null",
        "_values",
        "_cached_result",
        "_request_parameters",
        "_response_attributes_extractor",
        "_chat_completion_type",
    )

    def __init__(
        self,
        request_parameters: Mapping[str, Any],
        chat_completion_type: Type["ChatCompletion"],
        response_attributes_extractor: Optional[_CanGetAttributesFromResponse] = None,
    ) -> None:
        self._chat_completion_type = chat_completion_type
        self._request_parameters = request_parameters
        self._response_attributes_extractor = response_attributes_extractor
        self._is_null = True
        self._cached_result: Optional[Dict[str, Any]] = None
        self._values = _ValuesAccumulator(
            choices=_IndexedAccumulator(
                lambda: _ValuesAccumulator(
                    message=_ValuesAccumulator(
                        content=_StringAccumulator(),
                        # streamed across chunks like content: `refusal` is a first-party
                        # delta field, `reasoning_content` (DeepSeek, Qwen3) and `reasoning`
                        # (current vLLM) come from OpenAI-compatible servers
                        refusal=_StringAccumulator(),
                        reasoning_content=_StringAccumulator(),
                        reasoning=_StringAccumulator(),
                        function_call=_ValuesAccumulator(arguments=_StringAccumulator()),
                        tool_calls=_ToolCallsAccumulator(
                            lambda: _ValuesAccumulator(
                                id=_StringAccumulator(),
                                function=_ValuesAccumulator(arguments=_StringAccumulator()),
                            )
                        ),
                    ),
                ),
            ),
        )

    def process_chunk(self, chunk: "ChatCompletionChunk") -> None:
        self._is_null = False
        self._cached_result = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # `warnings=False` in `model_dump()` is only supported in Pydantic v2
            values = chunk.model_dump(exclude_unset=True)
        for choice in values.get("choices", ()):
            if delta := choice.pop("delta", None):
                choice["message"] = delta
        self._values += values

    def _result(self) -> Optional[Dict[str, Any]]:
        if self._is_null:
            return None
        if not self._cached_result:
            self._cached_result = dict(self._values)
        return self._cached_result

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if not (result := self._result()):
            return
        json_string = safe_json_dumps(result)
        yield from _as_output_attributes(
            _ValueAndType(json_string, OpenInferenceMimeTypeValues.JSON),
        )

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if not (result := self._result()):
            return
        if self._response_attributes_extractor:
            yield from self._response_attributes_extractor.get_attributes_from_response(
                self._chat_completion_type.construct(**result),
                self._request_parameters,
            )


class _CompletionAccumulator:
    __slots__ = (
        "_is_null",
        "_values",
        "_cached_result",
        "_request_parameters",
        "_response_attributes_extractor",
        "_completion_type",
    )

    def __init__(
        self,
        request_parameters: Mapping[str, Any],
        completion_type: Type["Completion"],
        response_attributes_extractor: Optional[_CanGetAttributesFromResponse] = None,
    ) -> None:
        self._completion_type = completion_type
        self._request_parameters = request_parameters
        self._response_attributes_extractor = response_attributes_extractor
        self._is_null = True
        self._cached_result: Optional[Dict[str, Any]] = None
        self._values = _ValuesAccumulator(
            choices=_IndexedAccumulator(lambda: _ValuesAccumulator(text=_StringAccumulator())),
        )

    def process_chunk(self, chunk: "Completion") -> None:
        self._is_null = False
        self._cached_result = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # `warnings=False` in `model_dump()` is only supported in Pydantic v2
            values = chunk.model_dump(exclude_unset=True)
        self._values += values

    def _result(self) -> Optional[Dict[str, Any]]:
        if self._is_null:
            return None
        if not self._cached_result:
            self._cached_result = dict(self._values)
        return self._cached_result

    def get_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if not (result := self._result()):
            return
        json_string = safe_json_dumps(result)
        yield from _as_output_attributes(
            _ValueAndType(json_string, OpenInferenceMimeTypeValues.JSON),
        )

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if not (result := self._result()):
            return
        if self._response_attributes_extractor:
            yield from self._response_attributes_extractor.get_attributes_from_response(
                self._completion_type.construct(**result),
                self._request_parameters,
            )


class _ValuesAccumulator:
    __slots__ = ("_values",)

    def __init__(self, **values: Any) -> None:
        self._values: Dict[str, Any] = values

    def __iter__(self) -> Iterator[Tuple[str, Any]]:
        for key, value in self._values.items():
            if value is None:
                continue
            if isinstance(value, _ValuesAccumulator):
                if dict_value := dict(value):
                    yield key, dict_value
            elif isinstance(value, _IndexedAccumulator):
                if list_value := list(value):
                    yield key, list_value
            elif isinstance(value, _StringAccumulator):
                if str_value := str(value):
                    yield key, str_value
            else:
                yield key, value

    def __iadd__(self, values: Optional[Mapping[str, Any]]) -> "_ValuesAccumulator":
        if not values:
            return self
        for key in self._values.keys():
            if (value := values.get(key)) is None:
                continue
            self_value = self._values[key]
            if isinstance(self_value, _ValuesAccumulator):
                if isinstance(value, Mapping):
                    self_value += value
            elif isinstance(self_value, _StringAccumulator):
                if isinstance(value, str):
                    self_value += value
            elif isinstance(self_value, _IndexedAccumulator):
                if isinstance(value, Iterable):
                    for v in value:
                        self_value += v
                else:
                    self_value += value
            elif isinstance(self_value, List) and isinstance(value, Iterable):
                self_value.extend(value)
            else:
                self._values[key] = value  # replacement
        for key in values.keys():
            if key in self._values or (value := values[key]) is None:
                continue
            value = deepcopy(value)
            if isinstance(value, Mapping):
                value = _ValuesAccumulator(**value)
            self._values[key] = value  # new entry
        return self


class _StringAccumulator:
    __slots__ = ("_fragments",)

    def __init__(self) -> None:
        self._fragments: List[str] = []

    def __str__(self) -> str:
        return "".join(self._fragments)

    def __iadd__(self, value: Optional[str]) -> "_StringAccumulator":
        if not value:
            return self
        self._fragments.append(value)
        return self


class _IndexedAccumulator:
    __slots__ = ("_indexed",)

    def __init__(self, factory: Callable[[], _ValuesAccumulator]) -> None:
        self._indexed: DefaultDict[int, _ValuesAccumulator] = defaultdict(factory)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for _, values in sorted(self._indexed.items()):
            yield dict(values)

    def __iadd__(self, values: Optional[Mapping[str, Any]]) -> "_IndexedAccumulator":
        if not values or not hasattr(values, "get") or (index := values.get("index")) is None:
            return self
        self._indexed[index] += values
        return self


class _ToolCallsAccumulator(_IndexedAccumulator):
    """
    Streamed tool calls. Some OpenAI-compatible servers, such as Gemini's, leave `index` out
    of tool call deltas. Such a delta starts a new call when its `id` differs from the latest
    call's (or, without an `id`, when it names a function), and otherwise continues the latest
    call.
    """

    __slots__ = ("_latest_index", "_ids", "_next_index")

    def __init__(self, factory: Callable[[], _ValuesAccumulator]) -> None:
        super().__init__(factory)
        self._latest_index = -1
        self._ids: Dict[int, str] = {}
        self._next_index = 0

    def __iadd__(self, values: Optional[Mapping[str, Any]]) -> "_ToolCallsAccumulator":
        if not values or not hasattr(values, "get"):
            return self
        if isinstance(index := values.get("index"), int):
            self._latest_index = index
            self._next_index = max(self._next_index, index + 1)
        else:
            call_id = values.get("id")
            function = values.get("function")
            names_function = isinstance(function, Mapping) and function.get("name") is not None
            latest_id = self._ids.get(self._latest_index)
            if self._latest_index < 0 or (call_id != latest_id if call_id else names_function):
                self._latest_index = self._next_index
                self._next_index += 1
            elif call_id:
                # The accumulator concatenates strings, so don't add the same id again.
                values = {key: value for key, value in values.items() if key != "id"}
            values = {**values, "index": self._latest_index}
        if call_id := values.get("id"):
            self._ids.setdefault(self._latest_index, call_id)
        super().__iadd__(values)
        return self
