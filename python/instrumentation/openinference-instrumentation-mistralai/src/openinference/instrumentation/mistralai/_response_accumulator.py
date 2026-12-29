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
)

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.mistralai._utils import (
    _as_output_attributes,
    _ValueAndType,
)
from openinference.semconv.trace import OpenInferenceMimeTypeValues

if TYPE_CHECKING:
    from mistralai.client.models import CompletionEvent

__all__ = ("_ChatCompletionAccumulator",)


class _CanGetAttributesFromResponse(Protocol):
    def get_attributes_from_response(
        self,
        response: Any,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]: ...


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
        chat_completion_type: Type["CompletionEvent"],
        response_attributes_extractor: Optional[_CanGetAttributesFromResponse] = None,
    ) -> None:
        self._chat_completion_type = chat_completion_type
        self._request_parameters = request_parameters
        self._response_attributes_extractor = response_attributes_extractor
        self._is_null = True
        self._cached_result: Optional[Dict[str, Any]] = None
        self._values = _ValuesAccumulator(
            data=_ValuesAccumulator(
                choices=_IndexedAccumulator(
                    lambda: _ValuesAccumulator(
                        message=_ValuesAccumulator(
                            content=_ContentAccumulator(),
                            tool_calls=_IndexedAccumulator(
                                lambda: _ValuesAccumulator(
                                    function=_ValuesAccumulator(arguments=_StringAccumulator()),
                                )
                            ),
                        ),
                    ),
                ),
            ),
        )

    def process_chunk(self, chunk: "CompletionEvent") -> None:
        self._is_null = False
        self._cached_result = None
        values = chunk.model_dump(exclude_unset=True, warnings=False)
        data = values.get("data", ())
        for choice in data.get("choices", ()):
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
            _ValueAndType(json_string, OpenInferenceMimeTypeValues.JSON)
        )

    def get_extra_attributes(self) -> Iterator[Tuple[str, AttributeValue]]:
        if not (result := self._result()):
            return
        if self._response_attributes_extractor:
            yield from self._response_attributes_extractor.get_attributes_from_response(
                self._chat_completion_type.construct(**result),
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
            elif isinstance(value, _ContentAccumulator):
                if content_value := value.value():
                    yield key, content_value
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
                if isinstance(value, Mapping):
                    # Arguments sent as a JSON object rather than as a string of JSON.
                    value = safe_json_dumps(value)
                if isinstance(value, str):
                    self_value += value
            elif isinstance(self_value, _ContentAccumulator):
                self_value += value
            elif isinstance(self_value, _IndexedAccumulator):
                if isinstance(value, Iterable):
                    for index, v in enumerate(value):
                        if isinstance(v, Dict) and "index" not in v:
                            v["index"] = index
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


class _ContentAccumulator:
    """
    Assistant content streamed either as text or, from reasoning models, as lists
    of chunks (a thinking chunk, then the text). A delta that continues the
    trailing chunk of the same type extends it, so the accumulated message has
    the same chunks a non-streamed response would.
    """

    __slots__ = ("_text", "_chunks")

    def __init__(self) -> None:
        self._text: List[str] = []
        self._chunks: List[Dict[str, Any]] = []

    def value(self) -> Any:
        if not self._chunks:
            return "".join(self._text)
        return self._chunks

    def __iadd__(self, value: Any) -> "_ContentAccumulator":
        if not value:
            return self
        if isinstance(value, str):
            if self._chunks:
                self._append({"type": "text", "text": value})
            else:
                self._text.append(value)
            return self
        if isinstance(value, Iterable):
            if self._text and not self._chunks:
                self._chunks.append({"type": "text", "text": "".join(self._text)})
                self._text = []
            for chunk in value:
                if isinstance(chunk, Mapping):
                    self._append(dict(chunk))
        return self

    def _append(self, chunk: Dict[str, Any]) -> None:
        last = self._chunks[-1] if self._chunks else None
        if last is not None and last.get("type") == chunk.get("type"):
            if chunk.get("type") == "text":
                last["text"] = last.get("text", "") + chunk.get("text", "")
                return
            if chunk.get("type") == "thinking":
                thoughts = last.setdefault("thinking", [])
                for thought in chunk.get("thinking") or []:
                    if (
                        thoughts
                        and thoughts[-1].get("type") == "text"
                        and thought.get("type") == "text"
                    ):
                        thoughts[-1]["text"] = thoughts[-1].get("text", "") + thought.get(
                            "text", ""
                        )
                    else:
                        thoughts.append(dict(thought))
                return
        self._chunks.append(chunk)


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
