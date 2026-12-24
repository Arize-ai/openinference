import dataclasses
import json
from enum import Enum
from typing import Any

from langchain_core.runnables import RunnableLambda
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.langchain._tracer import _json_dumps
from openinference.semconv.trace import OpenInferenceMimeTypeValues, SpanAttributes


class TelemetryAttribute(Enum):
    USER_EMAIL = "user.email"
    REQUEST_ID = "request.id"


def test_json_dumps_converts_dict_keys_to_strings() -> None:
    """Converts all dictionary keys to strings to ensure JSON compatibility."""
    input_attributes: dict[Any, Any] = {
        TelemetryAttribute.USER_EMAIL: "alice@example.com",
        TelemetryAttribute.REQUEST_ID: "req-123",
        404: "not_found",
        3.5: "latency_seconds",
        True: "is_cached",
        None: "unset_value",
        "already_string": "ok",
    }

    expected_attributes: dict[str, Any] = {
        str(TelemetryAttribute.USER_EMAIL): "alice@example.com",
        str(TelemetryAttribute.REQUEST_ID): "req-123",
        "404": "not_found",
        "3.5": "latency_seconds",
        "True": "is_cached",
        "None": "unset_value",
        "already_string": "ok",
    }

    result = _json_dumps(input_attributes)
    parsed = json.loads(result)

    assert parsed == expected_attributes


def test_json_dumps_handles_non_dict_input() -> None:
    """Handles non-dictionary inputs correctly."""
    non_dict_input = ["unexpected", "list", "value"]

    result = _json_dumps(non_dict_input)
    parsed = json.loads(result)

    assert parsed == non_dict_input


def test_json_dumps_stringifies_nested_non_string_keys() -> None:
    """Stringifies non-JSON keys of nested dicts instead of raising."""
    result = _json_dumps({"stats": {"pairs": {("a", "b"): 1}}, "items": [{b"k": 2}]})

    assert json.loads(result) == {
        "stats": {"pairs": {"('a', 'b')": 1}},
        "items": [{"b'k'": 2}],
    }


@dataclasses.dataclass
class _Counts:
    counts: dict[tuple[str, str], int]


def test_json_dumps_stringifies_non_string_keys_in_encoder_output() -> None:
    """Stringifies non-JSON keys in dicts returned by the encoder."""
    result = _json_dumps({"result": _Counts(counts={("a", "b"): 1})})

    assert json.loads(result) == {"result": {"counts": {"('a', 'b')": 1}}}


def test_runnable_with_nested_non_string_key_keeps_input_and_output_values(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    RunnableLambda(lambda x: x).invoke({"stats": {"pairs": {("a", "b"): 1}}})

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    expected = {"stats": {"pairs": {"('a', 'b')": 1}}}
    assert isinstance(input_value := attributes.get(SpanAttributes.INPUT_VALUE), str)
    assert isinstance(output_value := attributes.get(SpanAttributes.OUTPUT_VALUE), str)
    assert json.loads(input_value) == expected
    assert json.loads(output_value) == expected
    assert attributes.get(SpanAttributes.INPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
    assert attributes.get(SpanAttributes.OUTPUT_MIME_TYPE) == OpenInferenceMimeTypeValues.JSON.value
