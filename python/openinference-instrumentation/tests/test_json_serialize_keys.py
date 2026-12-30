"""Regression coverage for non-string mapping keys in core JSON serialization."""

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation import OITracer, safe_json_dumps
from openinference.instrumentation._attributes import _json_serialize
from openinference.semconv.trace import SpanAttributes


class KeyEnum(Enum):
    FOO = "foo"


@dataclass
class _WithTupleKeys:
    scores: Dict[Any, int] = field(default_factory=lambda: {("a", "b"): 1})


def test_json_serialize_stringifies_unsupported_keys_recursively() -> None:
    parameters: Dict[Any, Any] = {
        ("a", "b"): 1,
        b"raw": 2,
        KeyEnum.FOO: 3,
        "nested": {
            ("x", "y"): [{(b"deep",): "value", "keep": "café"}],
        },
    }

    serialized = _json_serialize(parameters)

    assert json.loads(serialized) == {
        "('a', 'b')": 1,
        "b'raw'": 2,
        str(KeyEnum.FOO): 3,
        "nested": {
            "('x', 'y')": [{"(b'deep',)": "value", "keep": "café"}],
        },
    }
    assert "café" in serialized  # ensure_ascii=False is preserved


def test_json_serialize_stringifies_unsupported_keys_inside_dataclasses() -> None:
    serialized = _json_serialize({"items": [_WithTupleKeys()]})

    assert json.loads(serialized) == {"items": [{"scores": {"('a', 'b')": 1}}]}


def test_json_serialize_preserves_json_native_keys() -> None:
    serialized = _json_serialize(
        {3: "int", 2.5: "float", True: "bool", None: "none", "str": "str"},
    )

    assert json.loads(serialized) == {
        "3": "int",
        "2.5": "float",
        "true": "bool",
        "null": "none",
        "str": "str",
    }


def test_tracer_tool_runs_with_non_string_parameter_keys(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer: OITracer,
) -> None:
    calls: List[int] = []
    parameters: Dict[Any, Any] = {("a", "b"): 1}

    @tracer.tool(parameters=parameters)
    def decorated_tool(value: int) -> int:
        calls.append(value)
        return value * 2

    assert decorated_tool(3) == 6
    assert calls == [3]

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    tool_parameters = attributes[SpanAttributes.TOOL_PARAMETERS]
    assert isinstance(tool_parameters, str)
    assert json.loads(tool_parameters) == {"('a', 'b')": 1}


def test_tracer_chain_runs_with_non_string_keys_in_input_and_output(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer: OITracer,
) -> None:
    @tracer.chain
    def decorated_chain(scores: Dict[Any, int]) -> Dict[Any, int]:
        return {key: value + 1 for key, value in scores.items()}

    assert decorated_chain({("a", "b"): 1}) == {("a", "b"): 2}

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert json.loads(str(attributes[SpanAttributes.INPUT_VALUE])) == {"('a', 'b')": 1}
    assert json.loads(str(attributes[SpanAttributes.OUTPUT_VALUE])) == {"('a', 'b')": 2}


def test_safe_json_dumps_stringifies_unsupported_keys() -> None:
    assert safe_json_dumps({("a", 1): "x"}) == '{"(\'a\', 1)": "x"}'

    serialized = safe_json_dumps({("a", "b"): 1, b"raw": 2, KeyEnum.FOO: 3})

    assert json.loads(serialized) == {
        "('a', 'b')": 1,
        "b'raw'": 2,
        str(KeyEnum.FOO): 3,
    }


def test_safe_json_dumps_stringifies_unsupported_keys_recursively() -> None:
    parameters: Dict[Any, Any] = {
        "nested": {
            ("x", "y"): [{(b"deep",): "value", "keep": "café"}],
        },
    }

    serialized = safe_json_dumps(parameters)

    assert json.loads(serialized) == {
        "nested": {"('x', 'y')": [{"(b'deep',)": "value", "keep": "café"}]},
    }
    assert "café" in serialized  # ensure_ascii=False is preserved


def test_safe_json_dumps_passes_kwargs_with_unsupported_keys() -> None:
    serialized = safe_json_dumps({("b", 1): 1, "a": 2}, sort_keys=True, indent=2)

    assert serialized == '{\n  "(\'b\', 1)": 1,\n  "a": 2\n}'


def test_json_serialize_falls_back_to_str_for_circular_references() -> None:
    parameters: Dict[Any, Any] = {"name": "loop"}
    parameters["self"] = parameters

    assert json.loads(_json_serialize(parameters)) == str(parameters)
    assert json.loads(safe_json_dumps(parameters)) == str(parameters)


def test_json_serialize_falls_back_to_str_for_circular_references_with_tuple_keys() -> None:
    parameters: Dict[Any, Any] = {("a", "b"): 1}
    parameters["self"] = parameters

    assert json.loads(_json_serialize(parameters)) == str(parameters)
    assert json.loads(safe_json_dumps(parameters)) == str(parameters)


def test_tracer_chain_runs_with_circular_input_and_output(
    in_memory_span_exporter: InMemorySpanExporter,
    tracer: OITracer,
) -> None:
    state: Dict[str, Any] = {"step": 1}
    state["self"] = state
    calls: List[int] = []

    @tracer.chain
    def decorated_chain(value: Dict[str, Any]) -> Dict[str, Any]:
        calls.append(value["step"])
        return value

    assert decorated_chain(state) is state
    assert calls == [1]

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = dict(spans[0].attributes or {})
    assert json.loads(str(attributes[SpanAttributes.INPUT_VALUE])) == str(state)
    assert json.loads(str(attributes[SpanAttributes.OUTPUT_VALUE])) == str(state)


def test_circular_reference_fallback_logs_the_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parameters: Dict[Any, Any] = {"name": "loop"}
    parameters["self"] = parameters

    with caplog.at_level(logging.ERROR):
        _json_serialize(parameters)
        safe_json_dumps(parameters)

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 2
    assert all(r.exc_info and isinstance(r.exc_info[1], ValueError) for r in errors)


def test_deeply_nested_value_does_not_raise() -> None:
    # Whether json.dumps or str() gets through this depth depends on the interpreter
    # build and the stack size, so only the contract is fixed: no raise, valid JSON.
    nested: Dict[str, Any] = {}
    current = nested
    for _ in range(50_000):
        current["a"] = {}
        current = current["a"]

    json.loads(_json_serialize(nested))
    json.loads(safe_json_dumps(nested))


class _Unprintable:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


def test_value_whose_str_raises_falls_back_to_a_type_placeholder() -> None:
    # The cycle comes first, so json.dumps raises ValueError before default=str
    # reaches the element whose repr() raises.
    items: List[Any] = []
    items.append(items)
    items.append(_Unprintable())

    assert json.loads(_json_serialize(items)) == "<unserializable list>"
    assert json.loads(safe_json_dumps(items)) == "<unserializable list>"
