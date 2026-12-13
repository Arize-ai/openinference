"""Regression coverage for non-string mapping keys in core JSON serialization."""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List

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
