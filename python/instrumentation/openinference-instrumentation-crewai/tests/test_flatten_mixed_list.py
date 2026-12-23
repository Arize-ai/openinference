from __future__ import annotations

from typing import Any, Dict

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.crewai._wrappers import _flatten, _log_span_event


class TestFlattenMixedList:
    def test_mixed_mapping_and_string_does_not_raise(self) -> None:
        attributes: Dict[str, Any] = dict(
            _flatten({"metadata": {"tags": [{"kind": "review"}, "follow-up"]}})
        )
        assert attributes == {
            "metadata.tags.0.kind": "review",
            "metadata.tags.1": "follow-up",
        }

    def test_none_items_are_skipped(self) -> None:
        attributes: Dict[str, Any] = dict(_flatten({"m": [{"a": 1}, None]}))
        assert attributes == {"m.0.a": 1}

    def test_list_of_strings_is_kept(self) -> None:
        attributes: Dict[str, Any] = dict(_flatten({"metadata": {"tags": ["a", "b"]}}))
        assert attributes == {"metadata.tags": "a, b"}

    def test_circular_reference_gets_placeholder(self) -> None:
        mapping: Dict[str, Any] = {"metadata": {}}
        mapping["metadata"]["self"] = mapping
        attributes: Dict[str, Any] = dict(_flatten(mapping))
        assert attributes == {"metadata.self": "<circular reference>"}

    def test_self_referencing_list_gets_placeholder(self) -> None:
        values: list[Any] = ["a"]
        values.append(values)
        attributes: Dict[str, Any] = dict(_flatten({"m": values}))
        assert attributes == {"m": "<circular reference>"}

    def test_log_span_event_does_not_raise_on_mixed_list(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)
        with tracer.start_as_current_span("long_term_memory.save"):
            _log_span_event("long_term_memory.save", {"metadata": {"tags": [{"k": "v"}, "plain"]}})
        (exported,) = exporter.get_finished_spans()
        assert exported.events[0].attributes is not None
        assert exported.events[0].attributes["metadata.tags.0.k"] == "v"
        assert exported.events[0].attributes["metadata.tags.1"] == "plain"
