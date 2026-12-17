"""Untrusted keys in run data must not be copied into span attribute names.

`_flatten` expands every nested mapping into one attribute per leaf, named by the full key
path. A message content part such as `{"type": "text", "text": {<key>: {"a": 1, "b": 2}}}`
is accepted by `HumanMessage`, so a client-chosen `<key>` becomes part of every attribute
name, and a long key above many leaves is copied into each of them (quadratic memory).

Finding ANT-2026-6GF8DT3R, https://github.com/Arize-ai/openinference/issues/4759
"""

import json
from typing import Any, Dict, List

from httpx import Response
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respx import MockRouter

UNTRUSTED_KEY = "untrusted-key-" * 100


def test_untrusted_content_part_keys_are_not_copied_into_attribute_names(
    respx_mock: MockRouter,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    leaves = {f"leaf{i}": i for i in range(20)}
    content: List[Any] = [{"type": "text", "text": {UNTRUSTED_KEY: leaves}}]
    returned_message: Dict[str, Any] = {"role": "assistant", "content": "ok"}
    choice = {"index": 0, "message": returned_message, "finish_reason": "stop"}
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(status_code=200, json={"choices": [choice]})
    )

    ChatOpenAI(model="gpt-4o-mini").invoke([HumanMessage(content=content)])

    spans = in_memory_span_exporter.get_finished_spans()
    assert spans
    names = [name for span in spans for name in (span.attributes or {})]
    assert any(name.startswith("llm.input_messages") for name in names)
    offending = [name[:80] for name in names if UNTRUSTED_KEY in name]
    assert not offending, (
        f"{len(offending)} attribute names contain the untrusted key; "
        f"longest name has {max(len(name) for name in names)} characters"
    )
    # The nested value is kept, as one JSON string under the content part's text.
    llm_span = next(span for span in spans if span.name == "ChatOpenAI")
    text = (llm_span.attributes or {})[
        "llm.input_messages.0.message.contents.0.message_content.text"
    ]
    assert isinstance(text, str)
    assert json.loads(text) == {UNTRUSTED_KEY: leaves}
