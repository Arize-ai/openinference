import base64
import struct
from typing import Any, Dict, List

import pytest
from haystack.dataclasses.chat_message import ChatMessage

from openinference.instrumentation.haystack._wrappers import (
    _decode_embedding_vector,
    _get_llm_finish_reason_attributes,
)
from openinference.semconv.trace import SpanAttributes


def _make_base64_vector(floats: List[float]) -> str:
    """Helper to create base64-encoded float32 vector."""
    return base64.b64encode(struct.pack(f"{len(floats)}f", *floats)).decode("ascii")


@pytest.mark.parametrize(
    "value, expected",
    [
        pytest.param(None, None, id="none"),
        pytest.param("", None, id="empty-string"),
        pytest.param([], [], id="empty-list"),
        pytest.param("AAAA!", None, id="invalid-base64"),
        pytest.param("AAA=", None, id="valid-base64-wrong-length"),
        pytest.param([1, 2, 3], [1, 2, 3], id="list-of-ints"),
        pytest.param([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], id="list-of-floats"),
        pytest.param((1.0, 2.0), [1.0, 2.0], id="tuple-converts-to-list"),
        pytest.param(["a", "b"], None, id="non-numeric-list"),
        pytest.param([[1, 2]], None, id="nested-structure"),
        pytest.param({"a": 1}, None, id="dict"),
        pytest.param(42, None, id="single-number"),
        pytest.param(
            _make_base64_vector([1.0, 2.0, 3.0, 4.0]), [1.0, 2.0, 3.0, 4.0], id="base64-encoded"
        ),
    ],
)
def test_decode_embedding_vector(value: Any, expected: Any) -> None:
    """Test _decode_embedding_vector with various edge cases."""
    result = _decode_embedding_vector(value)
    if expected is None:
        assert result is None
    elif isinstance(expected, list) and all(isinstance(x, float) for x in expected):
        assert result is not None
        assert len(result) == len(expected)
        for i, val in enumerate(result):
            assert abs(val - expected[i]) < 1e-6
    else:
        assert result == expected


@pytest.mark.parametrize(
    "response, expected",
    [
        pytest.param(
            {"replies": ["cut off"], "meta": [{"model": "fake-model", "finish_reason": "length"}]},
            {SpanAttributes.LLM_FINISH_REASON: "length"},
            id="text-generator-meta",
        ),
        pytest.param(
            {"replies": [ChatMessage.from_assistant("hi", meta={"finish_reason": "stop"})]},
            {SpanAttributes.LLM_FINISH_REASON: "stop"},
            id="chat-reply-meta",
        ),
        pytest.param(
            {
                "replies": [
                    ChatMessage.from_assistant(
                        "hi",
                        meta={
                            "finish_reason": "stop",
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                        },
                    )
                ],
                "meta": [{"model": "x"}],
            },
            {SpanAttributes.LLM_FINISH_REASON: "stop"},
            id="response-meta-without-finish-reason-falls-back-to-reply",
        ),
        pytest.param(
            {"replies": [ChatMessage.from_assistant("hi", meta={"finish_reason": None})]},
            {},
            id="streamed-reply-without-finish-reason",
        ),
        pytest.param({"replies": []}, {}, id="no-replies"),
    ],
)
def test_get_llm_finish_reason_attributes(
    response: Dict[str, Any], expected: Dict[str, Any]
) -> None:
    assert dict(_get_llm_finish_reason_attributes(response)) == expected
