from typing import Any, Dict
from unittest.mock import MagicMock

import pytest

from openinference.instrumentation.bedrock.utils._extract_invoke_model_attributes import (
    _set_token_count_attributes,
)
from openinference.semconv.trace import SpanAttributes


def _record(headers: Dict[str, str]) -> Dict[str, Any]:
    span = MagicMock()
    recorded: Dict[str, Any] = {}
    span.set_attribute.side_effect = lambda k, v: recorded.__setitem__(k, v)
    _set_token_count_attributes(span, {"HTTPHeaders": headers})
    return recorded


@pytest.mark.parametrize(
    "input_count, output_count",
    [("12", "0"), ("0", "7"), ("0", "0"), ("12", "7")],
)
def test_header_token_counts_keep_genuine_zero(input_count: str, output_count: str) -> None:
    recorded = _record(
        {
            "x-amzn-bedrock-input-token-count": input_count,
            "x-amzn-bedrock-output-token-count": output_count,
        }
    )
    assert recorded == {
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: int(input_count),
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: int(output_count),
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: int(input_count) + int(output_count),
    }


def test_header_token_counts_with_only_one_header_do_not_raise() -> None:
    recorded = _record({"x-amzn-bedrock-input-token-count": "5"})
    assert recorded == {SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 5}
