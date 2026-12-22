from typing import Any, Dict

import pytest

from openinference.instrumentation.bedrock._attribute_extractor import AttributeExtractor


@pytest.mark.parametrize(
    "usage, expected",
    [
        pytest.param(
            {"inputTokens": 10, "outputTokens": 5},
            {"prompt": 10, "completion": 5, "total": 15},
            id="both",
        ),
        pytest.param(
            {"inputTokens": 10, "outputTokens": 0},
            {"prompt": 10, "completion": 0, "total": 10},
            id="no-output-tokens",
        ),
        pytest.param(
            {"inputTokens": 0, "outputTokens": 5},
            {"prompt": 0, "completion": 5, "total": 5},
            id="no-input-tokens",
        ),
        pytest.param(
            {"inputTokens": 10},
            {"prompt": 10, "completion": 0, "total": 10},
            id="input-only",
        ),
    ],
)
def test_total_token_count_is_prompt_plus_completion(
    usage: Dict[str, Any], expected: Dict[str, int]
) -> None:
    output_params: Dict[str, Any] = {"metadata": {"usage": usage}}
    token_count = AttributeExtractor.get_token_counts(output_params)
    assert token_count == expected
