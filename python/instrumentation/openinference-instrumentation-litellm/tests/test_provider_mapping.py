from types import SimpleNamespace
import sys

import pytest
from openinference.semconv.trace import OpenInferenceLLMProviderValues

from openinference.instrumentation.litellm import (
    _LITELLM_TO_OPENINFERENCE_PROVIDERS,
    _get_oi_provider_from_litellm_model_name,
)


@pytest.mark.parametrize(
    ("litellm_provider", "expected"),
    [
        ("cohere_chat", OpenInferenceLLMProviderValues.COHERE),
        ("bedrock_converse", OpenInferenceLLMProviderValues.AWS),
        ("azure_ai", OpenInferenceLLMProviderValues.AZURE),
        ("groq", OpenInferenceLLMProviderValues.GROQ),
        ("fireworks_ai", OpenInferenceLLMProviderValues.FIREWORKS),
        ("together_ai", OpenInferenceLLMProviderValues.TOGETHER),
        ("ollama", OpenInferenceLLMProviderValues.OLLAMA),
        ("ollama_chat", OpenInferenceLLMProviderValues.OLLAMA),
        ("perplexity", OpenInferenceLLMProviderValues.PERPLEXITY),
        ("cerebras", OpenInferenceLLMProviderValues.CEREBRAS),
        ("moonshot", OpenInferenceLLMProviderValues.MOONSHOT),
        ("watsonx", OpenInferenceLLMProviderValues.IBM),
        ("watsonx_text", OpenInferenceLLMProviderValues.IBM),
        ("meta_llama", OpenInferenceLLMProviderValues.META),
        ("zai", OpenInferenceLLMProviderValues.ZAI),
        ("minimax", OpenInferenceLLMProviderValues.MINIMAX),
        ("oci", OpenInferenceLLMProviderValues.ORACLE),
    ],
)
def test_well_known_litellm_providers_mapped(
    monkeypatch: pytest.MonkeyPatch,
    litellm_provider: str,
    expected: OpenInferenceLLMProviderValues,
) -> None:
    assert _LITELLM_TO_OPENINFERENCE_PROVIDERS[litellm_provider] == expected
    fake_litellm = SimpleNamespace(
        get_llm_provider=lambda model: (model, litellm_provider, None, None)
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    assert _get_oi_provider_from_litellm_model_name(f"{litellm_provider}/test-model") == expected
