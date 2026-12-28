import os
from contextlib import ExitStack, suppress
from random import random
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import pytest
from opentelemetry.context import Context
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace import SpanLimits
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, Decision, Sampler, SamplingResult
from opentelemetry.trace import Link, SpanKind, TracerProvider, TraceState, use_span
from opentelemetry.util.types import Attributes, AttributeValue

from openinference.instrumentation import (
    Blob,
    Message,
    OITracer,
    TraceConfig,
    get_llm_attributes,
    suppress_tracing,
    using_trace_config,
)
from openinference.instrumentation._spans import _IMPORTANT_ATTRIBUTES  # type:ignore[attr-defined]
from openinference.instrumentation.config import (
    DEFAULT_BASE64_IMAGE_MAX_LENGTH,
    DEFAULT_ENABLE_GENAI_SEMCONV,
    DEFAULT_GENAI_SEMCONV_ONLY,
    DEFAULT_HIDE_CHOICES,
    DEFAULT_HIDE_EMBEDDING_VECTORS,
    DEFAULT_HIDE_EMBEDDINGS_TEXT,
    DEFAULT_HIDE_EMBEDDINGS_VECTORS,
    DEFAULT_HIDE_INPUT_IMAGES,
    DEFAULT_HIDE_INPUT_MESSAGES,
    DEFAULT_HIDE_INPUT_TEXT,
    DEFAULT_HIDE_INPUTS,
    DEFAULT_HIDE_LLM_INVOCATION_PARAMETERS,
    DEFAULT_HIDE_LLM_TOOLS,
    DEFAULT_HIDE_OUTPUT_MESSAGES,
    DEFAULT_HIDE_OUTPUT_TEXT,
    DEFAULT_HIDE_OUTPUTS,
    DEFAULT_HIDE_PROMPTS,
    DEFAULT_HIDE_REASONING,
    DEFAULT_HIDE_RETRIEVAL_DOCUMENTS,
    OPENINFERENCE_BASE64_IMAGE_MAX_LENGTH,
    OPENINFERENCE_ENABLE_GENAI_SEMCONV,
    OPENINFERENCE_GENAI_SEMCONV_ONLY,
    OPENINFERENCE_HIDE_CHOICES,
    OPENINFERENCE_HIDE_EMBEDDING_VECTORS,
    OPENINFERENCE_HIDE_EMBEDDINGS_TEXT,
    OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS,
    OPENINFERENCE_HIDE_INPUT_IMAGES,
    OPENINFERENCE_HIDE_INPUT_MESSAGES,
    OPENINFERENCE_HIDE_INPUT_TEXT,
    OPENINFERENCE_HIDE_INPUTS,
    OPENINFERENCE_HIDE_LLM_TOOLS,
    OPENINFERENCE_HIDE_OUTPUT_MESSAGES,
    OPENINFERENCE_HIDE_OUTPUT_TEXT,
    OPENINFERENCE_HIDE_OUTPUTS,
    OPENINFERENCE_HIDE_PROMPTS,
    OPENINFERENCE_HIDE_REASONING,
    OPENINFERENCE_HIDE_RETRIEVAL_DOCUMENTS,
    REDACTED_VALUE,
)
from openinference.semconv.trace import (
    DocumentAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
    ToolAttributes,
)


def test_default_settings() -> None:
    config = TraceConfig()
    assert config.hide_llm_invocation_parameters == DEFAULT_HIDE_LLM_INVOCATION_PARAMETERS
    assert config.hide_llm_tools == DEFAULT_HIDE_LLM_TOOLS
    assert config.hide_inputs == DEFAULT_HIDE_INPUTS
    assert config.hide_outputs == DEFAULT_HIDE_OUTPUTS
    assert config.hide_input_messages == DEFAULT_HIDE_INPUT_MESSAGES
    assert config.hide_output_messages == DEFAULT_HIDE_OUTPUT_MESSAGES
    assert config.hide_input_images == DEFAULT_HIDE_INPUT_IMAGES
    assert config.hide_input_text == DEFAULT_HIDE_INPUT_TEXT
    assert config.hide_output_text == DEFAULT_HIDE_OUTPUT_TEXT
    assert config.hide_embedding_vectors == DEFAULT_HIDE_EMBEDDING_VECTORS
    assert config.hide_embeddings_vectors == DEFAULT_HIDE_EMBEDDINGS_VECTORS
    assert config.hide_embeddings_text == DEFAULT_HIDE_EMBEDDINGS_TEXT
    assert config.hide_prompts == DEFAULT_HIDE_PROMPTS
    assert config.hide_choices == DEFAULT_HIDE_CHOICES
    assert config.hide_retrieval_documents == DEFAULT_HIDE_RETRIEVAL_DOCUMENTS
    assert config.hide_reasoning == DEFAULT_HIDE_REASONING
    assert config.enable_genai_semconv == DEFAULT_ENABLE_GENAI_SEMCONV
    assert config.genai_semconv_only == DEFAULT_GENAI_SEMCONV_ONLY
    assert config.base64_image_max_length == DEFAULT_BASE64_IMAGE_MAX_LENGTH


def test_unparsable_bool_env_var_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OPENINFERENCE_HIDE_INPUTS, "yes")
    assert TraceConfig().hide_inputs == DEFAULT_HIDE_INPUTS


def test_unparsable_bool_env_var_falls_back_to_default_while_handling_an_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare ``raise`` would re-raise the exception being handled here, so the
    fallback in ``_parse_value`` would never run."""
    monkeypatch.setenv(OPENINFERENCE_HIDE_INPUTS, "yes")
    try:
        raise KeyboardInterrupt("unrelated")
    except KeyboardInterrupt:
        assert TraceConfig().hide_inputs == DEFAULT_HIDE_INPUTS


def test_oi_tracer(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(tracer_provider.get_tracer(__name__), TraceConfig(hide_inputs=True))
    with tracer.start_as_current_span("a", attributes={"input.value": "c"}):
        tracer.start_span("b", attributes={"input.value": "d"}).end()
    assert len(spans := in_memory_span_exporter.get_finished_spans()) == 2
    for span in spans:
        assert (span.attributes or {}).get("input.value") == REDACTED_VALUE


@pytest.mark.parametrize("k", _IMPORTANT_ATTRIBUTES)
def test_attribute_priority(k: str, in_memory_span_exporter: InMemorySpanExporter) -> None:
    limit = 2
    tracer_provider = trace_sdk.TracerProvider(span_limits=SpanLimits(max_attributes=limit))
    tracer_provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = OITracer(tracer_provider.get_tracer(__name__), TraceConfig())
    v: AttributeValue = random()
    attributes: Dict[str, AttributeValue] = {k: v}
    extra_attributes: Dict[str, AttributeValue] = dict(zip("12345", "54321"))
    assert len(extra_attributes) > limit
    with tracer.start_as_current_span("0", attributes=attributes) as span0:
        span0.set_attributes(extra_attributes)
    with tracer.start_as_current_span("1") as span1:
        span1.set_attributes(extra_attributes)
        span1.set_attributes(attributes)
        span1.set_attributes(extra_attributes)
    span2 = tracer.start_span("2", attributes=attributes)
    span2.set_attributes(extra_attributes)
    span2.end()
    span3 = tracer.start_span("3")
    span3.set_attributes(extra_attributes)
    span3.set_attributes(attributes)
    span3.set_attributes(extra_attributes)
    span3.end()
    with suppress(RuntimeError):
        with tracer.start_as_current_span("4", attributes=attributes):
            span0.set_attributes(extra_attributes)
            raise RuntimeError
    with suppress(RuntimeError):
        with tracer.start_as_current_span("5") as span5:
            span5.set_attributes(extra_attributes)
            span5.set_attributes(attributes)
            span5.set_attributes(extra_attributes)
            raise RuntimeError
    with suppress(RuntimeError):
        with use_span(tracer.start_span("6", attributes=attributes), True) as span6:
            span6.set_attributes(extra_attributes)
            raise RuntimeError
    with suppress(RuntimeError):
        with use_span(tracer.start_span("7"), True) as span7:
            span7.set_attributes(extra_attributes)
            span7.set_attributes(attributes)
            span7.set_attributes(extra_attributes)
            raise RuntimeError
    assert len(spans := in_memory_span_exporter.get_finished_spans()) == 8
    for span in spans:
        assert (span.attributes or {}).get(k) == v


@pytest.mark.parametrize("hide_inputs", [False, True])
@pytest.mark.parametrize("hide_outputs", [False, True])
@pytest.mark.parametrize("hide_input_messages", [False, True])
@pytest.mark.parametrize("hide_output_messages", [False, True])
@pytest.mark.parametrize("hide_input_images", [False, True])
@pytest.mark.parametrize("hide_input_text", [False, True])
@pytest.mark.parametrize("hide_output_text", [False, True])
@pytest.mark.parametrize("hide_embeddings_vectors", [False, True])
@pytest.mark.parametrize("hide_embeddings_text", [False, True])
@pytest.mark.parametrize("hide_prompts", [False, True])
@pytest.mark.parametrize("hide_choices", [False, True])
@pytest.mark.parametrize("hide_llm_tools", [False, True])
@pytest.mark.parametrize("enable_genai_semconv", [False, True])
@pytest.mark.parametrize("base64_image_max_length", [10_000])
def test_settings_from_env_vars_and_code(
    hide_inputs: bool,
    hide_outputs: bool,
    hide_input_messages: bool,
    hide_output_messages: bool,
    hide_input_images: bool,
    hide_input_text: bool,
    hide_output_text: bool,
    hide_embeddings_vectors: bool,
    hide_embeddings_text: bool,
    hide_prompts: bool,
    hide_choices: bool,
    hide_llm_tools: bool,
    enable_genai_semconv: bool,
    base64_image_max_length: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # First part of the test verifies that environment variables are read correctly
    monkeypatch.setenv(OPENINFERENCE_HIDE_INPUTS, str(hide_inputs))
    monkeypatch.setenv(OPENINFERENCE_HIDE_OUTPUTS, str(hide_outputs))
    monkeypatch.setenv(OPENINFERENCE_HIDE_INPUT_MESSAGES, str(hide_input_messages))
    monkeypatch.setenv(OPENINFERENCE_HIDE_OUTPUT_MESSAGES, str(hide_output_messages))
    monkeypatch.setenv(OPENINFERENCE_HIDE_INPUT_IMAGES, str(hide_input_images))
    monkeypatch.setenv(OPENINFERENCE_HIDE_PROMPTS, str(hide_prompts))
    monkeypatch.setenv(OPENINFERENCE_HIDE_CHOICES, str(hide_choices))
    monkeypatch.setenv(OPENINFERENCE_HIDE_RETRIEVAL_DOCUMENTS, str(hide_outputs))
    monkeypatch.setenv(OPENINFERENCE_HIDE_INPUT_TEXT, str(hide_input_text))
    monkeypatch.setenv(OPENINFERENCE_HIDE_OUTPUT_TEXT, str(hide_output_text))
    monkeypatch.setenv(OPENINFERENCE_HIDE_REASONING, str(hide_output_text))
    monkeypatch.setenv(OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS, str(hide_embeddings_vectors))
    monkeypatch.setenv(OPENINFERENCE_HIDE_EMBEDDINGS_TEXT, str(hide_embeddings_text))
    monkeypatch.setenv(OPENINFERENCE_HIDE_LLM_TOOLS, str(hide_llm_tools))
    monkeypatch.setenv(OPENINFERENCE_BASE64_IMAGE_MAX_LENGTH, str(base64_image_max_length))
    monkeypatch.setenv(OPENINFERENCE_ENABLE_GENAI_SEMCONV, str(enable_genai_semconv))

    config = TraceConfig()
    assert config.hide_inputs is parse_bool_from_env(OPENINFERENCE_HIDE_INPUTS)
    assert config.hide_outputs is parse_bool_from_env(OPENINFERENCE_HIDE_OUTPUTS)
    assert config.hide_input_messages is parse_bool_from_env(OPENINFERENCE_HIDE_INPUT_MESSAGES)
    assert config.hide_output_messages is parse_bool_from_env(OPENINFERENCE_HIDE_OUTPUT_MESSAGES)
    assert config.hide_input_images is parse_bool_from_env(OPENINFERENCE_HIDE_INPUT_IMAGES)
    assert config.hide_input_text is parse_bool_from_env(OPENINFERENCE_HIDE_INPUT_TEXT)
    assert config.hide_output_text is parse_bool_from_env(OPENINFERENCE_HIDE_OUTPUT_TEXT)
    assert config.hide_reasoning is parse_bool_from_env(OPENINFERENCE_HIDE_REASONING)
    assert config.hide_embeddings_vectors is parse_bool_from_env(
        OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS
    )
    assert config.hide_embeddings_text is parse_bool_from_env(OPENINFERENCE_HIDE_EMBEDDINGS_TEXT)
    assert config.hide_prompts is parse_bool_from_env(OPENINFERENCE_HIDE_PROMPTS)
    assert config.hide_choices is parse_bool_from_env(OPENINFERENCE_HIDE_CHOICES)
    assert config.hide_retrieval_documents is parse_bool_from_env(
        OPENINFERENCE_HIDE_RETRIEVAL_DOCUMENTS
    )
    assert config.hide_llm_tools is parse_bool_from_env(OPENINFERENCE_HIDE_LLM_TOOLS)
    assert config.enable_genai_semconv is parse_bool_from_env(OPENINFERENCE_ENABLE_GENAI_SEMCONV)
    assert config.base64_image_max_length == int(
        os.getenv(OPENINFERENCE_BASE64_IMAGE_MAX_LENGTH, default=-1)
    )

    # This next part of the text verifies that the code specified values overwrite
    # the configuration from the environment variables
    new_base64_image_max_length = base64_image_max_length + 500
    new_hide_inputs = not hide_inputs
    new_hide_outputs = not hide_outputs
    new_hide_input_messages = not hide_input_messages
    new_hide_output_messages = not hide_output_messages
    new_hide_input_images = not hide_input_images
    new_hide_input_text = not hide_input_text
    new_hide_output_text = not hide_output_text
    new_hide_reasoning = not hide_output_text
    new_hide_embeddings_vectors = not hide_embeddings_vectors
    new_hide_embeddings_text = not hide_embeddings_text
    new_hide_prompts = not hide_prompts
    new_hide_choices = not hide_choices
    new_hide_retrieval_documents = not hide_outputs
    new_hide_llm_tools = not hide_llm_tools
    new_enable_genai_semconv = not enable_genai_semconv
    config = TraceConfig(
        hide_inputs=new_hide_inputs,
        hide_outputs=new_hide_outputs,
        hide_input_messages=new_hide_input_messages,
        hide_output_messages=new_hide_output_messages,
        hide_input_images=new_hide_input_images,
        hide_input_text=new_hide_input_text,
        hide_output_text=new_hide_output_text,
        hide_reasoning=new_hide_reasoning,
        hide_embeddings_vectors=new_hide_embeddings_vectors,
        hide_embeddings_text=new_hide_embeddings_text,
        hide_prompts=new_hide_prompts,
        hide_choices=new_hide_choices,
        hide_retrieval_documents=new_hide_retrieval_documents,
        hide_llm_tools=new_hide_llm_tools,
        enable_genai_semconv=new_enable_genai_semconv,
        base64_image_max_length=new_base64_image_max_length,
    )
    assert config.hide_inputs is new_hide_inputs
    assert config.hide_outputs is new_hide_outputs
    assert config.hide_input_messages is new_hide_input_messages
    assert config.hide_output_messages is new_hide_output_messages
    assert config.hide_input_images is new_hide_input_images
    assert config.hide_input_text is new_hide_input_text
    assert config.hide_output_text is new_hide_output_text
    assert config.hide_reasoning is new_hide_reasoning
    assert config.hide_embeddings_vectors is new_hide_embeddings_vectors
    assert config.hide_embeddings_text is new_hide_embeddings_text
    assert config.hide_prompts is new_hide_prompts
    assert config.hide_choices is new_hide_choices
    assert config.hide_retrieval_documents is new_hide_retrieval_documents
    assert config.hide_llm_tools is new_hide_llm_tools
    assert config.enable_genai_semconv is new_enable_genai_semconv
    assert config.base64_image_max_length == new_base64_image_max_length


@pytest.mark.parametrize(
    ("env_value", "code_value", "expected"),
    [
        (None, None, False),
        ("true", None, True),
        ("true", False, False),
        (None, True, True),
    ],
)
def test_genai_semconv_only_implies_enable_genai_semconv(
    env_value: Optional[str],
    code_value: Optional[bool],
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if env_value is not None:
        monkeypatch.setenv(OPENINFERENCE_GENAI_SEMCONV_ONLY, env_value)
    config = TraceConfig(enable_genai_semconv=False, genai_semconv_only=code_value)
    assert config.genai_semconv_only is expected
    assert config.enable_genai_semconv is expected


@pytest.mark.parametrize(
    "param,param_value,attr_key,attr_value,expected_value",
    [
        (
            "hide_llm_invocation_parameters",
            True,
            SpanAttributes.LLM_INVOCATION_PARAMETERS,
            "{api_key: '123'}",
            None,
        ),
        (
            "hide_llm_invocation_parameters",
            None,
            SpanAttributes.LLM_INVOCATION_PARAMETERS,
            "{api_key: '123'}",
            "{api_key: '123'}",
        ),
        (
            "hide_llm_tools",
            True,
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}",
            "{'type': 'function', 'function': {'name': 'get_weather'}}",
            None,
        ),
        (
            "hide_llm_tools",
            True,
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_NAME}",
            "get_weather",
            None,
        ),
        (
            "hide_llm_tools",
            True,
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_DESCRIPTION}",
            "Get the weather",
            None,
        ),
        (
            "hide_llm_tools",
            None,
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}",
            "{'type': 'function', 'function': {'name': 'get_weather'}}",
            "{'type': 'function', 'function': {'name': 'get_weather'}}",
        ),
        (
            "hide_inputs",
            True,
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}",
            "{'type': 'function', 'function': {'name': 'get_weather'}}",
            None,
        ),
        (
            "hide_inputs",
            True,
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_NAME}",
            "get_weather",
            None,
        ),
        (
            "hide_inputs",
            True,
            f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_DESCRIPTION}",
            "Get the weather",
            None,
        ),
        (
            "hide_retrieval_documents",
            True,
            f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_CONTENT}",
            "sensitive document text",
            REDACTED_VALUE,
        ),
        (
            "hide_retrieval_documents",
            True,
            f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_METADATA}",
            "{'source': 'secret.pdf'}",
            REDACTED_VALUE,
        ),
        (
            "hide_retrieval_documents",
            True,
            f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_ID}",
            "doc-1",
            "doc-1",
        ),
        (
            "hide_retrieval_documents",
            None,
            f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_CONTENT}",
            "sensitive document text",
            "sensitive document text",
        ),
        (
            "hide_outputs",
            True,
            f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_CONTENT}",
            "sensitive document text",
            REDACTED_VALUE,
        ),
    ],
)
def test_trace_config(
    param: str,
    param_value: Optional[bool],
    attr_key: str,
    attr_value: Any,
    expected_value: Any,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    config = TraceConfig(**({} if param_value is None else {param: param_value}))  # type: ignore[arg-type]
    tracer = OITracer(tracer_provider.get_tracer(__name__), config=config)
    tracer.start_span("test", attributes={attr_key: attr_value}).end()
    span = in_memory_span_exporter.get_finished_spans()[0]
    assert span.attributes is not None
    if expected_value is None:
        assert span.attributes.get(attr_key) is None
    else:
        assert span.attributes.get(attr_key) == expected_value


def parse_bool_from_env(env_var: str) -> Optional[bool]:
    env_value = os.getenv(env_var)
    if isinstance(env_value, str) and env_value.lower() == "true":
        return True
    elif isinstance(env_value, str) and env_value.lower() == "false":
        return False
    else:
        return None


@pytest.mark.parametrize(
    "use_deprecated",
    [True, False],
)
def test_embedding_vectors_backwards_compatibility(
    use_deprecated: bool,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Test that both hide_embedding_vectors (deprecated) and hide_embeddings_vectors work."""
    from openinference.semconv.trace import EmbeddingAttributes, SpanAttributes

    if use_deprecated:
        config = TraceConfig(hide_embedding_vectors=True)
    else:
        config = TraceConfig(hide_embeddings_vectors=True)

    tracer = OITracer(tracer_provider.get_tracer(__name__), config=config)
    tracer.start_span(
        "test",
        attributes={
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}": (
                1.0,
                2.0,
                3.0,
            )
        },
    ).end()
    span = in_memory_span_exporter.get_finished_spans()[0]
    assert span.attributes is not None
    assert (
        span.attributes.get(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
        )
        == REDACTED_VALUE
    )


@pytest.mark.parametrize(
    "use_deprecated",
    [True, False],
)
def test_embedding_vectors_env_var_backwards_compatibility(
    use_deprecated: bool,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that both OPENINFERENCE_HIDE_EMBEDDING_VECTORS (deprecated) and OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS work."""
    from openinference.semconv.trace import EmbeddingAttributes, SpanAttributes

    if use_deprecated:
        monkeypatch.setenv(OPENINFERENCE_HIDE_EMBEDDING_VECTORS, "True")
    else:
        monkeypatch.setenv(OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS, "True")

    config = TraceConfig()
    tracer = OITracer(tracer_provider.get_tracer(__name__), config=config)
    tracer.start_span(
        "test",
        attributes={
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}": (
                1.0,
                2.0,
                3.0,
            )
        },
    ).end()
    span = in_memory_span_exporter.get_finished_spans()[0]
    assert span.attributes is not None
    assert (
        span.attributes.get(
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_VECTOR}"
        )
        == REDACTED_VALUE
    )


@pytest.mark.parametrize(
    "messages_prefix",
    [SpanAttributes.LLM_INPUT_MESSAGES, SpanAttributes.LLM_OUTPUT_MESSAGES],
)
def test_base64_image_max_length_applies_to_input_and_output_messages(
    messages_prefix: str,
) -> None:
    """base64_image_max_length must redact oversized base64 image URLs in both
    input and output messages. Multimodal / image-generation models return
    base64 images in output messages; previously the truncation guard only
    matched LLM_INPUT_MESSAGES, so an oversized base64 image in an output
    message was stored in full, ignoring the configured limit."""
    config = TraceConfig(base64_image_max_length=100)
    key = (
        f"{messages_prefix}.0.message.contents.0."
        f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
    )

    over_limit = "data:image/png;base64," + "A" * 200
    under_limit = "data:image/png;base64," + "A" * 20

    assert config.mask(key, over_limit) == REDACTED_VALUE
    # A base64 image under the limit must pass through untouched.
    assert config.mask(key, under_limit) == under_limit


@pytest.mark.parametrize(
    ("images_prefix", "other_prefix", "hiding_config"),
    [
        (SpanAttributes.INPUT_IMAGES, SpanAttributes.OUTPUT_IMAGES, {"hide_inputs": True}),
        (SpanAttributes.INPUT_IMAGES, SpanAttributes.OUTPUT_IMAGES, {"hide_input_images": True}),
        (SpanAttributes.OUTPUT_IMAGES, SpanAttributes.INPUT_IMAGES, {"hide_outputs": True}),
    ],
)
def test_hiding_applies_to_span_level_images(
    images_prefix: str,
    other_prefix: str,
    hiding_config: Dict[str, Any],
) -> None:
    """The span-level image namespaces obey the same hiding controls as message
    images, so a configured hide setting cannot be bypassed by recording an image
    outside the LLM message structure."""
    config = TraceConfig(**hiding_config)
    url = "https://example.com/a.png"
    url_key = f"{images_prefix}.0.{ImageAttributes.IMAGE_URL}"

    assert config.mask(url_key, "data:image/png;base64,iVBORw0KGgo=") is None
    # The whole namespace is removed, not only the image.url leaves.
    assert config.mask(images_prefix, "[]") is None
    # The setting is scoped to its own side: the other namespace is untouched.
    other_key = f"{other_prefix}.0.{ImageAttributes.IMAGE_URL}"
    assert config.mask(other_key, url) == url
    # A sibling namespace that merely shares the prefix string is not matched.
    assert config.mask(f"{images_prefix}et.0.{ImageAttributes.IMAGE_URL}", url) == url
    # Without the hide setting the same keys pass through.
    assert TraceConfig().mask(url_key, url) == url


@pytest.mark.parametrize(
    "hiding_config",
    [{"hide_input_messages": True}, {"hide_output_messages": True}],
)
def test_hiding_messages_leaves_span_level_images_visible(
    hiding_config: Dict[str, Any],
) -> None:
    """input.images / output.images live outside the message structure, so the
    message-only hide settings do not reach them."""
    config = TraceConfig(**hiding_config)
    url = "https://example.com/a.png"
    for prefix in (SpanAttributes.INPUT_IMAGES, SpanAttributes.OUTPUT_IMAGES):
        assert config.mask(f"{prefix}.0.{ImageAttributes.IMAGE_URL}", url) == url


@pytest.mark.parametrize(
    "images_prefix",
    [SpanAttributes.INPUT_IMAGES, SpanAttributes.OUTPUT_IMAGES],
)
def test_base64_image_max_length_applies_to_span_level_images(
    images_prefix: str,
) -> None:
    """The size limit follows the image.url leaf, so an oversized base64 payload is
    redacted whether it sits under a message content item or at the span level."""
    config = TraceConfig(base64_image_max_length=100)
    key = f"{images_prefix}.0.{ImageAttributes.IMAGE_URL}"

    over_limit = "data:image/png;base64," + "A" * 200
    under_limit = "data:image/png;base64," + "A" * 20

    assert config.mask(key, over_limit) == REDACTED_VALUE
    assert config.mask(key, under_limit) == under_limit
    # A plain URI is never subject to the base64 budget.
    assert config.mask(key, "https://example.com/a.png") == "https://example.com/a.png"


_REASONING_INPUT_MESSAGES: List[Message] = [
    {"role": "user", "contents": [{"type": "text", "text": "What is 2+2?"}]},
    {
        # A prior assistant turn replayed as input, as reasoning models require.
        "role": "assistant",
        "contents": [
            {"type": "reasoning", "text": "earlier thoughts", "signature": "sig-0"},
            {"type": "text", "text": "4"},
        ],
    },
    {"role": "user", "contents": [{"type": "text", "text": "And 3+3?"}]},
]
_REASONING_OUTPUT_MESSAGES: List[Message] = [
    {
        "role": "assistant",
        "contents": [
            {"type": "reasoning", "text": "3+3 is six", "signature": "sig-1"},
            {"type": "text", "text": "6"},
            {"type": "reasoning", "data": "opaque-redacted-thinking"},
            {"type": "image", "image": {"url": "https://example.com/six.png"}},
            {"type": "reasoning", "encrypted_content": "gAAAA"},
        ],
    },
]


def _message_contents(
    attributes: Mapping[str, Any], messages_key: str, message_index: int
) -> List[Dict[str, Any]]:
    """Unflattens the content parts of one message, failing on index gaps."""
    prefix = f"{messages_key}.{message_index}.{MessageAttributes.MESSAGE_CONTENTS}."
    parts: Dict[int, Dict[str, Any]] = {}
    for key, value in attributes.items():
        if key.startswith(prefix):
            index, _, suffix = key[len(prefix) :].partition(".")
            parts.setdefault(int(index), {})[suffix] = value
    assert sorted(parts) == list(range(len(parts))), f"non-contiguous indices: {sorted(parts)}"
    return [parts[index] for index in range(len(parts))]


def _end_llm_span(
    config: TraceConfig,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> Mapping[str, Any]:
    tracer = OITracer(tracer_provider.get_tracer(__name__), config=config)
    span = tracer.start_span("llm", openinference_span_kind="llm")
    span.set_attributes(
        get_llm_attributes(
            input_messages=_REASONING_INPUT_MESSAGES,
            output_messages=_REASONING_OUTPUT_MESSAGES,
        )
    )
    span.end()
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes
    assert attributes is not None
    return attributes


_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
_IMAGE_URL = f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
_SIGNATURE = MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE
_DATA = MessageContentAttributes.MESSAGE_CONTENT_DATA
_ENCRYPTED_CONTENT = MessageContentAttributes.MESSAGE_CONTENT_ENCRYPTED_CONTENT

# The contents of _REASONING_OUTPUT_MESSAGES[0] with hide_reasoning: each reasoning
# part stays at its index with its type, and everything else on it is redacted.
_REDACTED_OUTPUT_CONTENTS: List[Dict[str, Any]] = [
    {_TYPE: "reasoning", _TEXT: REDACTED_VALUE, _SIGNATURE: REDACTED_VALUE},
    {_TYPE: "text", _TEXT: "6"},
    {_TYPE: "reasoning", _DATA: REDACTED_VALUE},
    {_TYPE: "image", _IMAGE_URL: "https://example.com/six.png"},
    {_TYPE: "reasoning", _ENCRYPTED_CONTENT: REDACTED_VALUE},
]
_REASONING_SECRETS = [
    value
    for message in (*_REASONING_INPUT_MESSAGES, *_REASONING_OUTPUT_MESSAGES)
    for content in message.get("contents", ())
    if content["type"] == "reasoning"
    for key, value in content.items()
    if key != "type"
]


def test_hide_reasoning_from_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPENINFERENCE_HIDE_REASONING, "true")
    assert TraceConfig().hide_reasoning is True
    # A value passed in code takes precedence over the environment variable.
    assert TraceConfig(hide_reasoning=False).hide_reasoning is False


def test_hide_reasoning_redacts_reasoning_parts_in_place_and_keeps_the_answer(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Reasoning parts are redacted in output messages and in prior turns replayed as
    input messages. Every part keeps its index, so no other part moves."""
    attributes = _end_llm_span(
        TraceConfig(hide_reasoning=True), tracer_provider, in_memory_span_exporter
    )
    output_messages = SpanAttributes.LLM_OUTPUT_MESSAGES
    input_messages = SpanAttributes.LLM_INPUT_MESSAGES
    assert _message_contents(attributes, output_messages, 0) == _REDACTED_OUTPUT_CONTENTS
    assert _message_contents(attributes, input_messages, 1) == [
        {_TYPE: "reasoning", _TEXT: REDACTED_VALUE, _SIGNATURE: REDACTED_VALUE},
        {_TYPE: "text", _TEXT: "4"},
    ]
    assert _message_contents(attributes, input_messages, 0) == [
        {_TYPE: "text", _TEXT: "What is 2+2?"}
    ]
    assert _message_contents(attributes, input_messages, 2) == [{_TYPE: "text", _TEXT: "And 3+3?"}]
    assert attributes[f"{output_messages}.0.{MessageAttributes.MESSAGE_ROLE}"] == "assistant"
    for secret in _REASONING_SECRETS:
        assert secret not in attributes.values()


@pytest.mark.parametrize("hide_outputs", [False, True])
def test_hide_reasoning_only_filters_message_contents(
    hide_outputs: bool,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Reasoning recorded outside the message contents, such as a raw provider response
    in output.value, is not filtered; hide_outputs is what removes it."""
    raw_response = '{"reasoning": "3+3 is six", "answer": "6"}'
    tracer = OITracer(
        tracer_provider.get_tracer(__name__),
        config=TraceConfig(hide_reasoning=True, hide_outputs=hide_outputs),
    )
    span = tracer.start_span("llm", openinference_span_kind="llm")
    span.set_attributes(
        {
            SpanAttributes.OUTPUT_VALUE: raw_response,
            SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
        }
    )
    span.end()
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes
    assert attributes is not None
    if hide_outputs:
        assert attributes[SpanAttributes.OUTPUT_VALUE] == REDACTED_VALUE
    else:
        assert attributes[SpanAttributes.OUTPUT_VALUE] == raw_response


def test_hide_reasoning_is_off_by_default(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    attributes = _end_llm_span(TraceConfig(), tracer_provider, in_memory_span_exporter)
    assert dict(attributes) == {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "LLM",
        **get_llm_attributes(
            input_messages=_REASONING_INPUT_MESSAGES,
            output_messages=_REASONING_OUTPUT_MESSAGES,
        ),
    }


def test_hide_reasoning_does_not_depend_on_attribute_order(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Instrumentors that flatten messages themselves may set a part's text before its
    type; the reasoning text must still be redacted."""
    tracer = OITracer(tracer_provider.get_tracer(__name__), TraceConfig(hide_reasoning=True))
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}"
    span = tracer.start_span("llm", openinference_span_kind="llm")
    span.set_attribute(f"{prefix}.0.{_TEXT}", "secret thoughts")
    span.set_attribute(f"{prefix}.1.{_TEXT}", "answer")
    span.set_attribute(f"{prefix}.1.{_TYPE}", "text")
    span.set_attribute(f"{prefix}.0.{_TYPE}", "reasoning")
    span.end()
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes or {}
    assert _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0) == [
        {_TYPE: "reasoning", _TEXT: REDACTED_VALUE},
        {_TYPE: "text", _TEXT: "answer"},
    ]


def test_hide_reasoning_applies_to_start_span_attributes(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Message content parts passed to start_span are redacted like those set later."""
    tracer = OITracer(tracer_provider.get_tracer(__name__), TraceConfig(hide_reasoning=True))
    tracer.start_span(
        "llm",
        attributes=dict(get_llm_attributes(output_messages=_REASONING_OUTPUT_MESSAGES)),
    ).end()
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes or {}
    assert _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0) == (
        _REDACTED_OUTPUT_CONTENTS
    )


@pytest.mark.parametrize(
    ("hiding_config", "expected_answer"),
    [
        ({"hide_output_text": True}, {_TYPE: "text", _TEXT: REDACTED_VALUE}),
        ({"hide_output_messages": True}, None),
        ({"hide_outputs": True}, None),
    ],
)
def test_hide_reasoning_composes_with_output_hiding(
    hiding_config: Dict[str, Any],
    expected_answer: Optional[Dict[str, Any]],
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """The other hide settings still apply to the parts that aren't reasoning, at
    their original indices."""
    attributes = _end_llm_span(
        TraceConfig(hide_reasoning=True, **hiding_config),
        tracer_provider,
        in_memory_span_exporter,
    )
    contents = _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0)
    if expected_answer is None:
        assert contents == []
    else:
        assert contents[0] == _REDACTED_OUTPUT_CONTENTS[0]
        assert contents[1] == expected_answer


_OUTPUT_PART = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}.0"


@pytest.mark.parametrize(
    ("hide_reasoning", "content_type", "exported"),
    [
        pytest.param(True, "reasoning", False, id="reasoning-hidden"),
        pytest.param(True, "text", True, id="text-kept"),
        pytest.param(False, "reasoning", True, id="flag-off"),
    ],
)
def test_hide_reasoning_holds_start_span_parts_until_their_type_is_known(
    hide_reasoning: bool,
    content_type: str,
    exported: bool,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A part's text given to start_span is not written to the span before its type,
    set later, says whether it is reasoning."""
    tracer = OITracer(
        tracer_provider.get_tracer(__name__), TraceConfig(hide_reasoning=hide_reasoning)
    )
    span = tracer.start_span("llm", attributes={f"{_OUTPUT_PART}.{_TEXT}": "secret"})
    span.set_attribute(f"{_OUTPUT_PART}.{_TYPE}", content_type)
    span.end()
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes or {}
    expected = [{_TYPE: content_type, _TEXT: "secret" if exported else REDACTED_VALUE}]
    assert _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0) == expected


@pytest.mark.parametrize(
    ("hide_reasoning", "content_type", "exported"),
    [
        pytest.param(True, "reasoning", False, id="reasoning-hidden"),
        pytest.param(True, "text", True, id="text-kept"),
        pytest.param(False, "reasoning", True, id="flag-off"),
    ],
)
def test_hide_reasoning_applies_to_text_set_after_a_start_span_type(
    hide_reasoning: bool,
    content_type: str,
    exported: bool,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__), TraceConfig(hide_reasoning=hide_reasoning)
    )
    span = tracer.start_span("llm", attributes={f"{_OUTPUT_PART}.{_TYPE}": content_type})
    span.set_attribute(f"{_OUTPUT_PART}.{_TEXT}", "secret")
    span.end()
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes or {}
    expected = [{_TYPE: content_type, _TEXT: "secret" if exported else REDACTED_VALUE}]
    assert _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0) == expected


class _AttributeCapturingSampler(Sampler):
    def __init__(self) -> None:
        self.attributes: Dict[str, Any] = {}

    def should_sample(
        self,
        parent_context: Optional[Context],
        trace_id: int,
        name: str,
        kind: Optional[SpanKind] = None,
        attributes: Attributes = None,
        links: Optional[Sequence[Link]] = None,
        trace_state: Optional[TraceState] = None,
    ) -> SamplingResult:
        self.attributes.update(attributes or {})
        return SamplingResult(Decision.RECORD_AND_SAMPLE, attributes)

    def get_description(self) -> str:
        return "AttributeCapturingSampler"


def test_hide_reasoning_keeps_message_content_parts_from_the_sampler() -> None:
    """Whether a part is reasoning can depend on attributes set after the sampler runs,
    so the sampler sees no message content parts at all."""
    sampler = _AttributeCapturingSampler()
    tracer = OITracer(
        trace_sdk.TracerProvider(sampler=sampler).get_tracer(__name__),
        TraceConfig(hide_reasoning=True),
    )
    tracer.start_span(
        "llm",
        attributes={
            f"{_OUTPUT_PART}.{_TEXT}": "secret",
            SpanAttributes.LLM_MODEL_NAME: "model",
        },
    ).end()
    assert sampler.attributes == {SpanAttributes.LLM_MODEL_NAME: "model"}


@pytest.mark.parametrize(
    ("hide_reasoning", "content_type"),
    [
        pytest.param(False, "reasoning", id="flag-off"),
        pytest.param(True, "text", id="not-reasoning"),
    ],
)
def test_held_message_content_parts_are_written_when_the_span_exits_a_with_block(
    hide_reasoning: bool,
    content_type: str,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(
        tracer_provider.get_tracer(__name__), TraceConfig(hide_reasoning=hide_reasoning)
    )
    span = tracer.start_span("llm")
    with span as entered:
        assert entered is span
        span.set_attribute(f"{_OUTPUT_PART}.{_TYPE}", content_type)
        span.set_attribute(f"{_OUTPUT_PART}.{_TEXT}", "answer")
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes or {}
    assert _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0) == [
        {_TYPE: content_type, _TEXT: "answer"}
    ]


@pytest.mark.parametrize("suppressed", [False, True], ids=["sampled-out", "suppressed"])
def test_with_block_on_non_recording_span_with_genai_semconv(
    suppressed: bool,
    tracer_provider: TracerProvider,
) -> None:
    if suppressed:
        provider: TracerProvider = tracer_provider
    else:
        provider = trace_sdk.TracerProvider(sampler=ALWAYS_OFF)
    tracer = OITracer(provider.get_tracer(__name__), TraceConfig(enable_genai_semconv=True))
    with ExitStack() as stack:
        if suppressed:
            stack.enter_context(suppress_tracing())
        with tracer.start_span("llm") as span:
            assert not span.is_recording()
        with pytest.raises(ValueError, match="user error"):
            with tracer.start_span("llm"):
                raise ValueError("user error")


def test_with_block_masks_attributes_set_through_the_bound_span(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(tracer_provider.get_tracer(__name__), TraceConfig(hide_inputs=True))
    with tracer.start_span("llm") as span:
        span.set_attribute(SpanAttributes.INPUT_VALUE, "SECRET")
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes or {}
    assert attributes[SpanAttributes.INPUT_VALUE] == REDACTED_VALUE


def test_hide_reasoning_redacts_a_part_whose_type_is_set_lazily(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    tracer = OITracer(tracer_provider.get_tracer(__name__), TraceConfig(hide_reasoning=True))
    span = tracer.start_span("llm")
    # The proxy accepts lazy values at runtime; the public stub only types plain ones.
    span.set_attribute(f"{_OUTPUT_PART}.{_TYPE}", lambda: "reasoning")  # type: ignore[arg-type]
    span.set_attribute(f"{_OUTPUT_PART}.{_TEXT}", "thinking")
    span.end()
    attributes = in_memory_span_exporter.get_finished_spans()[0].attributes or {}
    assert _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0) == [
        {_TYPE: "reasoning", _TEXT: REDACTED_VALUE}
    ]


def test_hide_reasoning_applies_through_using_trace_config(
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A using_trace_config scope can turn hide_reasoning on for the spans started
    inside it; spans started outside keep the instrumentor's config."""
    with using_trace_config(hide_reasoning=True):
        hidden = dict(_end_llm_span(TraceConfig(), tracer_provider, in_memory_span_exporter))
    in_memory_span_exporter.clear()
    kept = dict(_end_llm_span(TraceConfig(), tracer_provider, in_memory_span_exporter))

    output_messages = SpanAttributes.LLM_OUTPUT_MESSAGES
    assert _message_contents(hidden, output_messages, 0) == _REDACTED_OUTPUT_CONTENTS
    for secret in _REASONING_SECRETS:
        assert secret not in hidden.values()
        assert secret in kept.values()


def test_held_parts_do_not_evict_replayed_attributes_from_a_full_span(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Held content parts are written before the replayed and important
    attributes, so a span at its attribute limit keeps the protected ones. The
    order only matters on opentelemetry-sdk<1.46, which evicts the oldest
    attribute when full; there, the reverse order evicts the replayed model
    name."""
    max_attributes = 4
    provider = trace_sdk.TracerProvider(span_limits=SpanLimits(max_attributes=max_attributes))
    provider.add_span_processor(SimpleSpanProcessor(in_memory_span_exporter))
    tracer = OITracer(provider.get_tracer(__name__), TraceConfig(hide_reasoning=True))

    with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
        span.set_attribute(SpanAttributes.LLM_MODEL_NAME, "gpt-4o")
        for i in range(10):
            span.set_attribute(f"filler.{i}", i)
        # More held keys than the limit: written after the replay, they would
        # evict it.
        contents = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}"
        for i in range(3):
            span.set_attribute(f"{contents}.{i}.{_TYPE}", "text")
            span.set_attribute(f"{contents}.{i}.{_TEXT}", f"answer {i}")

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.get(SpanAttributes.LLM_MODEL_NAME) == "gpt-4o"
    assert len(attributes) == max_attributes


def _raise_lazy() -> str:
    raise RuntimeError("lazy boom")


@pytest.mark.parametrize("raising", ["type", "text"])
@pytest.mark.parametrize("current", [True, False], ids=["start_as_current_span", "start_span"])
def test_a_raising_held_part_still_ends_the_span_and_keeps_the_user_error(
    raising: str,
    current: bool,
    tracer_provider: TracerProvider,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """Held parts are first evaluated when the span ends. A value that raises is
    left out, and a part whose type raises is redacted, since it may be reasoning.
    The span is still exported with the other parts, and the exception from the
    caller's code propagates unchanged."""
    tracer = OITracer(tracer_provider.get_tracer(__name__), TraceConfig(hide_reasoning=True))
    second = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{MessageAttributes.MESSAGE_CONTENTS}.1"

    def fill_and_fail(span: Any) -> None:
        # Typed Any: the proxy accepts lazy values at runtime; the stub doesn't.
        if raising == "type":
            span.set_attribute(f"{_OUTPUT_PART}.{_TYPE}", _raise_lazy)
            span.set_attribute(f"{_OUTPUT_PART}.{_TEXT}", "maybe reasoning")
        else:
            span.set_attribute(f"{_OUTPUT_PART}.{_TYPE}", "text")
            span.set_attribute(f"{_OUTPUT_PART}.{_TEXT}", _raise_lazy)
        span.set_attribute(f"{second}.{_TYPE}", "text")
        span.set_attribute(f"{second}.{_TEXT}", "answer")
        raise ValueError("user error")

    with pytest.raises(ValueError, match="user error"):
        if current:
            with tracer.start_as_current_span("llm", openinference_span_kind="llm") as span:
                fill_and_fail(span)
        else:
            with tracer.start_span("llm", openinference_span_kind="llm") as span:
                fill_and_fail(span)

    (finished,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    contents = _message_contents(attributes, SpanAttributes.LLM_OUTPUT_MESSAGES, 0)
    if raising == "type":
        # The part may be reasoning, so it is redacted, and its type is left out.
        assert contents == [{_TEXT: REDACTED_VALUE}, {_TYPE: "text", _TEXT: "answer"}]
    else:
        assert contents == [{_TYPE: "text"}, {_TYPE: "text", _TEXT: "answer"}]
    assert "maybe reasoning" not in attributes.values()


def _message_document_key(messages_prefix: str, leaf: str) -> str:
    return (
        f"{messages_prefix}.0.message.contents.1."
        f"{MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT}.{leaf}"
    )


_ALL_DOCUMENT_URL_KEYS = [
    _message_document_key(SpanAttributes.LLM_INPUT_MESSAGES, DocumentAttributes.DOCUMENT_URL),
    _message_document_key(SpanAttributes.LLM_OUTPUT_MESSAGES, DocumentAttributes.DOCUMENT_URL),
    f"{SpanAttributes.INPUT_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_URL}",
    f"{SpanAttributes.OUTPUT_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_URL}",
]


@pytest.mark.parametrize(
    ("documents_prefix", "other_prefix", "hiding_config"),
    [
        (SpanAttributes.INPUT_DOCUMENTS, SpanAttributes.OUTPUT_DOCUMENTS, {"hide_inputs": True}),
        (SpanAttributes.OUTPUT_DOCUMENTS, SpanAttributes.INPUT_DOCUMENTS, {"hide_outputs": True}),
    ],
)
def test_hiding_applies_to_span_level_documents(
    documents_prefix: str,
    other_prefix: str,
    hiding_config: Dict[str, Any],
) -> None:
    config = TraceConfig(**hiding_config)
    url = "https://example.com/report.pdf"
    for leaf, value in [
        (DocumentAttributes.DOCUMENT_URL, url),
        (DocumentAttributes.DOCUMENT_CONTENT, "quarterly numbers"),
        (DocumentAttributes.DOCUMENT_MIME_TYPE, "application/pdf"),
        (DocumentAttributes.DOCUMENT_NAME, "report.pdf"),
        (DocumentAttributes.DOCUMENT_ID, "doc-1"),
    ]:
        assert config.mask(f"{documents_prefix}.0.{leaf}", value) is None
    assert config.mask(documents_prefix, "[]") is None
    other_key = f"{other_prefix}.0.{DocumentAttributes.DOCUMENT_URL}"
    assert config.mask(other_key, url) == url
    assert config.mask(f"{documents_prefix}et.0.{DocumentAttributes.DOCUMENT_URL}", url) == url
    assert TraceConfig().mask(f"{documents_prefix}.0.{DocumentAttributes.DOCUMENT_URL}", url) == url


@pytest.mark.parametrize(
    ("messages_prefix", "hiding_config"),
    [
        (SpanAttributes.LLM_INPUT_MESSAGES, {"hide_inputs": True}),
        (SpanAttributes.LLM_INPUT_MESSAGES, {"hide_input_messages": True}),
        (SpanAttributes.LLM_OUTPUT_MESSAGES, {"hide_outputs": True}),
        (SpanAttributes.LLM_OUTPUT_MESSAGES, {"hide_output_messages": True}),
    ],
)
def test_hiding_messages_removes_message_content_documents(
    messages_prefix: str,
    hiding_config: Dict[str, Any],
) -> None:
    config = TraceConfig(**hiding_config)
    for leaf in (DocumentAttributes.DOCUMENT_URL, DocumentAttributes.DOCUMENT_CONTENT):
        assert config.mask(_message_document_key(messages_prefix, leaf), "x") is None


@pytest.mark.parametrize(
    ("messages_prefix", "other_prefix", "hiding_config"),
    [
        (
            SpanAttributes.LLM_INPUT_MESSAGES,
            SpanAttributes.LLM_OUTPUT_MESSAGES,
            {"hide_input_text": True},
        ),
        (
            SpanAttributes.LLM_OUTPUT_MESSAGES,
            SpanAttributes.LLM_INPUT_MESSAGES,
            {"hide_output_text": True},
        ),
    ],
)
def test_hide_text_redacts_message_document_content(
    messages_prefix: str,
    other_prefix: str,
    hiding_config: Dict[str, Any],
) -> None:
    config = TraceConfig(**hiding_config)
    content = "the contract says"
    content_key = _message_document_key(messages_prefix, DocumentAttributes.DOCUMENT_CONTENT)

    assert config.mask(content_key, content) == REDACTED_VALUE
    other_key = _message_document_key(other_prefix, DocumentAttributes.DOCUMENT_CONTENT)
    assert config.mask(other_key, content) == content
    name_key = _message_document_key(messages_prefix, DocumentAttributes.DOCUMENT_NAME)
    assert config.mask(name_key, "contract.txt") == "contract.txt"
    assert TraceConfig().mask(content_key, content) == content


class _RecordingUploader:
    def __init__(self, uri: str = "https://storage.example.com/blob") -> None:
        self.uri = uri
        self.uploads: List[Blob] = []

    def upload(self, blob: Blob) -> Optional[str]:
        self.uploads.append(blob)
        return self.uri

    def shutdown(self, timeout_sec: float = 10.0) -> None:
        pass


_OVERSIZED_PDF = "data:application/pdf;base64," + "A" * 200


def _oversized_pdf(lazy: bool) -> Union[str, Callable[[], str]]:
    return (lambda: _OVERSIZED_PDF) if lazy else _OVERSIZED_PDF


def _never_evaluated() -> str:
    raise AssertionError("a hidden attribute's lazy value was evaluated")


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("key", _ALL_DOCUMENT_URL_KEYS)
def test_oversized_document_url_is_externalized(key: str, lazy: bool) -> None:
    uploader = _RecordingUploader()
    config = TraceConfig(base64_image_max_length=100, blob_uploader=uploader)
    value = _oversized_pdf(lazy)

    assert config.mask(key, value) == "https://storage.example.com/blob"
    assert len(uploader.uploads) == 1
    blob = uploader.uploads[0]
    assert blob.mime_type == "application/pdf"
    assert blob.modality == "document"
    assert blob.attribute_key == key


@pytest.mark.parametrize("key", _ALL_DOCUMENT_URL_KEYS)
def test_oversized_document_url_with_media_type_parameter_is_externalized(key: str) -> None:
    uploader = _RecordingUploader()
    config = TraceConfig(base64_image_max_length=100, blob_uploader=uploader)
    value = "data:application/pdf;name=report.pdf;base64," + "A" * 200

    assert config.mask(key, value) == "https://storage.example.com/blob"
    assert len(uploader.uploads) == 1
    assert uploader.uploads[0].mime_type == "application/pdf"


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("key", _ALL_DOCUMENT_URL_KEYS)
def test_oversized_document_url_falls_back_to_redaction(key: str, lazy: bool) -> None:
    value = _oversized_pdf(lazy)
    assert TraceConfig(base64_image_max_length=100).mask(key, value) == REDACTED_VALUE

    uploader = _RecordingUploader()
    config = TraceConfig(base64_image_max_length=100, blob_uploader=uploader)
    assert config.mask(key, value, externalize=False) == REDACTED_VALUE
    assert uploader.uploads == []

    invalid = TraceConfig(
        base64_image_max_length=100, blob_uploader=_RecordingUploader(uri="not a uri")
    )
    assert invalid.mask(key, value) == REDACTED_VALUE


@pytest.mark.parametrize("key", _ALL_DOCUMENT_URL_KEYS)
def test_small_or_plain_document_urls_are_not_uploaded(key: str) -> None:
    uploader = _RecordingUploader()
    config = TraceConfig(base64_image_max_length=100, blob_uploader=uploader)
    under_limit = "data:application/pdf;base64," + "A" * 20

    assert config.mask(key, under_limit) == under_limit
    for plain in (
        "https://example.com/" + "a" * 200 + ".pdf",
        "gs://bucket/" + "a" * 200 + ".pdf",
        "s3://bucket/" + "a" * 200 + ".pdf",
        "data:text/plain," + "x" * 200 + ";base64,hello",
    ):
        assert config.mask(key, plain) == plain
    assert uploader.uploads == []


@pytest.mark.parametrize(
    ("key", "hiding_config"),
    [
        (
            f"{SpanAttributes.INPUT_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_URL}",
            {"hide_inputs": True},
        ),
        (
            _message_document_key(
                SpanAttributes.LLM_INPUT_MESSAGES, DocumentAttributes.DOCUMENT_URL
            ),
            {"hide_inputs": True},
        ),
        (
            _message_document_key(
                SpanAttributes.LLM_INPUT_MESSAGES, DocumentAttributes.DOCUMENT_URL
            ),
            {"hide_input_messages": True},
        ),
        (
            f"{SpanAttributes.OUTPUT_DOCUMENTS}.0.{DocumentAttributes.DOCUMENT_URL}",
            {"hide_outputs": True},
        ),
        (
            _message_document_key(
                SpanAttributes.LLM_OUTPUT_MESSAGES, DocumentAttributes.DOCUMENT_URL
            ),
            {"hide_outputs": True},
        ),
        (
            _message_document_key(
                SpanAttributes.LLM_OUTPUT_MESSAGES, DocumentAttributes.DOCUMENT_URL
            ),
            {"hide_output_messages": True},
        ),
    ],
)
def test_hidden_document_is_not_uploaded(key: str, hiding_config: Dict[str, Any]) -> None:
    uploader = _RecordingUploader()
    config = TraceConfig(base64_image_max_length=100, blob_uploader=uploader, **hiding_config)

    assert config.mask(key, _OVERSIZED_PDF) is None
    assert config.mask(key, _never_evaluated) is None
    assert uploader.uploads == []


@pytest.mark.parametrize(
    "key",
    [
        f"{SpanAttributes.INPUT_DOCUMENTS}.0.custom_document.url",
        f"{SpanAttributes.OUTPUT_DOCUMENTS}.0.custom_document.url",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.contents.1."
        f"{MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT}.foo.{DocumentAttributes.DOCUMENT_URL}",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.contents.1."
        f"custom_{MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT}.{DocumentAttributes.DOCUMENT_URL}",
        f"custom.{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.contents.1."
        f"{MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT}.{DocumentAttributes.DOCUMENT_URL}",
    ],
)
def test_lookalike_document_url_keys_are_untouched(key: str) -> None:
    uploader = _RecordingUploader()
    config = TraceConfig(base64_image_max_length=100, blob_uploader=uploader)

    assert config.mask(key, _OVERSIZED_PDF) == _OVERSIZED_PDF
    assert uploader.uploads == []


@pytest.mark.parametrize(
    "key",
    [
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.contents.1."
        f"{MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT}.foo.{DocumentAttributes.DOCUMENT_CONTENT}",
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.contents.1."
        f"custom_{MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT}.{DocumentAttributes.DOCUMENT_CONTENT}",
    ],
)
def test_lookalike_document_content_keys_are_not_redacted(key: str) -> None:
    assert TraceConfig(hide_input_text=True).mask(key, "the contract says") == "the contract says"


def test_document_rules_leave_images_unchanged() -> None:
    uploader = _RecordingUploader()
    config = TraceConfig(base64_image_max_length=100, blob_uploader=uploader, hide_input_text=True)
    image_key = (
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.contents.0."
        f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}"
    )
    oversized_image = "data:image/png;base64," + "A" * 200
    non_image_data_uri = "data:application/pdf;base64," + "A" * 200

    assert config.mask(image_key, oversized_image) == "https://storage.example.com/blob"
    assert len(uploader.uploads) == 1
    assert config.mask(image_key, non_image_data_uri) == non_image_data_uri


class _CallableStr(str):
    """A ``str`` that is also callable, like LangChain's ``message.text`` (``TextAccessor``),
    whose call is deprecated."""

    def __call__(self) -> str:
        raise AssertionError("a callable str must not be evaluated as a lazy value")


@pytest.mark.parametrize(
    "key",
    [
        SpanAttributes.OUTPUT_VALUE,
        f"{SpanAttributes.LLM_INPUT_MESSAGES}.0.message.contents.0."
        f"{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}",
        _message_document_key(SpanAttributes.LLM_INPUT_MESSAGES, DocumentAttributes.DOCUMENT_URL),
    ],
)
def test_mask_does_not_call_callable_str(key: str) -> None:
    value = _CallableStr("hello")
    assert TraceConfig().mask(key, value) == "hello"


def test_mask_still_evaluates_lazy_values() -> None:
    assert TraceConfig().mask(SpanAttributes.OUTPUT_VALUE, lambda: "hello") == "hello"
