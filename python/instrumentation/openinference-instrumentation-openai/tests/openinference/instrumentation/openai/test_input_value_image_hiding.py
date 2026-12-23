import json
import os
from typing import Callable, Iterator

import openai
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import TracerProvider

from openinference.instrumentation import REDACTED_VALUE, TraceConfig, using_trace_config
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes


@pytest.fixture
def custom_instrumentation(
    tracer_provider: TracerProvider, in_memory_span_exporter: InMemorySpanExporter
) -> Iterator[Callable[[TraceConfig], None]]:
    """Fixture for tests that need custom TraceConfig."""
    # Uninstrument the default instrumentation
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]

    def _instrument_with_config(config: TraceConfig) -> None:
        OpenAIInstrumentor().instrument(config=config, tracer_provider=tracer_provider)  # type: ignore[no-untyped-call]

    yield _instrument_with_config

    # Always cleanup, even if test fails
    OpenAIInstrumentor().uninstrument()  # type: ignore[no-untyped-call]
    in_memory_span_exporter.clear()


class TestInputValueImageHiding:
    """Test that input.value respects hide_input_images configuration."""

    @pytest.mark.vcr
    def test_input_value_hides_base64_images(
        self,
        custom_instrumentation: Callable[[TraceConfig], None],
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        """Test that input.value redacts base64 images when hide_input_images=True."""

        config = TraceConfig(
            hide_inputs=False,  # Keep inputs visible
            hide_input_images=True,  # But hide images
            base64_image_max_length=0,  # Redact all base64 images
        )
        custom_instrumentation(config)

        # Small 1x1 pixel base64 image for testing
        base64_image = (
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
            "AAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )

        client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "sk-fake-test-key-for-unit-tests")
        )
        resp = client.chat.completions.create(
            extra_headers={"Accept-Encoding": "gzip"},
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {"type": "image_url", "image_url": {"url": base64_image}},
                    ],
                }
            ],
        )

        # Verify we got a response
        assert resp.choices[0].message.content is not None

        # Check the span attributes
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) >= 1
        span = spans[-1]  # Get the OpenAI span

        attributes = dict(span.attributes or {})
        input_value = attributes.get(SpanAttributes.INPUT_VALUE)

        assert input_value is not None
        assert isinstance(input_value, str)

        # Parse the input value JSON
        input_data = json.loads(input_value)

        # The image URL should be redacted in input.value
        message_content = input_data["messages"][0]["content"]
        image_content = next((c for c in message_content if c.get("type") == "image_url"), None)
        assert image_content is not None
        assert image_content["image_url"]["url"] == REDACTED_VALUE

    @pytest.mark.vcr
    def test_input_value_preserves_images_when_disabled(
        self,
        custom_instrumentation: Callable[[TraceConfig], None],
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        """Test that input.value preserves images when hide_input_images=False."""

        config = TraceConfig(
            hide_inputs=False,
            hide_input_images=False,  # Don't hide images
        )
        custom_instrumentation(config)

        # Small 1x1 pixel base64 image for testing
        base64_image = (
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
            "AAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )

        client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "sk-fake-test-key-for-unit-tests")
        )
        resp = client.chat.completions.create(
            extra_headers={"Accept-Encoding": "gzip"},
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {"type": "image_url", "image_url": {"url": base64_image}},
                    ],
                }
            ],
        )

        # Verify we got a response
        assert resp.choices[0].message.content is not None

        # Check the span attributes
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) >= 1
        span = spans[-1]  # Get the OpenAI span

        attributes = dict(span.attributes or {})
        input_value = attributes.get(SpanAttributes.INPUT_VALUE)

        assert input_value is not None
        assert isinstance(input_value, str)

        # Parse the input value JSON
        input_data = json.loads(input_value)

        # The image URL should be preserved in input.value
        message_content = input_data["messages"][0]["content"]
        image_content = next((c for c in message_content if c.get("type") == "image_url"), None)
        assert image_content is not None
        assert image_content["image_url"]["url"] == base64_image

    @pytest.mark.vcr
    def test_input_value_hides_regular_url_images(
        self,
        custom_instrumentation: Callable[[TraceConfig], None],
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        """Test that input.value redacts regular URL images when hide_input_images=True."""

        config = TraceConfig(
            hide_inputs=False,
            hide_input_images=True,  # Hide images
        )
        custom_instrumentation(config)

        client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "sk-fake-test-key-for-unit-tests")
        )

        # The test URL will cause a 400 error, but we still want to check span data
        try:
            client.chat.completions.create(
                extra_headers={"Accept-Encoding": "gzip"},
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What's in this image?"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/test-image.jpg"},
                            },
                        ],
                    }
                ],
            )
        except openai.BadRequestError:
            # Expected error for invalid image URL
            pass

        # Check the span attributes
        spans = in_memory_span_exporter.get_finished_spans()
        assert len(spans) >= 1
        span = spans[-1]  # Get the OpenAI span

        attributes = dict(span.attributes or {})
        input_value = attributes.get(SpanAttributes.INPUT_VALUE)

        assert input_value is not None
        assert isinstance(input_value, str)

        # Parse the input value JSON
        input_data = json.loads(input_value)

        # The image URL should be redacted in input.value
        message_content = input_data["messages"][0]["content"]
        image_content = next((c for c in message_content if c.get("type") == "image_url"), None)
        assert image_content is not None
        assert image_content["image_url"]["url"] == REDACTED_VALUE


@pytest.mark.vcr
@pytest.mark.default_cassette("TestInputValueImageHiding.test_input_value_hides_base64_images.yaml")
def test_using_trace_config_hides_base64_images_in_input_value(
    custom_instrumentation: Callable[[TraceConfig], None],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    """A scoped override reaches the request redaction, not just the per-key masking."""
    custom_instrumentation(TraceConfig())
    base64_image = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
        "AAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-fake-test-key-for-unit-tests"))
    with using_trace_config(hide_input_images=True):
        client.chat.completions.create(
            extra_headers={"Accept-Encoding": "gzip"},
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {"type": "image_url", "image_url": {"url": base64_image}},
                    ],
                }
            ],
        )
    attributes = dict(in_memory_span_exporter.get_finished_spans()[-1].attributes or {})
    assert "iVBORw0KGgo" not in json.dumps(attributes)
    input_data = json.loads(str(attributes[SpanAttributes.INPUT_VALUE]))
    content = input_data["messages"][0]["content"]
    assert content[0]["text"] == "What's in this image?"
    assert content[1]["image_url"]["url"] == REDACTED_VALUE
