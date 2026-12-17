import logging
from base64 import b64encode
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple

from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.ollama._with_span import _WithSpan
from openinference.semconv.trace import MessageAttributes, MessageContentAttributes

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _as_arguments_json(arguments: Any) -> str:
    # Ollama returns tool-call arguments as a mapping, unlike the OpenAI-style
    # JSON string. Serialize mappings so the attribute is always a JSON string.
    if isinstance(arguments, str):
        return arguments
    return safe_json_dumps(arguments)


def _image_as_given(image: Any) -> str:
    # Never serialize an ``ollama.Image``: its serializer reads a string value
    # naming an existing path and returns that file's contents. Record the
    # value as given (a path or base64 string) instead.
    value = getattr(image, "value", image)
    if isinstance(value, bytes):
        return b64encode(value).decode()
    return str(value)


def _get_attributes_from_message_text(
    content: Any, thinking: Any
) -> Iterator[Tuple[str, AttributeValue]]:
    # With `think=True` Ollama returns the reasoning in `message.thinking`. Emit it as
    # ordered reasoning and text content items; otherwise keep the plain `message.content`.
    if not thinking:
        if content:
            yield MessageAttributes.MESSAGE_CONTENT, content
        return
    prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.0."
    yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", "reasoning"
    yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TEXT}", thinking
    if content:
        prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.1."
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", "text"
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TEXT}", content


def _finish_tracing(
    with_span: _WithSpan,
    attributes: Iterable[Tuple[str, AttributeValue]],
    extra_attributes: Iterable[Tuple[str, AttributeValue]],
    status: Optional[trace_api.Status] = None,
) -> None:
    attributes_dict: Optional[Dict[str, AttributeValue]] = None
    extra_attributes_dict: Optional[Dict[str, AttributeValue]] = None
    try:
        attributes_dict = dict(attributes)
    except Exception:
        logger.exception("Failed to get attributes")
    try:
        extra_attributes_dict = dict(extra_attributes)
    except Exception:
        logger.exception("Failed to get extra attributes")
    try:
        with_span.finish_tracing(
            status=status,
            attributes=attributes_dict,
            extra_attributes=extra_attributes_dict,
        )
    except Exception:
        logger.exception("Failed to finish tracing")
