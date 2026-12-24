import base64
import logging
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence, Tuple

from opentelemetry import trace as trace_api
from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.ollama._with_span import _WithSpan
from openinference.semconv.trace import (
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _as_arguments_json(arguments: Any) -> str:
    # Ollama returns tool-call arguments as a mapping, unlike the OpenAI-style
    # JSON string. Serialize mappings so the attribute is always a JSON string.
    if isinstance(arguments, str):
        return arguments
    return safe_json_dumps(arguments)


def _sniff_image_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _image_to_url(image: Any) -> Optional[str]:
    raw = getattr(image, "value", image)
    if isinstance(raw, (bytes, bytearray)):
        data = bytes(raw)
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:{_sniff_image_mime(data)};base64,{b64}"
    if isinstance(raw, str):
        if raw.startswith(("data:", "http://", "https://")):
            return raw
        stripped = raw.strip()
        if len(stripped) >= 4 and "/" not in stripped and "\\" not in stripped:
            try:
                decoded = base64.b64decode(stripped, validate=True)
            except Exception:
                return None
            if decoded:
                return f"data:{_sniff_image_mime(decoded)};base64,{stripped}"
    return None


def _get_attributes_from_message_text(
    content: Any,
    thinking: Any,
    images: Any = None,
) -> Iterator[Tuple[str, AttributeValue]]:
    image_urls: list[str] = []
    if isinstance(images, Sequence) and not isinstance(images, (str, bytes)):
        for image in images:
            if url := _image_to_url(image):
                image_urls.append(url)

    # With `think=True` Ollama returns the reasoning in `message.thinking`. Emit it as
    # ordered content items; otherwise keep the plain `message.content` when no images exist.
    if not thinking and not image_urls:
        if content:
            yield MessageAttributes.MESSAGE_CONTENT, content
        return

    idx = 0
    if thinking:
        prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.{idx}."
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", "reasoning"
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TEXT}", thinking
        idx += 1
    if content:
        prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.{idx}."
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", "text"
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TEXT}", content
        idx += 1
    for url in image_urls:
        prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.{idx}."
        yield f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", "image"
        yield (
            f"{prefix}{MessageContentAttributes.MESSAGE_CONTENT_IMAGE}.{ImageAttributes.IMAGE_URL}",
            url,
        )
        idx += 1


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
