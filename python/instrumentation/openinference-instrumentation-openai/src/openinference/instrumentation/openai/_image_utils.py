import base64
import mimetypes
import os
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Tuple

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import REDACTED_VALUE
from openinference.instrumentation.config import is_base64_url
from openinference.semconv.trace import ImageAttributes, SpanAttributes


def get_attributes_from_image_files(
    files: Any,
    max_data_url_length: Optional[int] = None,
) -> Iterator[Tuple[str, AttributeValue]]:
    """
    Extract span-level image attributes from OpenAI multipart request files.

    An upload whose data URL would be longer than `max_data_url_length` is recorded as redacted
    without being read, since the URL would be redacted anyway: reading it would buffer the whole
    file, which the SDK itself streams.
    """
    index = 0
    for _, file in _iter_image_files(files):
        if data_url := _file_to_data_url(file, max_data_url_length):
            yield (
                f"{SpanAttributes.INPUT_IMAGES}.{index}.{ImageAttributes.IMAGE_URL}",
                data_url,
            )
            index += 1


def image_b64_to_data_url(b64_json: str, image_format: Any = None) -> str:
    """Convert an Images API ``b64_json`` value into an image data URL."""
    if b64_json.startswith("data:image/"):
        return b64_json
    media_type = _media_type_from_format(image_format) or "image/png"
    return f"data:{media_type};base64,{b64_json}"


def _iter_image_files(files: Any) -> Iterator[Tuple[str, Any]]:
    if isinstance(files, Mapping):
        entries: Iterable[Any] = files.items()
    elif isinstance(files, (list, tuple)):
        entries = files
    else:
        return
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            continue
        field_name, file = entry
        if field_name in ("image", "image[]", "mask"):
            yield field_name, file


def _file_to_data_url(file: Any, max_data_url_length: Optional[int] = None) -> Optional[str]:
    filename: Optional[str] = None
    media_type: Optional[str] = None
    content = file
    if isinstance(file, os.PathLike):
        filename = os.fspath(file)
    elif isinstance(file, tuple):
        if len(file) < 2:
            return None
        if isinstance(file[0], (str, os.PathLike)):
            filename = os.fspath(file[0])
        content = file[1]
        if len(file) >= 3 and isinstance(file[2], str) and file[2].startswith("image/"):
            media_type = file[2]
    if max_data_url_length is not None and (size := _file_size(content)) is not None:
        # The base64 payload alone, without the `data:<media type>;base64,` prefix.
        if 4 * ((size + 2) // 3) > max_data_url_length:
            return REDACTED_VALUE
    data = _read_file_bytes(content)
    if data is None:
        return None
    media_type = media_type or _sniff_image_media_type(data) or _media_type_from_filename(filename)
    return f"data:{media_type or 'image/png'};base64,{base64.b64encode(data).decode('ascii')}"


def _file_size(content: Any) -> Optional[int]:
    """The size of an upload in bytes, found without reading it, or None if it can't be."""
    if isinstance(content, bytes):
        return len(content)
    if isinstance(content, os.PathLike):
        try:
            return os.path.getsize(content)
        except OSError:
            return None
    try:
        if not callable(getattr(content, "seek", None)) or not callable(
            getattr(content, "tell", None)
        ):
            return None
        if hasattr(content, "seekable") and not content.seekable():
            return None
        position = content.tell()
        try:
            size = content.seek(0, os.SEEK_END)
        finally:
            content.seek(position)
    except Exception:
        return None
    return size if isinstance(size, int) else None


def _read_file_bytes(content: Any) -> Optional[bytes]:
    if isinstance(content, bytes):
        return content
    if isinstance(content, os.PathLike):
        try:
            with open(content, "rb") as file:
                return file.read()
        except OSError:
            return None
    if not hasattr(content, "read") or not callable(content.read):
        return None
    try:
        if hasattr(content, "seekable") and not content.seekable():
            return None
        position = content.tell()
        try:
            content.seek(0)
            data = content.read()
        finally:
            # Reading is observational: leave the stream exactly where the SDK
            # found it, even when read() itself raises after advancing it.
            content.seek(position)
    except Exception:
        return None
    return data if isinstance(data, bytes) else None


def _media_type_from_filename(filename: Optional[str]) -> Optional[str]:
    if not filename:
        return None
    media_type, _ = mimetypes.guess_type(filename)
    return media_type if media_type and media_type.startswith("image/") else None


def _media_type_from_format(image_format: Any) -> Optional[str]:
    if not isinstance(image_format, str):
        return None
    normalized = image_format.lower()
    if normalized == "jpg":
        normalized = "jpeg"
    if normalized in ("png", "jpeg", "webp", "gif"):
        return f"image/{normalized}"
    return None


def _sniff_image_media_type(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def redact_images_from_request_parameters(
    request_parameters: Dict[str, Any],
    hide_input_images: bool,
    base64_image_max_length: int,
) -> Dict[str, Any]:
    """
    Create a copy of request parameters with image data redacted based on configuration.

    Images are found wherever the request carries an `image_url`, not only in message content:
    e.g. in tool outputs (`computer_call_output`, `function_call_output`), prompt variables and
    image masks. Only the containers of a redacted image are copied; the request parameters
    themselves are left as they are.

    Args:
        request_parameters: The original request parameters
        hide_input_images: Whether to hide image data
        base64_image_max_length: Maximum length for base64 images before redaction

    Returns:
        Modified copy of request parameters with images redacted if configured
    """
    if not hide_input_images and base64_image_max_length <= 0:
        return request_parameters
    redacted: Dict[str, Any] = _redact_images(
        request_parameters, base64_image_max_length, hide_input_images
    )
    return redacted


def _redact_images(obj: Any, base64_image_max_length: int, hide_input_images: bool) -> Any:
    """
    Returns a JSON-like request with every image URL redacted: the string `image_url` of a
    Responses API image (`input_image`, `computer_screenshot`, an image mask) and the `url` of a
    Chat Completions `image_url` object. A dict or list with nothing to redact is returned as is.
    """
    if isinstance(obj, list):
        items = [_redact_images(item, base64_image_max_length, hide_input_images) for item in obj]
        return items if any(new is not old for new, old in zip(items, obj)) else obj
    if not isinstance(obj, dict):
        return obj
    result: Optional[Dict[str, Any]] = None
    for key, value in obj.items():
        if (
            key == "image_url"
            and isinstance(value, str)
            and _should_redact(value, base64_image_max_length, hide_input_images)
        ):
            new_value: Any = REDACTED_VALUE
        elif (
            key == "image_url"
            and isinstance(value, dict)
            and isinstance(url := value.get("url"), str)
            and _should_redact(url, base64_image_max_length, hide_input_images)
        ):
            new_value = {**value, "url": REDACTED_VALUE}
        else:
            new_value = _redact_images(value, base64_image_max_length, hide_input_images)
        if new_value is not value:
            if result is None:
                result = dict(obj)
            result[key] = new_value
    return obj if result is None else result


def _should_redact(url: str, base64_image_max_length: int, hide_input_images: bool) -> bool:
    # When hide_input_images=True, redact ALL images regardless of type or length; otherwise only
    # the base64 images that exceed the length limit.
    return hide_input_images or (is_base64_url(url) and len(url) > base64_image_max_length)
