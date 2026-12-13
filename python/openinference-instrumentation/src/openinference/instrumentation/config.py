import copy
import inspect
import os
import re
from dataclasses import dataclass, field, fields
from types import TracebackType
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Mapping,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
    get_args,
)

from opentelemetry.context import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    Context,
    attach,
    create_key,
    detach,
    get_current,
    get_value,
    set_value,
)
from opentelemetry.util.types import AttributeValue
from typing_extensions import TypeGuard

from openinference.semconv.trace import (
    DocumentAttributes,
    EmbeddingAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    RerankerAttributes,
    SpanAttributes,
)

from ._blob_upload import (
    BlobUploader,
    decode_base64_data_uri_to_blob,
    is_valid_reference_uri,
    load_blob_uploader,
)
from .context_attributes import _UsingAttributesContextManager
from .logging import logger


class suppress_tracing:
    """
    Context manager to pause OpenTelemetry instrumentation.

    Examples:
        with suppress_tracing():
            # No tracing will occur within this block
            ...

        async with suppress_tracing():
            # No tracing will occur within this block
            ...
    """

    def __enter__(self) -> "suppress_tracing":
        self._token = attach(set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
        return self

    async def __aenter__(self) -> "suppress_tracing":
        self._token = attach(set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        detach(self._token)

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        detach(self._token)


OPENINFERENCE_HIDE_LLM_INVOCATION_PARAMETERS = "OPENINFERENCE_HIDE_LLM_INVOCATION_PARAMETERS"
OPENINFERENCE_HIDE_LLM_TOOLS = "OPENINFERENCE_HIDE_LLM_TOOLS"
# Hides the tool definitions advertised to the LLM
OPENINFERENCE_HIDE_INPUTS = "OPENINFERENCE_HIDE_INPUTS"
# Hides input value, input images, input documents & messages
OPENINFERENCE_HIDE_OUTPUTS = "OPENINFERENCE_HIDE_OUTPUTS"
# Hides output value, output images, output documents & messages
OPENINFERENCE_HIDE_INPUT_MESSAGES = "OPENINFERENCE_HIDE_INPUT_MESSAGES"
# Hides all input messages
OPENINFERENCE_HIDE_OUTPUT_MESSAGES = "OPENINFERENCE_HIDE_OUTPUT_MESSAGES"
# Hides all output messages
OPENINFERENCE_HIDE_INPUT_IMAGES = "OPENINFERENCE_HIDE_INPUT_IMAGES"
# Hides images from input messages and the span-level input.images
OPENINFERENCE_HIDE_INPUT_TEXT = "OPENINFERENCE_HIDE_INPUT_TEXT"
# Hides text from input messages, including message document content
OPENINFERENCE_HIDE_OUTPUT_TEXT = "OPENINFERENCE_HIDE_OUTPUT_TEXT"
# Hides text from output messages, including message document content
OPENINFERENCE_HIDE_REASONING = "OPENINFERENCE_HIDE_REASONING"
# Drops reasoning content parts from input and output messages
OPENINFERENCE_HIDE_EMBEDDING_VECTORS = "OPENINFERENCE_HIDE_EMBEDDING_VECTORS"
# Deprecated: use OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS instead
OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS = "OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS"
# Hides embedding vectors
OPENINFERENCE_HIDE_EMBEDDINGS_TEXT = "OPENINFERENCE_HIDE_EMBEDDINGS_TEXT"
# Hides embedding text
OPENINFERENCE_BASE64_IMAGE_MAX_LENGTH = "OPENINFERENCE_BASE64_IMAGE_MAX_LENGTH"
# Limits characters of a base64 data URI in an image or document url
OPENINFERENCE_BLOB_UPLOADER = "OPENINFERENCE_BLOB_UPLOADER"
# Names a BlobUploader registered under the
# "openinference_blob_uploader" entry-point group; base64 images and documents exceeding
# base64_image_max_length are handed to it and the attribute records the
# returned URI
OPENINFERENCE_HIDE_PROMPTS = "OPENINFERENCE_HIDE_PROMPTS"
# Hides LLM prompts (completions API)
OPENINFERENCE_HIDE_CHOICES = "OPENINFERENCE_HIDE_CHOICES"
# Hides LLM choices (completions API outputs)
OPENINFERENCE_HIDE_RETRIEVAL_DOCUMENTS = "OPENINFERENCE_HIDE_RETRIEVAL_DOCUMENTS"
# Hides the content (and metadata) of documents returned on RETRIEVER spans
OPENINFERENCE_ENABLE_GENAI_SEMCONV = "OPENINFERENCE_ENABLE_GENAI_SEMCONV"
# Emits OTel GenAI semantic conventions alongside OpenInference attributes
OPENINFERENCE_GENAI_SEMCONV_ONLY = "OPENINFERENCE_GENAI_SEMCONV_ONLY"
# Emits OTel GenAI semantic conventions in place of OpenInference attributes
REDACTED_VALUE = "__REDACTED__"
# When a value is hidden, it will be replaced by this redacted value

DEFAULT_HIDE_LLM_INVOCATION_PARAMETERS = False
DEFAULT_HIDE_LLM_TOOLS = False
DEFAULT_HIDE_PROMPTS = False
DEFAULT_HIDE_CHOICES = False
DEFAULT_HIDE_RETRIEVAL_DOCUMENTS = False
DEFAULT_ENABLE_GENAI_SEMCONV = False
DEFAULT_GENAI_SEMCONV_ONLY = False
DEFAULT_HIDE_INPUTS = False
DEFAULT_HIDE_OUTPUTS = False

DEFAULT_HIDE_INPUT_MESSAGES = False
DEFAULT_HIDE_OUTPUT_MESSAGES = False

DEFAULT_HIDE_INPUT_IMAGES = False
DEFAULT_HIDE_INPUT_TEXT = False
DEFAULT_HIDE_OUTPUT_TEXT = False
DEFAULT_HIDE_REASONING = False

DEFAULT_HIDE_EMBEDDING_VECTORS = False  # Deprecated
DEFAULT_HIDE_EMBEDDINGS_VECTORS = False
DEFAULT_HIDE_EMBEDDINGS_TEXT = False
DEFAULT_BASE64_IMAGE_MAX_LENGTH = 32_000


@dataclass(frozen=True)
class TraceConfig:
    """
    TraceConfig helps you modify the observability level of your tracing.
    For instance, you may want to keep sensitive information from being logged
    for security reasons, or you may want to limit the size of the base64
    encoded images to reduce payloads.

    For those attributes not passed, this object tries to read from designated
    environment variables and, if not found, has default values that maximize
    observability.
    """

    hide_llm_invocation_parameters: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_LLM_INVOCATION_PARAMETERS,
            "default_value": DEFAULT_HIDE_LLM_INVOCATION_PARAMETERS,
        },
    )
    hide_llm_tools: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_LLM_TOOLS,
            "default_value": DEFAULT_HIDE_LLM_TOOLS,
        },
    )
    """Hides the tool definitions advertised to the LLM"""
    hide_inputs: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_INPUTS,
            "default_value": DEFAULT_HIDE_INPUTS,
        },
    )
    """Hides input value, input images, input documents & messages"""
    hide_outputs: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_OUTPUTS,
            "default_value": DEFAULT_HIDE_OUTPUTS,
        },
    )
    """Hides output value, output images, output documents & messages"""
    hide_input_messages: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_INPUT_MESSAGES,
            "default_value": DEFAULT_HIDE_INPUT_MESSAGES,
        },
    )
    """Hides all input messages"""
    hide_output_messages: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_OUTPUT_MESSAGES,
            "default_value": DEFAULT_HIDE_OUTPUT_MESSAGES,
        },
    )
    """Hides all output messages"""
    hide_input_images: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_INPUT_IMAGES,
            "default_value": DEFAULT_HIDE_INPUT_IMAGES,
        },
    )
    """Hides images from input messages and the span-level input.images"""
    hide_input_text: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_INPUT_TEXT,
            "default_value": DEFAULT_HIDE_INPUT_TEXT,
        },
    )
    """Hides text from input messages, including message document content"""
    hide_output_text: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_OUTPUT_TEXT,
            "default_value": DEFAULT_HIDE_OUTPUT_TEXT,
        },
    )
    """Hides text from output messages, including message document content"""
    hide_reasoning: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_REASONING,
            "default_value": DEFAULT_HIDE_REASONING,
        },
    )
    """Drops ``reasoning`` content parts (chain of thought) from input and output
    messages while keeping the other parts, such as the answer text. The parts
    that remain are re-indexed without gaps. A part's type and text are
    separate attributes, so this is applied per span by ``OITracer`` rather
    than by ``mask``. Only these structured message parts are filtered: reasoning
    that an instrumentor also records elsewhere, such as a raw provider response
    in ``output.value``, is kept. Combine with ``hide_outputs`` (and
    ``hide_inputs`` for replayed turns) if reasoning must not be exported at
    all. Span-processor instrumentors that call ``mask`` themselves, such as
    strands-agents and agent-framework, don't apply it."""
    hide_embedding_vectors: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_EMBEDDING_VECTORS,
            "default_value": DEFAULT_HIDE_EMBEDDING_VECTORS,
        },
    )
    """Deprecated: use hide_embeddings_vectors instead"""
    hide_embeddings_vectors: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS,
            "default_value": DEFAULT_HIDE_EMBEDDINGS_VECTORS,
        },
    )
    """Hides embedding vectors"""
    hide_embeddings_text: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_EMBEDDINGS_TEXT,
            "default_value": DEFAULT_HIDE_EMBEDDINGS_TEXT,
        },
    )
    """Hides embedding text"""
    hide_prompts: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_PROMPTS,
            "default_value": DEFAULT_HIDE_PROMPTS,
        },
    )
    """Hides LLM prompts (completions API)"""
    hide_choices: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_CHOICES,
            "default_value": DEFAULT_HIDE_CHOICES,
        },
    )
    """Hides LLM choices (completions API outputs)"""
    hide_retrieval_documents: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_HIDE_RETRIEVAL_DOCUMENTS,
            "default_value": DEFAULT_HIDE_RETRIEVAL_DOCUMENTS,
        },
    )
    """Redacts the content and metadata of documents on RETRIEVER spans
    (``retrieval.documents.*.document.content`` /
    ``retrieval.documents.*.document.metadata``). ``hide_outputs`` implies
    this, mirroring how it already redacts ``reranker.output_documents.*``."""
    enable_genai_semconv: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_ENABLE_GENAI_SEMCONV,
            "default_value": DEFAULT_ENABLE_GENAI_SEMCONV,
        },
    )
    """Emits OTel GenAI semantic conventions alongside OpenInference attributes"""
    genai_semconv_only: Optional[bool] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_GENAI_SEMCONV_ONLY,
            "default_value": DEFAULT_GENAI_SEMCONV_ONLY,
        },
    )
    """Emits OTel GenAI semantic conventions in place of OpenInference attributes.
    Turns ``enable_genai_semconv`` on, even over an explicit
    ``enable_genai_semconv=False``. At span end, after the ``gen_ai.*``
    attributes are derived, the attributes in OpenInference namespaces
    (``llm.*``, ``input.*``, ``output.*``, ``session.id``, ``metadata``, ...) are
    removed. Attributes without a GenAI mapping are lost."""
    base64_image_max_length: Optional[int] = field(
        default=None,
        metadata={
            "env_var": OPENINFERENCE_BASE64_IMAGE_MAX_LENGTH,
            "default_value": DEFAULT_BASE64_IMAGE_MAX_LENGTH,
        },
    )
    """Limits characters of a base64 data URI in an image or document url"""
    blob_uploader: Optional[BlobUploader] = field(
        default=None,
        metadata={"env_var": None, "default_value": None},
    )
    """Uploads base64 images and documents exceeding base64_image_max_length
    to external storage and records the destination URI in the span attribute
    instead of redacting. OpenInference ships no implementation — pass any
    object satisfying the BlobUploader protocol, or set the
    OPENINFERENCE_BLOB_UPLOADER environment variable to the name of an
    uploader registered under the "openinference_blob_uploader" entry-point
    group."""

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.metadata.get("env_var") is None:
                continue
            expected_type = get_args(f.type)[0]
            # Optional is Union[T,NoneType]. get_args()returns (T, NoneType).
            # We collect the first type
            self._parse_value(
                f.name,
                expected_type,
                f.metadata["env_var"],
                f.metadata["default_value"],
            )
        if self.genai_semconv_only:
            object.__setattr__(self, "enable_genai_semconv", True)
        if self.blob_uploader is None:
            self._init_blob_uploader_from_env()
        else:
            self._validate_blob_uploader()

    def _init_blob_uploader_from_env(self) -> None:
        name = os.getenv(OPENINFERENCE_BLOB_UPLOADER)
        if not name:
            return
        if (uploader := load_blob_uploader(name)) is not None:
            object.__setattr__(self, "blob_uploader", uploader)

    def _validate_blob_uploader(self) -> None:
        uploader = self.blob_uploader
        if isinstance(uploader, str):
            raise TypeError(
                f"blob_uploader must be a BlobUploader instance, not the string {uploader!r}. "
                "To select a registered uploader by name, set the "
                f"{OPENINFERENCE_BLOB_UPLOADER} environment variable, or pass "
                f"load_blob_uploader({uploader!r})."
            )
        if inspect.isclass(uploader):
            raise TypeError(
                f"blob_uploader must be a BlobUploader instance, not the class "
                f"{uploader.__name__}; pass an instance, e.g. "
                f"blob_uploader={uploader.__name__}(...)."
            )
        if not isinstance(uploader, BlobUploader):
            raise TypeError(
                "blob_uploader must satisfy the BlobUploader protocol — "
                "upload(blob) -> Optional[str] and shutdown(timeout_sec) — got "
                f"{type(uploader).__name__}."
            )

    def mask(
        self,
        key: str,
        value: Union[AttributeValue, Callable[[], AttributeValue]],
        *,
        externalize: bool = True,
    ) -> Optional[AttributeValue]:
        if self.hide_llm_invocation_parameters and key == SpanAttributes.LLM_INVOCATION_PARAMETERS:
            return None
        elif (self.hide_inputs or self.hide_llm_tools) and SpanAttributes.LLM_TOOLS in key:
            return None
        elif self.hide_inputs and key == SpanAttributes.INPUT_VALUE:
            value = REDACTED_VALUE
        elif self.hide_inputs and key == SpanAttributes.INPUT_MIME_TYPE:
            return None
        elif self.hide_inputs and key == RerankerAttributes.RERANKER_QUERY:
            value = REDACTED_VALUE
        elif self.hide_inputs and _is_within(key, RerankerAttributes.RERANKER_INPUT_DOCUMENTS):
            return None
        elif self.hide_outputs and key == SpanAttributes.OUTPUT_VALUE:
            value = REDACTED_VALUE
        elif self.hide_outputs and key == SpanAttributes.OUTPUT_MIME_TYPE:
            return None
        elif self.hide_outputs and _is_within(key, RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS):
            return None
        elif (
            self.hide_retrieval_documents or self.hide_outputs
        ) and _is_retrieval_document_content(key):
            value = REDACTED_VALUE
        elif (
            self.hide_inputs or self.hide_input_messages
        ) and SpanAttributes.LLM_INPUT_MESSAGES in key:
            return None
        elif (self.hide_inputs or self.hide_prompts) and SpanAttributes.LLM_PROMPTS in key:
            value = REDACTED_VALUE
        elif (
            self.hide_outputs or self.hide_output_messages
        ) and SpanAttributes.LLM_OUTPUT_MESSAGES in key:
            return None
        elif (self.hide_outputs or self.hide_choices) and SpanAttributes.LLM_CHOICES in key:
            value = REDACTED_VALUE
        elif (
            self.hide_input_text
            and SpanAttributes.LLM_INPUT_MESSAGES in key
            and MessageAttributes.MESSAGE_CONTENT in key
            and MessageAttributes.MESSAGE_CONTENTS not in key
        ):
            value = REDACTED_VALUE
        elif (
            self.hide_output_text
            and SpanAttributes.LLM_OUTPUT_MESSAGES in key
            and MessageAttributes.MESSAGE_CONTENT in key
            and MessageAttributes.MESSAGE_CONTENTS not in key
        ):
            value = REDACTED_VALUE
        elif (
            self.hide_input_text
            and SpanAttributes.LLM_INPUT_MESSAGES in key
            and (
                MessageContentAttributes.MESSAGE_CONTENT_TEXT in key
                or _is_message_document_content(key)
            )
        ):
            value = REDACTED_VALUE
        elif (
            self.hide_output_text
            and SpanAttributes.LLM_OUTPUT_MESSAGES in key
            and (
                MessageContentAttributes.MESSAGE_CONTENT_TEXT in key
                or _is_message_document_content(key)
            )
        ):
            value = REDACTED_VALUE
        # The hide checks must precede the size/externalize branch below so a
        # hidden image never reaches the blob uploader.
        elif (self.hide_inputs or self.hide_input_images) and _is_input_image(key):
            return None
        elif self.hide_outputs and _is_output_image(key):
            return None
        elif _is_image_url(key):
            # Resolve lazy values before the size check so an oversized image
            # cannot bypass the budget by arriving as a callable.
            value = _resolve_lazy_value(value)
            if (
                is_base64_url(value) and len(value) > self.base64_image_max_length  # type:ignore
            ):
                value = self._externalize_or_redact(key, value) if externalize else REDACTED_VALUE  # type:ignore
        elif self.hide_inputs and _is_within(key, SpanAttributes.INPUT_DOCUMENTS):
            return None
        elif self.hide_outputs and _is_within(key, SpanAttributes.OUTPUT_DOCUMENTS):
            return None
        elif _is_document_url(key):
            value = _resolve_lazy_value(value)
            if (
                _is_base64_data_uri(value) and len(value) > self.base64_image_max_length  # type: ignore[operator]
            ):
                value = self._externalize_or_redact(key, value) if externalize else REDACTED_VALUE
        elif (
            (self.hide_embedding_vectors or self.hide_embeddings_vectors)
            and SpanAttributes.EMBEDDING_EMBEDDINGS in key
            and EmbeddingAttributes.EMBEDDING_VECTOR in key
        ):
            value = REDACTED_VALUE
        elif (
            self.hide_embeddings_text
            and SpanAttributes.EMBEDDING_EMBEDDINGS in key
            and EmbeddingAttributes.EMBEDDING_TEXT in key
        ):
            value = REDACTED_VALUE
        return _resolve_lazy_value(value)

    def _externalize_or_redact(self, key: str, value: str) -> AttributeValue:
        """
        Uploads an oversized base64 data URI to external storage and returns
        the destination URI, falling back to redaction when no uploader is
        configured, the upload cannot be accepted, or the returned reference
        is not a valid absolute URI.
        """
        if self.blob_uploader is not None:
            try:
                # The base64 decode and sha256 digest run synchronously on the
                # instrumented call path before the uploader can refuse the
                # blob. Payload size is effectively bounded by provider
                # request limits today; if that stops holding, a pre-decode
                # ceiling on the base64 string length belongs here, as a
                # separate knob from the inline-vs-offload budget.
                if blob := decode_base64_data_uri_to_blob(value, attribute_key=key):
                    if uri := self.blob_uploader.upload(blob):
                        if is_valid_reference_uri(uri):
                            return uri
                        logger.warning(
                            f"Blob uploader {type(self.blob_uploader).__name__} returned "
                            f"{uri!r} for attribute '{key}', which is not a valid absolute "
                            "URI (a scheme such as https:// or s3:// is required). "
                            "Falling back to redaction."
                        )
            except Exception:
                logger.exception(f"Failed to externalize media for attribute '{key}'.")
        return REDACTED_VALUE

    def _parse_value(
        self,
        field_name: str,
        expected_type: Any,
        env_var: str,
        default_value: Any,
    ) -> None:
        type_name = expected_type.__name__
        init_value = getattr(self, field_name, None)
        if init_value is None:
            env_value = os.getenv(env_var)
            if env_value is None:
                object.__setattr__(self, field_name, default_value)
            else:
                try:
                    env_value = self._cast_value(env_value, expected_type)
                    object.__setattr__(self, field_name, env_value)
                except Exception:
                    logger.warning(
                        f"Could not parse '{env_value}' to {type_name} "
                        f"for the environment variable '{env_var}'. "
                        f"Using default value instead: {default_value}."
                    )
                    object.__setattr__(self, field_name, default_value)
        else:
            if not isinstance(init_value, expected_type):
                raise TypeError(
                    f"The field {field_name} must be of type '{type_name}' "
                    f"but '{type(init_value).__name__}' was found."
                )

    def _cast_value(
        self,
        value: Any,
        cast_to: Any,
    ) -> Any:
        if cast_to is bool:
            if isinstance(value, str) and value.lower() == "true":
                return True
            if isinstance(value, str) and value.lower() == "false":
                return False
            raise ValueError(f"Cannot cast {value!r} to bool.")
        else:
            return cast_to(value)


_MASK_EXTERNALIZE_SUPPORT: Dict[type, bool] = {}


def _mask_supports_externalize(config_type: Type[TraceConfig]) -> bool:
    if config_type not in _MASK_EXTERNALIZE_SUPPORT:
        try:
            supported = "externalize" in inspect.signature(config_type.mask).parameters
        except (TypeError, ValueError):
            supported = False
        _MASK_EXTERNALIZE_SUPPORT[config_type] = supported
    return _MASK_EXTERNALIZE_SUPPORT[config_type]


def _resolve_lazy_value(
    value: Union[AttributeValue, Callable[[], AttributeValue]],
) -> AttributeValue:
    """Evaluates a lazy (callable) attribute value. A ``str`` is never treated as lazy,
    even when it is callable: LangChain's ``message.text`` returns a callable ``str``
    subclass whose call is deprecated."""
    if callable(value) and not isinstance(value, str):
        return value()
    return value


def mask_without_externalization(
    config: TraceConfig,
    key: str,
    value: Union[AttributeValue, Callable[[], AttributeValue]],
) -> Optional[AttributeValue]:
    """
    Applies ``config.mask`` as a pure view — no blob-upload side effects.
    Falls back to the two-argument form for TraceConfig subclasses that
    override ``mask`` without the ``externalize`` keyword.
    """
    if _mask_supports_externalize(type(config)):
        return config.mask(key, value, externalize=False)
    return config.mask(key, value)


def _is_within(key: str, namespace: str) -> bool:
    """True for the namespace itself and anything indexed under it."""
    return key == namespace or key.startswith(f"{namespace}.")


def _is_retrieval_document_content(key: str) -> bool:
    """True for the content or metadata leaf of a retrieval document, e.g.
    ``retrieval.documents.0.document.content`` /
    ``retrieval.documents.0.document.metadata``."""
    return _is_within(key, SpanAttributes.RETRIEVAL_DOCUMENTS) and (
        key.endswith(DocumentAttributes.DOCUMENT_CONTENT)
        or key.endswith(DocumentAttributes.DOCUMENT_METADATA)
    )


_MESSAGES = "|".join(
    re.escape(key)
    for key in (SpanAttributes.LLM_INPUT_MESSAGES, SpanAttributes.LLM_OUTPUT_MESSAGES)
)
_MESSAGE_CONTENT_PART_KEY = re.compile(
    rf"^((?:{_MESSAGES})\.\d+\.{re.escape(MessageAttributes.MESSAGE_CONTENTS)})\.(\d+)\.(.+)$"
)
"""Splits e.g. ``llm.output_messages.0.message.contents.1.message_content.text`` into
the message's contents key, the part index and the part attribute."""


def _is_message_content_part(key: str) -> bool:
    """True for an attribute of a content part of an input or output message."""
    return _MESSAGE_CONTENT_PART_KEY.match(key) is not None


_LazyAttributeValue = Union[AttributeValue, Callable[[], AttributeValue]]


def _drop_reasoning_content_parts(
    attributes: "Mapping[str, _LazyAttributeValue]",
) -> Dict[str, _LazyAttributeValue]:
    """
    Drops the message content parts whose ``message_content.type`` is ``reasoning``
    and re-indexes each message's remaining parts contiguously, in their original
    order. A part's type is a sibling of its text, so this needs every attribute
    of the part at once, which ``TraceConfig.mask`` never sees.
    """
    result: Dict[str, _LazyAttributeValue] = {}
    parts: Dict[Tuple[str, int], Dict[str, _LazyAttributeValue]] = {}
    for key, value in attributes.items():
        if match := _MESSAGE_CONTENT_PART_KEY.match(key):
            contents_key, index, part_key = match.groups()
            parts.setdefault((contents_key, int(index)), {})[part_key] = value
        else:
            result[key] = value
    next_index: Dict[str, int] = {}
    for (contents_key, _), part in sorted(parts.items(), key=lambda item: item[0]):
        content_type = part.get(MessageContentAttributes.MESSAGE_CONTENT_TYPE)
        if callable(content_type):
            try:
                content_type = content_type()
            except Exception:
                # Whether the part is reasoning can't be told, so it is hidden.
                logger.exception("Failed to evaluate a message content type; dropping the part")
                continue
            part[MessageContentAttributes.MESSAGE_CONTENT_TYPE] = content_type
        if content_type == "reasoning":
            continue
        index = next_index.get(contents_key, 0)
        next_index[contents_key] = index + 1
        for part_key, value in part.items():
            result[f"{contents_key}.{index}.{part_key}"] = value
    return result


def _is_input_image(key: str) -> bool:
    """True for an image nested under an input message content item and for the
    span-level input.images namespace."""
    return (
        SpanAttributes.LLM_INPUT_MESSAGES in key
        and MessageContentAttributes.MESSAGE_CONTENT_IMAGE in key
    ) or _is_within(key, SpanAttributes.INPUT_IMAGES)


def _is_output_image(key: str) -> bool:
    """True for an image nested under an output message content item and for the
    span-level output.images namespace."""
    return (
        SpanAttributes.LLM_OUTPUT_MESSAGES in key
        and MessageContentAttributes.MESSAGE_CONTENT_IMAGE in key
    ) or _is_within(key, SpanAttributes.OUTPUT_IMAGES)


def _is_image_url(key: str) -> bool:
    """True for the image.url leaf of any image, whether nested under a message
    content item or recorded at the span level."""
    return key.endswith(ImageAttributes.IMAGE_URL) and (
        _is_input_image(key) or _is_output_image(key)
    )


def _is_message_document_leaf(key: str, leaf: str) -> bool:
    """True for a leaf of a message content document in input or output messages, e.g.
    ``llm.input_messages.0.message.contents.1.message_content.document.document.url``."""
    return (
        _is_within(key, SpanAttributes.LLM_INPUT_MESSAGES)
        or _is_within(key, SpanAttributes.LLM_OUTPUT_MESSAGES)
    ) and key.endswith(f".{MessageContentAttributes.MESSAGE_CONTENT_DOCUMENT}.{leaf}")


def _is_message_document_content(key: str) -> bool:
    return _is_message_document_leaf(key, DocumentAttributes.DOCUMENT_CONTENT)


def _is_document_url(key: str) -> bool:
    """True for the document.url leaf of a message content document, or of a span-level
    input.documents / output.documents entry."""
    if _is_message_document_leaf(key, DocumentAttributes.DOCUMENT_URL):
        return True
    return (
        _is_within(key, SpanAttributes.INPUT_DOCUMENTS)
        or _is_within(key, SpanAttributes.OUTPUT_DOCUMENTS)
    ) and key.endswith(f".{DocumentAttributes.DOCUMENT_URL}")


def _is_base64_data_uri(value: Any) -> TypeGuard[str]:
    """True for a data URI whose header, before the first comma, ends in ;base64."""
    if not isinstance(value, str) or not value.startswith("data:"):
        return False
    header, sep, _ = value.partition(",")
    return bool(sep) and header.endswith(";base64")


def is_base64_url(url: str) -> bool:
    if not isinstance(url, str):
        return False
    return url.startswith("data:image/") and "base64" in url


_HIDDEN_FIELDS_KEY = create_key("openinference-trace-config-hidden-fields")
_HIDE_FIELDS = frozenset(f.name for f in fields(TraceConfig) if f.name.startswith("hide_"))


class using_trace_config(_UsingAttributesContextManager):
    """
    Context manager (or decorator) that hides more content for spans started within
    its scope. It accepts only ``hide_*`` fields set to ``True``: a scope can add
    masking on top of the instrumentor's config but never remove it. Nested blocks
    combine their hidden fields.

    The config is resolved when a span starts and kept for that span's lifetime, so
    spans that end after the block exits (e.g. streamed responses) still use it.

    The override lives in the OpenTelemetry context, which is not propagated to
    threads started inside the block (e.g. ``ThreadPoolExecutor`` workers). Spans
    created there use the instrumentor's config unless the context is propagated.

    Examples:
        with using_trace_config(hide_inputs=True, hide_outputs=True):
            client.chat.completions.create(...)

        @using_trace_config(hide_inputs=True)
        def call_fn(*args, **kwargs):
            ...
    """

    def __init__(self, **hidden: bool) -> None:
        super().__init__()
        _validate_hidden_fields(hidden)
        self._hidden = frozenset(hidden)

    def _context_with_attributes(self) -> Context:
        ctx = get_current()
        outer = cast(Optional[FrozenSet[str]], get_value(_HIDDEN_FIELDS_KEY, ctx))
        return set_value(_HIDDEN_FIELDS_KEY, (outer or frozenset()) | self._hidden, ctx)


def get_current_trace_config(default: TraceConfig) -> TraceConfig:
    """
    Return ``default`` with every field hidden by the active ``using_trace_config``
    scopes set to ``True``, or ``default`` itself when no scope is active.

    Instrumentors call this when a span starts and use the result for everything
    they record on that span.
    """
    hidden = cast(Optional[FrozenSet[str]], get_value(_HIDDEN_FIELDS_KEY))
    if not hidden:
        return default
    # Copy instead of dataclasses.replace so __post_init__ does not re-read the
    # environment or reload the blob uploader.
    merged = copy.copy(default)
    for name in hidden:
        object.__setattr__(merged, name, True)
    return merged


def _validate_hidden_fields(hidden: Dict[str, Any]) -> None:
    for name, value in hidden.items():
        if name not in _HIDE_FIELDS:
            raise TypeError(
                f"using_trace_config() got an unexpected field {name!r}; "
                "only hide_* fields can be set"
            )
        if value is not True:
            raise TypeError(
                f"using_trace_config() only accepts {name}=True; "
                "a scope can hide more content but cannot reveal it"
            )
