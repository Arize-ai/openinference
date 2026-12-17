import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields
from datetime import datetime
from enum import Enum
from json import JSONEncoder
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
)

from opentelemetry.util.types import AttributeValue
from typing_extensions import TypeGuard

from openinference.semconv.trace import (
    AnnotationAttributes,
    DocumentAttributes,
    EmbeddingAttributes,
    EvaluationAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceLLMProviderValues,
    OpenInferenceLLMSystemValues,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    RerankerAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

from ._types import (
    Annotation,
    AnnotationScope,
    DecisionTokenCount,
    Document,
    Embedding,
    Message,
    OpenInferenceDecisionProvider,
    OpenInferenceDecisionProviderValues,
    OpenInferenceDecisionSystem,
    OpenInferenceDecisionSystemValues,
    OpenInferenceLLMProvider,
    OpenInferenceLLMSystem,
    OpenInferenceMimeType,
    OpenInferenceSpanKind,
    TokenCount,
    Tool,
)
from .helpers import _normalize_mapping_keys, safe_json_dumps

pydantic: Optional[ModuleType]
try:
    import pydantic  # try to import without adding a dependency
except ImportError:
    pydantic = None

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

# Maps hostname suffixes to their corresponding LLM provider value.
_HOST_SUFFIX_TO_PROVIDER: Dict[str, OpenInferenceLLMProviderValues] = {
    "api.openai.com": OpenInferenceLLMProviderValues.OPENAI,
    "openai.azure.com": OpenInferenceLLMProviderValues.AZURE,
    "services.ai.azure.com": OpenInferenceLLMProviderValues.AZURE,
    "cognitiveservices.azure.com": OpenInferenceLLMProviderValues.AZURE,
    "api.anthropic.com": OpenInferenceLLMProviderValues.ANTHROPIC,
    "api.cohere.com": OpenInferenceLLMProviderValues.COHERE,
    "api.cohere.ai": OpenInferenceLLMProviderValues.COHERE,
    "api.mistral.ai": OpenInferenceLLMProviderValues.MISTRALAI,
    "generativelanguage.googleapis.com": OpenInferenceLLMProviderValues.GOOGLE,
    "aiplatform.googleapis.com": OpenInferenceLLMProviderValues.GOOGLE,
    "amazonaws.com": OpenInferenceLLMProviderValues.AWS,
    "api.x.ai": OpenInferenceLLMProviderValues.XAI,
    "api.deepseek.com": OpenInferenceLLMProviderValues.DEEPSEEK,
    "api.groq.com": OpenInferenceLLMProviderValues.GROQ,
    "api.fireworks.ai": OpenInferenceLLMProviderValues.FIREWORKS,
    "api.moonshot.cn": OpenInferenceLLMProviderValues.MOONSHOT,
    "api.cerebras.ai": OpenInferenceLLMProviderValues.CEREBRAS,
    "api.perplexity.ai": OpenInferenceLLMProviderValues.PERPLEXITY,
    "api.together.ai": OpenInferenceLLMProviderValues.TOGETHER,
    "api.together.xyz": OpenInferenceLLMProviderValues.TOGETHER,
}
# OLLAMA joined OpenInferenceLLMProviderValues after semconv 0.1.31; guard the
# reference so importing against an older semconv release degrades to "no
# ollama host mapping" instead of an import-time AttributeError.
if _ollama_provider := getattr(OpenInferenceLLMProviderValues, "OLLAMA", None):
    _HOST_SUFFIX_TO_PROVIDER["ollama.com"] = _ollama_provider

# META, ZAI and MINIMAX joined OpenInferenceLLMProviderValues after semconv
# 0.1.34; guard the references the same way so an older semconv release degrades
# to "no host mapping" for them instead of an import-time AttributeError.
if _meta_provider := getattr(OpenInferenceLLMProviderValues, "META", None):
    _HOST_SUFFIX_TO_PROVIDER["api.meta.ai"] = _meta_provider

if _zai_provider := getattr(OpenInferenceLLMProviderValues, "ZAI", None):
    _HOST_SUFFIX_TO_PROVIDER["api.z.ai"] = _zai_provider

if _minimax_provider := getattr(OpenInferenceLLMProviderValues, "MINIMAX", None):
    _HOST_SUFFIX_TO_PROVIDER["api.minimax.io"] = _minimax_provider
    _HOST_SUFFIX_TO_PROVIDER["api.minimaxi.com"] = _minimax_provider
    _HOST_SUFFIX_TO_PROVIDER["api.minimax.chat"] = _minimax_provider

# ORACLE joined OpenInferenceLLMProviderValues after semconv 0.1.37; same guard.
# OCI Generative AI serves inference.generativeai.<region>.oci.oraclecloud.com,
# so the suffix covers every region.
if _oracle_provider := getattr(OpenInferenceLLMProviderValues, "ORACLE", None):
    _HOST_SUFFIX_TO_PROVIDER["oci.oraclecloud.com"] = _oracle_provider

# TYPESAFE joined OpenInferenceLLMProviderValues after semconv 0.1.40; same guard.
# TypeSafe AI serves its System One decision API from api.typesafe.ai.
if _typesafe_provider := getattr(OpenInferenceLLMProviderValues, "TYPESAFE", None):
    _HOST_SUFFIX_TO_PROVIDER["api.typesafe.ai"] = _typesafe_provider

# IBM joined OpenInferenceLLMProviderValues after semconv 0.1.43; same guard.
# IBM watsonx.ai serves <region>.ml.cloud.ibm.com, so the suffix covers every region.
if _ibm_provider := getattr(OpenInferenceLLMProviderValues, "IBM", None):
    _HOST_SUFFIX_TO_PROVIDER["ml.cloud.ibm.com"] = _ibm_provider

# DOUBLEWORD joined OpenInferenceLLMProviderValues after semconv 0.1.44; same guard.
# Doubleword serves its OpenAI-compatible API from api.doubleword.ai.
if _doubleword_provider := getattr(OpenInferenceLLMProviderValues, "DOUBLEWORD", None):
    _HOST_SUFFIX_TO_PROVIDER["api.doubleword.ai"] = _doubleword_provider

# Maps model name prefixes to their corresponding LLM system value.
_MODEL_PREFIX_TO_SYSTEM: Dict[str, OpenInferenceLLMSystemValues] = {
    "google_anthropic_vertex": OpenInferenceLLMSystemValues.ANTHROPIC,
    "anthropic": OpenInferenceLLMSystemValues.ANTHROPIC,
    "claude": OpenInferenceLLMSystemValues.ANTHROPIC,
    "gpt": OpenInferenceLLMSystemValues.OPENAI,
    "o1": OpenInferenceLLMSystemValues.OPENAI,
    "o3": OpenInferenceLLMSystemValues.OPENAI,
    "o4": OpenInferenceLLMSystemValues.OPENAI,
    "text-embedding": OpenInferenceLLMSystemValues.OPENAI,
    "davinci": OpenInferenceLLMSystemValues.OPENAI,
    "curie": OpenInferenceLLMSystemValues.OPENAI,
    "babbage": OpenInferenceLLMSystemValues.OPENAI,
    "ada": OpenInferenceLLMSystemValues.OPENAI,
    "azure": OpenInferenceLLMSystemValues.OPENAI,
    "openai": OpenInferenceLLMSystemValues.OPENAI,
    "cohere": OpenInferenceLLMSystemValues.COHERE,
    "command": OpenInferenceLLMSystemValues.COHERE,
    "mistral": OpenInferenceLLMSystemValues.MISTRALAI,
    "mixtral": OpenInferenceLLMSystemValues.MISTRALAI,
    "pixtral": OpenInferenceLLMSystemValues.MISTRALAI,
    "gemini": OpenInferenceLLMSystemValues.VERTEXAI,
    "vertex": OpenInferenceLLMSystemValues.VERTEXAI,
    "google": OpenInferenceLLMSystemValues.VERTEXAI,
}

# TYPESAFE joined OpenInferenceLLMSystemValues after semconv 0.1.40; guard the
# reference so an older semconv release degrades to "no prefix mapping" instead
# of an import-time AttributeError. TypeSafe's System One models are the "jev"
# family (e.g. jev-latest, jev-1.13.0).
if _typesafe_system := getattr(OpenInferenceLLMSystemValues, "TYPESAFE", None):
    _MODEL_PREFIX_TO_SYSTEM["jev"] = _typesafe_system
    _MODEL_PREFIX_TO_SYSTEM["typesafe"] = _typesafe_system

# The mapping is deliberately not exhaustive. `llm.system` has more well-known
# values than these (xai, deepseek, amazon, meta, ai21), and any other string
# is valid too; a system is only inferred from a model name where the name
# reliably identifies it.


def infer_llm_provider_from_host(host: str) -> Optional[OpenInferenceLLMProviderValues]:
    """Return the LLM provider name for the given API hostname."""
    if not isinstance(host, str):
        return None

    normalised = host.lower().strip()
    for suffix, provider in _HOST_SUFFIX_TO_PROVIDER.items():
        # Anchor at a label boundary so e.g. "smollama.com" does not match
        # the "ollama.com" suffix.
        if normalised == suffix or normalised.endswith("." + suffix):
            return provider
    return None


def infer_llm_system_from_model_name(model_name: str) -> Optional[OpenInferenceLLMSystemValues]:
    """Return the LLM system name for the given model identifier."""
    if not isinstance(model_name, str):
        return None

    normalised = model_name.lower().strip()
    for prefix, system in _MODEL_PREFIX_TO_SYSTEM.items():
        if normalised.startswith(prefix):
            return system
    return None


def get_reranker_attributes(
    *,
    query: Optional[str] = None,
    model_name: Optional[str] = None,
    input_documents: Optional[List[Document]] = None,
    output_documents: Optional[List[Document]] = None,
    top_k: Optional[int] = None,
) -> Dict[str, AttributeValue]:
    attributes: Dict[str, AttributeValue] = {}
    if query is not None:
        attributes[RERANKER_QUERY] = query
    if model_name is not None:
        attributes[RERANKER_MODEL_NAME] = model_name
    if top_k is not None:
        attributes[RERANKER_TOP_K] = top_k
    if isinstance(input_documents, list):
        for index, document in enumerate(input_documents):
            attributes.update(
                _document_attributes(
                    document=document,
                    document_index=index,
                    key_prefix=RERANKER_INPUT_DOCUMENTS,
                )
            )
    if isinstance(output_documents, list):
        for index, document in enumerate(output_documents):
            attributes.update(
                _document_attributes(
                    document=document,
                    document_index=index,
                    key_prefix=RERANKER_OUTPUT_DOCUMENTS,
                )
            )
    return attributes


def get_retriever_attributes(*, documents: List[Document]) -> Dict[str, AttributeValue]:
    attributes: Dict[str, AttributeValue] = {}
    if not isinstance(documents, list):
        return attributes
    for index, document in enumerate(documents):
        attributes.update(
            _document_attributes(
                document=document,
                document_index=index,
                key_prefix=RETRIEVAL_DOCUMENTS,
            )
        )
    return attributes


def get_annotation_attributes(
    *,
    annotations: "Sequence[Annotation]",
    scope: AnnotationScope = "span",
) -> Dict[str, AttributeValue]:
    """Return flattened OpenInference attributes for annotations.

    Collection indices are assigned in input order. Metadata dictionaries are
    JSON-serialized, while metadata strings are preserved as provided.
    """
    return _get_scoped_annotation_attributes(
        annotations=annotations,
        terminology="annotation",
        scope=scope,
    )


def get_evaluation_attributes(
    *,
    evaluations: "Sequence[Annotation]",
    scope: AnnotationScope = "span",
) -> Dict[str, AttributeValue]:
    """Return annotations encoded using evaluation terminology.

    Collection indices are assigned in input order. Metadata dictionaries are
    JSON-serialized, while metadata strings are preserved as provided.
    """
    return _get_scoped_annotation_attributes(
        annotations=evaluations,
        terminology="evaluation",
        scope=scope,
    )


def _get_scoped_annotation_attributes(
    *,
    annotations: "Sequence[Annotation]",
    terminology: Literal["annotation", "evaluation"],
    scope: AnnotationScope,
) -> Dict[str, AttributeValue]:
    if isinstance(annotations, (str, bytes)) or not isinstance(annotations, Sequence):
        raise TypeError("annotations must be a sequence of annotation objects")

    collection_prefix = _get_annotation_collection_prefix(
        terminology=terminology,
        scope=scope,
    )
    field_names = _get_annotation_field_names(terminology)
    attributes: Dict[str, AttributeValue] = {}

    for index, result in enumerate(annotations):
        if not isinstance(result, Mapping):
            raise TypeError("each annotation must be a mapping")
        if not isinstance(result.get("name"), str):
            raise ValueError("each annotation must have a string name")
        if not any(result.get(field) is not None for field in ("score", "label", "explanation")):
            raise ValueError(
                "each annotation must have at least one of score, label, or explanation"
            )

        for field, semantic_name in field_names.items():
            value: Any = result.get(field)
            if value is None:
                continue
            if field == "metadata" and not isinstance(value, str):
                value = safe_json_dumps(value)
            attributes[f"{collection_prefix}.{index}.{semantic_name}"] = value

    return attributes


def _get_annotation_collection_prefix(
    *,
    terminology: Literal["annotation", "evaluation"],
    scope: AnnotationScope,
) -> str:
    prefixes = {
        ("annotation", "span"): SpanAttributes.ANNOTATIONS,
        ("annotation", "trace"): SpanAttributes.TRACE_ANNOTATIONS,
        ("annotation", "session"): SpanAttributes.SESSION_ANNOTATIONS,
        ("evaluation", "span"): SpanAttributes.EVALUATIONS,
        ("evaluation", "trace"): SpanAttributes.TRACE_EVALUATIONS,
        ("evaluation", "session"): SpanAttributes.SESSION_EVALUATIONS,
    }
    try:
        return prefixes[(terminology, scope)]
    except KeyError:
        raise ValueError(
            f"Invalid annotation terminology or scope: {terminology!r}, {scope!r}"
        ) from None


def _get_annotation_field_names(
    terminology: Literal["annotation", "evaluation"],
) -> Dict[str, str]:
    if terminology == "annotation":
        return {
            "name": AnnotationAttributes.ANNOTATION_NAME,
            "score": AnnotationAttributes.ANNOTATION_SCORE,
            "label": AnnotationAttributes.ANNOTATION_LABEL,
            "explanation": AnnotationAttributes.ANNOTATION_EXPLANATION,
            "annotator_kind": AnnotationAttributes.ANNOTATION_ANNOTATOR_KIND,
            "identifier": AnnotationAttributes.ANNOTATION_IDENTIFIER,
            "metadata": AnnotationAttributes.ANNOTATION_METADATA,
        }
    if terminology == "evaluation":
        return {
            "name": EvaluationAttributes.EVALUATION_NAME,
            "score": EvaluationAttributes.EVALUATION_SCORE,
            "label": EvaluationAttributes.EVALUATION_LABEL,
            "explanation": EvaluationAttributes.EVALUATION_EXPLANATION,
            "annotator_kind": EvaluationAttributes.EVALUATION_ANNOTATOR_KIND,
            "identifier": EvaluationAttributes.EVALUATION_IDENTIFIER,
            "metadata": EvaluationAttributes.EVALUATION_METADATA,
        }
    raise ValueError(f"Invalid annotation terminology: {terminology!r}")


def _document_attributes(
    *,
    document: Document,
    document_index: int,
    key_prefix: str,
) -> Iterator[Tuple[str, AttributeValue]]:
    if not isinstance(document, dict):
        return
    if (content := document.get("content")) is not None:
        yield f"{key_prefix}.{document_index}.{DOCUMENT_CONTENT}", content
    if (document_id := document.get("id")) is not None:
        yield f"{key_prefix}.{document_index}.{DOCUMENT_ID}", document_id
    if (metadata := document.get("metadata")) is not None:
        key = f"{key_prefix}.{document_index}.{DOCUMENT_METADATA}"
        serialized_metadata: str
        if isinstance(metadata, str):
            serialized_metadata = metadata
        else:
            serialized_metadata = safe_json_dumps(metadata)
        yield key, serialized_metadata
    if (score := document.get("score")) is not None:
        yield f"{key_prefix}.{document_index}.{DOCUMENT_SCORE}", score


def get_embedding_attributes(
    *,
    model_name: Optional[str] = None,
    embeddings: Optional[List[Embedding]] = None,
) -> Dict[str, AttributeValue]:
    attributes: Dict[str, AttributeValue] = {}
    if model_name is not None:
        attributes[EMBEDDING_MODEL_NAME] = model_name
    if isinstance(embeddings, list):
        for index, embedding in enumerate(embeddings):
            if (text := embedding.get("text")) is not None:
                key = f"{EMBEDDING_EMBEDDINGS}.{index}.{EMBEDDING_TEXT}"
                attributes[key] = text
            if (vector := embedding.get("vector")) is not None:
                key = f"{EMBEDDING_EMBEDDINGS}.{index}.{EMBEDDING_VECTOR}"
                attributes[key] = vector
    return attributes


def get_context_attributes(
    *,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    metadata: Optional[Union[str, Dict[str, Any]]] = None,
    tags: Optional[List[str]] = None,
) -> Dict[str, AttributeValue]:
    attributes: Dict[str, AttributeValue] = {}
    if session_id is not None:
        attributes.update(get_session_attributes(session_id=session_id))
    if user_id is not None:
        attributes.update(get_user_id_attributes(user_id=user_id))
    if metadata is not None:
        attributes.update(get_metadata_attributes(metadata=metadata))
    if tags is not None:
        attributes.update(get_tag_attributes(tags=tags))
    return attributes


def get_session_attributes(*, session_id: str) -> Dict[str, AttributeValue]:
    return {SESSION_ID: session_id}


def get_tag_attributes(*, tags: List[str]) -> Dict[str, AttributeValue]:
    return {TAG_TAGS: tags}


def get_metadata_attributes(*, metadata: Union[str, Dict[str, Any]]) -> Dict[str, AttributeValue]:
    serialized_metadata: str
    if isinstance(metadata, str):
        serialized_metadata = metadata
    else:
        serialized_metadata = safe_json_dumps(metadata)
    return {METADATA: serialized_metadata}


def get_user_id_attributes(*, user_id: str) -> Dict[str, AttributeValue]:
    return {USER_ID: user_id}


def get_span_kind_attributes(kind: "OpenInferenceSpanKind", /) -> Dict[str, AttributeValue]:
    normalized_kind = _normalize_openinference_span_kind(kind)
    return {
        OPENINFERENCE_SPAN_KIND: normalized_kind.value,
    }


def get_input_attributes(
    value: Any,
    *,
    mime_type: Optional[OpenInferenceMimeType] = None,
) -> Dict[str, AttributeValue]:
    normalized_mime_type: Optional[OpenInferenceMimeTypeValues] = None
    if mime_type is not None:
        normalized_mime_type = _normalize_mime_type(mime_type)
    if normalized_mime_type is OpenInferenceMimeTypeValues.TEXT:
        value = str(value)
    elif normalized_mime_type is OpenInferenceMimeTypeValues.JSON:
        if not isinstance(value, str):
            value = _json_serialize(value)
    else:
        value, normalized_mime_type = _infer_serialized_io_value_and_mime_type(value)
    attributes = {
        INPUT_VALUE: value,
    }
    if normalized_mime_type is not None:
        attributes[INPUT_MIME_TYPE] = normalized_mime_type.value
    return attributes


def get_output_attributes(
    value: Any,
    *,
    mime_type: Optional[OpenInferenceMimeType] = None,
) -> Dict[str, AttributeValue]:
    normalized_mime_type: Optional[OpenInferenceMimeTypeValues] = None
    if mime_type is not None:
        normalized_mime_type = _normalize_mime_type(mime_type)
    if normalized_mime_type is OpenInferenceMimeTypeValues.TEXT:
        value = str(value)
    elif normalized_mime_type is OpenInferenceMimeTypeValues.JSON:
        if not isinstance(value, str):
            value = _json_serialize(value)
    else:
        value, normalized_mime_type = _infer_serialized_io_value_and_mime_type(value)
    attributes = {
        OUTPUT_VALUE: value,
    }
    if normalized_mime_type is not None:
        attributes[OUTPUT_MIME_TYPE] = normalized_mime_type.value
    return attributes


def _infer_serialized_io_value_and_mime_type(
    value: Any,
) -> Tuple[Any, Optional[OpenInferenceMimeTypeValues]]:
    if isinstance(value, (str, bool, int, float)):
        return str(value), OpenInferenceMimeTypeValues.TEXT
    if isinstance(value, (Sequence, Mapping)):
        return _json_serialize(value), OpenInferenceMimeTypeValues.JSON
    if _is_dataclass_instance(value):
        return _json_serialize(value), OpenInferenceMimeTypeValues.JSON
    if pydantic is not None and isinstance(value, pydantic.BaseModel):
        return _json_serialize(value), OpenInferenceMimeTypeValues.JSON
    return str(value), OpenInferenceMimeTypeValues.TEXT


class IOValueJSONEncoder(JSONEncoder):
    def default(self, obj: Any) -> Any:
        try:
            if _is_dataclass_instance(obj):
                try:
                    # asdict() can return mappings with keys json.dumps rejects.
                    return _normalize_mapping_keys(asdict(obj))
                except Exception:
                    # asdict() fails on fields it cannot deepcopy, such as generators.
                    # Unlike str(), which LlamaIndex's StreamingResponse overrides to
                    # read its stream, the dataclass repr does not consume them.
                    return repr(obj)
            if pydantic is not None and isinstance(obj, pydantic.BaseModel):
                if _holds_iterator(obj):
                    # model_dump() would read held iterators and streams to the end.
                    return repr(obj)
                return obj.model_dump(mode="json")
            if isinstance(obj, datetime):
                return obj.isoformat()
            return super().default(obj)
        except Exception:
            return str(obj)


def _holds_iterator(obj: Any) -> bool:
    """
    True if `obj` holds an iterator, such as a generator or a file object, in its
    fields or in nested containers, pydantic models or dataclasses.
    """
    stack: List[Any] = [obj]
    seen = set()

    def push(values: Iterable[Any]) -> None:
        values = values if isinstance(values, (list, tuple)) else list(values)
        # Checking the types first keeps large lists of numbers, such as embeddings,
        # from being walked one element at a time.
        if not set(map(type, values)) <= _SCALAR_TYPES:
            stack.extend(values)

    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, Iterator):
            return True
        if isinstance(value, Mapping):
            push(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            push(value)
        elif pydantic is not None and isinstance(value, pydantic.BaseModel):
            push(vars(value).values())
            push((getattr(value, "__pydantic_extra__", None) or {}).values())
        elif _is_dataclass_instance(value):
            push(getattr(value, f.name) for f in fields(value))
    return False


_SCALAR_TYPES = frozenset((str, bytes, int, float, bool, type(None)))


def _json_serialize(obj: Any, **kwargs: Any) -> str:
    """
    Safely JSON dumps input and handles special types such as dataclasses and
    pydantic models.
    """
    try:
        return json.dumps(obj, cls=IOValueJSONEncoder, ensure_ascii=False)
    except TypeError:
        # Only an unsupported mapping key gets here, since the encoder's default() never
        # raises. Normalizing on this fallback path keeps the common case at C-encoder speed.
        return json.dumps(_normalize_mapping_keys(obj), cls=IOValueJSONEncoder, ensure_ascii=False)


def get_tool_attributes(
    *,
    name: str,
    description: Optional[str] = None,
    parameters: Union[str, Dict[str, Any]],
) -> Dict[str, AttributeValue]:
    if isinstance(parameters, str):
        parameters_json = parameters
    elif isinstance(parameters, Mapping):
        parameters_json = _json_serialize(parameters)
    else:
        raise ValueError(f"Invalid parameters type: {type(parameters)}")
    attributes: Dict[str, AttributeValue] = {
        TOOL_NAME: name,
        TOOL_PARAMETERS: parameters_json,
    }
    if description is not None:
        attributes[TOOL_DESCRIPTION] = description
    return attributes


def _normalize_mime_type(mime_type: OpenInferenceMimeType) -> OpenInferenceMimeTypeValues:
    if isinstance(mime_type, OpenInferenceMimeTypeValues):
        return mime_type
    try:
        return OpenInferenceMimeTypeValues(mime_type)
    except ValueError:
        raise ValueError(f"Invalid mime type: {mime_type}")


def _normalize_openinference_span_kind(
    kind: "OpenInferenceSpanKind",
) -> OpenInferenceSpanKindValues:
    if isinstance(kind, OpenInferenceSpanKindValues):
        return kind
    if not kind.islower():
        raise ValueError("kind must be lowercase if provided as a string")
    try:
        return OpenInferenceSpanKindValues(kind.upper())
    except ValueError:
        raise ValueError(f"Invalid OpenInference span kind: {kind}")


def _is_dataclass_instance(obj: Any) -> TypeGuard["DataclassInstance"]:
    """
    dataclasses.is_dataclass return true for both dataclass types and instances.
    This function returns true only for instances.

    See https://github.com/python/cpython/blob/05d12eecbde1ace39826320cadf8e673d709b229/Lib/dataclasses.py#L1391
    """
    cls = type(obj)
    return hasattr(cls, "__dataclass_fields__")


def get_llm_attributes(
    *,
    provider: Optional[OpenInferenceLLMProvider] = None,
    system: Optional[OpenInferenceLLMSystem] = None,
    model_name: Optional[str] = None,
    request_model_name: Optional[str] = None,
    response_model_name: Optional[str] = None,
    invocation_parameters: Optional[Union[str, Dict[str, Any]]] = None,
    input_messages: Optional["Sequence[Message]"] = None,
    output_messages: Optional["Sequence[Message]"] = None,
    token_count: Optional[TokenCount] = None,
    tools: Optional["Sequence[Tool]"] = None,
) -> Dict[str, AttributeValue]:
    """Build OpenInference LLM span attributes.

    ``llm.model_name`` is ``model_name``, else ``response_model_name``, else
    ``request_model_name``. ``llm.request.model_name`` and
    ``llm.response.model_name`` are set only when those arguments are passed.
    """
    return {
        **get_llm_provider_attributes(provider),
        **get_llm_system_attributes(system),
        **get_llm_model_name_attributes(model_name or response_model_name or request_model_name),
        **get_llm_request_model_name_attributes(request_model_name),
        **get_llm_response_model_name_attributes(response_model_name),
        **get_llm_invocation_parameter_attributes(invocation_parameters),
        **get_llm_input_message_attributes(input_messages),
        **get_llm_output_message_attributes(output_messages),
        **get_llm_token_count_attributes(token_count),
        **get_llm_tool_attributes(tools),
    }


def get_llm_provider_attributes(
    provider: Optional[OpenInferenceLLMProvider],
) -> "Mapping[str, AttributeValue]":
    return _get_vendor_attributes(LLM_PROVIDER, provider, (OpenInferenceLLMProviderValues,))


def get_llm_system_attributes(
    system: Optional[OpenInferenceLLMSystem],
) -> "Mapping[str, AttributeValue]":
    return _get_vendor_attributes(LLM_SYSTEM, system, (OpenInferenceLLMSystemValues,))


def get_llm_model_name_attributes(
    model_name: Optional[str],
) -> "Mapping[str, AttributeValue]":
    return _get_model_name_attributes(LLM_MODEL_NAME, model_name)


def get_llm_request_model_name_attributes(
    request_model_name: Optional[str],
) -> "Mapping[str, AttributeValue]":
    return _get_model_name_attributes(LLM_REQUEST_MODEL_NAME, request_model_name)


def get_llm_response_model_name_attributes(
    response_model_name: Optional[str],
) -> "Mapping[str, AttributeValue]":
    return _get_model_name_attributes(LLM_RESPONSE_MODEL_NAME, response_model_name)


def _get_vendor_attributes(
    key: str,
    value: Union[str, Enum, None],
    well_known_values: Tuple[type, ...],
) -> "Mapping[str, AttributeValue]":
    """Attributes for a provider or system identifier.

    Well-known enum members are recorded by value; free-form strings are
    lowercased so the same vendor is spelled the same way on every span.
    """
    if isinstance(value, well_known_values) and isinstance(value, Enum):
        return {key: value.value}
    if isinstance(value, str):
        return {key: value.lower()}
    return {}


def _get_model_name_attributes(
    key: str,
    model_name: Optional[str],
) -> "Mapping[str, AttributeValue]":
    if isinstance(model_name, str):
        return {key: model_name}
    return {}


def get_llm_invocation_parameter_attributes(
    invocation_parameters: Optional[Union[str, Dict[str, Any]]],
) -> "Mapping[str, AttributeValue]":
    if isinstance(invocation_parameters, str):
        return {LLM_INVOCATION_PARAMETERS: invocation_parameters}
    elif isinstance(invocation_parameters, Dict):
        return {LLM_INVOCATION_PARAMETERS: _json_serialize(invocation_parameters)}
    return {}


def get_llm_input_message_attributes(
    messages: Optional["Sequence[Message]"],
) -> "Mapping[str, AttributeValue]":
    return {
        **dict(_llm_messages_attributes(messages, "input")),
    }


def get_llm_output_message_attributes(
    messages: Optional["Sequence[Message]"],
) -> "Mapping[str, AttributeValue]":
    return {
        **dict(_llm_messages_attributes(messages, "output")),
    }


def _llm_messages_attributes(
    messages: Optional["Sequence[Message]"],
    message_type: Literal["input", "output"],
) -> Iterator[Tuple[str, AttributeValue]]:
    base_key = LLM_INPUT_MESSAGES if message_type == "input" else LLM_OUTPUT_MESSAGES
    if not isinstance(messages, Sequence):
        return
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if isinstance(role := message.get("role"), str):
            yield f"{base_key}.{message_index}.{MESSAGE_ROLE}", role
        contents = message.get("contents")
        if (content := message.get("content")) is not None:
            if isinstance(content, str):
                yield f"{base_key}.{message_index}.{MESSAGE_CONTENT}", content
            elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
                # Some frameworks pass content blocks as a list under `content`.
                # `contents` is the declared channel for typed blocks, so only
                # fall back to `content` when `contents` is absent.
                if not isinstance(contents, Sequence):
                    contents = content
        if isinstance(contents, Sequence):
            for content_block_index, content_block in enumerate(contents):
                if not isinstance(content_block, dict):
                    continue
                if (type := content_block.get("type")) is not None:
                    yield (
                        f"{base_key}.{message_index}.{MESSAGE_CONTENTS}.{content_block_index}.{MESSAGE_CONTENT_TYPE}",
                        type,
                    )
                    if isinstance(text := content_block.get("text"), str):
                        yield (
                            f"{base_key}.{message_index}.{MESSAGE_CONTENTS}.{content_block_index}.{MESSAGE_CONTENT_TEXT}",
                            text,
                        )
                if isinstance(image := content_block.get("image"), dict):
                    if isinstance(url := image.get("url"), str):
                        yield (
                            f"{base_key}.{message_index}.{MESSAGE_CONTENTS}.{content_block_index}.{MESSAGE_CONTENT_IMAGE}.{IMAGE_URL}",
                            url,
                        )
                if isinstance(signature := content_block.get("signature"), str):
                    yield (
                        f"{base_key}.{message_index}.{MESSAGE_CONTENTS}.{content_block_index}.{MESSAGE_CONTENT_SIGNATURE}",
                        signature,
                    )
                if isinstance(data := content_block.get("data"), str):
                    yield (
                        f"{base_key}.{message_index}.{MESSAGE_CONTENTS}.{content_block_index}.{MESSAGE_CONTENT_DATA}",
                        data,
                    )
                if isinstance(encrypted_content := content_block.get("encrypted_content"), str):
                    yield (
                        f"{base_key}.{message_index}.{MESSAGE_CONTENTS}.{content_block_index}.{MESSAGE_CONTENT_ENCRYPTED_CONTENT}",
                        encrypted_content,
                    )
        if isinstance(tool_call_id := message.get("tool_call_id"), str):
            yield f"{base_key}.{message_index}.{MESSAGE_TOOL_CALL_ID}", tool_call_id
        if isinstance(tool_calls := message.get("tool_calls"), Sequence):
            for tool_call_index, tool_call in enumerate(tool_calls):
                if not isinstance(tool_call, dict):
                    continue
                if (tool_call_id := tool_call.get("id")) is not None:
                    yield (
                        f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_ID}",
                        tool_call_id,
                    )
                if isinstance(reasoning_signature := tool_call.get("reasoning_signature"), str):
                    yield (
                        f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_REASONING_SIGNATURE}",
                        reasoning_signature,
                    )
                if (function := tool_call.get("function")) is not None:
                    if isinstance(function, dict):
                        if isinstance(function_name := function.get("name"), str):
                            yield (
                                f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_FUNCTION_NAME}",
                                function_name,
                            )
                        if isinstance(function_arguments := function.get("arguments"), str):
                            yield (
                                f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                                function_arguments,
                            )
                        elif isinstance(function_arguments, dict):
                            yield (
                                f"{base_key}.{message_index}.{MESSAGE_TOOL_CALLS}.{tool_call_index}.{TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                                _json_serialize(function_arguments),
                            )


def get_llm_token_count_attributes(
    token_count: Optional[TokenCount],
) -> "Mapping[str, AttributeValue]":
    attributes: Dict[str, AttributeValue] = {}
    if isinstance(token_count, dict):
        if (prompt := token_count.get("prompt")) is not None:
            attributes[LLM_TOKEN_COUNT_PROMPT] = prompt
        if (completion := token_count.get("completion")) is not None:
            attributes[LLM_TOKEN_COUNT_COMPLETION] = completion
        if (total := token_count.get("total")) is not None:
            attributes[LLM_TOKEN_COUNT_TOTAL] = total
        if (prompt_details := token_count.get("prompt_details")) is not None:
            if isinstance(prompt_details, dict):
                if (cache_write := prompt_details.get("cache_write")) is not None:
                    attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE] = cache_write
                if (cache_read := prompt_details.get("cache_read")) is not None:
                    attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] = cache_read
                if (audio := prompt_details.get("audio")) is not None:
                    attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO] = audio
    return attributes


def get_llm_tool_attributes(
    tools: Optional["Sequence[Tool]"],
) -> "Mapping[str, AttributeValue]":
    attributes: Dict[str, AttributeValue] = {}
    if not isinstance(tools, Sequence):
        return {}
    for tool_index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            continue
        if isinstance(tool_json_schema := tool.get("json_schema"), str):
            attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}"] = tool_json_schema
        elif isinstance(tool_json_schema, dict):
            attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_JSON_SCHEMA}"] = _json_serialize(
                tool_json_schema
            )
        if isinstance(tool_name := tool.get("name"), str) and tool_name:
            attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_NAME}"] = tool_name
        if isinstance(tool_description := tool.get("description"), str) and tool_description:
            attributes[f"{LLM_TOOLS}.{tool_index}.{TOOL_DESCRIPTION}"] = tool_description
    return attributes


def get_decision_attributes(
    *,
    provider: Optional[OpenInferenceDecisionProvider] = None,
    system: Optional[OpenInferenceDecisionSystem] = None,
    model_name: Optional[str] = None,
    request_model_name: Optional[str] = None,
    response_model_name: Optional[str] = None,
    token_count: Optional[DecisionTokenCount] = None,
) -> Dict[str, AttributeValue]:
    """Build OpenInference DECISION span attributes.

    A decision model scores or selects among candidate options supplied in the
    request rather than generating text, so decision spans identify the model
    under ``decision.*`` instead of ``llm.*``. The arguments mirror
    :func:`get_llm_attributes` and follow the same rules: ``system`` names the
    decision API ecosystem the call conforms to, ``provider`` names who hosts
    the model, and ``decision.model_name`` is ``model_name``, else
    ``response_model_name``, else ``request_model_name``.
    ``decision.request.model_name`` and ``decision.response.model_name`` are set
    only when those arguments are passed.

    Decision spans have no input or output messages; record the raw request and
    response with ``span.set_input`` / ``span.set_output``.
    """
    return {
        **get_decision_provider_attributes(provider),
        **get_decision_system_attributes(system),
        **get_decision_model_name_attributes(
            model_name or response_model_name or request_model_name
        ),
        **get_decision_request_model_name_attributes(request_model_name),
        **get_decision_response_model_name_attributes(response_model_name),
        **get_decision_token_count_attributes(token_count),
    }


def get_decision_provider_attributes(
    provider: Optional[OpenInferenceDecisionProvider],
) -> "Mapping[str, AttributeValue]":
    # decision.provider shares the llm.provider identifier space, so both enums
    # are well-known here.
    return _get_vendor_attributes(
        DECISION_PROVIDER,
        provider,
        (OpenInferenceDecisionProviderValues, OpenInferenceLLMProviderValues),
    )


def get_decision_system_attributes(
    system: Optional[OpenInferenceDecisionSystem],
) -> "Mapping[str, AttributeValue]":
    return _get_vendor_attributes(
        DECISION_SYSTEM,
        system,
        (OpenInferenceDecisionSystemValues, OpenInferenceLLMSystemValues),
    )


def get_decision_model_name_attributes(
    model_name: Optional[str],
) -> "Mapping[str, AttributeValue]":
    return _get_model_name_attributes(DECISION_MODEL_NAME, model_name)


def get_decision_request_model_name_attributes(
    request_model_name: Optional[str],
) -> "Mapping[str, AttributeValue]":
    return _get_model_name_attributes(DECISION_REQUEST_MODEL_NAME, request_model_name)


def get_decision_response_model_name_attributes(
    response_model_name: Optional[str],
) -> "Mapping[str, AttributeValue]":
    return _get_model_name_attributes(DECISION_RESPONSE_MODEL_NAME, response_model_name)


def get_decision_token_count_attributes(
    token_count: Optional[DecisionTokenCount],
) -> "Mapping[str, AttributeValue]":
    attributes: Dict[str, AttributeValue] = {}
    if isinstance(token_count, dict):
        if (input_tokens := token_count.get("input")) is not None:
            attributes[DECISION_TOKEN_COUNT_INPUT] = input_tokens
        if (output_tokens := token_count.get("output")) is not None:
            attributes[DECISION_TOKEN_COUNT_OUTPUT] = output_tokens
    return attributes


# document attributes
DOCUMENT_CONTENT = DocumentAttributes.DOCUMENT_CONTENT
DOCUMENT_ID = DocumentAttributes.DOCUMENT_ID
DOCUMENT_METADATA = DocumentAttributes.DOCUMENT_METADATA
DOCUMENT_SCORE = DocumentAttributes.DOCUMENT_SCORE

# embedding attributes
EMBEDDING_TEXT = EmbeddingAttributes.EMBEDDING_TEXT
EMBEDDING_VECTOR = EmbeddingAttributes.EMBEDDING_VECTOR

# image attributes
IMAGE_URL = ImageAttributes.IMAGE_URL

# message attributes
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
MESSAGE_TOOL_CALL_ID = MessageAttributes.MESSAGE_TOOL_CALL_ID
MESSAGE_TOOL_CALLS = MessageAttributes.MESSAGE_TOOL_CALLS

# message content attributes
MESSAGE_CONTENT_DATA = MessageContentAttributes.MESSAGE_CONTENT_DATA
MESSAGE_CONTENT_ENCRYPTED_CONTENT = MessageContentAttributes.MESSAGE_CONTENT_ENCRYPTED_CONTENT
MESSAGE_CONTENT_ID = MessageContentAttributes.MESSAGE_CONTENT_ID
MESSAGE_CONTENT_IMAGE = MessageContentAttributes.MESSAGE_CONTENT_IMAGE
MESSAGE_CONTENT_SIGNATURE = MessageContentAttributes.MESSAGE_CONTENT_SIGNATURE
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE

# reranker attributes
RERANKER_INPUT_DOCUMENTS = RerankerAttributes.RERANKER_INPUT_DOCUMENTS
RERANKER_MODEL_NAME = RerankerAttributes.RERANKER_MODEL_NAME
RERANKER_OUTPUT_DOCUMENTS = RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS
RERANKER_QUERY = RerankerAttributes.RERANKER_QUERY
RERANKER_TOP_K = RerankerAttributes.RERANKER_TOP_K


# span attributes
# The DECISION_* keys joined SpanAttributes after semconv 0.1.40. Until the
# minimum semconv version includes them, fall back to the spec's literal keys
# so that importing this module does not require the newer semconv. The table
# is checked against SpanAttributes in the test suite so the two cannot drift;
# delete it (and read SpanAttributes directly) once the pin is bumped.
_DECISION_ATTRIBUTE_FALLBACKS: Dict[str, str] = {
    "DECISION_MODEL_NAME": "decision.model_name",
    "DECISION_PROVIDER": "decision.provider",
    "DECISION_REQUEST_MODEL_NAME": "decision.request.model_name",
    "DECISION_RESPONSE_MODEL_NAME": "decision.response.model_name",
    "DECISION_SYSTEM": "decision.system",
    "DECISION_TOKEN_COUNT_INPUT": "decision.token_count.input",
    "DECISION_TOKEN_COUNT_OUTPUT": "decision.token_count.output",
}


def _decision_attribute(name: str) -> str:
    return str(getattr(SpanAttributes, name, _DECISION_ATTRIBUTE_FALLBACKS[name]))


DECISION_MODEL_NAME = _decision_attribute("DECISION_MODEL_NAME")
DECISION_PROVIDER = _decision_attribute("DECISION_PROVIDER")
DECISION_REQUEST_MODEL_NAME = _decision_attribute("DECISION_REQUEST_MODEL_NAME")
DECISION_RESPONSE_MODEL_NAME = _decision_attribute("DECISION_RESPONSE_MODEL_NAME")
DECISION_SYSTEM = _decision_attribute("DECISION_SYSTEM")
DECISION_TOKEN_COUNT_INPUT = _decision_attribute("DECISION_TOKEN_COUNT_INPUT")
DECISION_TOKEN_COUNT_OUTPUT = _decision_attribute("DECISION_TOKEN_COUNT_OUTPUT")
EMBEDDING_EMBEDDINGS = SpanAttributes.EMBEDDING_EMBEDDINGS
EMBEDDING_MODEL_NAME = SpanAttributes.EMBEDDING_MODEL_NAME
INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_REQUEST_MODEL_NAME = SpanAttributes.LLM_REQUEST_MODEL_NAME
LLM_RESPONSE_MODEL_NAME = SpanAttributes.LLM_RESPONSE_MODEL_NAME
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_SYSTEM = SpanAttributes.LLM_SYSTEM
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ = SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ
LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE = (
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE
)
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
LLM_TOOLS = SpanAttributes.LLM_TOOLS
METADATA = SpanAttributes.METADATA
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
RETRIEVAL_DOCUMENTS = SpanAttributes.RETRIEVAL_DOCUMENTS
SESSION_ID = SpanAttributes.SESSION_ID
TAG_TAGS = SpanAttributes.TAG_TAGS
TOOL_DESCRIPTION = SpanAttributes.TOOL_DESCRIPTION
TOOL_NAME = SpanAttributes.TOOL_NAME
TOOL_PARAMETERS = SpanAttributes.TOOL_PARAMETERS
USER_ID = SpanAttributes.USER_ID

# tool attributes
TOOL_JSON_SCHEMA = ToolAttributes.TOOL_JSON_SCHEMA

# tool call attributes
TOOL_CALL_FUNCTION_ARGUMENTS_JSON = ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON
TOOL_CALL_FUNCTION_NAME = ToolCallAttributes.TOOL_CALL_FUNCTION_NAME
TOOL_CALL_ID = ToolCallAttributes.TOOL_CALL_ID
TOOL_CALL_REASONING_SIGNATURE = ToolCallAttributes.TOOL_CALL_REASONING_SIGNATURE
