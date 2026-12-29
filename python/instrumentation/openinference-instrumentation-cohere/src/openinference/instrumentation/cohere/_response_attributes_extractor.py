import base64
import logging
import struct
import warnings
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import get_reranker_attributes, safe_json_dumps
from openinference.instrumentation.cohere._request_attributes_extractor import (
    _as_reranker_documents,
    _embed_texts,
    _embedding_text_key,
    _replayable_sequence,
)
from openinference.semconv.trace import (
    EmbeddingAttributes,
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
    ToolCallAttributes,
)

__all__ = ("_ResponseAttributesExtractor",)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _ResponseAttributesExtractor:
    def get_attributes(self, response: Any) -> Iterator[Tuple[str, AttributeValue]]:
        try:
            with warnings.catch_warnings():
                # Pydantic emits serializer warnings for union-typed response fields
                # whose server-sent shape is not an exact match. `warnings=False` on
                # `model_dump_json()` is Pydantic v2 only, so suppress them here to
                # keep instrumentation from polluting the caller's stderr.
                warnings.simplefilter("ignore")
                value = response.model_dump_json(exclude_unset=True)
        except Exception:
            yield SpanAttributes.OUTPUT_VALUE, str(response)
            return
        yield SpanAttributes.OUTPUT_VALUE, value
        yield SpanAttributes.OUTPUT_MIME_TYPE, "application/json"

    def get_extra_attributes(
        self,
        response: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        yield from self._get_attributes_from_usage(getattr(response, "usage", None))
        if message := getattr(response, "message", None):
            for key, value in self._get_attributes_from_response_message(message):
                yield f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0.{key}", value
        if (finish_reason := getattr(response, "finish_reason", None)) is not None:
            yield SpanAttributes.LLM_FINISH_REASON, finish_reason

    def get_attributes_from_embed_response(
        self,
        response: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        yield from self.get_attributes(response)
        if meta := _get_attribute(response, "meta"):
            yield from self._get_attributes_from_usage(meta)

    def get_extra_attribute_groups_from_embed_response(
        self,
        response: Any,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Dict[str, AttributeValue]]:
        """Yield each input's text and vector together, in input order.

        Each pair is one group, so a span that runs out of room keeps or leaves out
        a text and its vector together, rather than texts without their vectors.
        """
        texts = dict(_embed_texts(request_parameters))
        vectors = list(_embedding_vectors(_get_attribute(response, "embeddings")))
        for index in range(max(len(vectors), max(texts, default=-1) + 1)):
            group: Dict[str, AttributeValue] = {}
            if (text := texts.get(index)) is not None:
                group[_embedding_text_key(index)] = text
            if index < len(vectors):
                group[
                    f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.{index}."
                    f"{EmbeddingAttributes.EMBEDDING_VECTOR}"
                ] = vectors[index]
            if group:
                yield group

    def get_extra_attributes_from_rerank_response(
        self,
        response: Any,
        input_documents: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        documents = _replayable_sequence(input_documents)
        if documents is None:
            return
        converted_input_documents = _as_reranker_documents(documents)
        results = _get_attribute(response, "results")
        if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
            return

        output_documents: List[Any] = []
        for result in results:
            index = _get_attribute(result, "index")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= len(converted_input_documents)
            ):
                continue
            document = dict(converted_input_documents[index])
            score = _get_attribute(result, "relevance_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                document["score"] = float(score)
            output_documents.append(document)

        yield from get_reranker_attributes(output_documents=output_documents).items()

    def _get_attributes_from_response_message(
        self,
        message: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if role := getattr(message, "role", None):
            yield MessageAttributes.MESSAGE_ROLE, role
        if (content := getattr(message, "content", None)) is not None:
            yield from _get_attributes_from_content(content)
        if (tool_calls := getattr(message, "tool_calls", None)) and isinstance(
            tool_calls, Iterable
        ):
            for index, tool_call in enumerate(tool_calls):
                if (tool_call_id := getattr(tool_call, "id", None)) is not None:
                    yield (
                        f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                        f"{ToolCallAttributes.TOOL_CALL_ID}",
                        tool_call_id,
                    )
                if function := getattr(tool_call, "function", None):
                    if name := getattr(function, "name", None):
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}",
                            name,
                        )
                    if (arguments := getattr(function, "arguments", None)) is not None:
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                            arguments if isinstance(arguments, str) else safe_json_dumps(arguments),
                        )

    def _get_attributes_from_usage(
        self,
        usage: Any,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # Cohere nests token counts under ``usage.tokens``. Embed responses carry no
        # ``meta.tokens`` and report the count only under ``meta.billed_units``.
        tokens = getattr(usage, "tokens", None) or getattr(usage, "billed_units", None)
        if tokens is None:
            return
        prompt_tokens = getattr(tokens, "input_tokens", None)
        completion_tokens = getattr(tokens, "output_tokens", None)
        if prompt_tokens is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT, int(prompt_tokens)
        if completion_tokens is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, int(completion_tokens)
        if prompt_tokens is not None or completion_tokens is not None:
            yield (
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL,
                int(prompt_tokens or 0) + int(completion_tokens or 0),
            )
        # Prompt tokens served from Cohere's inference cache (a float in the SDK).
        if (cached_tokens := getattr(usage, "cached_tokens", None)) is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, int(cached_tokens)


def _get_attributes_from_content(content: Any) -> Iterator[Tuple[str, AttributeValue]]:
    """Yield the content of an assistant message.

    Reasoning models return ``thinking`` blocks ahead of the ``text`` block. When one
    is present, the blocks are emitted as ordered reasoning and text content items;
    otherwise the plain ``message.content`` form is kept.
    """
    if not isinstance(content, list) or not any(
        _get_attribute(item, "thinking") for item in content
    ):
        if text := _content_text(content):
            yield MessageAttributes.MESSAGE_CONTENT, text
        return
    index = 0
    for item in content:
        if thinking := _get_attribute(item, "thinking"):
            content_type, text = "reasoning", thinking
        elif text := _get_attribute(item, "text"):
            content_type = "text"
        else:
            continue
        prefix = f"{MessageAttributes.MESSAGE_CONTENTS}.{index}"
        yield f"{prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", content_type
        yield f"{prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}", text
        index += 1


def _content_text(content: Any) -> str:
    """Collapse Cohere content (a string or a list of typed blocks) into a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            text = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
            if text:
                parts.append(text)
        return "".join(parts)
    return ""


def _get_attribute(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _embedding_vectors(embeddings: Any) -> Iterator[Sequence[float]]:
    """Return Cohere vectors as floats, preferring its lossless response formats."""
    if embeddings is None:
        return

    float_vectors = _get_attribute(embeddings, "float_") or _get_attribute(embeddings, "float")
    if float_vectors is not None:
        yield from _numeric_vectors(float_vectors)
        return

    if base64_vectors := _get_attribute(embeddings, "base64"):
        for encoded_vector in base64_vectors:
            if not isinstance(encoded_vector, str):
                continue
            try:
                raw_vector = base64.b64decode(encoded_vector, validate=True)
                if not raw_vector or len(raw_vector) % 4:
                    continue
                size = len(raw_vector) // 4
                yield struct.unpack(f"<{size}f", raw_vector)
            except (ValueError, struct.error):
                logger.exception("Failed to decode a base64 Cohere embedding")
        return

    # Quantized responses are still embedding vectors. Converting their numeric
    # components to floats keeps the semantic-convention value type consistent.
    for embedding_type in ("int8", "uint8", "binary", "ubinary"):
        if vectors := _get_attribute(embeddings, embedding_type):
            yield from _numeric_vectors(vectors)
            return


def _numeric_vectors(vectors: Any) -> Iterator[Sequence[float]]:
    if not isinstance(vectors, Sequence) or isinstance(vectors, (str, bytes)):
        return
    for vector in vectors:
        if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
            continue
        try:
            yield tuple(float(component) for component in vector)
        except (TypeError, ValueError):
            logger.exception("Failed to convert a Cohere embedding to floats")
