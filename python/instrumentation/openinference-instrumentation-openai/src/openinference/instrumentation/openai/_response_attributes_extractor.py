from __future__ import annotations

import base64
import logging
import struct
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    Tuple,
    Type,
)

from opentelemetry.util.types import AttributeValue

from openinference.instrumentation import safe_json_dumps
from openinference.instrumentation.openai._attributes._responses_api import _ResponsesApiAttributes
from openinference.instrumentation.openai._image_utils import image_b64_to_data_url
from openinference.instrumentation.openai._utils import _get_decision_type, _get_openai_version
from openinference.semconv.trace import (
    ChoiceAttributes,
    EmbeddingAttributes,
    ImageAttributes,
    MessageAttributes,
    SpanAttributes,
    ToolCallAttributes,
)

if TYPE_CHECKING:
    from openai.types import Completion, CreateEmbeddingResponse, ImagesResponse
    from openai.types.chat import ChatCompletion
    from openai.types.responses.response import Response

__all__ = ("_ResponseAttributesExtractor",)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class _ResponseAttributesExtractor:
    __slots__ = (
        "_openai",
        "_chat_completion_type",
        "_completion_type",
        "_create_embedding_response_type",
        "_responses_type",
        "_images_response_type",
        "_decision_type",
    )

    def __init__(self, openai: ModuleType) -> None:
        self._openai = openai
        self._chat_completion_type: Type["ChatCompletion"] = openai.types.chat.ChatCompletion
        self._completion_type: Type["Completion"] = openai.types.Completion
        self._responses_type: Type["Response"] = openai.types.responses.response.Response
        self._images_response_type: Type["ImagesResponse"] = openai.types.ImagesResponse
        self._create_embedding_response_type: Type["CreateEmbeddingResponse"] = (
            openai.types.CreateEmbeddingResponse
        )
        # `None` on openai < 3.26.0, which predates the Decisions API.
        self._decision_type: Optional[type] = _get_decision_type(openai)

    def get_attributes_from_response(
        self,
        response: Any,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        if isinstance(response, self._chat_completion_type):
            yield from self._get_attributes_from_chat_completion(
                completion=response,
                request_parameters=request_parameters,
            )
        elif isinstance(response, self._responses_type):
            yield from self._get_attributes_from_responses_response(
                response=response,
                request_parameters=request_parameters,
            )
        elif isinstance(response, self._create_embedding_response_type):
            yield from self._get_attributes_from_create_embedding_response(
                response=response,
            )
        elif isinstance(response, self._completion_type):
            yield from self._get_attributes_from_completion(
                completion=response,
            )
        elif self._decision_type is not None and isinstance(response, self._decision_type):
            yield from self._get_attributes_from_decision(
                decision=response,
            )
        elif isinstance(response, self._images_response_type) or (
            response.__class__.__name__ == "ImagesResponse" and hasattr(response, "data")
        ):
            # Older SDK releases can expose an equivalent ImagesResponse class
            # from a different module. Keep this fallback limited to that
            # explicit class name so paginated responses are not misclassified.
            yield from self._get_attributes_from_images_response(
                response=response,
                request_parameters=request_parameters,
            )

    def _get_attributes_from_decision(
        self,
        decision: object,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        """
        Extract response-side attributes for the Decisions API (`client.decisions.create`).

        The answers themselves are recorded in `output.value` as the response JSON; this adds
        the model that answered and the token usage under `decision.*`. Decision spans have no
        prompt/completion split and no total, so only `usage.input_tokens` and
        `usage.output_tokens` are recorded, and only when the response reports them.

        See https://github.com/Arize-ai/openinference/blob/main/spec/spans/decision.md and
        openai.types.Decision (openai>=3.26.0).
        """
        if isinstance(model := getattr(decision, "model", None), str) and model:
            yield SpanAttributes.DECISION_RESPONSE_MODEL_NAME, model
            # Overrides the requested model recorded from the request parameters, so
            # `decision.model_name` is the most specific identifier available.
            yield SpanAttributes.DECISION_MODEL_NAME, model
        if (usage := getattr(decision, "usage", None)) is not None:
            if isinstance(input_tokens := getattr(usage, "input_tokens", None), int):
                yield SpanAttributes.DECISION_TOKEN_COUNT_INPUT, input_tokens
            if isinstance(output_tokens := getattr(usage, "output_tokens", None), int):
                yield SpanAttributes.DECISION_TOKEN_COUNT_OUTPUT, output_tokens

    def _get_attributes_from_images_response(
        self,
        response: "ImagesResponse",
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        yield from _get_attributes_from_image_usage(getattr(response, "usage", None))
        image_format = getattr(response, "output_format", None) or request_parameters.get(
            "output_format"
        )
        if not (images := getattr(response, "data", None)) or not isinstance(images, Iterable):
            return
        for index, image in enumerate(images):
            image_url = (
                image.get("url") if isinstance(image, Mapping) else getattr(image, "url", None)
            )
            b64_json = (
                image.get("b64_json")
                if isinstance(image, Mapping)
                else getattr(image, "b64_json", None)
            )
            if not image_url and b64_json:
                image_url = image_b64_to_data_url(b64_json, image_format)
            if image_url:
                yield (
                    f"{SpanAttributes.OUTPUT_IMAGES}.{index}.{ImageAttributes.IMAGE_URL}",
                    image_url,
                )

    def _get_attributes_from_responses_response(
        self,
        response: Response,
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        yield from _ResponsesApiAttributes._get_attributes_from_response(
            response, request_parameters=request_parameters
        )

    def _get_attributes_from_chat_completion(
        self,
        completion: "ChatCompletion",
        request_parameters: Mapping[str, Any],
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/chat/chat_completion.py#L40  # noqa: E501
        if model := getattr(completion, "model", None):
            yield SpanAttributes.LLM_MODEL_NAME, model
        if usage := getattr(completion, "usage", None):
            yield from self._get_attributes_from_completion_usage(usage)

        if (choices := getattr(completion, "choices", None)) and isinstance(choices, Iterable):
            for choice in choices:
                if (index := getattr(choice, "index", None)) is None:
                    continue
                if message := getattr(choice, "message", None):
                    for key, value in self._get_attributes_from_chat_completion_message(message):
                        yield f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.{index}.{key}", value
                # Only capture finish_reason for the first choice.
                if index == 0:
                    if (finish_reason := getattr(choice, "finish_reason", None)) is not None:
                        yield SpanAttributes.LLM_FINISH_REASON, finish_reason

    def _get_attributes_from_completion(
        self,
        completion: "Completion",
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/completion.py#L13  # noqa: E501
        if model := getattr(completion, "model", None):
            yield SpanAttributes.LLM_MODEL_NAME, model
        if usage := getattr(completion, "usage", None):
            yield from self._get_attributes_from_completion_usage(usage)

        if (choices := getattr(completion, "choices", None)) and isinstance(choices, Iterable):
            for choice in choices:
                if (index := getattr(choice, "index", None)) is None:
                    continue
                if text := getattr(choice, "text", None):
                    yield (
                        f"{SpanAttributes.LLM_CHOICES}.{index}.{ChoiceAttributes.COMPLETION_TEXT}",
                        text,
                    )
                # Only capture finish_reason for the first choice.
                if index == 0:
                    if (finish_reason := getattr(choice, "finish_reason", None)) is not None:
                        yield SpanAttributes.LLM_FINISH_REASON, finish_reason

    def _get_attributes_from_create_embedding_response(
        self,
        response: "CreateEmbeddingResponse",
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/create_embedding_response.py#L20  # noqa: E501
        if usage := getattr(response, "usage", None):
            yield from self._get_attributes_from_embedding_usage(usage)
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/embedding_create_params.py#L23  # noqa: E501
        if model := getattr(response, "model"):
            yield f"{SpanAttributes.EMBEDDING_MODEL_NAME}", model
        if (data := getattr(response, "data", None)) and isinstance(data, Iterable):
            # Extract embedding vectors using the explicit index from each embedding object
            for embedding_item in data:
                # Use the explicit index field from the API response
                index = getattr(embedding_item, "index", None)
                if index is None:
                    continue

                raw_vector = getattr(embedding_item, "embedding", None)
                if not raw_vector:
                    continue

                vector = None
                # Check if it's a list of floats
                if isinstance(raw_vector, (list, tuple)) and raw_vector:
                    if isinstance(raw_vector[0], (int, float)):
                        vector = list(raw_vector)
                elif isinstance(raw_vector, str) and raw_vector:
                    # Base64-encoded vector (when encoding_format="base64")
                    try:
                        # Decode base64 to float32 array
                        decoded = base64.b64decode(raw_vector)
                        # Unpack as float32 values
                        num_floats = len(decoded) // 4
                        vector = list(struct.unpack(f"{num_floats}f", decoded))
                    except Exception:
                        # If decoding fails, skip this vector
                        continue

                if vector:
                    yield (
                        f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.{index}.{EmbeddingAttributes.EMBEDDING_VECTOR}",
                        vector,
                    )

    def _get_attributes_from_chat_completion_message(
        self,
        message: object,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # openai.types.chat.ChatCompletionMessage
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/chat/chat_completion_message.py#L25  # noqa: E501
        if role := getattr(message, "role", None):
            yield MessageAttributes.MESSAGE_ROLE, role
        if content := getattr(message, "content", None):
            yield MessageAttributes.MESSAGE_CONTENT, content
        if function_call := getattr(message, "function_call", None):
            # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/chat/chat_completion_message.py#L12  # noqa: E501
            if name := getattr(function_call, "name", None):
                yield MessageAttributes.MESSAGE_FUNCTION_CALL_NAME, name
            if arguments := getattr(function_call, "arguments", None):
                yield MessageAttributes.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON, arguments
        if (
            _get_openai_version() >= (1, 1, 0)
            and (tool_calls := getattr(message, "tool_calls", None))
            and isinstance(tool_calls, Iterable)
        ):
            # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/chat/chat_completion_message_tool_call.py#L23  # noqa: E501
            for index, tool_call in enumerate(tool_calls):
                if (tool_call_id := getattr(tool_call, "id", None)) is not None:
                    # https://github.com/openai/openai-python/blob/891e1c17b7fecbae34d1915ba90c15ddece807f9/src/openai/types/chat/chat_completion_message_tool_call.py#L24
                    yield (
                        f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                        f"{ToolCallAttributes.TOOL_CALL_ID}",
                        tool_call_id,
                    )
                if function := getattr(tool_call, "function", None):
                    # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/chat/chat_completion_message_tool_call.py#L10  # noqa: E501
                    if name := getattr(function, "name", None):
                        yield (
                            (
                                f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                                f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
                            ),
                            name,
                        )
                    if arguments := getattr(function, "arguments", None):
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                            arguments,
                        )
                elif custom := getattr(tool_call, "custom", None):
                    # Custom tool calls carry free-form `input` instead of JSON arguments;
                    # record them the way the Responses API path does.
                    if name := getattr(custom, "name", None):
                        yield (
                            (
                                f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                                f"{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"
                            ),
                            name,
                        )
                    if (input_data := getattr(custom, "input", None)) is not None:
                        yield (
                            f"{MessageAttributes.MESSAGE_TOOL_CALLS}.{index}."
                            f"{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                            safe_json_dumps({"input": input_data}),
                        )

    def _get_attributes_from_completion_usage(
        self,
        usage: object,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # openai.types.CompletionUsage
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/completion_usage.py#L8  # noqa: E501
        if (total_tokens := getattr(usage, "total_tokens", None)) is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_TOTAL, total_tokens
        if (prompt_tokens := getattr(usage, "prompt_tokens", None)) is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT, prompt_tokens
        if (completion_tokens := getattr(usage, "completion_tokens", None)) is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, completion_tokens
        if (prompt_completion_tokens := getattr(usage, "prompt_tokens_details", None)) is not None:
            if (
                cached_tokens := getattr(prompt_completion_tokens, "cached_tokens", None)
            ) is not None:
                yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, cached_tokens
            if (
                cache_write_tokens := getattr(prompt_completion_tokens, "cache_write_tokens", None)
            ) is not None:
                yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, cache_write_tokens
            if (
                audio_tokens := getattr(prompt_completion_tokens, "audio_tokens", None)
            ) is not None:
                yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO, audio_tokens
        if (
            completion_completion_tokens := getattr(usage, "completion_tokens_details", None)
        ) is not None:
            if (
                reasoning_tokens := getattr(completion_completion_tokens, "reasoning_tokens", None)
            ) is not None:
                yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING, reasoning_tokens
            if (
                audio_tokens := getattr(completion_completion_tokens, "audio_tokens", None)
            ) is not None:
                yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_AUDIO, audio_tokens

    def _get_attributes_from_embedding_usage(
        self,
        usage: object,
    ) -> Iterator[Tuple[str, AttributeValue]]:
        # openai.types.create_embedding_response.Usage
        # See https://github.com/openai/openai-python/blob/f1c7d714914e3321ca2e72839fe2d132a8646e7f/src/openai/types/create_embedding_response.py#L12  # noqa: E501
        if (total_tokens := getattr(usage, "total_tokens", None)) is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_TOTAL, total_tokens
        if (prompt_tokens := getattr(usage, "prompt_tokens", None)) is not None:
            yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT, prompt_tokens


def _get_attributes_from_image_usage(
    usage: object,
) -> Iterator[Tuple[str, AttributeValue]]:
    if isinstance(total_tokens := getattr(usage, "total_tokens", None), int):
        yield SpanAttributes.LLM_TOKEN_COUNT_TOTAL, total_tokens
    if isinstance(input_tokens := getattr(usage, "input_tokens", None), int):
        yield SpanAttributes.LLM_TOKEN_COUNT_PROMPT, input_tokens
    if isinstance(output_tokens := getattr(usage, "output_tokens", None), int):
        yield SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, output_tokens
