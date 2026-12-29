import type { Attributes, AttributeValue } from "@opentelemetry/api";
import { diag } from "@opentelemetry/api";
import { isAttributeValue } from "@opentelemetry/core";
import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";

import {
  getDecisionAttributes,
  getInputAttributes,
  getOutputAttributes,
  isObjectWithStringKeys,
  isRecord,
  isString,
  safelyJSONParse,
  safelyJSONStringify,
  withSafety,
} from "@arizeai/openinference-core";
import { convertGenAISpanAttributesToOpenInferenceSpanAttributes } from "@arizeai/openinference-genai";
import {
  MimeType,
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import {
  EveOperationNameToSpanKindMap,
  GenAIAgentIdentityAttributes,
  GenAIOperationNameToSpanKindMap,
  VercelSDKFunctionNameToSpanKindMap,
} from "./constants.js";
import type { OpenInferenceIOConventionKey, SpanFilter } from "./types.js";
import { isArrayOfObjects, isStringArray } from "./typeUtils.js";
import { VercelAISemanticConventions } from "./VercelAISemanticConventions.js";

const onErrorCallback = (attributeType: string) => (error: unknown) => {
  diag.warn(
    `Unable to get OpenInference ${attributeType} attributes from AI attributes falling back to null: ${String(error)}`,
  );
};

/**
 * Gets the Vercel function name from the operation.name attribute
 * @param operationName - the operation name of the span
 * Operation names are set on Vercel spans as under the operation.name attribute with the
 * @example ai.generateText.doGenerate <functionId>
 * @returns the Vercel function name from the operation name or undefined if not found
 */
const getVercelFunctionNameFromOperationName = (operationName: string): string | undefined => {
  return operationName.split(" ")[0];
};

/**
 * Gets the OpenInference span kind that corresponds to the Vercel operation name.
 * This is more specific than the gen_ai.* operation detection.
 * @param attributes - The attributes of the span
 * @returns the OpenInference span kind associated with the attributes or undefined if not found
 */
const getOISpanKindFromAttributes = (
  attributes: Attributes,
): OpenInferenceSpanKind | string | undefined => {
  // If the span kind is already set, just use it
  const existingOISpanKind = attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND];
  if (existingOISpanKind != null && typeof existingOISpanKind === "string") {
    return existingOISpanKind;
  }
  const hasAgentIdentity = GenAIAgentIdentityAttributes.some((key) => attributes[key] != null);
  const maybeOperationName = attributes["operation.name"];
  if (typeof maybeOperationName === "string") {
    const maybeFunctionName = getVercelFunctionNameFromOperationName(maybeOperationName);
    if (maybeFunctionName != null) {
      const spanKind =
        VercelSDKFunctionNameToSpanKindMap.get(maybeFunctionName) ??
        (hasAgentIdentity ? undefined : EveOperationNameToSpanKindMap.get(maybeFunctionName));
      if (spanKind != null) {
        return spanKind;
      }
    }
  }

  const maybeGenAIOperationName = attributes["gen_ai.operation.name"];

  // eve 0.76+ sets operation.name and gen_ai.operation.name to "workflow" on its control-flow
  // spans and keeps the span name (e.g. agent.step) under resource.name. Only that shape is
  // matched here, so every other span classifies as it did before.
  const maybeResourceName = attributes["resource.name"];
  if (
    typeof maybeResourceName === "string" &&
    !hasAgentIdentity &&
    maybeGenAIOperationName === "workflow"
  ) {
    const spanKind = EveOperationNameToSpanKindMap.get(maybeResourceName);
    if (spanKind != null) {
      return spanKind;
    }
  }

  if (typeof maybeGenAIOperationName === "string") {
    return GenAIOperationNameToSpanKindMap.get(maybeGenAIOperationName);
  }
  return undefined;
};

/**
 * {@link getOISpanKindFromAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetOISpanKindFromAttributes = withSafety({
  fn: getOISpanKindFromAttributes,
  onError: onErrorCallback("span kind"),
});

/**
 * Takes the attributes from the span and accumulates the attributes that are prefixed with "ai.settings" to be used as the invocation parameters
 * This is a fallback if gen_ai.* invocation parameters are not present.
 * @param attributes the initial attributes of the span
 * @returns the OpenInference attributes associated with the invocation parameters
 */
const getInvocationParamAttributes = (attributes: Attributes) => {
  const settingAttributeKeys = Object.keys(attributes).filter((key) => {
    if (!key.startsWith(`${VercelAISemanticConventions.SETTINGS}.`)) {
      return false;
    }
    return key.split(".").length === 3;
  });
  if (settingAttributeKeys.length === 0) {
    return null;
  }
  const settingAttributes = settingAttributeKeys.reduce<Attributes>((acc, key) => {
    const keyParts = key.split(".");
    const paramKey = keyParts[keyParts.length - 1];
    acc[paramKey] = attributes[key];
    return acc;
  }, {});

  return {
    [SemanticConventions.LLM_INVOCATION_PARAMETERS]:
      safelyJSONStringify(settingAttributes) ?? undefined,
  };
};

/**
 * {@link getInvocationParamAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetInvocationParamAttributes = withSafety({
  fn: getInvocationParamAttributes,
  onError: onErrorCallback("invocation parameters"),
});

/**
 * Determines whether the value is a valid JSON string
 * @param value the value to check
 * @returns whether the value is a valid JSON string
 */
const isValidJsonString = (value?: AttributeValue) => {
  if (typeof value !== "string") {
    return false;
  }
  const parsed = safelyJSONParse(value);
  return typeof parsed === "object" && parsed !== null;
};

/**
 * Gets the mime type of the attribute value
 * @param value the attribute value to check
 * @returns the mime type of the value
 */
const getMimeTypeFromValue = (value?: AttributeValue) => {
  if (isValidJsonString(value)) {
    return MimeType.JSON;
  }
  return MimeType.TEXT;
};

/**
 * Gets OpenInference attributes associated with the IO
 * @param object.attributeValue the IO attribute value set by Vercel
 * @param object.OpenInferenceSemanticConventionKey the corresponding OpenInference semantic convention
 * @returns the OpenInference attributes associated with the IO value
 */
const getIOValueAttributes = ({
  attributeValue,
  OpenInferenceSemanticConventionKey,
}: {
  attributeValue?: AttributeValue;
  OpenInferenceSemanticConventionKey: OpenInferenceIOConventionKey;
}) => {
  const mimeTypeSemanticConvention =
    OpenInferenceSemanticConventionKey === SemanticConventions.INPUT_VALUE
      ? SemanticConventions.INPUT_MIME_TYPE
      : SemanticConventions.OUTPUT_MIME_TYPE;
  return {
    [OpenInferenceSemanticConventionKey]: attributeValue,
    [mimeTypeSemanticConvention]: getMimeTypeFromValue(attributeValue),
  };
};

/**
 * {@link getIOValueAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetIOValueAttributes = withSafety({
  fn: getIOValueAttributes,
  onError: onErrorCallback("input / output"),
});

/**
 * Formats an embedding attribute value (i.e., embedding text or vector) into the expected format
 * Vercel embedding vector attributes are stringified arrays, however, the OpenInference spec expects them to be un-stringified arrays
 * @param value the value to format (either embedding text or vector)
 * @returns the formatted value or the original value if it is not a string or cannot be parsed
 */
const formatEmbeddingValue = (value: AttributeValue) => {
  if (typeof value !== "string") {
    return value;
  }
  const parsedValue = safelyJSONParse(value);
  if (isAttributeValue(parsedValue) && parsedValue !== null) {
    return parsedValue;
  }
  return value;
};

/**
 * Takes the Vercel embedding attribute value and returns the OpenInference attributes
 * @param attributes the span attributes
 * @param spanKind the span kind
 * @returns the OpenInference attributes associated with the embedding
 */
const getEmbeddingAttributes = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes | null => {
  // Only process embeddings for EMBEDDING spans
  if (spanKind !== OpenInferenceSpanKind.EMBEDDING) {
    return null;
  }

  const EMBEDDING_PREFIX = SemanticConventions.EMBEDDING_EMBEDDINGS;
  const result: Attributes = {};

  // Handle single embedding text (ai.value)
  const embeddingText = attributes[VercelAISemanticConventions.EMBEDDING_TEXT];
  if (embeddingText != null) {
    if (typeof embeddingText === "string") {
      result[`${EMBEDDING_PREFIX}.0.${SemanticConventions.EMBEDDING_TEXT}`] =
        formatEmbeddingValue(embeddingText);
    }
  }

  // Handle multiple embedding texts (ai.values)
  const embeddingTexts = attributes[VercelAISemanticConventions.EMBEDDING_TEXTS];
  if (isStringArray(embeddingTexts)) {
    embeddingTexts.forEach((text, index) => {
      result[`${EMBEDDING_PREFIX}.${index}.${SemanticConventions.EMBEDDING_TEXT}`] =
        formatEmbeddingValue(text);
    });
  }

  // Handle single embedding vector (ai.embedding)
  const embeddingVector = attributes[VercelAISemanticConventions.EMBEDDING_VECTOR];
  if (embeddingVector != null) {
    if (typeof embeddingVector === "string") {
      result[`${EMBEDDING_PREFIX}.0.${SemanticConventions.EMBEDDING_VECTOR}`] =
        formatEmbeddingValue(embeddingVector);
    }
  }

  // Handle multiple embedding vectors (ai.embeddings)
  const embeddingVectors = attributes[VercelAISemanticConventions.EMBEDDING_VECTORS];
  if (isStringArray(embeddingVectors)) {
    embeddingVectors.forEach((vector, index) => {
      result[`${EMBEDDING_PREFIX}.${index}.${SemanticConventions.EMBEDDING_VECTOR}`] =
        formatEmbeddingValue(vector);
    });
  }

  return Object.keys(result).length > 0 ? result : null;
};

/**
 * {@link getEmbeddingAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetEmbeddingAttributes = withSafety({
  fn: getEmbeddingAttributes,
  onError: onErrorCallback("embedding"),
});

/** The `type` values of the content parts in `ai.prompt.messages` that are tool calls. */
const TOOL_CALL_CONTENT_TYPES = new Set(["tool-call", "tool_call"]);

/** The `type` values of an AI SDK tool result `output` whose `value` is the tool's output. */
const TOOL_RESULT_OUTPUT_VALUE_TYPES = new Set(["text", "json", "error-text", "error-json"]);

/**
 * Unwraps the `output` of an AI SDK tool result part, such as `{ type: "text", value: "sunny" }`,
 * the way `@ai-sdk/otel` does for `gen_ai.input.messages`, so that `ai.prompt.messages` and
 * `gen_ai.input.messages` give the same tool message content. An `execution-denied` output becomes
 * `{ denied, reason }`. Any other value, such as a plain object or string, is returned unchanged.
 * @param output the `output` of a tool result part
 * @returns the tool's output value
 */
const getToolResultOutputValue = (output: unknown): unknown => {
  if (!isRecord(output) || !isString(output.type)) {
    return output;
  }
  if (TOOL_RESULT_OUTPUT_VALUE_TYPES.has(output.type) && "value" in output) {
    return output.value;
  }
  if (output.type === "execution-denied") {
    return { denied: true, reason: output.reason };
  }
  return output;
};

/**
 * Gets the tool call attributes of one tool call content part of an `ai.prompt.messages` message.
 * @param params.toolCallPrefix the `llm.input_messages.<i>.message.tool_calls.<j>` prefix of the tool call
 * @param params.content the tool call content part
 * @returns the `tool_call.id`, `tool_call.function.name` and `tool_call.function.arguments` attributes
 */
const getPromptToolCallAttributes = ({
  toolCallPrefix,
  content,
}: {
  toolCallPrefix: string;
  content: Record<string, unknown>;
}): Attributes => {
  // prefer the input property over the args property
  // newer versions of ai-sdk use the input property instead of the args property
  const TOOL_CALL_ARGS =
    content.input != null ? content.input : content.args != null ? content.args : undefined;
  // Do not double-stringify the tool call arguments
  const TOOL_CALL_ARGS_JSON =
    typeof TOOL_CALL_ARGS === "string"
      ? TOOL_CALL_ARGS
      : TOOL_CALL_ARGS != null
        ? (safelyJSONStringify(TOOL_CALL_ARGS) ?? undefined)
        : undefined;
  return {
    [`${toolCallPrefix}.${SemanticConventions.TOOL_CALL_ID}`]:
      typeof content.toolCallId === "string" ? content.toolCallId : undefined,
    [`${toolCallPrefix}.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]:
      typeof content.toolName === "string" ? content.toolName : undefined,
    [`${toolCallPrefix}.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
      TOOL_CALL_ARGS_JSON,
  };
};

/**
 * Gets the input_messages OpenInference attributes from ai.prompt.messages
 * @param promptMessages the attribute value of the Vercel prompt messages
 * @returns input_messages attributes
 */
const getInputMessageAttributes = (promptMessages?: AttributeValue) => {
  if (typeof promptMessages !== "string") {
    return null;
  }

  const messages = safelyJSONParse(promptMessages);

  if (!isArrayOfObjects(messages)) {
    return null;
  }

  // Track the output message index separately since tool messages with multiple results
  // get expanded into multiple OpenInference messages
  let outputMessageIndex = 0;

  return messages.reduce((acc: Attributes, message) => {
    if (message.role === "tool") {
      const contentArray: unknown[] = Array.isArray(message.content)
        ? message.content
        : message.content
          ? [message.content]
          : [];

      // Per OpenInference spec, each tool result should be a separate message with:
      // - message.role: "tool"
      // - message.content: the result content
      // - message.tool_call_id: linking back to the original tool call
      // When Vercel sends multiple tool results in one message, we expand them.
      const toolResultAttributes = contentArray.reduce<Attributes>((toolAcc, content) => {
        if (typeof content !== "object" || content === null) {
          // bail out if the content is not an object
          return toolAcc;
        }
        if (!("output" in content) && !("result" in content)) {
          // bail out if the content does not have an output or result property
          return toolAcc;
        }
        const MESSAGE_PREFIX = `${SemanticConventions.LLM_INPUT_MESSAGES}.${outputMessageIndex}`;
        outputMessageIndex++;

        // Extract tool output from various possible formats:
        // 1. Newer AI SDK versions (v6, v7): content.output, a { type, value } wrapper around the output
        // 2. Legacy format: content.result
        const TOOL_OUTPUT =
          "output" in content
            ? getToolResultOutputValue(content.output)
            : "result" in content
              ? content.result
              : undefined;
        const TOOL_OUTPUT_JSON =
          typeof TOOL_OUTPUT === "string"
            ? TOOL_OUTPUT
            : TOOL_OUTPUT != null
              ? (safelyJSONStringify(TOOL_OUTPUT) ?? undefined)
              : undefined;
        const TOOL_CALL_ID =
          "toolCallId" in content && typeof content.toolCallId === "string"
            ? content.toolCallId
            : undefined;
        return {
          ...toolAcc,
          [`${MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_ROLE}`]: "tool",
          [`${MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_CONTENT}`]: TOOL_OUTPUT_JSON,
          [`${MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]: TOOL_CALL_ID,
        };
      }, {});

      return {
        ...acc,
        ...toolResultAttributes,
      };
    }

    const MESSAGE_PREFIX = `${SemanticConventions.LLM_INPUT_MESSAGES}.${outputMessageIndex}`;
    outputMessageIndex++;

    if (isArrayOfObjects(message.content)) {
      // Tool calls are numbered on their own, so a tool call after a text part is still tool_calls.0
      let toolCallIndex = 0;
      const messageAttributes = message.content.reduce((acc: Attributes, content, contentIndex) => {
        const CONTENTS_PREFIX = `${MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_CONTENTS}.${contentIndex}`;
        const contentAttributes: Attributes = {
          ...acc,
          [`${CONTENTS_PREFIX}.${SemanticConventions.MESSAGE_CONTENT_TYPE}`]:
            typeof content.type === "string" ? content.type : undefined,
          [`${CONTENTS_PREFIX}.${SemanticConventions.MESSAGE_CONTENT_TEXT}`]:
            typeof content.text === "string" ? content.text : undefined,
          [`${CONTENTS_PREFIX}.${SemanticConventions.MESSAGE_CONTENT_IMAGE}`]:
            typeof content.image === "string" ? content.image : undefined,
        };
        const isToolCall = isString(content.type) && TOOL_CALL_CONTENT_TYPES.has(content.type);
        if (!isToolCall) {
          return contentAttributes;
        }
        const toolCallPrefix = `${MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_TOOL_CALLS}.${toolCallIndex}`;
        toolCallIndex++;
        return {
          ...contentAttributes,
          ...getPromptToolCallAttributes({ toolCallPrefix, content }),
        };
      }, {});
      acc = {
        ...acc,
        ...messageAttributes,
      };
    } else if (typeof message.content === "string") {
      acc[`${MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_CONTENT}`] = message.content;
    }
    acc[`${MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_ROLE}`] =
      typeof message.role === "string" ? message.role : undefined;
    return acc;
  }, {});
};

/**
 * {@link getInputMessageAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetInputMessageAttributes = withSafety({
  fn: getInputMessageAttributes,
  onError: onErrorCallback("input message"),
});

/**
 * Extracts messages from a prompt value and returns llm.input_messages attributes.
 * The Vercel AI SDK sets `ai.prompt` on top level spans as a JSON string containing
 * the full prompt object (e.g., { messages: [...], system: "..." }).
 * This function parses the prompt, extracts messages, and converts them to
 * OpenInference llm.input_messages format.
 * @param promptValue the ai.prompt attribute value
 * @returns llm.input_messages attributes or null if messages cannot be extracted
 */
const getInputMessagesFromPrompt = (promptValue?: AttributeValue) => {
  if (typeof promptValue !== "string") {
    return null;
  }

  const parsed = safelyJSONParse(promptValue);
  // If the prompt itself is an array of messages, use it directly
  if (Array.isArray(parsed)) {
    return getInputMessageAttributes(promptValue);
  }

  if (!isObjectWithStringKeys(parsed)) {
    return null;
  }

  const prompt = parsed;
  const messagesArray: unknown[] = [];

  // Prepend system message if present at the top level
  if (typeof prompt.system === "string") {
    messagesArray.push({ role: "system", content: prompt.system });
  }

  // Extract the messages array
  if (Array.isArray(prompt.messages)) {
    messagesArray.push(...prompt.messages);
  }

  if (messagesArray.length === 0) {
    return null;
  }

  return getInputMessageAttributes(JSON.stringify(messagesArray));
};

/**
 * {@link getInputMessagesFromPrompt} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetInputMessagesFromPrompt = withSafety({
  fn: getInputMessagesFromPrompt,
  onError: onErrorCallback("input messages from prompt"),
});

/**
 * Gets the output_messages tool_call OpenInference attributes
 * @param toolCalls the attribute value of the Vercel ai.response.toolCalls
 * @returns output_messages tool_call attributes
 */
const getToolCallMessageAttributes = (toolCalls?: AttributeValue) => {
  if (typeof toolCalls !== "string") {
    return null;
  }

  const parsedToolCalls = safelyJSONParse(toolCalls);

  if (!isArrayOfObjects(parsedToolCalls)) {
    return null;
  }

  const OUTPUT_MESSAGE_PREFIX = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0`;
  return {
    [`${OUTPUT_MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_ROLE}`]: "assistant",
    ...parsedToolCalls.reduce((acc: Attributes, toolCall, index) => {
      const TOOL_CALL_PREFIX = `${OUTPUT_MESSAGE_PREFIX}.${SemanticConventions.MESSAGE_TOOL_CALLS}.${index}`;
      // newer versions of Vercel use the input property instead of the args property
      const toolCallArgsJSON =
        toolCall.args != null
          ? safelyJSONStringify(toolCall.args)
          : toolCall.input != null
            ? safelyJSONStringify(toolCall.input)
            : undefined;
      return {
        ...acc,
        [`${TOOL_CALL_PREFIX}.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]: isAttributeValue(
          toolCall.toolName,
        )
          ? toolCall.toolName
          : undefined,
        [`${TOOL_CALL_PREFIX}.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
          toolCallArgsJSON != null ? toolCallArgsJSON : undefined,
        [`${TOOL_CALL_PREFIX}.${SemanticConventions.TOOL_CALL_ID}`]:
          typeof toolCall.toolCallId === "string" ? toolCall.toolCallId : undefined,
      };
    }, {}),
  };
};

/**
 * {@link getToolCallMessageAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetToolCallMessageAttributes = withSafety({
  fn: getToolCallMessageAttributes,
  onError: onErrorCallback("tool call"),
});

/**
 * Gets the OpenInference metadata attributes from ai.telemetry.metadata.*
 * Both vercel and OpenInference attach metadata attributes to spans in a flat structure
 * @example Vercel: ai.telemetry.metadata.<metadataKey>
 * @example OpenInference: metadata.<metadataKey>
 * @param attributes the initial attributes of the span
 * @returns the OpenInference metadata attributes
 */
const getMetadataAttributes = (attributes: Attributes) => {
  const metadataAttributeKeys = Object.keys(attributes)
    .filter((key) => key.startsWith(VercelAISemanticConventions.METADATA))
    .map((key) => ({ key: key.split(".")[3], value: attributes[key] }));
  if (metadataAttributeKeys.length === 0) {
    return null;
  }
  return metadataAttributeKeys.reduce((acc, { key, value }) => {
    return key != null
      ? {
          ...acc,
          [`${SemanticConventions.METADATA}.${key}`]: value,
        }
      : acc;
  }, {});
};

/**
 * {@link getMetadataAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetMetadataAttributes = withSafety({
  fn: getMetadataAttributes,
  onError: onErrorCallback("metadata"),
});

/**
 * Gets OpenInference metadata attributes from AI SDK v7 runtime context attributes.
 * @param attributes the initial attributes of the span
 * @returns the OpenInference metadata attributes
 */
const getSettingsContextAttributes = (attributes: Attributes) => {
  const contextPrefix = `${VercelAISemanticConventions.SETTINGS}.context.`;
  const contextAttributeKeys = Object.keys(attributes)
    .filter((key) => key.startsWith(contextPrefix))
    .map((key) => ({ key: key.slice(contextPrefix.length), value: attributes[key] }));

  if (contextAttributeKeys.length === 0) {
    return null;
  }

  return contextAttributeKeys.reduce((acc, { key, value }) => {
    return key.length > 0
      ? {
          ...acc,
          [`${SemanticConventions.METADATA}.${key}`]: value,
        }
      : acc;
  }, {});
};

const safelyGetSettingsContextAttributes = withSafety({
  fn: getSettingsContextAttributes,
  onError: onErrorCallback("settings context"),
});

/**
 * Gets the tool call span attributes for TOOL spans
 * @param attributes the span attributes
 * @param spanKind the span kind
 * @returns the OpenInference tool attributes
 */
const getToolCallSpanAttributes = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes | null => {
  if (spanKind !== OpenInferenceSpanKind.TOOL) {
    return null;
  }

  const result: Attributes = {};

  const toolCallId = attributes[VercelAISemanticConventions.TOOL_CALL_ID];
  if (typeof toolCallId === "string") {
    result[SemanticConventions.TOOL_CALL_ID] = toolCallId;
  }

  const toolCallName = attributes[VercelAISemanticConventions.TOOL_CALL_NAME];
  if (typeof toolCallName === "string") {
    result[SemanticConventions.TOOL_NAME] = toolCallName;
  }

  const toolCallArgs = attributes[VercelAISemanticConventions.TOOL_CALL_ARGS];
  if (toolCallArgs != null) {
    result[SemanticConventions.TOOL_PARAMETERS] = toolCallArgs;
    // For tool spans, also set input value
    result[SemanticConventions.INPUT_VALUE] = toolCallArgs;
    result[SemanticConventions.INPUT_MIME_TYPE] = getMimeTypeFromValue(toolCallArgs);
  }

  const toolCallResult = attributes[VercelAISemanticConventions.TOOL_CALL_RESULT];
  if (toolCallResult != null) {
    result[SemanticConventions.OUTPUT_VALUE] = toolCallResult;
    result[SemanticConventions.OUTPUT_MIME_TYPE] = getMimeTypeFromValue(toolCallResult);
  }

  return Object.keys(result).length > 0 ? result : null;
};

/**
 * {@link getToolCallSpanAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetToolCallSpanAttributes = withSafety({
  fn: getToolCallSpanAttributes,
  onError: onErrorCallback("tool call span"),
});

/**
 * Gets streaming performance metrics and stores them as metadata
 * These are Vercel-specific metrics not part of OpenInference spec
 * @param attributes the span attributes
 * @returns metadata attributes for streaming metrics
 */
const getStreamingMetrics = (attributes: Attributes): Attributes | null => {
  const result: Attributes = {};

  const msToFirstChunk = attributes[VercelAISemanticConventions.RESPONSE_MS_TO_FIRST_CHUNK];
  if (typeof msToFirstChunk === "number") {
    result[`${SemanticConventions.METADATA}.ai.response.msToFirstChunk`] = msToFirstChunk;
  }

  const msToFinish = attributes[VercelAISemanticConventions.RESPONSE_MS_TO_FINISH];
  if (typeof msToFinish === "number") {
    result[`${SemanticConventions.METADATA}.ai.response.msToFinish`] = msToFinish;
  }

  const avgTokensPerSec =
    attributes[VercelAISemanticConventions.RESPONSE_AVG_OUTPUT_TOKENS_PER_SECOND];
  if (typeof avgTokensPerSec === "number") {
    result[`${SemanticConventions.METADATA}.ai.response.avgOutputTokensPerSecond`] =
      avgTokensPerSec;
  }

  return Object.keys(result).length > 0 ? result : null;
};

/**
 * {@link getStreamingMetrics} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetStreamingMetrics = withSafety({
  fn: getStreamingMetrics,
  onError: onErrorCallback("streaming metrics"),
});

/**
 * Gets input/output value attributes from Vercel-specific attributes
 * @param attributes the span attributes
 * @param spanKind the span kind
 * @returns the OpenInference IO attributes
 */
const getVercelIOAttributes = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes | null => {
  // Tool spans have their own IO handling
  if (spanKind === OpenInferenceSpanKind.TOOL) {
    return null;
  }

  const result: Attributes = {};

  // Input from ai.prompt (simple prompt string)
  const prompt = attributes[VercelAISemanticConventions.PROMPT];
  if (typeof prompt === "string") {
    const ioAttrs = safelyGetIOValueAttributes({
      attributeValue: prompt,
      OpenInferenceSemanticConventionKey: SemanticConventions.INPUT_VALUE,
    });
    if (ioAttrs) {
      Object.assign(result, ioAttrs);
    }
  }

  // Output from ai.response.text
  const responseText = attributes[VercelAISemanticConventions.RESPONSE_TEXT];
  if (typeof responseText === "string") {
    const ioAttrs = safelyGetIOValueAttributes({
      attributeValue: responseText,
      OpenInferenceSemanticConventionKey: SemanticConventions.OUTPUT_VALUE,
    });
    if (ioAttrs) {
      Object.assign(result, ioAttrs);
    }
  }

  // Output from ai.response.object (for generateObject)
  const responseObject = attributes[VercelAISemanticConventions.RESPONSE_OBJECT];
  if (typeof responseObject === "string" && !result[SemanticConventions.OUTPUT_VALUE]) {
    const ioAttrs = safelyGetIOValueAttributes({
      attributeValue: responseObject,
      OpenInferenceSemanticConventionKey: SemanticConventions.OUTPUT_VALUE,
    });
    if (ioAttrs) {
      Object.assign(result, ioAttrs);
    }
  }

  return Object.keys(result).length > 0 ? result : null;
};

/**
 * {@link getVercelIOAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetVercelIOAttributes = withSafety({
  fn: getVercelIOAttributes,
  onError: onErrorCallback("Vercel IO"),
});

/**
 * Gets the OpenInference finish reason from Vercel's response attributes.
 * @param attributes the span attributes
 * @returns the finish reason attribute, or null when it is unavailable
 */
const getFinishReasonAttribute = (attributes: Attributes): Attributes | null => {
  const finishReason = attributes[VercelAISemanticConventions.RESPONSE_FINISH_REASON];
  if (typeof finishReason !== "string") {
    return null;
  }
  return { [SemanticConventions.LLM_FINISH_REASON]: finishReason };
};

/**
 * {@link getFinishReasonAttribute} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetFinishReasonAttribute = withSafety({
  fn: getFinishReasonAttribute,
  onError: onErrorCallback("finish reason"),
});

/**
 * Gets model name from Vercel attributes when gen_ai.* attributes are not present
 * @param attributes the span attributes
 * @param spanKind the span kind
 * @returns the model name attribute
 */
const getModelNameAttribute = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes | null => {
  const modelId = attributes[VercelAISemanticConventions.MODEL_ID];
  if (typeof modelId !== "string") {
    return null;
  }

  const modelSemanticConvention =
    spanKind === OpenInferenceSpanKind.EMBEDDING
      ? SemanticConventions.EMBEDDING_MODEL_NAME
      : SemanticConventions.LLM_MODEL_NAME;

  return {
    [modelSemanticConvention]: modelId,
  };
};

/**
 * {@link getModelNameAttribute} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetModelNameAttribute = withSafety({
  fn: getModelNameAttribute,
  onError: onErrorCallback("model name"),
});

/**
 * Gets a model name from GenAI model attributes using the OpenInference key for the span kind.
 * @param attributes the span attributes
 * @param spanKind the OpenInference span kind
 * @returns the model name attribute for the span kind
 */
const getGenAIModelNameAttribute = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes | null => {
  const requestModel = attributes["gen_ai.request.model"];
  const responseModel = attributes["gen_ai.response.model"];
  const modelName = typeof responseModel === "string" ? responseModel : requestModel;

  if (typeof modelName !== "string") {
    return null;
  }

  if (spanKind === OpenInferenceSpanKind.EMBEDDING) {
    return { [SemanticConventions.EMBEDDING_MODEL_NAME]: modelName };
  }
  if (spanKind === OpenInferenceSpanKind.RERANKER) {
    return { [SemanticConventions.RERANKER_MODEL_NAME]: modelName };
  }
  if (spanKind === OpenInferenceSpanKind.LLM || spanKind === OpenInferenceSpanKind.AGENT) {
    return { [SemanticConventions.LLM_MODEL_NAME]: modelName };
  }

  return null;
};

const safelyGetGenAIModelNameAttribute = withSafety({
  fn: getGenAIModelNameAttribute,
  onError: onErrorCallback("gen_ai model name"),
});

const getGenAIMessageContent = (value: unknown): string | undefined => {
  if (typeof value === "string") {
    return value;
  }
  return value != null ? (safelyJSONStringify(value) ?? undefined) : undefined;
};

const getGenAIInputMessageAttributes = ({
  inputMessages,
  startIndex,
}: {
  inputMessages: string;
  startIndex: number;
}): Attributes => {
  const parsedInputMessages = safelyJSONParse(inputMessages);
  if (!isArrayOfObjects(parsedInputMessages)) {
    return {};
  }

  const result: Attributes = {};
  let inputMessageIndex = startIndex;

  parsedInputMessages.forEach((message) => {
    const role = typeof message.role === "string" ? message.role : undefined;
    const parts = Array.isArray(message.parts) ? message.parts : [];

    if (role === "tool") {
      const toolResponseParts = parts.filter(
        (part): part is Record<string, unknown> =>
          typeof part === "object" &&
          part !== null &&
          "type" in part &&
          part.type === "tool_call_response",
      );

      if (toolResponseParts.length > 0) {
        toolResponseParts.forEach((part) => {
          const messagePrefix = `${SemanticConventions.LLM_INPUT_MESSAGES}.${inputMessageIndex}`;
          const toolResponseContent = getGenAIMessageContent(part.response);
          result[`${messagePrefix}.${SemanticConventions.MESSAGE_ROLE}`] = "tool";
          result[`${messagePrefix}.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`] =
            typeof part.id === "string" ? part.id : undefined;
          result[`${messagePrefix}.${SemanticConventions.MESSAGE_CONTENT}`] = toolResponseContent;
          result[
            `${messagePrefix}.${SemanticConventions.MESSAGE_CONTENTS}.0.${SemanticConventions.MESSAGE_CONTENT_TYPE}`
          ] = "text";
          result[
            `${messagePrefix}.${SemanticConventions.MESSAGE_CONTENTS}.0.${SemanticConventions.MESSAGE_CONTENT_TEXT}`
          ] = toolResponseContent;
          inputMessageIndex++;
        });
        return;
      }
    }

    const messagePrefix = `${SemanticConventions.LLM_INPUT_MESSAGES}.${inputMessageIndex}`;
    result[`${messagePrefix}.${SemanticConventions.MESSAGE_ROLE}`] = role;

    let toolCallIndex = 0;
    let contentIndex = 0;
    parts.forEach((part) => {
      if (typeof part !== "object" || part === null) {
        return;
      }
      if (part.type === "text") {
        const contentsPrefix = `${messagePrefix}.${SemanticConventions.MESSAGE_CONTENTS}.${contentIndex}`;
        result[`${contentsPrefix}.${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "text";
        result[`${contentsPrefix}.${SemanticConventions.MESSAGE_CONTENT_TEXT}`] =
          typeof part.content === "string" ? part.content : undefined;
        if (parts.length === 1 && typeof part.content === "string") {
          result[`${messagePrefix}.${SemanticConventions.MESSAGE_CONTENT}`] = part.content;
        }
        contentIndex++;
      }
      if (part.type === "tool_call") {
        const toolCallPrefix = `${messagePrefix}.${SemanticConventions.MESSAGE_TOOL_CALLS}.${toolCallIndex}`;
        result[`${toolCallPrefix}.${SemanticConventions.TOOL_CALL_ID}`] =
          typeof part.id === "string" ? part.id : undefined;
        result[`${toolCallPrefix}.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`] =
          typeof part.name === "string" ? part.name : undefined;
        result[`${toolCallPrefix}.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`] =
          getGenAIMessageContent(part.arguments);
        toolCallIndex++;
      }
    });

    inputMessageIndex++;
  });

  return result;
};

/**
 * Maps `gen_ai.system_instructions` onto the first OpenInference input message
 * (system instructions always occupy input message index 0).
 * @param systemInstructions the raw `gen_ai.system_instructions` value
 * @returns the mapped attributes, empty when the value is not a JSON array
 */
const getGenAISystemInstructionAttributes = (systemInstructions: string): Attributes => {
  const parsedSystemInstructions = safelyJSONParse(systemInstructions);
  if (!Array.isArray(parsedSystemInstructions)) {
    return {};
  }

  const attributes: Attributes = {};
  const messagePrefix = `${SemanticConventions.LLM_INPUT_MESSAGES}.0`;
  attributes[`${messagePrefix}.${SemanticConventions.MESSAGE_ROLE}`] = "system";
  let contentIndex = 0;
  parsedSystemInstructions.forEach((part) => {
    if (typeof part === "object" && part !== null && "content" in part) {
      const contentsPrefix = `${messagePrefix}.${SemanticConventions.MESSAGE_CONTENTS}.${contentIndex}`;
      attributes[`${contentsPrefix}.${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "text";
      attributes[`${contentsPrefix}.${SemanticConventions.MESSAGE_CONTENT_TEXT}`] =
        typeof part.content === "string" ? part.content : undefined;
      contentIndex++;
    }
  });

  return attributes;
};

/**
 * Maps `gen_ai.tool.definitions` onto OpenInference tool JSON schema attributes.
 * @param toolDefinitions the raw `gen_ai.tool.definitions` value
 * @returns the mapped attributes
 */
const getGenAIToolDefinitionAttributes = (toolDefinitions: string): Attributes => {
  const parsedToolDefinitions = safelyJSONParse(toolDefinitions);
  if (!isArrayOfObjects(parsedToolDefinitions)) {
    return {};
  }

  const attributes: Attributes = {};
  parsedToolDefinitions.forEach((toolDefinition, index) => {
    const name = toolDefinition.name;
    const description = toolDefinition.description;
    const inputSchema = toolDefinition.inputSchema;
    if (typeof name !== "string") {
      return;
    }
    const toolJsonSchema = safelyJSONStringify({
      type: "function",
      function: {
        name,
        description: typeof description === "string" ? description : undefined,
        parameters: inputSchema,
      },
    });
    if (toolJsonSchema != null) {
      attributes[
        `${SemanticConventions.LLM_TOOLS}.${index}.${SemanticConventions.TOOL_JSON_SCHEMA}`
      ] = toolJsonSchema;
    }
  });

  return attributes;
};

/**
 * Maps the `gen_ai.tool.*` attributes that only apply to TOOL spans.
 * @param attributes the span attributes
 * @returns the mapped attributes
 */
const getGenAIToolSpanAttributes = (attributes: Attributes): Attributes => {
  const result: Attributes = {};

  const toolCallId = attributes["gen_ai.tool.call.id"];
  if (typeof toolCallId === "string") {
    result[SemanticConventions.TOOL_CALL_ID] = toolCallId;
  }

  const toolName = attributes["gen_ai.tool.name"];
  if (typeof toolName === "string") {
    result[SemanticConventions.TOOL_NAME] = toolName;
  }

  const toolCallArguments = attributes["gen_ai.tool.call.arguments"];
  if (toolCallArguments != null) {
    result[SemanticConventions.TOOL_PARAMETERS] = toolCallArguments;
    result[SemanticConventions.INPUT_VALUE] = toolCallArguments;
    result[SemanticConventions.INPUT_MIME_TYPE] = getMimeTypeFromValue(toolCallArguments);
  }

  const toolCallResult = attributes["gen_ai.tool.call.result"];
  if (toolCallResult != null) {
    result[SemanticConventions.OUTPUT_VALUE] = toolCallResult;
    result[SemanticConventions.OUTPUT_MIME_TYPE] = getMimeTypeFromValue(toolCallResult);
  }

  return result;
};

/**
 * Gets Vercel-specific fixes for GenAI attributes that need span-kind-aware OpenInference keys.
 * @param attributes the span attributes
 * @param spanKind the OpenInference span kind
 * @returns the mapped OpenInference attributes
 */
const getVercelGenAIAttributes = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes => {
  const result: Attributes = {
    ...safelyGetGenAIModelNameAttribute(attributes, spanKind),
  };

  const providerName = attributes["gen_ai.provider.name"];
  if (typeof providerName === "string") {
    result[SemanticConventions.LLM_SYSTEM] = providerName;
  }

  const cacheReadInputTokens = attributes["gen_ai.usage.cache_read.input_tokens"];
  if (typeof cacheReadInputTokens === "number") {
    result[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] = cacheReadInputTokens;
  }

  const cacheCreationInputTokens = attributes["gen_ai.usage.cache_creation.input_tokens"];
  if (typeof cacheCreationInputTokens === "number") {
    result[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE] =
      cacheCreationInputTokens;
  }

  const agentName = attributes["gen_ai.agent.name"];
  if (typeof agentName === "string") {
    result[SemanticConventions.AGENT_NAME] = agentName;
  }

  const inputMessages = attributes["gen_ai.input.messages"];
  if (typeof inputMessages === "string") {
    result[SemanticConventions.INPUT_VALUE] = inputMessages;
    result[SemanticConventions.INPUT_MIME_TYPE] = MimeType.JSON;
  }

  const outputMessages = attributes["gen_ai.output.messages"];
  if (typeof outputMessages === "string") {
    result[SemanticConventions.OUTPUT_VALUE] = outputMessages;
    result[SemanticConventions.OUTPUT_MIME_TYPE] = MimeType.JSON;
  }

  let inputMessageIndex = 0;
  const systemInstructions = attributes["gen_ai.system_instructions"];
  if (typeof systemInstructions === "string") {
    const systemInstructionAttributes = getGenAISystemInstructionAttributes(systemInstructions);
    Object.assign(result, systemInstructionAttributes);
    if (Object.keys(systemInstructionAttributes).length > 0) {
      inputMessageIndex = 1;
    }
  }

  if (typeof inputMessages === "string") {
    const parsedInputMessages = safelyJSONParse(inputMessages);
    if (isArrayOfObjects(parsedInputMessages)) {
      Object.assign(
        result,
        getGenAIInputMessageAttributes({
          inputMessages,
          startIndex: inputMessageIndex,
        }),
      );
    }
  }

  if (typeof outputMessages === "string") {
    const parsedOutputMessages = safelyJSONParse(outputMessages);
    if (isArrayOfObjects(parsedOutputMessages)) {
      parsedOutputMessages.forEach((message, index) => {
        const messagePrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.${index}`;
        result[`${messagePrefix}.${SemanticConventions.MESSAGE_ROLE}`] =
          typeof message.role === "string" ? message.role : undefined;
      });
    }
  }

  const toolDefinitions = attributes["gen_ai.tool.definitions"];
  if (typeof toolDefinitions === "string") {
    Object.assign(result, getGenAIToolDefinitionAttributes(toolDefinitions));
  }

  if (spanKind === OpenInferenceSpanKind.TOOL) {
    Object.assign(result, getGenAIToolSpanAttributes(attributes));
  }

  if (attributes["gen_ai.output.type"] === "json") {
    result[SemanticConventions.OUTPUT_MIME_TYPE] = MimeType.JSON;
  }

  return result;
};

/**
 * Gets token count attributes from Vercel ai.usage.* attributes when gen_ai.* are not present
 * @param attributes the span attributes
 * @param spanKind the span kind
 * @returns the token count attributes
 */
const getTokenCountAttributes = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes | null => {
  // Only process token counts for LLM spans
  if (spanKind !== OpenInferenceSpanKind.LLM) {
    return null;
  }

  const result: Attributes = {};

  // Prompt/input tokens
  const promptTokens = attributes[VercelAISemanticConventions.TOKEN_COUNT_PROMPT];
  const inputTokens = attributes[VercelAISemanticConventions.TOKEN_COUNT_INPUT];
  const promptCount = promptTokens ?? inputTokens;
  if (typeof promptCount === "number") {
    result[SemanticConventions.LLM_TOKEN_COUNT_PROMPT] = promptCount;
  }

  // Completion/output tokens
  const completionTokens = attributes[VercelAISemanticConventions.TOKEN_COUNT_COMPLETION];
  const outputTokens = attributes[VercelAISemanticConventions.TOKEN_COUNT_OUTPUT];
  const completionCount = completionTokens ?? outputTokens;
  if (typeof completionCount === "number") {
    result[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION] = completionCount;
  }

  const totalCount = attributes[VercelAISemanticConventions.TOKEN_COUNT_TOTAL];
  if (typeof totalCount === "number") {
    result[SemanticConventions.LLM_TOKEN_COUNT_TOTAL] = totalCount;
  }

  const reasoningCount = attributes[VercelAISemanticConventions.TOKEN_COUNT_REASONING];
  if (typeof reasoningCount === "number") {
    result[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] = reasoningCount;
  }

  const cachedInputCount = attributes[VercelAISemanticConventions.TOKEN_COUNT_CACHED_INPUT];
  if (typeof cachedInputCount === "number") {
    result[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] = cachedInputCount;
  }

  return Object.keys(result).length > 0 ? result : null;
};

/**
 * {@link getTokenCountAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
const safelyGetTokenCountAttributes = withSafety({
  fn: getTokenCountAttributes,
  onError: onErrorCallback("token counts"),
});

/**
 * Gets reranker input and output document attributes from AI SDK v7 supplemental attributes.
 * @param attributes the span attributes
 * @param spanKind the OpenInference span kind
 * @returns the reranker document attributes
 */
const getRerankAttributes = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes | null => {
  if (spanKind !== OpenInferenceSpanKind.RERANKER) {
    return null;
  }

  const result: Attributes = {};
  const documents = attributes[VercelAISemanticConventions.RERANK_DOCUMENTS];
  if (Array.isArray(documents)) {
    documents.forEach((document, index) => {
      if (isAttributeValue(document)) {
        result[`${SemanticConventions.RERANKER_INPUT_DOCUMENTS}.${index}.document.content`] =
          document;
      }
    });
  }

  const ranking = attributes[VercelAISemanticConventions.RERANKING_OUTPUT];
  if (Array.isArray(ranking)) {
    ranking.forEach((document, index) => {
      if (isAttributeValue(document)) {
        result[`${SemanticConventions.RERANKER_OUTPUT_DOCUMENTS}.${index}.document.content`] =
          document;
      }
    });
  }

  return Object.keys(result).length > 0 ? result : null;
};

const safelyGetRerankAttributes = withSafety({
  fn: getRerankAttributes,
  onError: onErrorCallback("rerank"),
});

/**
 * Normalizes an AI SDK provider identifier to an OpenInference decision provider name.
 *
 * The AI SDK names providers `<vendor>.<modality>` (e.g. `typesafe.decision`), and the
 * Vercel AI Gateway prefixes model IDs with `<vendor>-ai/` (e.g. `typesafe-ai/jev`).
 * Stripping the modality suffix and the `-ai` gateway suffix yields the vendor, which
 * {@link getDecisionAttributes} lowercases to match the `DecisionProvider` and
 * `DecisionSystem` values (e.g. `typesafe`, `openai`).
 *
 * This normalization is specific to decision spans: there is no well-known
 * `decision.provider` value for a modality-suffixed name, whereas LLM spans keep the
 * GenAI provider name unchanged in `llm.system` for parity with the GenAI converter.
 * @param provider - the raw provider or gateway vendor identifier
 * @returns the normalized decision provider name
 */
const normalizeDecisionProviderName = (provider: string): string => {
  const [vendor] = provider.split(".");
  return vendor.endsWith("-ai") ? vendor.slice(0, -"-ai".length) : vendor;
};

/**
 * Gets decision model identity and usage attributes from AI SDK v7 `gen_ai.*` attributes,
 * falling back to the legacy `ai.*` attributes.
 * @param attributes - the span attributes
 * @returns the `decision.*` model and token count attributes
 */
const getDecisionModelAttributes = (attributes: Attributes): Attributes => {
  const requestModelName =
    attributes["gen_ai.request.model"] ?? attributes[VercelAISemanticConventions.MODEL_ID];
  const responseModelName =
    attributes["gen_ai.response.model"] ?? attributes[VercelAISemanticConventions.RESPONSE_MODEL];
  const provider =
    attributes["gen_ai.provider.name"] ?? attributes[VercelAISemanticConventions.MODEL_PROVIDER];
  const inputTokens =
    attributes["gen_ai.usage.input_tokens"] ??
    attributes[VercelAISemanticConventions.TOKEN_COUNT_INPUT];
  const outputTokens =
    attributes["gen_ai.usage.output_tokens"] ??
    attributes[VercelAISemanticConventions.TOKEN_COUNT_OUTPUT];

  // Gateway model IDs (`<vendor>/<model>`) identify the API ecosystem even when the
  // gateway hosts the call, so the vendor prefix is the system and the gateway the provider.
  const system =
    typeof requestModelName === "string" && requestModelName.includes("/")
      ? requestModelName.split("/")[0]
      : provider;

  return getDecisionAttributes({
    system: typeof system === "string" ? normalizeDecisionProviderName(system) : undefined,
    provider: typeof provider === "string" ? normalizeDecisionProviderName(provider) : undefined,
    requestModelName: typeof requestModelName === "string" ? requestModelName : undefined,
    responseModelName: typeof responseModelName === "string" ? responseModelName : undefined,
    tokenCount: {
      input: typeof inputTokens === "number" ? inputTokens : undefined,
      output: typeof outputTokens === "number" ? outputTokens : undefined,
    },
  });
};

/**
 * Gets input and output attributes from the AI SDK decision supplemental attributes
 * (`ai.decision.state`, `ai.decision.questions`, `ai.decision.answers`).
 * The input is a JSON object of whichever of state and questions were recorded.
 * @param attributes - the span attributes
 * @returns the input and output attributes
 */
const getDecisionIOAttributes = (attributes: Attributes): Attributes => {
  const result: Attributes = {};
  const input: Record<string, unknown> = {};
  const state = attributes[VercelAISemanticConventions.DECISION_STATE];
  const questions = attributes[VercelAISemanticConventions.DECISION_QUESTIONS];
  if (typeof state === "string") {
    const parsedState = safelyJSONParse(state);
    if (parsedState !== undefined) {
      input.state = parsedState;
    }
  }
  if (typeof questions === "string") {
    const parsedQuestions = safelyJSONParse(questions);
    if (parsedQuestions !== undefined) {
      input.questions = parsedQuestions;
    }
  }
  if (Object.keys(input).length > 0) {
    const inputValue = safelyJSONStringify(input);
    if (inputValue != null) {
      Object.assign(result, getInputAttributes({ value: inputValue, mimeType: MimeType.JSON }));
    }
  }

  const answers = attributes[VercelAISemanticConventions.DECISION_ANSWERS];
  if (typeof answers === "string" && safelyJSONParse(answers) !== undefined) {
    Object.assign(result, getOutputAttributes({ value: answers, mimeType: MimeType.JSON }));
  }

  return result;
};

const safelyGetDecisionIOAttributes = withSafety({
  fn: getDecisionIOAttributes,
  onError: onErrorCallback("decision input and output"),
});

/** Maps AI SDK decision model call telemetry into the dedicated OpenInference namespace. */
const getDecisionModelCallAttributes = (attributes: Attributes): Attributes => ({
  ...getDecisionModelAttributes(attributes),
  ...getDecisionIOAttributes(attributes),
});

const safelyGetDecisionModelCallAttributes = withSafety({
  fn: getDecisionModelCallAttributes,
  onError: onErrorCallback("decision"),
});

/**
 * Whether the span was emitted by an AI SDK `decide` operation or decision model call.
 * Checks the v7 `gen_ai.operation.name` and the legacy `operation.name`.
 * @param attributes - the span attributes
 * @returns true if the span is part of a decision operation
 */
const isDecideOperation = (attributes: Attributes): boolean => {
  if (attributes["gen_ai.operation.name"] === "decide") {
    return true;
  }
  const operationName = attributes["operation.name"];
  return (
    typeof operationName === "string" &&
    getVercelFunctionNameFromOperationName(operationName)?.startsWith("ai.decide") === true
  );
};

/**
 * Whether the span carries decision telemetry: either the `DECISION` model call or the
 * `CHAIN` operation wrapping it.
 * @param attributes - the span attributes
 * @param spanKind - the OpenInference span kind resolved for the span
 * @returns true if the span is a decision model call or decision operation
 */
const isDecisionSpan = (attributes: Attributes, spanKind: AttributeValue | undefined): boolean =>
  spanKind === OpenInferenceSpanKind.DECISION ||
  (spanKind === OpenInferenceSpanKind.CHAIN && isDecideOperation(attributes));

/**
 * Removes `llm.*` attributes produced by the generic GenAI conversion, which treats every
 * model call as an LLM. Decision spans identify the model under `decision.*` instead.
 * @param attributes - the OpenInference attributes to strip in place
 */
const deleteLLMAttributes = (attributes: Attributes): void => {
  Object.keys(attributes).forEach((key) => {
    if (key.startsWith("llm.")) {
      delete attributes[key];
    }
  });
};

/**
 * Gets Vercel-specific attributes that are not covered by gen_ai.* conventions
 * @param attributes - The span attributes
 * @param spanKind - The OpenInference span kind
 * @returns Vercel-specific OpenInference attributes
 */
const getVercelSpecificAttributes = (
  attributes: Attributes,
  spanKind: OpenInferenceSpanKind | string | undefined,
): Attributes => {
  const result: Attributes = {
    // Embeddings (only for EMBEDDING spans)
    ...safelyGetEmbeddingAttributes(attributes, spanKind),

    // Tool call spans (only for TOOL spans)
    ...safelyGetToolCallSpanAttributes(attributes, spanKind),

    // Input/Output values from ai.response.* and ai.prompt
    ...safelyGetVercelIOAttributes(attributes, spanKind),

    // Finish reason from ai.response.finishReason
    ...safelyGetFinishReasonAttribute(attributes),

    // Metadata from ai.telemetry.metadata.*
    ...safelyGetMetadataAttributes(attributes),

    // Runtime context from AI SDK v7 supplemental telemetry
    ...safelyGetSettingsContextAttributes(attributes),

    // Output messages from ai.response.toolCalls
    ...safelyGetToolCallMessageAttributes(
      attributes[VercelAISemanticConventions.RESPONSE_TOOL_CALLS],
    ),

    // Input messages from ai.prompt.messages
    ...safelyGetInputMessageAttributes(attributes[VercelAISemanticConventions.PROMPT_MESSAGES]),

    // Extract messages from ai.prompt for AGENT spans (e.g., ai.streamText, ai.generateText).
    // ai.prompt contains the full prompt object with messages and optional system field.
    ...safelyGetInputMessagesFromPrompt(attributes[VercelAISemanticConventions.PROMPT]),

    // Streaming performance metrics (store as metadata)
    ...safelyGetStreamingMetrics(attributes),

    // Model name from ai.model.id (fallback if gen_ai.* not present)
    ...safelyGetModelNameAttribute(attributes, spanKind),

    // Invocation parameters from ai.settings.* (fallback if gen_ai.* not present)
    ...safelyGetInvocationParamAttributes(attributes),

    // Token counts from ai.usage.* (fallback if gen_ai.* not present)
    ...safelyGetTokenCountAttributes(attributes, spanKind),

    // Reranking documents from v7 supplemental ai.* attributes
    ...safelyGetRerankAttributes(attributes, spanKind),
  };

  // Set output.value from tool calls if output is not already meaningfully set
  // (e.g., when ai.response.text is empty for tool-calls-only responses)
  const toolCallsValue = attributes[VercelAISemanticConventions.RESPONSE_TOOL_CALLS];
  if (
    typeof toolCallsValue === "string" &&
    (result[SemanticConventions.OUTPUT_VALUE] == null ||
      result[SemanticConventions.OUTPUT_VALUE] === "")
  ) {
    result[SemanticConventions.OUTPUT_VALUE] = toolCallsValue;
    result[SemanticConventions.OUTPUT_MIME_TYPE] = MimeType.JSON;
  }

  // Set input.value from prompt messages if not already set
  // (ai.prompt is not present on LLM spans, so this ensures input.value is populated)
  const promptMessagesValue = attributes[VercelAISemanticConventions.PROMPT_MESSAGES];
  if (typeof promptMessagesValue === "string" && !result[SemanticConventions.INPUT_VALUE]) {
    result[SemanticConventions.INPUT_VALUE] = promptMessagesValue;
    result[SemanticConventions.INPUT_MIME_TYPE] = MimeType.JSON;
  }

  return result;
};

/**
 * Checks if the span has any gen_ai.* attributes
 * @param attributes - The span attributes
 * @returns true if the span has gen_ai attributes
 */
const hasGenAIAttributes = (attributes: Attributes): boolean => {
  return Object.keys(attributes).some((key) => key.startsWith("gen_ai."));
};

/**
 * Convert Vercel AI SDK v6 span attributes to OpenInference attributes.
 *
 * Strategy:
 * 1. First apply openinference-genai to handle standard gen_ai.* attributes
 * 2. Then apply Vercel-specific mappings for ai.* attributes
 * 3. Merge results, with gen_ai mappings taking precedence where overlap exists
 *
 * @param attributes - The initial attributes of the span
 * @returns The OpenInference attributes associated with the span
 */
const getOpenInferenceAttributes = (attributes: Attributes): Attributes => {
  // Step 1: Convert gen_ai.* attributes using openinference-genai
  // Only apply if there are actual gen_ai.* attributes
  const hasGenAI = hasGenAIAttributes(attributes);
  const genAIAttributes: Attributes = hasGenAI
    ? (convertGenAISpanAttributesToOpenInferenceSpanAttributes(attributes) ?? {})
    : {};

  if (typeof attributes["gen_ai.input.messages"] === "string") {
    Object.keys(genAIAttributes).forEach((key) => {
      if (key.startsWith(SemanticConventions.LLM_INPUT_MESSAGES)) {
        delete genAIAttributes[key];
      }
    });
  }

  // Step 2: Determine span kind from operation.name (Vercel-specific, more precise)
  const spanKind = safelyGetOISpanKindFromAttributes(attributes) ?? undefined;
  if (
    attributes["gen_ai.operation.name"] === "decide" &&
    attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND] == null &&
    attributes["operation.name"] == null
  ) {
    // The AI SDK emits identical gen_ai.* attributes on the decide operation and its
    // model call, so without the enrichSpan hint both become DECISION spans.
    diag.debug(
      "AI SDK decide span has no openinference.span.kind; pass enrichSpanWithOpenInference as the OpenTelemetry enrichSpan option to distinguish the decide operation from its model call",
    );
  }

  // Step 3: Get Vercel-specific attributes not covered by gen_ai.*
  const vercelSpecificAttributes = getVercelSpecificAttributes(attributes, spanKind);
  const vercelGenAIAttributes = getVercelGenAIAttributes(attributes, spanKind);

  // Step 4: Determine final span kind
  // Use Vercel's operation.name-based span kind as it's more specific
  // Only fall back to genai span kind if we have gen_ai attributes
  const finalSpanKind =
    spanKind ??
    (hasGenAI ? genAIAttributes[SemanticConventions.OPENINFERENCE_SPAN_KIND] : undefined);

  // Step 5: Merge with gen_ai attributes taking precedence for overlapping keys
  const result: Attributes = {
    ...vercelSpecificAttributes,
    ...genAIAttributes, // gen_ai takes precedence for model name, tokens, etc.
    ...vercelGenAIAttributes,
    [SemanticConventions.OPENINFERENCE_SPAN_KIND]: finalSpanKind,
  };

  if (isDecisionSpan(attributes, finalSpanKind)) {
    deleteLLMAttributes(result);
    if (finalSpanKind === OpenInferenceSpanKind.DECISION) {
      Object.assign(result, safelyGetDecisionModelCallAttributes(attributes));
    } else {
      // The outer decide operation wraps the model call. Keep its input and
      // output, but leave model identity and usage on the child DECISION span.
      Object.assign(result, safelyGetDecisionIOAttributes(attributes));
    }
  }

  // A session.id already on the span (e.g. propagated from setSession context) takes precedence
  // over the one derived from gen_ai.conversation.id.
  if (attributes[SemanticConventions.SESSION_ID] != null) {
    delete result[SemanticConventions.SESSION_ID];
  }

  if (
    finalSpanKind === OpenInferenceSpanKind.EMBEDDING ||
    finalSpanKind === OpenInferenceSpanKind.RERANKER
  ) {
    delete result[SemanticConventions.LLM_MODEL_NAME];
    delete result[SemanticConventions.LLM_TOKEN_COUNT_PROMPT];
    delete result[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION];
    delete result[SemanticConventions.LLM_TOKEN_COUNT_TOTAL];
    delete result[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ];
    delete result[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE];
  }

  return result;
};

/**
 * {@link getOpenInferenceAttributes} wrapped in {@link withSafety} which will return null if any error is thrown
 */
export const safelyGetOpenInferenceAttributes = withSafety({
  fn: getOpenInferenceAttributes,
  onError: onErrorCallback(""),
});

export const isOpenInferenceSpan = (span: ReadableSpan) => {
  const maybeOpenInferenceSpanKind = span.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND];
  return typeof maybeOpenInferenceSpanKind === "string";
};

/**
 * Determines whether a span should be exported based on configuration and the spans attributes.
 * @param params - The parameters object
 * @param params.span - The span to check for export eligibility
 * @param params.spanFilter - A filter to apply to a span before exporting. If it returns true for a given span, the span will be exported
 * @returns true if the span should be exported, false otherwise.
 */
export const shouldExportSpan = ({
  span,
  spanFilter,
}: {
  span: ReadableSpan;
  spanFilter?: SpanFilter;
}): boolean => {
  if (spanFilter == null) {
    return true;
  }
  return spanFilter(span);
};

/**
 * Removes the GenAI model identity and usage attributes from a decision span.
 * Consumers such as Phoenix independently convert `gen_ai.request.model`, `gen_ai.response.model`,
 * `gen_ai.provider.name` and `gen_ai.usage.*` into `llm.*`, which would re-label the decision
 * model as an LLM. The values are preserved under `decision.*` on the DECISION span first.
 * @param span - the decision span to strip in place
 */
const deleteGenAIModelAttributes = (span: ReadableSpan): void => {
  Object.keys(span.attributes).forEach((key) => {
    if (
      key === "gen_ai.provider.name" ||
      key === "gen_ai.request.model" ||
      key === "gen_ai.response.model" ||
      key.startsWith("gen_ai.usage.")
    ) {
      delete span.attributes[key];
    }
  });
};

/**
 * Adds OpenInference attributes to a span based on the span's existing attributes.
 * @param span - The span to add OpenInference attributes to.
 */
export const addOpenInferenceAttributesToSpan = (span: ReadableSpan): void => {
  const newAttributes = {
    ...safelyGetOpenInferenceAttributes(span.attributes),
  };

  // newer versions of opentelemetry will not allow you to reassign
  // the attributes object, so you must edit it by keyname instead
  Object.entries(newAttributes).forEach(([key, value]) => {
    span.attributes[key] = value;
  });

  if (isDecisionSpan(span.attributes, newAttributes[SemanticConventions.OPENINFERENCE_SPAN_KIND])) {
    deleteGenAIModelAttributes(span);
  }

  // Remove GenAI semantic convention events (e.g., ai.stream.firstChunk, ai.stream.finish)
  // These are Vercel AI SDK stream events that are not needed for OpenInference.
  // newer versions of opentelemetry will also not allow you to reassign
  // the events object, so we must remove elements from the array directly
  for (let i = span.events.length - 1; i >= 0; i--) {
    if (span.events[i].name.startsWith("ai.stream.")) {
      span.events.splice(i, 1);
    }
  }
};
