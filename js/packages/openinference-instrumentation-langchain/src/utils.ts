import type { Run } from "@langchain/core/tracers/base";
import type { Attributes } from "@opentelemetry/api";
import { diag } from "@opentelemetry/api";
import { isAttributeValue } from "@opentelemetry/core";

import { withSafety } from "@arizeai/openinference-core";
import {
  MimeType,
  OpenInferenceSpanKind,
  RetrievalAttributePostfixes,
  SemanticAttributePrefixes,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import { getLLMProvider, getLLMSystem, parseLangSmithParams } from "./langSmithParams";
import type {
  LLMMessage,
  LLMMessageFunctionCall,
  LLMMessagesAttributes,
  LLMMessageToolCalls,
  LLMParameterAttributes,
  LLMProviderAttributes,
  ModelNameAttributes,
  PromptTemplateAttributes,
  RetrievalDocument,
  TokenCountAttributes,
  ToolAttributes,
  LLMMessageContent,
} from "./types";
import {
  assertUnreachable,
  getNonBlankString,
  isNonEmptyArray,
  isNumber,
  isObject,
  isString,
} from "./typeUtils";

export const RETRIEVAL_DOCUMENTS =
  `${SemanticAttributePrefixes.retrieval}.${RetrievalAttributePostfixes.documents}` as const;

export const SESSION_ID_KEYS = ["session_id", "thread_id", "conversation_id"] as const;

const FINISH_REASON_KEYS = ["finish_reason", "stop_reason", "finishReason", "stopReason"] as const;

/**
 * Handler for any unexpected errors that occur during processing.
 */
const onError = (message: string) => (error: unknown) => {
  diag.warn(
    `OpenInference-LangChain: error processing langchain run, falling back to null. ${message}. ${String(error)}`,
  );
};

const MAX_SERIALIZED_NODES = 10_000;
const MAX_SERIALIZED_DEPTH = 64;
const MAX_SERIALIZED_CHARS = 1_000_000;

/**
 * Checks whether an object graph stays within node/depth budgets when walked
 * by path (without calling `toJSON`). Prevents `Serializable.toJSON()` from
 * expanding exponential YAML alias bombs before the bounded serializer runs.
 * @param root - Root object to inspect.
 * @returns True if path-expansion stays within budget and has no cycles.
 */
function isWithinSerializationBudget(root: object, budget: { remaining: number }): boolean {
  const active = new WeakSet<object>();

  const walk = (val: unknown, depth: number): boolean => {
    if (val === null || typeof val !== "object") {
      return true;
    }
    if (ArrayBuffer.isView(val) || val instanceof ArrayBuffer || val instanceof Date) {
      return true;
    }
    budget.remaining -= 1;
    if (budget.remaining < 0 || depth > MAX_SERIALIZED_DEPTH || active.has(val)) {
      return false;
    }
    active.add(val);
    try {
      if (Array.isArray(val)) {
        if (val.length > budget.remaining) {
          return false;
        }
        for (let i = 0; i < val.length; i += 1) {
          if (!walk(val[i], depth + 1)) {
            return false;
          }
        }
        return true;
      }
      for (const entry of Object.values(val)) {
        if (!walk(entry, depth + 1)) {
          return false;
        }
      }
      return true;
    } finally {
      active.delete(val);
    }
  };

  return walk(root, 0);
}

function formatBinaryPlaceholder(val: object): string | null {
  if (ArrayBuffer.isView(val)) {
    const label = Buffer.isBuffer(val) ? "Buffer" : val.constructor?.name || "TypedArray";
    return JSON.stringify(`[Binary ${label} (${val.byteLength} bytes)]`);
  }
  if (val instanceof ArrayBuffer) {
    return JSON.stringify(`[Binary ArrayBuffer (${val.byteLength} bytes)]`);
  }
  return null;
}

/**
 * Serializes a value to JSON while bounding visited nodes, nesting depth,
 * and total output characters. Prevents exponential YAML alias expansion and
 * byte-by-byte binary buffer expansion from exhausting the heap or stalling
 * the event loop.
 * @param value - Value to serialize.
 * @returns JSON string representation, or undefined when not JSON-serializable.
 */
function boundedJSONStringify(value: unknown): string | undefined {
  let visitedNodes = 0;
  let totalChars = 0;
  let charLimitHit = false;
  const precheckBudget = { remaining: MAX_SERIALIZED_NODES };
  const out: string[] = [];
  const active = new WeakSet<object>();

  const pushRaw = (chunk: string): void => {
    totalChars += chunk.length;
    out.push(chunk);
  };

  const pushLeaf = (chunk: string): void => {
    if (charLimitHit || totalChars + chunk.length > MAX_SERIALIZED_CHARS) {
      charLimitHit = true;
      pushRaw('"[Truncated: char limit exceeded]"');
      return;
    }
    pushRaw(chunk);
  };

  const writeArray = (arr: unknown[], depth: number): void => {
    pushRaw("[");
    for (let i = 0; i < arr.length; i += 1) {
      if (i > 0) {
        pushRaw(",");
      }
      if (!write(arr[i], depth + 1, String(i))) {
        pushRaw("null");
      }
    }
    pushRaw("]");
  };

  const writeObject = (obj: object, depth: number): void => {
    pushRaw("{");
    let wroteAny = false;
    for (const [k, entry] of Object.entries(obj)) {
      const beforeLen = out.length;
      const beforeChars = totalChars;
      if (wroteAny) {
        pushRaw(",");
      }
      pushRaw(JSON.stringify(k));
      pushRaw(":");
      if (write(entry, depth + 1, k)) {
        wroteAny = true;
      } else {
        out.length = beforeLen;
        totalChars = beforeChars;
      }
    }
    pushRaw("}");
  };

  const writeObjectValue = (val: object, depth: number, key?: string): boolean => {
    // Emit compact binary placeholders even after the node budget is exhausted.
    const binary = formatBinaryPlaceholder(val);
    if (binary !== null) {
      pushLeaf(binary);
      return true;
    }
    visitedNodes += 1;
    if (visitedNodes > MAX_SERIALIZED_NODES) {
      pushRaw('"[Truncated: node limit exceeded]"');
      return true;
    }
    if (depth > MAX_SERIALIZED_DEPTH) {
      pushRaw('"[Truncated: max depth exceeded]"');
      return true;
    }
    if (active.has(val)) {
      pushRaw('"[Circular]"');
      return true;
    }
    active.add(val);
    try {
      const toJSON = (val as { toJSON?: (k?: string) => unknown }).toJSON;
      if (typeof toJSON === "function") {
        if (val instanceof Date || isWithinSerializationBudget(val, precheckBudget)) {
          return write(toJSON.call(val, key), depth + 1, key);
        }
        pushRaw('"[Truncated: node limit exceeded]"');
        return true;
      }
      if (charLimitHit) {
        pushRaw('"[Truncated: char limit exceeded]"');
        return true;
      }
      if (Array.isArray(val)) {
        writeArray(val, depth);
      } else {
        writeObject(val, depth);
      }
      return true;
    } finally {
      active.delete(val);
    }
  };

  const write = (val: unknown, depth: number, key?: string): boolean => {
    if (val === null || typeof val === "boolean" || typeof val === "string") {
      pushLeaf(JSON.stringify(val));
      return true;
    }
    if (typeof val === "number") {
      pushLeaf(Number.isFinite(val) ? String(val) : "null");
      return true;
    }
    if (typeof val === "bigint") {
      throw new TypeError("Do not know how to serialize a BigInt");
    }
    if (typeof val !== "object") {
      return false;
    }
    return writeObjectValue(val, depth, key);
  };

  return write(value, 0) ? out.join("") : undefined;
}

const safelyJSONStringify = withSafety({
  fn: boundedJSONStringify,
  onError: onError("Error stringifying JSON"),
});

/**
 * Flattens a nested object into a single level object with keys as dot-separated paths.
 * Specifies elements in arrays with their index as part of the path.
 * @param attributes - Nested attributes to flatten.
 * @param baseKey - Base key to prepend to all keys.
 * @returns Flattened attributes
 */
function flattenAttributes(attributes: Record<string, unknown>, baseKey: string = ""): Attributes {
  const result: Attributes = {};
  for (const key in attributes) {
    const newKey = baseKey ? `${baseKey}.${key}` : key;
    const value = attributes[key];

    if (value == null) {
      continue;
    }

    if (isObject(value)) {
      Object.assign(result, flattenAttributes(value, newKey));
    } else if (Array.isArray(value)) {
      value.forEach((item, index) => {
        if (isObject(item)) {
          Object.assign(result, flattenAttributes(item, `${newKey}.${index}`));
        } else {
          result[`${newKey}.${index}`] = item;
        }
      });
    } else if (isAttributeValue(value)) {
      result[newKey] = value;
    }
  }
  return result;
}

/**
 * Gets the OpenInferenceSpanKind based on the langchain run type.
 * @param runType - The langchain run type
 * @returns The OpenInferenceSpanKind based on the langchain run type or "UNKNOWN".
 */
function getOpenInferenceSpanKindFromRunType(runType: string) {
  const normalizedRunType = runType.toUpperCase();
  if (normalizedRunType.includes("AGENT")) {
    return OpenInferenceSpanKind.AGENT;
  }

  if (isOpenInferenceSpanKind(normalizedRunType)) {
    return OpenInferenceSpanKind[normalizedRunType];
  }
  return OpenInferenceSpanKind.CHAIN;
}

function isOpenInferenceSpanKind(value: string): value is keyof typeof OpenInferenceSpanKind {
  return value in OpenInferenceSpanKind;
}

/**
 * Formats the input or output of a langchain run into OpenInference attributes for a span.
 * @param ioConfig - The input or output of a langchain run and the type of IO
 * @param ioConfig.io - The input or output of a langchain run
 * @param ioConfig.ioType - The type of IO
 * @returns The formatted input or output attributes for the span
 */
function formatIO({
  io,
  ioType,
}: {
  io: Run["inputs"] | Run["outputs"];
  ioType: "input" | "output";
}) {
  let valueAttribute: string;
  let mimeTypeAttribute: string;
  switch (ioType) {
    case "input": {
      valueAttribute = SemanticConventions.INPUT_VALUE;
      mimeTypeAttribute = SemanticConventions.INPUT_MIME_TYPE;
      break;
    }
    case "output": {
      valueAttribute = SemanticConventions.OUTPUT_VALUE;
      mimeTypeAttribute = SemanticConventions.OUTPUT_MIME_TYPE;
      break;
    }
    default:
      assertUnreachable(ioType);
  }
  if (io == null) {
    return {};
  }
  const values = Object.values(io);
  if (values.length === 1 && typeof values[0] === "string") {
    return {
      [valueAttribute]: values[0],
      [mimeTypeAttribute]: isJSONString(values[0]) ? MimeType.JSON : MimeType.TEXT,
    };
  }

  return {
    [valueAttribute]: safelyJSONStringify(io),
    [mimeTypeAttribute]: MimeType.JSON,
  };
}

/**
 * Gets the role of a message from the langchain message data.
 * @param messageData - The langchain message data to extract the role from
 * @returns The role of the message or null
 */
function getRoleFromMessageData(messageData: Record<string, unknown>): string | null {
  const messageIds = messageData.lc_id;
  if (!isNonEmptyArray(messageIds)) {
    return null;
  }
  const langchainMessageClass = messageIds[messageIds.length - 1];
  const normalizedLangchainMessageClass = isString(langchainMessageClass)
    ? langchainMessageClass.toLowerCase()
    : "";
  if (normalizedLangchainMessageClass.includes("human")) {
    return "user";
  }
  if (normalizedLangchainMessageClass.includes("ai")) {
    return "assistant";
  }
  if (normalizedLangchainMessageClass.includes("system")) {
    return "system";
  }
  if (normalizedLangchainMessageClass.includes("function")) {
    return "function";
  }
  if (normalizedLangchainMessageClass.includes("tool")) {
    return "tool";
  }
  if (
    normalizedLangchainMessageClass.includes("chat") &&
    isObject(messageData.kwargs) &&
    isString(messageData.kwargs.role)
  ) {
    return messageData.kwargs.role;
  }
  return null;
}

/**
 * Gets the content of a message from the langchain message kwargs.
 * @param messageKwargs - The langchain message kwargs to extract the content from
 * @returns The content of the message or null
 */
function getContentFromMessageData(messageKwargs: Record<string, unknown>): string | null {
  return isString(messageKwargs.content) ? messageKwargs.content : null;
}

/**
 * Extracts the url of an image content block.
 *
 * Handles the OpenAI-style block `{ type: "image_url", image_url: url | { url } }`
 * as well as the langchain standard block `{ type: "image", ... }`, whose image
 * is given either as a `url` or as base64 `data` plus a `mimeType` (or the
 * legacy `mime_type`). Base64 data is folded into a data url so that the
 * TraceConfig base64 image masking applies to it.
 * @param block - The image content block
 * @returns The image url, or null when the block does not carry one
 */
function getImageUrlFromBlock(block: Record<string, unknown>): string | null {
  const imageUrl = block.image_url;
  if (isString(imageUrl)) {
    return imageUrl;
  }
  if (isObject(imageUrl) && isString(imageUrl.url)) {
    return imageUrl.url;
  }
  if (isString(block.url)) {
    return block.url;
  }
  const mimeType = isString(block.mimeType) ? block.mimeType : block.mime_type;
  if (isString(block.data) && isString(mimeType)) {
    return `data:${mimeType};base64,${block.data}`;
  }
  return null;
}

/**
 * Parses one entry of a langchain content block array into OpenInference
 * message contents. Text blocks carry their text, image blocks carry their
 * url, plain strings count as text, and unknown block types are skipped.
 * @param block - The content block to parse
 * @returns The OpenInference message content for the block, or null
 */
function parseMessageContentBlock(block: unknown): LLMMessageContent | null {
  if (isString(block)) {
    return {
      [SemanticConventions.MESSAGE_CONTENT_TYPE]: "text",
      [SemanticConventions.MESSAGE_CONTENT_TEXT]: block,
    };
  }
  if (!isObject(block)) {
    return null;
  }
  const type = block.type;
  if (type === "text" && isString(block.text)) {
    return {
      [SemanticConventions.MESSAGE_CONTENT_TYPE]: "text",
      [SemanticConventions.MESSAGE_CONTENT_TEXT]: block.text,
    };
  }
  if (type === "image_url" || type === "image") {
    const url = getImageUrlFromBlock(block);
    if (url != null) {
      return {
        [SemanticConventions.MESSAGE_CONTENT_TYPE]: "image",
        [SemanticConventions.MESSAGE_CONTENT_IMAGE]: {
          [SemanticConventions.IMAGE_URL]: url,
        },
      };
    }
  }
  return null;
}

function getFunctionCallDataFromAdditionalKwargs(
  additionalKwargs: Record<string, unknown>,
): LLMMessageFunctionCall {
  const functionCall = additionalKwargs.function_call;
  if (!isObject(functionCall)) {
    return {};
  }
  const functionCallName = isString(functionCall.name) ? functionCall.name : undefined;
  const functionCallArgs = isString(functionCall.args) ? functionCall.args : undefined;
  return {
    [SemanticConventions.MESSAGE_FUNCTION_CALL_NAME]: functionCallName,
    [SemanticConventions.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON]: functionCallArgs,
  };
}

/**
 * Gets the tool calls from the langchain message additional kwargs and formats them into OpenInference attributes.
 * @param additionalKwargs - The langchain message additional kwargs to extract the tool calls from
 * @returns the OpenInference attributes for the tool calls
 */
function getToolCallDataFromAdditionalKwargs(
  additionalKwargs: Record<string, unknown>,
): LLMMessageToolCalls {
  const toolCalls = additionalKwargs.tool_calls;
  if (!Array.isArray(toolCalls)) {
    return {};
  }
  const formattedToolCalls = toolCalls.map((toolCall) => {
    if (!isObject(toolCall) && !isObject(toolCall.function)) {
      return {};
    }
    const toolCallName = isString(toolCall.function.name) ? toolCall.function.name : undefined;
    const toolCallArgs = isString(toolCall.function.arguments)
      ? toolCall.function.arguments
      : undefined;
    return {
      [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: toolCallName,
      [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: toolCallArgs,
    };
  });
  return {
    [SemanticConventions.MESSAGE_TOOL_CALLS]: formattedToolCalls,
  };
}

/**
 * Parses a langchain message into OpenInference attributes.
 * @param messageData - The langchain message data to parse
 * @returns The OpenInference attributes for the message
 */
function parseMessage(messageData: Record<string, unknown>): LLMMessage {
  const message: LLMMessage = {};

  const maybeRole = getRoleFromMessageData(messageData);
  if (maybeRole != null) {
    message[SemanticConventions.MESSAGE_ROLE] = maybeRole;
  }

  const messageKwargs = messageData.lc_kwargs;
  if (!isObject(messageKwargs)) {
    return message;
  }
  const maybeContent = getContentFromMessageData(messageKwargs);
  if (maybeContent != null) {
    message[SemanticConventions.MESSAGE_CONTENT] = maybeContent;
  } else if (Array.isArray(messageKwargs.content)) {
    const contents = messageKwargs.content
      .map(parseMessageContentBlock)
      .filter((content): content is LLMMessageContent => content != null);
    if (contents.length > 0) {
      message[SemanticConventions.MESSAGE_CONTENTS] = contents;
    }
  }

  const additionalKwargs = messageKwargs.additional_kwargs;
  if (!isObject(additionalKwargs)) {
    return message;
  }
  return {
    ...message,
    ...getFunctionCallDataFromAdditionalKwargs(additionalKwargs),
    ...getToolCallDataFromAdditionalKwargs(additionalKwargs),
  };
}

/**
 * Formats the input messages of a langchain run into OpenInference attributes.
 * @param input - The input of a langchain run.
 * @returns The OpenInference attributes for the input messages.
 */
function formatInputMessages(input: Run["inputs"]): LLMMessagesAttributes | null {
  const maybeMessages = input.messages;
  if (!isNonEmptyArray(maybeMessages)) {
    return null;
  }

  // Only support the first 'set' of messages
  const firstMessages = maybeMessages[0];
  if (!isNonEmptyArray(firstMessages)) {
    return null;
  }

  const parsedMessages: LLMMessage[] = [];
  firstMessages.forEach((messageData) => {
    if (!isObject(messageData)) {
      return;
    }
    parsedMessages.push(parseMessage(messageData));
  });

  if (parsedMessages.length > 0) {
    return { [SemanticConventions.LLM_INPUT_MESSAGES]: parsedMessages };
  }

  return null;
}

/**
 * Gets the first generation of the output of a langchain run.
 * @param output - The output of a langchain run.
 * @returns The first generation of the output or null.
 */
function getFirstOutputGeneration(output: Run["outputs"]) {
  if (!isObject(output)) {
    return null;
  }
  const maybeGenerations = output.generations;
  if (!isNonEmptyArray(maybeGenerations)) {
    return null;
  }
  // Only support the first 'set' of generations
  const firstGeneration = maybeGenerations[0];
  if (!isNonEmptyArray(firstGeneration)) {
    return null;
  }
  return firstGeneration;
}

/**
 * Formats the output messages of a langchain run into OpenInference attributes.
 * @param output - The output of a langchain run.
 * @returns The OpenInference attributes for the output messages.
 */
function formatOutputMessages(output: Run["outputs"]): LLMMessagesAttributes | null {
  const firstGeneration = getFirstOutputGeneration(output);
  if (firstGeneration == null) {
    return null;
  }
  const parsedMessages: LLMMessage[] = [];
  firstGeneration.forEach((generation) => {
    if (!isObject(generation) || !isObject(generation.message)) {
      return;
    }
    parsedMessages.push(parseMessage(generation.message));
  });

  if (parsedMessages.length > 0) {
    return { [SemanticConventions.LLM_OUTPUT_MESSAGES]: parsedMessages };
  }

  return null;
}

/**
 * Parses a langchain retrieval document into OpenInference attributes.
 * @param document - The langchain retrieval document to parse
 * @returns The OpenInference attributes for the retrieval document
 */
function parseRetrievalDocument(document: unknown) {
  if (!isObject(document)) {
    return null;
  }
  const parsedDocument: RetrievalDocument = {};
  if (isString(document.pageContent)) {
    parsedDocument["document.content"] = document.pageContent;
  }
  if (isObject(document.metadata)) {
    parsedDocument["document.metadata"] = safelyJSONStringify(document.metadata) ?? undefined;
  }
  return parsedDocument;
}

/**
 * Formats the retrieval documents of a langchain run into OpenInference attributes.
 * @param run - The langchain run to extract the retrieval documents from
 * @returns The OpenInference attributes for the retrieval documents.
 */
function formatRetrievalDocuments(run: Run) {
  const normalizedRunType = run.run_type.toLowerCase();
  if (normalizedRunType !== "retriever") {
    return null;
  }
  if (!isObject(run.outputs) || !Array.isArray(run.outputs.documents)) {
    return null;
  }
  return {
    [RETRIEVAL_DOCUMENTS]: run.outputs.documents
      .map(parseRetrievalDocument)
      .filter((doc) => doc != null),
  };
}

/**
 * Formats the invocation params and tool schemas from the langchain run extra data.
 * @param runExtra - The extra data from a langchain run
 * @returns The OpenInference attributes for the invocation params and tools
 */
function formatLLMParams(runExtra: Run["extra"]): LLMParameterAttributes | null {
  if (!isObject(runExtra) || !isObject(runExtra.invocation_params)) {
    return null;
  }
  const openInferenceParams: LLMParameterAttributes = {};

  openInferenceParams[SemanticConventions.LLM_INVOCATION_PARAMETERS] =
    safelyJSONStringify(runExtra.invocation_params) ?? undefined;

  // add tool json schema if present in the invocation params
  const tools = runExtra.invocation_params.tools;
  if (Array.isArray(tools)) {
    tools.forEach((tool, index) => {
      const toolJsonSchema = safelyJSONStringify(tool);
      if (toolJsonSchema) {
        const key =
          `${SemanticConventions.LLM_TOOLS}.${index}.${SemanticConventions.TOOL_JSON_SCHEMA}` as const;
        openInferenceParams[key] = toolJsonSchema;
      }
    });
  }
  return openInferenceParams;
}

/**
 * Gets the first non-blank string among an object's `model_name` and `model` fields.
 */
function getModelNameFromObject(value: unknown): string | undefined {
  if (!isObject(value)) {
    return undefined;
  }
  return getNonBlankString(value.model_name) ?? getNonBlankString(value.model);
}

/**
 * Formats the model name of a langchain run into OpenInference attributes.
 *
 * Matches the Python instrumentation's precedence: the model the response
 * reports in `llmOutput` (e.g. `@langchain/anthropic`'s resolved model
 * version), then the model the chat model reports to LangChain as
 * `ls_model_name` (the only place `@langchain/google`'s chat models report it),
 * then the model in the invocation params.
 * @param run - The langchain run to extract the model name from
 * @returns The OpenInference attributes for the model name
 */
function formatModelName(run: Run): ModelNameAttributes | null {
  const runExtra = isObject(run.extra) ? run.extra : undefined;
  const modelName =
    getModelNameFromObject(isObject(run.outputs) ? run.outputs.llmOutput : undefined) ??
    parseLangSmithParams(runExtra?.metadata).ls_model_name ??
    getModelNameFromObject(runExtra?.invocation_params);
  if (modelName == null) {
    return null;
  }
  return { [SemanticConventions.LLM_MODEL_NAME]: modelName };
}

/**
 * Formats the provider and system of a langchain run into OpenInference
 * attributes, from the `ls_provider` that LangChain integrations report in the
 * run's metadata.
 * @param runExtra - The extra data from a langchain run
 * @returns The OpenInference attributes for the provider and system
 */
function formatLLMProvider(runExtra: Run["extra"]): LLMProviderAttributes | null {
  if (!isObject(runExtra)) {
    return null;
  }
  const lsProvider = parseLangSmithParams(runExtra.metadata).ls_provider;
  if (lsProvider == null) {
    return null;
  }
  const system = getLLMSystem(lsProvider);
  return {
    [SemanticConventions.LLM_PROVIDER]: getLLMProvider(lsProvider),
    ...(system != null && { [SemanticConventions.LLM_SYSTEM]: system }),
  };
}

function getTemplateFromSerialized(serialized: Run["serialized"]) {
  if (!isObject(serialized) || !isObject(serialized.kwargs)) {
    return null;
  }
  const messages = serialized.kwargs.messages;
  if (!isNonEmptyArray(messages)) {
    return null;
  }
  const firstMessage = messages[0];
  if (!isObject(firstMessage) || !isObject(firstMessage.prompt)) {
    return null;
  }
  const template = firstMessage.prompt.template;
  if (!isString(template)) {
    return null;
  }
  return template;
}

const safelyGetTemplateFromSerialized = withSafety({
  fn: getTemplateFromSerialized,
});

/**
 * A best effort function to extract the prompt template from a langchain run.
 * @param run - The langchain run to extract the prompt template from
 * @returns The OpenInference attributes for the prompt template
 */
function formatPromptTemplate(run: Run): PromptTemplateAttributes | null {
  if (run.run_type.toLowerCase() !== "prompt") {
    return null;
  }
  return {
    [SemanticConventions.PROMPT_TEMPLATE_VARIABLES]: safelyJSONStringify(run.inputs) ?? undefined,
    [SemanticConventions.PROMPT_TEMPLATE_TEMPLATE]:
      safelyGetTemplateFromSerialized(run.serialized) ?? undefined,
  };
}

function getTokenCount(maybeCount: unknown) {
  return isNumber(maybeCount) ? maybeCount : undefined;
}

/**
 * A function that determines if a string is JSON like
 * @param str - The string to check
 * @returns true if the string is JSON
 */
function isJSONString(str: string) {
  try {
    JSON.parse(str);
    return true;
  } catch {
    return false;
  }
}

/**
 * Formats the token counts of a langchain run into OpenInference attributes.
 * @param outputs - The outputs of a langchain run
 * @returns The OpenInference attributes for the token counts
 *
 * @see https://github.com/langchain-ai/langchainjs/blob/main/langchain-core/src/language_models/chat_models.ts#L403 for how token counts get added to outputs
 */
function formatTokenCounts(outputs: Run["outputs"]): TokenCountAttributes | null {
  if (!isObject(outputs)) {
    return null;
  }
  const firstGeneration = getFirstOutputGeneration(outputs);

  /**
   * Some community models have non standard output structures and show token counts in different places notable ChatBedrock
   * @see https://github.com/langchain-ai/langchainjs/blob/a173e300ef9ada416220876a2739e024b3a7f268/libs/langchain-community/src/chat_models/bedrock/web.ts
   */
  // Generations is an array of arrays containing messages
  const maybeGenerationComponent = firstGeneration != null ? firstGeneration[0] : null;
  const maybeMessage = isObject(maybeGenerationComponent) ? maybeGenerationComponent.message : null;
  const usageMetadata = isObject(maybeMessage) ? maybeMessage.usage_metadata : null;
  if (isObject(usageMetadata)) {
    const tokenCountAttributes: TokenCountAttributes = {
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: getTokenCount(usageMetadata.output_tokens),
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: getTokenCount(usageMetadata.input_tokens),
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: getTokenCount(usageMetadata.total_tokens),
    };
    // Parse out the prompt / input token details.
    // Note we fallback to undefined if the token details are not present just to save keys
    if (isObject(usageMetadata.input_token_details)) {
      tokenCountAttributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] =
        getTokenCount(usageMetadata.input_token_details.cache_read) || undefined;
      tokenCountAttributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE] =
        getTokenCount(usageMetadata.input_token_details.cache_creation) || undefined;
      tokenCountAttributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO] =
        getTokenCount(usageMetadata.input_token_details.audio) || undefined;
    }
    // Parse out the completion / output token details
    if (isObject(usageMetadata.output_token_details)) {
      tokenCountAttributes[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING] =
        getTokenCount(usageMetadata.output_token_details.reasoning) || undefined;
      tokenCountAttributes[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_AUDIO] =
        getTokenCount(usageMetadata.output_token_details.audio) || undefined;
    }
    return tokenCountAttributes;
  }
  const llmOutput = outputs.llmOutput;
  if (!isObject(llmOutput)) {
    return null;
  }
  if (isObject(llmOutput.tokenUsage)) {
    return {
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: getTokenCount(
        llmOutput.tokenUsage.completionTokens,
      ),
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: getTokenCount(
        llmOutput.tokenUsage.promptTokens,
      ),
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: getTokenCount(llmOutput.tokenUsage.totalTokens),
    };
  }
  /**
   * In the case of streamed outputs, the token counts are not available
   * only estimated counts provided by langchain (not the model provider) are available
   */
  if (isObject(llmOutput.estimatedTokenUsage)) {
    return {
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: getTokenCount(
        llmOutput.estimatedTokenUsage.completionTokens,
      ),
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: getTokenCount(
        llmOutput.estimatedTokenUsage.promptTokens,
      ),
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: getTokenCount(
        llmOutput.estimatedTokenUsage.totalTokens,
      ),
    };
  }

  /**
   * In some cases community models have a different output structure do to the way they extend the base model
   * Notably ChatBedrock may have tokens stored in this format instead of normalized
   * @see https://github.com/langchain-ai/langchainjs/blob/a173e300ef9ada416220876a2739e024b3a7f268/libs/langchain-community/src/chat_models/bedrock/web.ts for ChatBedrock
   * and
   * @see https://github.com/langchain-ai/langchainjs/blob/main/langchain-core/src/language_models/chat_models.ts#L403 for nomalization
   */
  if (isObject(llmOutput.usage)) {
    const maybePromptTokens = getTokenCount(llmOutput.usage.input_tokens);
    const maybeCompletionTokens = getTokenCount(llmOutput.usage.output_tokens);
    let maybeTotalTokens = getTokenCount(llmOutput.usage.total_tokens);
    if (maybeTotalTokens == null) {
      maybeTotalTokens =
        isNumber(maybePromptTokens) && isNumber(maybeCompletionTokens)
          ? maybePromptTokens + maybeCompletionTokens
          : undefined;
    }
    return {
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: getTokenCount(maybeCompletionTokens),
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: getTokenCount(maybePromptTokens),
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: maybeTotalTokens,
    };
  }
  return null;
}

function getFinishReason(metadata: unknown): string | null {
  if (!isObject(metadata)) {
    return null;
  }
  for (const key of FINISH_REASON_KEYS) {
    const finishReason = metadata[key];
    if (isString(finishReason) && finishReason.length > 0) {
      return finishReason;
    }
  }
  return null;
}

/**
 * Formats the finish reason of a langchain run into OpenInference attributes.
 * @param outputs - The outputs of a langchain run
 * @returns The OpenInference attributes for the finish reason
 */
function formatFinishReason(outputs: Run["outputs"]) {
  const firstGeneration = getFirstOutputGeneration(outputs);
  if (firstGeneration == null || !isObject(firstGeneration[0])) {
    return null;
  }
  const generation = firstGeneration[0];

  const generationFinishReason = getFinishReason(generation.generationInfo);
  if (generationFinishReason != null) {
    return { [SemanticConventions.LLM_FINISH_REASON]: generationFinishReason };
  }

  if (!isObject(generation.message)) {
    return null;
  }
  let responseMetadata = generation.message.response_metadata;
  if (!isObject(responseMetadata) && isObject(generation.message.lc_kwargs)) {
    responseMetadata = generation.message.lc_kwargs.response_metadata;
  }
  const responseMetadataFinishReason = getFinishReason(responseMetadata);
  return responseMetadataFinishReason == null
    ? null
    : { [SemanticConventions.LLM_FINISH_REASON]: responseMetadataFinishReason };
}

/**
 * Formats the function calls of a langchain run into OpenInference attributes.
 * @param outputs - The outputs of a langchain run
 * @returns The OpenInference attributes for the function calls
 */
function formatFunctionCalls(outputs: Run["outputs"]) {
  const firstGeneration = getFirstOutputGeneration(outputs);
  if (firstGeneration == null) {
    return null;
  }
  const maybeGeneration = firstGeneration[0];
  if (!isObject(maybeGeneration) || !isObject(maybeGeneration.message)) {
    return null;
  }

  const additionalKwargs = maybeGeneration.message.additional_kwargs;

  if (!isObject(additionalKwargs) || !isObject(additionalKwargs.function_call)) {
    return null;
  }

  return {
    [SemanticConventions.LLM_FUNCTION_CALL]: safelyJSONStringify(additionalKwargs.function_call),
  };
}

/**
 * Formats the tool calls of a langchain run into OpenInference attributes.
 * @param run - The langchain run to extract the tool calls from
 * @returns The OpenInference attributes for the tool calls
 */
function formatToolCalls(run: Run) {
  const normalizedRunType = run.run_type.toLowerCase();
  if (normalizedRunType !== "tool") {
    return null;
  }
  const toolAttributes: ToolAttributes = {
    [SemanticConventions.TOOL_NAME]: run.name,
  };
  if (!isObject(run.serialized)) {
    return toolAttributes;
  }
  if (isString(run.serialized.name)) {
    toolAttributes[SemanticConventions.TOOL_NAME] = run.serialized.name;
  }
  if (isString(run.serialized.description)) {
    toolAttributes[SemanticConventions.TOOL_DESCRIPTION] = run.serialized.description;
  }
  return toolAttributes;
}

/**
 * Formats the metadata of a langchain run into OpenInference attributes.
 * @param run - The langchain run to extract the metadata from
 * @returns The OpenInference attributes for the metadata
 */
function formatMetadata(run: Run) {
  if (!isObject(run.extra) || !isObject(run.extra.metadata)) {
    return null;
  }
  return {
    [SemanticConventions.METADATA]: safelyJSONStringify(run.extra.metadata),
  };
}

/**
 * Formats the session id of a langchain run into OpenInference attributes.
 *
 * @see https://docs.smith.langchain.com/observability/how_to_guides/monitoring/threads#group-traces-into-threads
 *
 * @param run - The langchain run to extract the session id from
 * @returns The OpenInference attributes for the session id
 */
function formatSessionId(run: Run) {
  if (!isObject(run.extra)) {
    return null;
  }
  const metadata = run.extra.metadata;
  if (!isObject(metadata)) {
    return null;
  }
  const sessionId = SESSION_ID_KEYS.find((key) => isString(metadata[key]));
  if (sessionId == null) {
    return null;
  }
  return {
    [SemanticConventions.SESSION_ID]: metadata[sessionId],
  };
}

export const safelyFlattenAttributes = withSafety({
  fn: flattenAttributes,
  onError: onError("Error flattening attributes"),
});
export const safelyFormatIO = withSafety({
  fn: formatIO,
  onError: onError("Error formatting IO"),
});
export const safelyFormatInputMessages = withSafety({
  fn: formatInputMessages,
  onError: onError("Error formatting input messages"),
});
export const safelyFormatOutputMessages = withSafety({
  fn: formatOutputMessages,
  onError: onError("Error formatting output messages"),
});
export const safelyGetOpenInferenceSpanKindFromRunType = withSafety({
  fn: getOpenInferenceSpanKindFromRunType,
  onError: onError("Error getting OpenInference span kind from run type"),
});
export const safelyFormatRetrievalDocuments = withSafety({
  fn: formatRetrievalDocuments,
  onError: onError("Error formatting retrieval documents"),
});
export const safelyFormatLLMParams = withSafety({
  fn: formatLLMParams,
  onError: onError("Error formatting LLM params"),
});
export const safelyFormatModelName = withSafety({
  fn: formatModelName,
  onError: onError("Error formatting model name"),
});
export const safelyFormatLLMProvider = withSafety({
  fn: formatLLMProvider,
  onError: onError("Error formatting LLM provider"),
});
export const safelyFormatPromptTemplate = withSafety({
  fn: formatPromptTemplate,
  onError: onError("Error formatting prompt template"),
});
export const safelyFormatTokenCounts = withSafety({
  fn: formatTokenCounts,
  onError: onError("Error formatting token counts"),
});
export const safelyFormatFinishReason = withSafety({
  fn: formatFinishReason,
  onError: onError("Error formatting finish reason"),
});
export const safelyFormatFunctionCalls = withSafety({
  fn: formatFunctionCalls,
  onError: onError("Error formatting function calls"),
});
export const safelyFormatToolCalls = withSafety({
  fn: formatToolCalls,
  onError: onError("Error formatting tool calls"),
});
export const safelyFormatMetadata = withSafety({
  fn: formatMetadata,
  onError: onError("Error formatting metadata"),
});
export const safelyFormatSessionId = withSafety({
  fn: formatSessionId,
  onError: onError("Error formatting session id"),
});
