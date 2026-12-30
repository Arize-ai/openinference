import type { Attributes } from "@opentelemetry/api";
import {
  ATTR_GEN_AI_INPUT_MESSAGES,
  ATTR_GEN_AI_OUTPUT_MESSAGES,
  ATTR_GEN_AI_SYSTEM_INSTRUCTIONS,
  ATTR_GEN_AI_TOOL_CALL_ARGUMENTS,
  ATTR_GEN_AI_TOOL_CALL_RESULT,
  ATTR_GEN_AI_TOOL_DEFINITIONS,
} from "@opentelemetry/semantic-conventions/incubating";

import { isDefined, mask, REDACTED_VALUE, type TraceConfig } from "@arizeai/openinference-core";
import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import type { OpenInferenceIOConventionKey } from "./types.js";
import { VercelAISemanticConventions } from "./VercelAISemanticConventions.js";

/** The GenAI converter also stores system instructions under `metadata`. */
const SYSTEM_INSTRUCTIONS_METADATA_KEY = `${SemanticConventions.METADATA}.${ATTR_GEN_AI_SYSTEM_INSTRUCTIONS}`;

/** Raw prompt containers can embed the same image as a flattened input message. */
const HIDE_INPUT_IMAGE_SOURCE_KEYS = [
  VercelAISemanticConventions.PROMPT,
  VercelAISemanticConventions.PROMPT_MESSAGES,
  ATTR_GEN_AI_INPUT_MESSAGES,
] as const;

/** Input text also appears outside the prompt on speech and system instruction spans. */
const HIDE_INPUT_MESSAGE_OR_TEXT_SOURCE_KEYS = [
  ...HIDE_INPUT_IMAGE_SOURCE_KEYS,
  VercelAISemanticConventions.REQUEST_TEXT,
  ATTR_GEN_AI_SYSTEM_INSTRUCTIONS,
  SYSTEM_INSTRUCTIONS_METADATA_KEY,
] as const;

/** Both tool definitions and the requested tool choice can reveal advertised tools. */
const HIDE_LLM_TOOL_SOURCE_KEYS = [
  VercelAISemanticConventions.PROMPT_TOOLS,
  VercelAISemanticConventions.PROMPT_TOOL_CHOICE,
  ATTR_GEN_AI_TOOL_DEFINITIONS,
] as const;

/** All request content covered by `hideInputs`, including non-chat operations. */
const HIDE_INPUT_SOURCE_KEYS = [
  ...HIDE_INPUT_MESSAGE_OR_TEXT_SOURCE_KEYS,
  ...HIDE_LLM_TOOL_SOURCE_KEYS,
  VercelAISemanticConventions.SCHEMA,
  VercelAISemanticConventions.EMBEDDING_TEXT,
  VercelAISemanticConventions.EMBEDDING_TEXTS,
  VercelAISemanticConventions.TOOL_CALL_ARGS,
  VercelAISemanticConventions.RERANK_DOCUMENTS,
  VercelAISemanticConventions.DECISION_STATE,
  VercelAISemanticConventions.DECISION_QUESTIONS,
  ATTR_GEN_AI_TOOL_CALL_ARGUMENTS,
] as const;

/** Serialized answers can contain either text or inline images. */
const RESPONSE_CONTENT_KEYS = [
  VercelAISemanticConventions.RESPONSE_TEXT,
  VercelAISemanticConventions.RESPONSE_OBJECT,
  ATTR_GEN_AI_OUTPUT_MESSAGES,
] as const;

/** Generated files carry base64 data independently of the serialized answer. */
const HIDE_OUTPUT_IMAGE_SOURCE_KEYS = [
  ...RESPONSE_CONTENT_KEYS,
  VercelAISemanticConventions.RESPONSE_FILES,
] as const;

/** Reasoning and generated tool arguments can also contain response text. */
const HIDE_OUTPUT_MESSAGE_OR_TEXT_SOURCE_KEYS = [
  ...RESPONSE_CONTENT_KEYS,
  VercelAISemanticConventions.RESPONSE_REASONING,
  VercelAISemanticConventions.RESPONSE_TOOL_CALLS,
] as const;

/** Drop response content under `hideOutputs` while retaining finish reasons and usage. */
const HIDE_OUTPUT_SOURCE_KEYS = [
  ...HIDE_OUTPUT_MESSAGE_OR_TEXT_SOURCE_KEYS,
  VercelAISemanticConventions.RESPONSE_FILES,
  VercelAISemanticConventions.TOOL_CALL_RESULT,
  VercelAISemanticConventions.RERANKING_OUTPUT,
  VercelAISemanticConventions.DECISION_ANSWERS,
  ATTR_GEN_AI_TOOL_CALL_RESULT,
] as const;

/** Single and batched embedding results have separate raw SDK attributes. */
const HIDE_EMBEDDING_VECTOR_SOURCE_KEYS = [
  VercelAISemanticConventions.EMBEDDING_VECTOR,
  VercelAISemanticConventions.EMBEDDING_VECTORS,
] as const;

/**
 * Removes raw SDK content and redacts an identical copy made by the IO converter.
 * Keep `input.value` or `output.value` when it differs from the hidden source.
 * @param params.attributes - Masked attributes to update in place.
 * @param params.keys - Raw source keys hidden by the current policy.
 * @param params.valueKey - Corresponding OpenInference IO key, if copied by the converter.
 */
function removeSourceKeys({
  attributes,
  keys,
  valueKey,
}: {
  attributes: Attributes;
  keys: readonly string[];
  valueKey?: OpenInferenceIOConventionKey;
}): void {
  for (const key of keys) {
    const source = attributes[key];
    if (isDefined(source) && isDefined(valueKey) && attributes[valueKey] === source) {
      attributes[valueKey] = REDACTED_VALUE;
    }
    delete attributes[key];
  }
}

/**
 * Checks for Vercel input copies outside the message tree covered by core masking.
 * @param key - Converted OpenInference attribute name.
 */
function isVercelInput(key: string): boolean {
  const isEmbeddingText =
    key.includes(SemanticConventions.EMBEDDING_EMBEDDINGS) &&
    key.includes(SemanticConventions.EMBEDDING_TEXT);
  return (
    key === SemanticConventions.TOOL_PARAMETERS ||
    key === SemanticConventions.RERANKER_QUERY ||
    key.startsWith(`${SemanticConventions.RERANKER_INPUT_DOCUMENTS}.`) ||
    isEmbeddingText
  );
}

/**
 * Applies core masking to context or span attributes, then removes Vercel-specific
 * copies. Only a newly redacted `image.url` triggers size-based source removal.
 * @param params.attributes - Original attributes, including any converted values.
 * @param params.config - Resolved processor configuration.
 * @returns A copy suitable for propagation or export with hidden keys omitted.
 */
export function applyTraceConfigMaskingToAttributes({
  attributes,
  config,
}: {
  attributes: Attributes;
  config: TraceConfig;
}): Attributes {
  const masked: Attributes = {};
  let hadOversizedInputBase64Image = false;
  let hadOversizedOutputBase64Image = false;

  for (const [key, value] of Object.entries(attributes)) {
    const maskedValue = mask({ config, key, value });
    if (!isDefined(maskedValue)) continue;
    const wasImageRedacted =
      maskedValue === REDACTED_VALUE &&
      value !== maskedValue &&
      key.endsWith(SemanticConventions.IMAGE_URL);
    if (wasImageRedacted) {
      if (key.startsWith(`${SemanticConventions.OUTPUT_IMAGES}.`)) {
        hadOversizedOutputBase64Image = true;
      } else {
        hadOversizedInputBase64Image = true;
      }
    }
    if (config.hideInputs && isVercelInput(key)) continue;
    if (config.hideOutputs && key.startsWith(`${SemanticConventions.RERANKER_OUTPUT_DOCUMENTS}.`)) {
      continue;
    }
    masked[key] = maskedValue;
  }

  stripHiddenSourceAttributes({
    attributes: masked,
    config,
    hadOversizedInputBase64Image,
    hadOversizedOutputBase64Image,
  });
  return masked;
}

/**
 * Remove SDK copies of content hidden by the processor. The broader input
 * policies include prompt images, even when no size limit was exceeded.
 * @param params.attributes - Masked copy to sanitize before propagation or export.
 * @param params.config - Resolved processor configuration.
 * @param params.hadOversizedInputBase64Image - Core redacted a prompt or input image.
 * @param params.hadOversizedOutputBase64Image - Core redacted an output image.
 */
function stripHiddenSourceAttributes({
  attributes,
  config,
  hadOversizedInputBase64Image,
  hadOversizedOutputBase64Image,
}: {
  attributes: Attributes;
  config: TraceConfig;
  hadOversizedInputBase64Image: boolean;
  hadOversizedOutputBase64Image: boolean;
}): void {
  const input = { attributes, valueKey: SemanticConventions.INPUT_VALUE };
  const output = { attributes, valueKey: SemanticConventions.OUTPUT_VALUE };
  if (config.hideInputs) {
    removeSourceKeys({ ...input, keys: HIDE_INPUT_SOURCE_KEYS });
  } else if (config.hideInputMessages || config.hideInputText) {
    removeSourceKeys({ ...input, keys: HIDE_INPUT_MESSAGE_OR_TEXT_SOURCE_KEYS });
  } else if (config.hideInputImages || hadOversizedInputBase64Image) {
    removeSourceKeys({ ...input, keys: HIDE_INPUT_IMAGE_SOURCE_KEYS });
  } else if (config.hidePrompts) {
    removeSourceKeys({ ...input, keys: [VercelAISemanticConventions.PROMPT] });
  }

  if (config.hideOutputs) {
    removeSourceKeys({ ...output, keys: HIDE_OUTPUT_SOURCE_KEYS });
  } else {
    if (config.hideOutputMessages || config.hideOutputText) {
      removeSourceKeys({ ...output, keys: HIDE_OUTPUT_MESSAGE_OR_TEXT_SOURCE_KEYS });
    }
    if (config.hideOutputMessages || hadOversizedOutputBase64Image) {
      removeSourceKeys({ ...output, keys: HIDE_OUTPUT_IMAGE_SOURCE_KEYS });
    }
  }
  if (config.hideLLMTools) {
    removeSourceKeys({ attributes, keys: HIDE_LLM_TOOL_SOURCE_KEYS });
  }
  if (config.hideEmbeddingVectors) {
    removeSourceKeys({ attributes, keys: HIDE_EMBEDDING_VECTOR_SOURCE_KEYS });
  }
}
