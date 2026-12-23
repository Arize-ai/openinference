import type { Attributes, AttributeValue } from "@opentelemetry/api";
import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";

import { REDACTED_VALUE, type TraceConfig } from "@arizeai/openinference-core";
import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

export type OversizedBase64ImageFlags = {
  hadOversizedInputBase64Image: boolean;
  hadOversizedOutputBase64Image: boolean;
};

type MaskingRuleArgs = {
  config: TraceConfig;
  key: string;
  value: AttributeValue | undefined;
};

type MaskingRule = {
  condition: (args: MaskingRuleArgs) => boolean;
  action: () => AttributeValue | undefined;
};

const isWithinImagesNamespace = (key: string, namespace: string): boolean =>
  key === namespace || key.startsWith(`${namespace}.`);

const isBase64ImageUrl = (value: unknown): value is string =>
  typeof value === "string" && value.startsWith("data:image/") && value.includes("base64");

export const isOversizedBase64ImageAttribute = (
  config: TraceConfig,
  key: string,
  value: unknown,
): "input" | "output" | null => {
  if (!isBase64ImageUrl(value) || value.length <= config.base64ImageMaxLength) {
    return null;
  }
  if (!key.endsWith(SemanticConventions.IMAGE_URL)) {
    return null;
  }
  if (
    (key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
      key.includes(SemanticConventions.MESSAGE_CONTENT_IMAGE)) ||
    isWithinImagesNamespace(key, SemanticConventions.INPUT_IMAGES)
  ) {
    return "input";
  }
  if (isWithinImagesNamespace(key, SemanticConventions.OUTPUT_IMAGES)) {
    return "output";
  }
  return null;
};

const SYSTEM_INSTRUCTIONS_METADATA_KEY = `${SemanticConventions.METADATA}.gen_ai.system_instructions`;

const isHiddenVercelInputKey = (key: string): boolean =>
  key === SemanticConventions.TOOL_PARAMETERS ||
  key === SemanticConventions.RERANKER_QUERY ||
  key.startsWith(`${SemanticConventions.RERANKER_INPUT_DOCUMENTS}.`) ||
  (key.includes(SemanticConventions.EMBEDDING_EMBEDDINGS) &&
    key.includes(SemanticConventions.EMBEDDING_TEXT)) ||
  key === "decision.state" ||
  key === "decision.questions";

const isHiddenVercelOutputKey = (key: string): boolean =>
  key.startsWith(`${SemanticConventions.RERANKER_OUTPUT_DOCUMENTS}.`) || key === "decision.answers";

const MASKING_RULES: MaskingRule[] = [
  {
    condition: ({ config, key }) => config.hideInputs && key === SemanticConventions.INPUT_VALUE,
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      config.hideInputs && key === SemanticConventions.INPUT_MIME_TYPE,
    action: () => undefined,
  },
  {
    condition: ({ config, key }) => config.hideOutputs && key === SemanticConventions.OUTPUT_VALUE,
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      config.hideOutputs && key === SemanticConventions.OUTPUT_MIME_TYPE,
    action: () => undefined,
  },
  {
    condition: ({ config, key }) =>
      (config.hideInputs || config.hideInputMessages) &&
      key.includes(SemanticConventions.LLM_INPUT_MESSAGES),
    action: () => undefined,
  },
  {
    condition: ({ config, key }) =>
      (config.hideOutputs || config.hideOutputMessages) &&
      key.includes(SemanticConventions.LLM_OUTPUT_MESSAGES),
    action: () => undefined,
  },
  {
    condition: ({ config, key }) =>
      config.hideInputText &&
      key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
      key.includes(SemanticConventions.MESSAGE_CONTENT) &&
      !key.includes(SemanticConventions.MESSAGE_CONTENTS),
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      config.hideOutputText &&
      key.includes(SemanticConventions.LLM_OUTPUT_MESSAGES) &&
      key.includes(SemanticConventions.MESSAGE_CONTENT) &&
      !key.includes(SemanticConventions.MESSAGE_CONTENTS),
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      config.hideInputText &&
      key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
      key.includes(SemanticConventions.MESSAGE_CONTENT_TEXT),
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      config.hideOutputText &&
      key.includes(SemanticConventions.LLM_OUTPUT_MESSAGES) &&
      key.includes(SemanticConventions.MESSAGE_CONTENT_TEXT),
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      config.hideInputImages &&
      key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
      key.includes(SemanticConventions.MESSAGE_CONTENT_IMAGE),
    action: () => undefined,
  },
  {
    condition: ({ config, key }) =>
      (config.hideInputs || config.hideInputImages) &&
      isWithinImagesNamespace(key, SemanticConventions.INPUT_IMAGES),
    action: () => undefined,
  },
  {
    condition: ({ config, key }) =>
      config.hideOutputs && isWithinImagesNamespace(key, SemanticConventions.OUTPUT_IMAGES),
    action: () => undefined,
  },
  {
    condition: ({ config, key, value }) =>
      isOversizedBase64ImageAttribute(config, key, value) != null,
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      config.hideEmbeddingVectors &&
      key.includes(SemanticConventions.EMBEDDING_EMBEDDINGS) &&
      key.includes(SemanticConventions.EMBEDDING_VECTOR),
    action: () => undefined,
  },
  {
    condition: ({ config, key }) => config.hidePrompts && key === SemanticConventions.LLM_PROMPTS,
    action: () => REDACTED_VALUE,
  },
  {
    condition: ({ config, key }) =>
      (config.hideInputs || config.hideLLMTools) && key.includes(SemanticConventions.LLM_TOOLS),
    action: () => undefined,
  },
  // Vercel-specific OpenInference attributes not covered by core masking rules
  {
    condition: ({ config, key }) => config.hideInputs && isHiddenVercelInputKey(key),
    action: () => undefined,
  },
  {
    condition: ({ config, key }) =>
      (config.hideInputs || config.hideInputMessages || config.hideInputText) &&
      key === SYSTEM_INSTRUCTIONS_METADATA_KEY,
    action: () => undefined,
  },
  {
    condition: ({ config, key }) => config.hideOutputs && isHiddenVercelOutputKey(key),
    action: () => undefined,
  },
];

/**
 * Mirrors `@arizeai/openinference-core`'s masking rules and extends them to
 * Vercel-specific OpenInference attributes (`tool.parameters`, `reranker.*`,
 * `embedding.text`, `decision.state/questions/answers`, and
 * `metadata.gen_ai.system_instructions`).
 *
 * Returns `undefined` when the attribute should be removed, `REDACTED_VALUE`
 * when it should be redacted, or the original value otherwise.
 */
export const maskOpenInferenceAttribute = (args: MaskingRuleArgs): AttributeValue | undefined => {
  for (const rule of MASKING_RULES) {
    if (rule.condition(args)) {
      return rule.action();
    }
  }
  return args.value;
};

export const applyTraceConfigMaskingToAttributes = (
  attributes: Attributes,
  config: TraceConfig,
): { masked: Attributes } & OversizedBase64ImageFlags => {
  const masked: Attributes = {};
  let hadOversizedInputBase64Image = false;
  let hadOversizedOutputBase64Image = false;

  for (const [key, value] of Object.entries(attributes)) {
    const oversizedKind = isOversizedBase64ImageAttribute(config, key, value);
    if (oversizedKind === "input") {
      hadOversizedInputBase64Image = true;
    } else if (oversizedKind === "output") {
      hadOversizedOutputBase64Image = true;
    }

    const nextValue = maskOpenInferenceAttribute({ config, key, value });
    if (nextValue !== undefined) {
      masked[key] = nextValue;
    }
  }

  return { masked, hadOversizedInputBase64Image, hadOversizedOutputBase64Image };
};

const HIDE_INPUT_SOURCE_KEYS = [
  "ai.prompt",
  "ai.prompt.messages",
  "ai.prompt.tools",
  "ai.prompt.toolChoice",
  "ai.value",
  "ai.values",
  "ai.toolCall.args",
  "ai.documents",
  "ai.decision.state",
  "ai.decision.questions",
  "gen_ai.input.messages",
  "gen_ai.system_instructions",
  "gen_ai.tool.definitions",
  "gen_ai.tool.call.arguments",
] as const;

const HIDE_INPUT_MESSAGE_OR_TEXT_SOURCE_KEYS = [
  "ai.prompt",
  "ai.prompt.messages",
  "gen_ai.input.messages",
  "gen_ai.system_instructions",
] as const;

const HIDE_INPUT_IMAGE_SOURCE_KEYS = [
  "ai.prompt",
  "ai.prompt.messages",
  "gen_ai.input.messages",
] as const;

const HIDE_OUTPUT_SOURCE_KEYS = [
  "ai.response.text",
  "ai.response.object",
  "ai.response.toolCalls",
  "ai.toolCall.result",
  "ai.ranking",
  "ai.decision.answers",
  "gen_ai.output.messages",
  "gen_ai.tool.call.result",
] as const;

const HIDE_OUTPUT_MESSAGE_OR_TEXT_SOURCE_KEYS = [
  "ai.response.text",
  "ai.response.object",
  "ai.response.toolCalls",
  "gen_ai.output.messages",
] as const;

const HIDE_OUTPUT_IMAGE_SOURCE_KEYS = [
  "ai.response.text",
  "ai.response.object",
  "gen_ai.output.messages",
] as const;

const HIDE_LLM_TOOL_SOURCE_KEYS = [
  "ai.prompt.tools",
  "ai.prompt.toolChoice",
  "gen_ai.tool.definitions",
] as const;

const HIDE_EMBEDDING_VECTOR_SOURCE_KEYS = ["ai.embedding", "ai.embeddings"] as const;

/**
 * Deletes raw Vercel `ai.*` and OpenTelemetry `gen_ai.*` source attributes
 * whose contents are hidden by `config` or redacted due to base64 image limits.
 */
export const stripHiddenSourceAttributes = (
  span: ReadableSpan,
  config: TraceConfig,
  flags: OversizedBase64ImageFlags,
): void => {
  const keysToDelete = new Set<string>();

  if (config.hideInputs) {
    HIDE_INPUT_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (config.hideInputMessages || config.hideInputText) {
    HIDE_INPUT_MESSAGE_OR_TEXT_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (config.hideInputImages || flags.hadOversizedInputBase64Image) {
    HIDE_INPUT_IMAGE_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (config.hideOutputs) {
    HIDE_OUTPUT_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (config.hideOutputMessages || config.hideOutputText) {
    HIDE_OUTPUT_MESSAGE_OR_TEXT_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (flags.hadOversizedOutputBase64Image) {
    HIDE_OUTPUT_IMAGE_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (config.hideLLMTools) {
    HIDE_LLM_TOOL_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (config.hideEmbeddingVectors) {
    HIDE_EMBEDDING_VECTOR_SOURCE_KEYS.forEach((key) => keysToDelete.add(key));
  }
  if (config.hidePrompts) {
    keysToDelete.add("ai.prompt");
  }

  for (const key of keysToDelete) {
    delete span.attributes[key];
  }
};
