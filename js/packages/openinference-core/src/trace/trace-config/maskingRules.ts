import type { AttributeValue } from "@opentelemetry/api";

import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import { REDACTED_VALUE } from "./constants";
import type { MaskingRule, MaskingRuleArgs } from "./types";

/**
 * Masks (redacts) input text in LLM input messages.
 * Will mask information stored under the key `llm.input_messages.[i].message.content`.
 * @example
 * ```typescript
 *  maskInputTextRule.condition({
 *      config: {hideInputText: true},
 *      key: "llm.input_messages.[i].message.content"
 *  }) // returns true so the rule applies and the value will be redacted
 * ```
 */
const maskInputTextRule: MaskingRule = {
  condition: ({ config, key }) =>
    config.hideInputText &&
    key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
    key.includes(SemanticConventions.MESSAGE_CONTENT) &&
    !key.includes(SemanticConventions.MESSAGE_CONTENTS),
  action: () => REDACTED_VALUE,
};

/**
 * Masks (redacts) output text in LLM output messages.
 * Will mask information stored under the key `llm.output_messages.[i].message.content`.
 * @example
 * ```typescript
 *  maskOutputTextRule.condition({
 *      config: {hideOutputText: true},
 *      key: "llm.output_messages.[i].message.content"
 *  }) // returns true so the rule applies and the value will be redacted
 * ```
 */
const maskOutputTextRule: MaskingRule = {
  condition: ({ config, key }) =>
    config.hideOutputText &&
    key.includes(SemanticConventions.LLM_OUTPUT_MESSAGES) &&
    key.includes(SemanticConventions.MESSAGE_CONTENT) &&
    !key.includes(SemanticConventions.MESSAGE_CONTENTS),
  action: () => REDACTED_VALUE,
};

/**
 * Masks (redacts) input text content in LLM input messages.
 * Will mask information stored under the key `llm.input_messages.[i].message.contents.[j].message_content.text`.
 * @example
 * ```typescript
 *  maskInputTextContentRule.condition({
 *      config: {hideInputText: true},
 *      key: "llm.input_messages.[i].message.contents.[j].message_content.text"
 *  }) // returns true so the rule applies and the value will be redacted
 * ```
 */
const maskInputTextContentRule: MaskingRule = {
  condition: ({ config, key }) =>
    config.hideInputText &&
    key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
    key.includes(SemanticConventions.MESSAGE_CONTENT_TEXT),
  action: () => REDACTED_VALUE,
};

/**
 * Masks (redacts) output text content in LLM output messages.
 * @example
 * ```typescript
 *  maskOutputTextContentRule.condition({
 *      config: {hideOutputText: true},
 *      key: "llm.output_messages.[i].message.contents.[j].message_content.text"
 *  }) // returns true so the rule applies and the value will be redacted
 * ```
 */
const maskOutputTextContentRule: MaskingRule = {
  condition: ({ config, key }) =>
    config.hideOutputText &&
    key.includes(SemanticConventions.LLM_OUTPUT_MESSAGES) &&
    key.includes(SemanticConventions.MESSAGE_CONTENT_TEXT),
  action: () => REDACTED_VALUE,
};

/**
 * Masks (removes) input images in LLM input messages.
 * @example
 * ```typescript
 *  maskInputImagesRule.condition({
 *      config: {hideInputImages: true},
 *      key: "llm.input_messages.[i].message.contents.[j].message_content.image"
 *  }) // returns true so the rule applies and the value will be removed
 * ```
 */
const maskInputImagesRule: MaskingRule = {
  condition: ({ config, key }) =>
    config.hideInputImages &&
    key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
    key.includes(SemanticConventions.MESSAGE_CONTENT_IMAGE),
  action: () => undefined,
};

/**
 * Returns true when `key` is `namespace` itself or an attribute nested under it.
 * For example, `input.images.0.image.url` is within the `input.images` namespace,
 * but `input.imageset.foo` is not.
 */
function isWithinImagesNamespace(key: string, namespace: string): boolean {
  return key === namespace || key.startsWith(`${namespace}.`);
}

/**
 * Masks (removes) span-level input images.
 * @example
 * ```typescript
 *  maskSpanInputImagesRule.condition({
 *      config: {hideInputImages: true},
 *      key: "input.images.0.image.url"
 *  }) // returns true so the rule applies and the value will be removed
 * ```
 */
const maskSpanInputImagesRule: MaskingRule = {
  condition: ({ config, key }) =>
    (config.hideInputs || config.hideInputImages) &&
    isWithinImagesNamespace(key, SemanticConventions.INPUT_IMAGES),
  action: () => undefined,
};

/**
 * Masks (removes) span-level output images.
 * @example
 * ```typescript
 *  maskSpanOutputImagesRule.condition({
 *      config: {hideOutputs: true},
 *      key: "output.images.0.image.url"
 *  }) // returns true so the rule applies and the value will be removed
 * ```
 */
const maskSpanOutputImagesRule: MaskingRule = {
  condition: ({ config, key }) =>
    config.hideOutputs && isWithinImagesNamespace(key, SemanticConventions.OUTPUT_IMAGES),
  action: () => undefined,
};

function isBase64Url(url?: AttributeValue): boolean {
  return typeof url === "string" && url.startsWith("data:image/") && url.includes("base64");
}

/**
 * Masks (redacts) base64 images that are too long.
 * @example
 * ```typescript
 *  maskLongBase64ImageRule.condition({
 *      config: {base64ImageMaxLength: 10},
 *      key: "llm.input_messages.[i].message.contents.[j].message_content.image.url",
 *      value: "data:image/base64,verylongbase64string"
 *  }) // returns true so the rule applies and the value will be redacted
 * ```
 */
const maskLongBase64ImageRule: MaskingRule = {
  condition: ({ config, key, value }) =>
    typeof value === "string" &&
    isBase64Url(value) &&
    value.length > config.base64ImageMaxLength &&
    key.endsWith(SemanticConventions.IMAGE_URL) &&
    ((key.includes(SemanticConventions.LLM_INPUT_MESSAGES) &&
      key.includes(SemanticConventions.MESSAGE_CONTENT_IMAGE)) ||
      isWithinImagesNamespace(key, SemanticConventions.INPUT_IMAGES) ||
      isWithinImagesNamespace(key, SemanticConventions.OUTPUT_IMAGES)),
  action: () => REDACTED_VALUE,
};

/**
 * Masks (removes) embedding vectors.
 * @example
 * ```typescript
 *  maskEmbeddingVectorsRule.condition({
 *      config: {hideEmbeddingVectors: true},
 *      key: "embedding.embeddings.[i].embedding.vector"
 *  }) // returns true so the rule applies and the value will be redacted
 * ```
 */
const maskEmbeddingVectorsRule: MaskingRule = {
  condition: ({ config, key }) =>
    config.hideEmbeddingVectors &&
    key.includes(SemanticConventions.EMBEDDING_EMBEDDINGS) &&
    key.includes(SemanticConventions.EMBEDDING_VECTOR),
  action: () => undefined,
};

/**
 * Masks (redacts) llm.prompts if hidePrompts is true.
 * @example
 * ```typescript
 *  maskPromptsRule.condition({
 *      config: {hidePrompts: true},
 *      key: "llm.prompts"
 *  }) // returns true so the rule applies and the value will be redacted
 * ```
 */
const maskPromptsRule: MaskingRule = {
  condition: ({ config, key }) => config.hidePrompts && key === SemanticConventions.LLM_PROMPTS,
  action: () => REDACTED_VALUE,
};

/**
 * Masks (removes) the tool definitions advertised to the LLM.
 * Will mask information stored under keys that include `llm.tools` such as
 * `llm.tools.[i].tool.json_schema`. Tool definitions are part of the request sent
 * to the LLM, so they are also hidden when `hideInputs` is true.
 * @example
 * ```typescript
 *  maskLLMToolsRule.condition({
 *      config: {hideLLMTools: true},
 *      key: "llm.tools.0.tool.json_schema"
 *  }) // returns true so the rule applies and the value will be removed
 * ```
 */
const maskLLMToolsRule: MaskingRule = {
  condition: ({ config, key }) =>
    (config.hideInputs || config.hideLLMTools) && key.includes(SemanticConventions.LLM_TOOLS),
  action: () => undefined,
};

/**
 * A list of {@link MaskingRule}s that are applied to span attributes to either redact or remove sensitive information.
 * The order of these rules is important as it can ensure appropriate masking of information
 * Rules should go from more specific to more general so that things like `llm.input_messages.[i].message.content` are masked with {@link REDACTED_VALUE} before the more generic masking of `llm.input_messages` with `undefined`.
 */
const maskingRules: MaskingRule[] = [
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
  maskInputTextRule,
  maskOutputTextRule,
  maskInputTextContentRule,
  maskOutputTextContentRule,
  maskInputImagesRule,
  maskSpanInputImagesRule,
  maskSpanOutputImagesRule,
  maskLongBase64ImageRule,
  maskEmbeddingVectorsRule,
  maskPromptsRule,
  maskLLMToolsRule,
];

/**
 * Applies the first matching {@link OISpan} masking rule to an OpenInference attribute.
 * Use this when processing attributes on spans created outside OpenInference.
 *
 * @param params.config - Resolved tracing options from {@link generateTraceConfig}.
 * @param params.key - OpenInference attribute name, such as `input.value`.
 * @param params.value - Original attribute value.
 * @returns `undefined` to omit the attribute, {@link REDACTED_VALUE} to hide its
 * contents, or the original value when no rule applies.
 * @example
 * ```ts
 * const config = generateTraceConfig({ hideInputs: true });
 * const value = mask({ config, key: SemanticConventions.INPUT_VALUE, value: "private" });
 * // value is REDACTED_VALUE
 * ```
 */
export function mask({ config, key, value }: MaskingRuleArgs): AttributeValue | undefined {
  for (const rule of maskingRules) {
    if (rule.condition({ config, key, value })) {
      return rule.action();
    }
  }
  return value;
}
