import type {
  SDKAssistantMessage,
  SDKResultError,
  SDKResultMessage,
  SDKResultSuccess,
  SDKSystemMessage,
} from "@anthropic-ai/claude-agent-sdk";
import type { Attributes } from "@opentelemetry/api";

import {
  getInputAttributes,
  getLLMAttributes,
  getOutputAttributes,
  safelyJSONStringify,
} from "@arizeai/openinference-core";
import { MimeType, SemanticConventions } from "@arizeai/openinference-semantic-conventions";

/**
 * Type guard: checks if a message is a system init message.
 */
export function isSystemInitMessage(msg: unknown): msg is SDKSystemMessage {
  return (
    msg != null &&
    typeof msg === "object" &&
    "type" in msg &&
    msg.type === "system" &&
    "subtype" in msg &&
    msg.subtype === "init" &&
    "session_id" in msg &&
    "model" in msg
  );
}

/**
 * Type guard: checks if a message is a result success message.
 */
export function isResultSuccessMessage(msg: unknown): msg is SDKResultSuccess {
  return (
    msg != null &&
    typeof msg === "object" &&
    "type" in msg &&
    msg.type === "result" &&
    "subtype" in msg &&
    msg.subtype === "success" &&
    "result" in msg &&
    "usage" in msg
  );
}

/**
 * Type guard: checks if a message is a result error message.
 */
export function isResultErrorMessage(msg: unknown): msg is SDKResultError {
  if (msg == null || typeof msg !== "object" || !("subtype" in msg)) return false;
  const subtype = msg.subtype;
  return (
    "type" in msg &&
    msg.type === "result" &&
    typeof subtype === "string" &&
    subtype.startsWith("error") &&
    "usage" in msg
  );
}

/**
 * Type guard: checks if a message is any kind of result message (success or error).
 */
export function isResultMessage(msg: unknown): msg is SDKResultMessage {
  return isResultSuccessMessage(msg) || isResultErrorMessage(msg);
}

/**
 * Gets the span status message for a result that reports a failed run, or undefined if the
 * message is not one. When an API error ends a run, the SDK sends a result with subtype
 * "success" and `is_error: true`, and puts the error text in `result`. That text is output,
 * so it is left out of the status message, which output masking does not cover.
 *
 * @param msg - An SDK message of any type
 * @returns The ERROR status message for a failed result, or undefined for any other message
 */
export function getResultErrorMessage(msg: unknown): string | undefined {
  if (isResultErrorMessage(msg)) return `Result error: ${msg.subtype}`;
  if (isResultSuccessMessage(msg) && msg.is_error) return "Result error: the run failed";
  return undefined;
}

/**
 * Type guard: checks if a message is an assistant message.
 */
export function isAssistantMessage(msg: unknown): msg is SDKAssistantMessage {
  return (
    msg != null &&
    typeof msg === "object" &&
    "type" in msg &&
    msg.type === "assistant" &&
    "message" in msg &&
    msg.message != null &&
    typeof msg.message === "object" &&
    "stop_reason" in msg.message
  );
}

/**
 * Extracts attributes from a system init message.
 */
export function extractInitAttributes(msg: SDKSystemMessage): {
  sessionId: string;
  model: string;
  tools: string[];
} {
  return {
    sessionId: msg.session_id,
    model: msg.model,
    tools: msg.tools,
  };
}

/**
 * Extracts the model's stop reason from a result message. The top-level
 * `stop_reason` field is available in Claude Agent SDK 0.2.31 and later.
 */
function extractStopReason(msg: SDKResultMessage): string | undefined {
  return msg.stop_reason ? String(msg.stop_reason) : undefined;
}

/**
 * Extracts the model's stop reason from an assistant message. Claude Agent SDK
 * versions 0.2.0 through 0.2.30 expose it only at `message.stop_reason`.
 */
export function extractAssistantStopReason(msg: SDKAssistantMessage): string | undefined {
  return msg.message.stop_reason ? String(msg.message.stop_reason) : undefined;
}

/**
 * Extracts token-count attributes from a result message's usage.
 *
 * Anthropic's `input_tokens` excludes prompt-cache tokens, and the Claude
 * Agent SDK serves most of Claude Code's system prompt from the cache, so
 * cache reads and writes are folded back into the prompt and total counts
 * (matching the Python instrumentor and the Anthropic instrumentor).
 */
function extractUsageAttributes(usage: SDKResultMessage["usage"]): Attributes {
  const cacheRead = usage.cache_read_input_tokens ?? 0;
  const cacheWrite = usage.cache_creation_input_tokens ?? 0;
  const prompt = usage.input_tokens + cacheRead + cacheWrite;
  return getLLMAttributes({
    tokenCount: {
      prompt,
      completion: usage.output_tokens,
      total: prompt + usage.output_tokens,
      promptDetails: { cacheRead, cacheWrite },
    },
  });
}

/**
 * Extracts span attributes from a result success message.
 */
export function extractResultSuccessAttributes(msg: SDKResultSuccess): Attributes {
  const stopReason = extractStopReason(msg);
  return {
    ...getOutputAttributes(msg.result),
    ...extractUsageAttributes(msg.usage),
    [SemanticConventions.LLM_COST_TOTAL]: msg.total_cost_usd,
    [SemanticConventions.SESSION_ID]: msg.session_id,
    ...(stopReason != null ? { [SemanticConventions.LLM_FINISH_REASON]: stopReason } : {}),
  };
}

/**
 * Extracts span attributes from a result error message.
 */
export function extractResultErrorAttributes(msg: SDKResultError): Attributes {
  const errorMessages = msg.errors;
  const outputAttrs =
    errorMessages && errorMessages.length > 0
      ? getOutputAttributes({
          value: safelyJSONStringify(errorMessages) ?? "",
          mimeType: MimeType.JSON,
        })
      : {};
  const stopReason = extractStopReason(msg);
  return {
    ...outputAttrs,
    ...extractUsageAttributes(msg.usage),
    [SemanticConventions.LLM_COST_TOTAL]: msg.total_cost_usd,
    [SemanticConventions.SESSION_ID]: msg.session_id,
    ...(stopReason != null ? { [SemanticConventions.LLM_FINISH_REASON]: stopReason } : {}),
  };
}

/**
 * Converts a prompt value into OpenTelemetry input attributes.
 * Strings produce text/plain attributes; objects are JSON-stringified.
 * Delegates to {@link getInputAttributes} from `@arizeai/openinference-core`.
 */
export function formatPromptAttributes(prompt: unknown): Attributes {
  if (typeof prompt === "string") {
    return getInputAttributes(prompt);
  }
  return getInputAttributes({ value: safelyJSONStringify(prompt) ?? "", mimeType: MimeType.JSON });
}
