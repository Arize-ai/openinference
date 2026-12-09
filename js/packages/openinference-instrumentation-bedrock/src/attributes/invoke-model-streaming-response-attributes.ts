/**
 * Streaming response attribute extraction for AWS Bedrock InvokeModel instrumentation
 *
 * Handles extraction of semantic convention attributes from streaming InvokeModel responses including:
 * - Streaming content processing
 * - Tool call extraction from streams
 * - Token usage accumulation
 * - Real-time span attribute setting
 * - Safe stream splitting with original stream preservation
 */

import type { MessageStopEvent } from "@aws-sdk/client-bedrock-runtime";
import type { Span } from "@opentelemetry/api";
import { diag } from "@opentelemetry/api";

import { isObjectWithStringKeys, withSafety } from "@arizeai/openinference-core";
import { LLMSystem, SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import type { UsageAttributes } from "../types/bedrock-types";
import { setSpanAttribute } from "./attribute-helpers";
import {
  extractFinishReason,
  getPromptTokenCount,
  normalizeUsageAttributes,
} from "./invoke-model-helpers";

/**
 * Interface for raw stream chunks from AWS SDK (network level)
 */
interface StreamChunk {
  chunk: {
    bytes: Uint8Array;
  };
}

/**
 * Valid stream event data structure
 * Covers the common fields across different provider streaming formats
 */
interface StreamEventData {
  messageStop?: MessageStopEvent;
  type?: string;
  message?: {
    usage?: Record<string, unknown>;
  };
  content_block?: {
    type: string;
    text?: string;
    id?: string;
    name?: string;
    input?: Record<string, unknown>;
  };
  delta?: {
    type?: string;
    text?: string;
    partial_json?: string;
  };
  index?: number;
  usage?: Record<string, unknown>;
  // OpenAI Chat Completions chunk fields
  choices?: Array<{
    delta?: {
      content?: string | null;
      refusal?: string | null;
      tool_calls?: Array<{
        index?: number;
        id?: string;
        function?: { name?: string; arguments?: string };
      }>;
    };
  }>;

  // Amazon-specific fields
  outputText?: string;
  tokenCount?: number;
  "amazon-bedrock-invocationMetrics"?: {
    inputTokenCount?: number;
    outputTokenCount?: number;
  };
  contentBlockDelta?: {
    delta?: {
      text?: string;
    };
  };
  metadata?: {
    usage?: Record<string, unknown>;
  };

  // Meta-specific fields
  generation?: string;
  generation_token_count?: number;
  prompt_token_count?: number;
}

/**
 * Type guard to check if an unknown object is a valid stream chunk
 */
function isValidStreamChunk(chunk: unknown): chunk is StreamChunk {
  return (
    isObjectWithStringKeys(chunk) &&
    isObjectWithStringKeys(chunk.chunk) &&
    chunk.chunk.bytes instanceof Uint8Array
  );
}

/**
 * Type guard to check if parsed JSON data matches expected stream event structure
 */
function isValidStreamEventData(data: unknown): data is StreamEventData {
  return isObjectWithStringKeys(data);
}

/**
 * Stream processing state shared across chunk processors
 * Contains accumulated content and usage data during stream consumption
 */
interface ContentBlock {
  type: string;
  text?: string;
  id?: string;
  name?: string;
  input?: Record<string, unknown>;
}

interface StreamProcessingState {
  finishReason?: string;
  outputText: string;
  contentBlocks: ContentBlock[];
  rawUsageData: Record<string, unknown>;
  /** Tool blocks by content block index, with their partial input JSON */
  toolBlocksByIndex: Record<number, { block: ContentBlock; json: string }>;
}

/**
 * Parses the joined JSON fragments of each streamed tool call into its block's input.
 */
function finalizeToolInputs(state: StreamProcessingState): void {
  for (const { block, json } of Object.values(state.toolBlocksByIndex)) {
    if (!json) continue;
    try {
      block.input = JSON.parse(json);
    } catch (error) {
      diag.warn("Failed to parse streamed tool call arguments:", error);
    }
  }
}

/**
 * Adds an Anthropic `input_json_delta` fragment to its tool block. The fragments are only
 * valid JSON once joined.
 */
function appendToolInputFragment(data: StreamEventData, state: StreamProcessingState): void {
  if (
    data.type !== "content_block_delta" ||
    data.delta?.type !== "input_json_delta" ||
    typeof data.delta.partial_json !== "string" ||
    typeof data.index !== "number"
  ) {
    return;
  }
  const tool = state.toolBlocksByIndex[data.index];
  if (tool) tool.json += data.delta.partial_json;
}

/**
 * Processes Anthropic stream chunks and updates processing state
 * Handles message events, content blocks, and token usage with proper delta accumulation
 *
 * @param data The parsed stream event data
 * @param state Current processing state to update
 * @returns Updated processing state
 */
function processAnthropicStreamChunk(
  data: StreamEventData,
  state: StreamProcessingState,
): StreamProcessingState {
  // Type guard for Anthropic-specific events
  if (!data.type || typeof data.type !== "string") {
    return state;
  }

  if (data.type === "message_start" && data.message?.usage) {
    state.rawUsageData = { ...state.rawUsageData, ...data.message.usage };
  }

  if (data.type === "content_block_start" && data.content_block) {
    // Store tool use blocks for later processing, don't add duplicates
    if (data.content_block.type === "tool_use") {
      state.contentBlocks.push(data.content_block);
      if (typeof data.index === "number") {
        state.toolBlocksByIndex[data.index] = { block: data.content_block, json: "" };
      }
    }
  }

  appendToolInputFragment(data, state);

  if (data.type === "content_block_delta" && data.delta?.text) {
    // Accumulate all text into the main outputText string
    state.outputText += data.delta.text;
  }

  if (data.type === "message_delta" && data.usage) {
    state.rawUsageData = { ...state.rawUsageData, ...data.usage };
  }

  return state;
}

/**
 * Processes Meta stream chunks and updates processing state
 * Handles generation text and token counting with proper accumulation logic
 *
 * @param data The parsed stream event data
 * @param state Current processing state to update
 * @returns Updated processing state
 */
function processMetaStreamChunk(
  data: StreamEventData,
  state: StreamProcessingState,
): StreamProcessingState {
  // Meta text generation - accumulate all text
  if (typeof data.generation === "string") {
    state.outputText += data.generation;
  }

  // Meta token counting - generation_token_count is total, not incremental
  if (typeof data.generation_token_count === "number") {
    state.rawUsageData.generation_token_count = data.generation_token_count;
  }

  if (typeof data.prompt_token_count === "number") {
    state.rawUsageData.prompt_token_count = data.prompt_token_count;
  }

  return state;
}

/**
 * Collects OpenAI streamed tool call fragments by index. The arguments JSON is joined and
 * parsed once the stream ends.
 */
function accumulateOpenAIToolCalls(
  toolCalls: NonNullable<NonNullable<StreamEventData["choices"]>[number]["delta"]>["tool_calls"],
  state: StreamProcessingState,
): void {
  for (const toolCall of toolCalls ?? []) {
    const index = toolCall.index ?? 0;
    let tool = state.toolBlocksByIndex[index];
    if (!tool) {
      tool = {
        block: { type: "tool_use", id: toolCall.id, name: toolCall.function?.name },
        json: "",
      };
      state.toolBlocksByIndex[index] = tool;
      state.contentBlocks.push(tool.block);
    }
    tool.json += toolCall.function?.arguments ?? "";
  }
}

/**
 * Turns Bedrock invocation metrics into usage fields. Each count is kept on its own and the
 * total needs both.
 */
function getOpenAIMetricsUsage(
  metrics: { inputTokenCount?: number; outputTokenCount?: number } | undefined,
): Record<string, number> {
  const input = metrics?.inputTokenCount;
  const output = metrics?.outputTokenCount;
  const usage: Record<string, number> = {};
  if (typeof input === "number") usage.prompt_tokens = input;
  if (typeof output === "number") usage.completion_tokens = output;
  if (typeof input === "number" && typeof output === "number") {
    usage.total_tokens = input + output;
  }
  return usage;
}

/**
 * Processes OpenAI Chat Completions stream chunks (gpt-oss, GPT-5.x, GPT-6)
 */
function processOpenAIStreamChunk(
  data: StreamEventData,
  state: StreamProcessingState,
): StreamProcessingState {
  const delta = data.choices?.[0]?.delta;
  if (typeof delta?.content === "string") {
    state.outputText += delta.content;
  }
  // A refusal streams in delta.refusal instead of delta.content
  if (typeof delta?.refusal === "string") {
    state.outputText += delta.refusal;
  }
  accumulateOpenAIToolCalls(delta?.tool_calls, state);
  // Without stream_options.include_usage, gpt-oss sends no usage chunk, only Bedrock's
  // invocation metrics on the last chunk. They fill the gaps; a usage chunk always wins.
  state.rawUsageData = {
    ...getOpenAIMetricsUsage(data["amazon-bedrock-invocationMetrics"]),
    ...state.rawUsageData,
  };
  if (data.usage && typeof data.usage === "object") {
    state.rawUsageData = { ...state.rawUsageData, ...data.usage };
  }
  return state;
}

/**
 * Type guard to identify Titan streaming format
 * Checks for Titan-specific fields: outputText, tokenCount, or amazon-bedrock-invocationMetrics
 */
function isTitanStreamChunk(data: StreamEventData): boolean {
  return !!(
    typeof data.outputText === "string" ||
    typeof data.tokenCount === "number" ||
    data["amazon-bedrock-invocationMetrics"]
  );
}

/**
 * Type guard to identify Nova streaming format
 * Checks for Nova-specific fields: contentBlockDelta, metadata.usage, or usage with camelCase tokens
 */
function isNovaStreamChunk(data: StreamEventData): boolean {
  return !!(
    data.contentBlockDelta?.delta?.text ||
    data.metadata?.usage ||
    // Nova usage without type field - check for camelCase token names
    (data.usage &&
      typeof data.usage === "object" &&
      !data.type &&
      ("inputTokens" in data.usage ||
        "outputTokens" in data.usage ||
        "cacheReadInputTokenCount" in data.usage ||
        "cacheWriteInputTokenCount" in data.usage))
  );
}

/**
 * Processes Amazon Titan stream chunks and updates processing state
 * Handles Titan-specific fields: outputText, tokenCount, and invocationMetrics
 *
 * @param data The parsed stream event data
 * @param state Current processing state to update
 * @returns Updated processing state
 */
function processTitanStreamChunk(
  data: StreamEventData,
  state: StreamProcessingState,
): StreamProcessingState {
  // Titan text output
  if (typeof data.outputText === "string") {
    state.outputText += data.outputText;
  }

  // Titan incremental token counting
  if (typeof data.tokenCount === "number") {
    const currentOutputTokenCount = state.rawUsageData.outputTokenCount;
    state.rawUsageData.outputTokenCount =
      (typeof currentOutputTokenCount === "number" ? currentOutputTokenCount : 0) + data.tokenCount;
  }

  // Titan final metrics (appears at end of stream)
  if (data["amazon-bedrock-invocationMetrics"]) {
    const metrics = data["amazon-bedrock-invocationMetrics"];
    if (typeof metrics.inputTokenCount === "number") {
      state.rawUsageData.inputTextTokenCount = metrics.inputTokenCount;
    }
    if (typeof metrics.outputTokenCount === "number") {
      state.rawUsageData.outputTokenCount = metrics.outputTokenCount;
    }
  }

  return state;
}

/**
 * Processes Amazon Nova stream chunks and updates processing state
 * Handles Nova-specific fields: contentBlockDelta and metadata.usage
 *
 * @param data The parsed stream event data
 * @param state Current processing state to update
 * @returns Updated processing state
 */
function processNovaStreamChunk(
  data: StreamEventData,
  state: StreamProcessingState,
): StreamProcessingState {
  // Nova text output
  if (
    data.contentBlockDelta?.delta?.text &&
    typeof data.contentBlockDelta.delta.text === "string"
  ) {
    state.outputText += data.contentBlockDelta.delta.text;
  }

  // Nova usage from metadata field (common location)
  if (data.metadata?.usage) {
    state.rawUsageData = { ...state.rawUsageData, ...data.metadata.usage };
  }

  // Nova usage at top level (alternative format) - ensure it's not Anthropic
  if (data.usage && typeof data.usage === "object" && !data.type) {
    // Nova provides cache tokens in camelCase format
    const usage = data.usage as Record<string, unknown>;
    state.rawUsageData = { ...state.rawUsageData, ...usage };

    // Specifically capture cache tokens if present
    if (typeof usage.cacheReadInputTokenCount === "number") {
      state.rawUsageData.cacheReadInputTokenCount = usage.cacheReadInputTokenCount;
    }
    if (typeof usage.cacheWriteInputTokenCount === "number") {
      state.rawUsageData.cacheWriteInputTokenCount = usage.cacheWriteInputTokenCount;
    }
  }

  return state;
}

/**
 * Normalizes accumulated raw usage data into standardized UsageAttributes format
 * Uses the normalizeUsageAttributes helper with appropriate response structure for each provider
 * This is the single source of truth for token normalization - streaming processors only accumulate raw data
 *
 * @param rawUsageData The accumulated raw usage data from stream processing
 * @param modelType The LLM system type to determine normalization strategy
 * @returns Normalized UsageAttributes object
 */
function normalizeStreamUsageData(
  rawUsageData: Record<string, unknown>,
  modelType: LLMSystem,
): UsageAttributes {
  if (modelType === LLMSystem.ANTHROPIC) {
    // Wrap usage data in expected Anthropic format
    const wrappedUsageData = { usage: rawUsageData };
    return normalizeUsageAttributes(wrappedUsageData, modelType) || {};
  }

  if (modelType === LLMSystem.AMAZON) {
    // Auto-detect Nova vs Titan based on accumulated token field names
    const isNovaFormat =
      rawUsageData.inputTokens !== undefined ||
      rawUsageData.outputTokens !== undefined ||
      rawUsageData.cacheReadInputTokenCount !== undefined ||
      rawUsageData.cacheWriteInputTokenCount !== undefined;

    if (isNovaFormat) {
      // Nova format - create structure that passes isNovaResponse check
      // Nova uses camelCase field names (inputTokens, outputTokens, cacheReadInputTokenCount, etc.)
      const responseStructure = {
        output: { message: {} }, // Required for isNovaResponse type guard
        usage: rawUsageData,
      };
      return normalizeUsageAttributes(responseStructure, modelType) || {};
    } else {
      // Titan format - create structure that passes isTitanResponse check
      const responseStructure = {
        inputTextTokenCount: rawUsageData.inputTextTokenCount,
        results: rawUsageData.outputTokenCount
          ? [{ tokenCount: rawUsageData.outputTokenCount }]
          : [],
      };
      return normalizeUsageAttributes(responseStructure, modelType) || {};
    }
  }

  if (modelType === LLMSystem.OPENAI) {
    return normalizeUsageAttributes({ usage: rawUsageData }, modelType) || {};
  }

  if (modelType === LLMSystem.META) {
    // Meta uses raw usage data directly
    return normalizeUsageAttributes(rawUsageData, modelType) || {};
  }

  // Fallback for unknown providers
  return {};
}

/**
 * Sets streaming output attributes on the OpenTelemetry span
 * Processes accumulated content blocks and usage data into semantic convention attributes
 *
 * @param params Object containing span and accumulated streaming data
 */
function setStreamingOutputAttributes({
  span,
  finishReason,
  outputText,
  contentBlocks,
  usage,
}: {
  span: Span;
  finishReason?: string;
  outputText: string;
  contentBlocks: StreamProcessingState["contentBlocks"];
  usage: UsageAttributes;
}): void {
  // Create the output value structure like the original streaming code
  const toolCalls = contentBlocks
    .filter((block) => block.type === "tool_use")
    .map((block) => ({
      id: block.id || "unknown",
      name: block.name || "unknown",
      input: block.input || {},
    }));

  const outputValue = {
    text: outputText || "",
    tool_calls: toolCalls,
    usage: usage || {},
    streaming: true,
  };

  // Set output value as JSON (matching original behavior)
  setSpanAttribute(span, SemanticConventions.OUTPUT_VALUE, JSON.stringify(outputValue));
  setSpanAttribute(span, SemanticConventions.OUTPUT_MIME_TYPE, "application/json");
  setSpanAttribute(span, SemanticConventions.LLM_FINISH_REASON, finishReason);

  // Set the message role
  setSpanAttribute(
    span,
    `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`,
    "assistant",
  );

  // Set the main accumulated text content
  if (outputText) {
    setSpanAttribute(
      span,
      `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`,
      outputText,
    );
  }

  // Set tool call attributes with sequential indexing
  const toolUseBlocks = contentBlocks.filter((block) => block.type === "tool_use");
  toolUseBlocks.forEach((block, toolCallIndex) => {
    const toolCallPrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.${toolCallIndex}`;

    setSpanAttribute(
      span,
      `${toolCallPrefix}.${SemanticConventions.TOOL_CALL_ID}`,
      block.id || "unknown",
    );
    setSpanAttribute(
      span,
      `${toolCallPrefix}.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`,
      block.name || "unknown",
    );
    setSpanAttribute(
      span,
      `${toolCallPrefix}.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`,
      JSON.stringify(block.input || {}),
    );
  });

  // Set usage attributes
  // input_tokens excludes cache reads and writes; fold them into the prompt count.
  setSpanAttribute(span, SemanticConventions.LLM_TOKEN_COUNT_PROMPT, getPromptTokenCount(usage));
  if (usage.output_tokens !== undefined) {
    setSpanAttribute(span, SemanticConventions.LLM_TOKEN_COUNT_COMPLETION, usage.output_tokens);
  }
  if (usage.total_tokens !== undefined) {
    setSpanAttribute(span, SemanticConventions.LLM_TOKEN_COUNT_TOTAL, usage.total_tokens);
  }
  if (usage.cache_read_input_tokens !== undefined) {
    setSpanAttribute(
      span,
      SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
      usage.cache_read_input_tokens,
    );
  }
  if (usage.cache_creation_input_tokens !== undefined) {
    setSpanAttribute(
      span,
      SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE,
      usage.cache_creation_input_tokens,
    );
  }
}

/**
 * Splits an async iterable into two async iterables that each yield every
 * item of the source, in order.
 *
 * The source is read only when one of the branches asks for an item that it
 * has not buffered yet, so either branch can drive the read. Items that one
 * branch has read and the other has not are kept in memory until the other
 * branch reads them. If the source throws, each branch first yields its
 * buffered items and then throws the same error.
 *
 * This uses only language features, so it works in Node.js and in web
 * browsers.
 *
 * @param source - The async iterable to split. It must not be read elsewhere.
 * @returns Two branches that share one read of the source.
 */
function teeAsyncIterable<T>(source: AsyncIterable<T>): [AsyncIterable<T>, AsyncIterable<T>] {
  const iterator = source[Symbol.asyncIterator]();
  // Items are wrapped so that a buffered `undefined` item is not mistaken for an empty buffer.
  const buffers: [{ value: T }[], { value: T }[]] = [[], []];
  let sourceDone = false;
  let sourceFailed = false;
  let sourceError: unknown;
  let pendingRead: Promise<void> | undefined;

  /**
   * Reads one item from the source into both buffers. Concurrent callers share
   * the read that is in progress.
   */
  const readFromSource = (): Promise<void> => {
    pendingRead ??= iterator
      .next()
      .then(
        (result) => {
          if (result.done) {
            sourceDone = true;
            return;
          }
          buffers[0].push({ value: result.value });
          buffers[1].push({ value: result.value });
        },
        (error: unknown) => {
          sourceFailed = true;
          sourceError = error;
        },
      )
      .finally(() => {
        pendingRead = undefined;
      });
    return pendingRead;
  };

  /**
   * Creates the branch that reads from one of the two buffers.
   *
   * @param buffer - The items the source has yielded that this branch has not read yet.
   */
  const createBranch = (buffer: { value: T }[]): AsyncIterable<T> => ({
    async *[Symbol.asyncIterator]() {
      while (true) {
        const next = buffer.shift();
        if (next) {
          yield next.value;
          continue;
        }
        if (sourceFailed) {
          throw sourceError;
        }
        if (sourceDone) {
          return;
        }
        await readFromSource();
      }
    },
  });

  return [createBranch(buffers[0]), createBranch(buffers[1])];
}

/**
 * Splits a streaming response so that the instrumentation and the user can
 * each read every chunk.
 *
 * @param params.originalStream - The response stream returned by the SDK.
 * @returns A stream for the instrumentation and a stream for the user. If the
 *   stream cannot be split, only the user stream is returned, unchanged.
 */
export function safelySplitStream({ originalStream }: { originalStream: AsyncIterable<unknown> }): {
  instrumentationStream?: AsyncIterable<unknown>;
  userStream: AsyncIterable<unknown>;
} {
  try {
    const [instrumentationStream, userStream] = teeAsyncIterable(originalStream);
    return { instrumentationStream, userStream };
  } catch (error) {
    diag.warn("Failed to split the response stream; spans will not record it:", error);
    return { userStream: originalStream };
  }
}

/**
 * Consumes AWS Bedrock streaming response chunks and extracts attributes for OpenTelemetry span.
 * Supports multiple providers: Anthropic, Amazon Titan, Meta Llama, and Amazon Nova.
 *
 * This function processes different Bedrock streaming formats and accumulates response content,
 * setting appropriate semantic convention attributes on the provided span. It runs in the
 * background without blocking the user's stream consumption.
 *
 * @param stream - The Bedrock response stream (AsyncIterable), typically from safelySplitStream()
 * @param span - The OpenTelemetry span to set attributes on
 * @param modelType - The LLM system type to determine parsing strategy
 * @throws {Error} If critical stream processing errors occur
 *
 * @example
 * ```typescript
 * // Background processing after stream splitting
 * const { instrumentationStream, userStream } = safelySplitStream({ originalStream: response.body });
 * consumeBedrockStreamChunks({ stream: instrumentationStream, span, modelType })
 *   .then(() => span.end())
 *   .catch(error => { span.recordException(error); span.end(); });
 * ```
 */
export const consumeBedrockStreamChunks = withSafety({
  fn: async ({
    stream,
    span,
    modelType,
  }: {
    stream: AsyncIterable<unknown>;
    span: Span;
    modelType: LLMSystem;
  }): Promise<void> => {
    // Initialize processing state
    const state: StreamProcessingState = {
      outputText: "",
      contentBlocks: [],
      rawUsageData: {},
      toolBlocksByIndex: {},
    };

    for await (const chunk of stream) {
      // Type guard for chunk structure
      if (isValidStreamChunk(chunk)) {
        const text = new TextDecoder().decode(chunk.chunk.bytes);
        const lines = text.split("\n").filter((line) => line.trim());

        for (const line of lines) {
          if (line.trim()) {
            try {
              const rawData = JSON.parse(line);
              if (!isValidStreamEventData(rawData)) {
                continue; // Skip invalid event data
              }
              const data: StreamEventData = rawData;

              // Stop events may arrive without content or usage. Preserve the reason
              // across subsequent metadata chunks until the stream is finalized.
              state.finishReason =
                extractFinishReason({ responseBody: data }) ??
                extractFinishReason({ responseBody: data.messageStop }) ??
                (data.type === "message_delta"
                  ? extractFinishReason({ responseBody: data.delta })
                  : undefined) ??
                (data.type === "message_start"
                  ? extractFinishReason({ responseBody: data.message })
                  : undefined) ??
                state.finishReason;

              // Process based on provider format using dedicated helpers
              if (modelType === LLMSystem.ANTHROPIC) {
                processAnthropicStreamChunk(data, state);
              } else if (modelType === LLMSystem.AMAZON) {
                if (isTitanStreamChunk(data)) {
                  processTitanStreamChunk(data, state);
                } else if (isNovaStreamChunk(data)) {
                  processNovaStreamChunk(data, state);
                }
              } else if (modelType === LLMSystem.META) {
                processMetaStreamChunk(data, state);
              } else if (modelType === LLMSystem.OPENAI) {
                processOpenAIStreamChunk(data, state);
              }
            } catch {
              // Skip malformed JSON lines silently
              continue;
            }
          }
        }
      }
    }

    finalizeToolInputs(state);

    // Normalize usage data once at the end
    const normalizedUsage = normalizeStreamUsageData(state.rawUsageData, modelType);

    setStreamingOutputAttributes({
      span,
      finishReason: state.finishReason,
      outputText: state.outputText,
      contentBlocks: state.contentBlocks,
      usage: normalizedUsage,
    });
  },
  onError: (error) => {
    diag.warn("Error consuming Bedrock stream chunks:", error);
    throw error;
  },
});
