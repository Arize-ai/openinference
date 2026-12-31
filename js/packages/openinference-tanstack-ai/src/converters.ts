import {
  convertSchemaToJsonSchema,
  type ChatMiddlewareConfig,
  type ContentPart,
  type ModelMessage,
  type SystemPrompt,
  type TokenUsage,
  type Tool as TanStackTool,
  type ToolCall as TanStackToolCall,
} from "@tanstack/ai";

import type {
  Message as OpenInferenceMessage,
  MessageContent as OpenInferenceMessageContent,
  TokenCount,
  Tool as OpenInferenceTool,
  ToolCall as OpenInferenceToolCall,
} from "@arizeai/openinference-core";
import {
  isArray,
  isDefined,
  isPresent,
  isString,
  safelyJSONStringify,
} from "@arizeai/openinference-core";
import { MimeType } from "@arizeai/openinference-semantic-conventions";

import type { CurrentLLMSpanState } from "./types";

/**
 * Reads the text of a system prompt. TanStack accepts a plain string or a
 * `{ content, metadata }` object; the metadata is not part of the prompt.
 *
 * @param prompt - A system prompt as passed to `chat()`.
 */
export function getSystemPromptText(prompt: SystemPrompt): string {
  return isString(prompt) ? prompt : prompt.content;
}

/**
 * Converts one TanStack content part into an OpenInference message content.
 *
 * Text parts and images (by URL or inline base64 data) are kept. Audio,
 * video and document parts have no OpenInference content type and are
 * dropped.
 *
 * @param part - A content part of a multimodal TanStack message.
 * @returns The OpenInference content, or `undefined` for an unsupported part.
 */
export function toOpenInferenceMessageContent(
  part: ContentPart,
): OpenInferenceMessageContent | undefined {
  if (part.type === "text") {
    return { type: "text", text: part.content };
  }
  if (part.type === "image") {
    const { source } = part;
    if (source.type === "url") {
      return { type: "image", image: { url: source.value } };
    }
    if (source.type === "data") {
      return { type: "image", image: { url: `data:${source.mimeType};base64,${source.value}` } };
    }
  }
  return undefined;
}

/**
 * Converts a TanStack tool call into the OpenInference tool-call shape.
 *
 * @param toolCall - A tool call of an assistant message. `function.arguments`
 * is the JSON string the model produced.
 */
export function toOpenInferenceToolCall(toolCall: TanStackToolCall): OpenInferenceToolCall {
  return {
    id: toolCall.id,
    function: {
      name: toolCall.function.name,
      arguments: toolCall.function.arguments,
    },
  };
}

/**
 * Converts a TanStack model message into an OpenInference message, keeping
 * the assistant's tool calls and the id that links a tool result to its call.
 *
 * @param message - A message as sent to the model.
 */
export function toOpenInferenceMessage(message: ModelMessage): OpenInferenceMessage {
  const result: OpenInferenceMessage = { role: message.role };

  if (isString(message.content)) {
    result.content = message.content;
  } else if (isArray(message.content)) {
    const contents = message.content.map(toOpenInferenceMessageContent).filter(isDefined);
    if (contents.length > 0) {
      result.contents = contents;
    }
  }

  const toolCalls = message.toolCalls ?? [];
  if (toolCalls.length > 0) {
    result.toolCalls = toolCalls.map(toOpenInferenceToolCall);
  }

  if (isDefined(message.toolCallId)) {
    result.toolCallId = message.toolCallId;
  }

  return result;
}

/**
 * Builds the input messages of one model call: the system prompts first,
 * then the conversation.
 *
 * `providerMessages` is preferred over `messages` when a middleware set it,
 * because it is what the provider receives.
 *
 * @param config - The resolved config of the model call.
 */
export function getInputMessages(config: ChatMiddlewareConfig): OpenInferenceMessage[] {
  const systemMessages: OpenInferenceMessage[] = config.systemPrompts.map((prompt) => ({
    role: "system",
    content: getSystemPromptText(prompt),
  }));
  const conversation = config.providerMessages ?? config.messages;
  return [...systemMessages, ...conversation.map(toOpenInferenceMessage)];
}

/**
 * Converts the tools of a model call into OpenInference tool definitions in
 * the OpenAI function-tool JSON shape.
 *
 * A tool with no input schema is still listed, with no parameters. A tool
 * whose schema cannot be converted to JSON Schema is skipped.
 *
 * @param tools - The tools offered to the model on this call.
 */
export function toOpenInferenceTools(tools: ReadonlyArray<TanStackTool>): OpenInferenceTool[] {
  return tools.flatMap((tool) => {
    try {
      const parameters = isDefined(tool.inputSchema)
        ? convertSchemaToJsonSchema(tool.inputSchema)
        : undefined;
      return [
        {
          jsonSchema: {
            type: "function",
            function: {
              name: tool.name,
              description: tool.description,
              ...(isDefined(parameters) ? { parameters } : {}),
            },
          },
        },
      ];
    } catch {
      return [];
    }
  });
}

/**
 * Collects the invocation parameters of a model call.
 *
 * TanStack 1.x passes sampling settings (temperature, max tokens and so on)
 * to the provider through `modelOptions`, so those are recorded as given.
 * `toolChoice` is added when the call sets one.
 *
 * @param config - The resolved config of the model call.
 */
export function getInvocationParameters(config: ChatMiddlewareConfig): Record<string, unknown> {
  return {
    ...config.modelOptions,
    ...(isDefined(config.toolChoice) ? { toolChoice: config.toolChoice } : {}),
  };
}

/**
 * Builds the raw JSON payload recorded as `input.value` on an LLM span.
 *
 * @param params - The converted request of one model call.
 * @param params.inputMessages - The messages sent to the model.
 * @param params.tools - The tools offered to the model.
 * @param params.invocationParameters - The model settings of the call.
 */
export function getLLMInputValue({
  inputMessages,
  tools,
  invocationParameters,
}: {
  inputMessages: OpenInferenceMessage[];
  tools: OpenInferenceTool[];
  invocationParameters: Record<string, unknown>;
}): string | undefined {
  return (
    safelyJSONStringify({
      messages: inputMessages,
      tools: tools.map((tool) => tool.jsonSchema),
      invocationParameters,
    }) ?? undefined
  );
}

/**
 * Builds the output of an LLM span from the text and tool calls streamed by
 * the model.
 *
 * A text-only answer is recorded as plain text. An answer with tool calls is
 * recorded as JSON so the calls are visible in `output.value`.
 *
 * @param state - The output accumulated for the current model call.
 * @returns The output value and message, or `undefined` when the model
 * produced nothing.
 */
export function getLLMOutput(
  state: Pick<CurrentLLMSpanState, "outputText" | "outputToolCalls">,
): { value: string; mimeType: MimeType; outputMessages: OpenInferenceMessage[] } | undefined {
  const outputToolCalls = Array.from(state.outputToolCalls.values());
  const hasText = state.outputText.length > 0;
  const hasToolCalls = outputToolCalls.length > 0;
  if (!hasText && !hasToolCalls) {
    return undefined;
  }

  const outputMessage: OpenInferenceMessage = {
    role: "assistant",
    ...(hasText ? { content: state.outputText } : {}),
    ...(hasToolCalls ? { toolCalls: outputToolCalls } : {}),
  };

  if (!hasToolCalls) {
    return { value: state.outputText, mimeType: MimeType.TEXT, outputMessages: [outputMessage] };
  }

  return {
    value:
      safelyJSONStringify({
        content: hasText ? state.outputText : undefined,
        tool_calls: outputToolCalls,
      }) ?? "{}",
    mimeType: MimeType.JSON,
    outputMessages: [outputMessage],
  };
}

/**
 * Converts TanStack token usage into OpenInference token counts, including
 * cached prompt tokens and prompt-cache writes.
 *
 * @param usage - The usage TanStack reported for one model call.
 */
export function toTokenCount(usage: TokenUsage): TokenCount {
  const promptDetails = usage.promptTokensDetails;
  const hasPromptDetails =
    isPresent(promptDetails) &&
    (isDefined(promptDetails.cachedTokens) || isDefined(promptDetails.cacheWriteTokens));
  return {
    prompt: usage.promptTokens,
    completion: usage.completionTokens,
    total: usage.totalTokens,
    ...(hasPromptDetails
      ? {
          promptDetails: {
            cacheRead: promptDetails.cachedTokens,
            cacheWrite: promptDetails.cacheWriteTokens,
          },
        }
      : {}),
  };
}
