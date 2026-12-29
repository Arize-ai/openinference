import type { LLMSystem, SemanticConventions } from "@arizeai/openinference-semantic-conventions";

/**
 * OpenInference attributes for a single tool call in an LLM message.
 */
export type LLMMessageToolCall = {
  /** Provider-assigned identifier for the tool call (`tool_call.id`). */
  [SemanticConventions.TOOL_CALL_ID]?: string;
  /** Name of the function invoked by the tool call (`tool_call.function.name`). */
  [SemanticConventions.TOOL_CALL_FUNCTION_NAME]?: string;
  /** JSON-encoded arguments passed to the tool call (`tool_call.function.arguments`). */
  [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]?: string;
};

export type LLMMessageToolCalls = {
  [SemanticConventions.MESSAGE_TOOL_CALLS]?: LLMMessageToolCall[];
};

export type LLMMessageFunctionCall = {
  [SemanticConventions.MESSAGE_FUNCTION_CALL_NAME]?: string;
  [SemanticConventions.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON]?: string;
};

export type LLMMessageContent = {
  [SemanticConventions.MESSAGE_CONTENT_TYPE]?: string;
  [SemanticConventions.MESSAGE_CONTENT_TEXT]?: string;
  [SemanticConventions.MESSAGE_CONTENT_IMAGE]?: {
    [SemanticConventions.IMAGE_URL]?: string;
  };
};

export type LLMMessage = LLMMessageToolCalls &
  LLMMessageFunctionCall & {
    [SemanticConventions.MESSAGE_ROLE]?: string;
    [SemanticConventions.MESSAGE_CONTENT]?: string;
    [SemanticConventions.MESSAGE_CONTENTS]?: LLMMessageContent[];
    /** Tool call identifier answered by a tool result message (`message.tool_call_id`). */
    [SemanticConventions.MESSAGE_TOOL_CALL_ID]?: string;
  };

export type LLMMessagesAttributes =
  | {
      [SemanticConventions.LLM_INPUT_MESSAGES]: LLMMessage[];
    }
  | {
      [SemanticConventions.LLM_OUTPUT_MESSAGES]: LLMMessage[];
    };

export type RetrievalDocument = {
  [SemanticConventions.DOCUMENT_CONTENT]?: string;
  [SemanticConventions.DOCUMENT_METADATA]?: string;
};

export type ModelNameAttributes = {
  [SemanticConventions.LLM_MODEL_NAME]: string;
};

export type LLMProviderAttributes = {
  [SemanticConventions.LLM_PROVIDER]: string;
  [SemanticConventions.LLM_SYSTEM]?: LLMSystem;
};

export type LLMParameterAttributes = {
  [SemanticConventions.LLM_INVOCATION_PARAMETERS]?: string;
  [key: `${typeof SemanticConventions.LLM_TOOLS}.${number}.${typeof SemanticConventions.TOOL_JSON_SCHEMA}`]: string;
};

export type PromptTemplateAttributes = {
  [SemanticConventions.PROMPT_TEMPLATE_TEMPLATE]?: string;
  [SemanticConventions.PROMPT_TEMPLATE_VARIABLES]?: string;
};
export type TokenCountAttributes = {
  [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]?: number;
  [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]?: number;
  [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]?: number;
  [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]?: number;
  [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]?: number;
  [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO]?: number;
  [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING]?: number;
  [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_AUDIO]?: number;
};

export type ToolAttributes = {
  [SemanticConventions.TOOL_NAME]?: string;
  [SemanticConventions.TOOL_DESCRIPTION]?: string;
};
