import type { Attributes } from "@opentelemetry/api";
import type {
  Response as ResponseType,
  ResponseCreateParamsBase,
  ResponseInputItem,
  ResponseOutputItem,
} from "openai/resources/responses/responses";

import { isPresent, isRecord, isString, safelyJSONStringify } from "@arizeai/openinference-core";
import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import { getImageDataURL } from "./imageAttributes";
import { getNumberProperty } from "./typeUtils";

/**
 * Extracts summary text entries from a reasoning item's `summary` array,
 * tolerating missing or malformed entries from OpenAI-compatible gateways.
 *
 * @param summary - Candidate `summary` field from a reasoning item
 * @returns The text of each `summary_text` entry
 */
function getReasoningSummaryTexts(summary: unknown): string[] {
  if (!Array.isArray(summary)) {
    return [];
  }
  const texts: string[] = [];
  for (const summaryPart of summary) {
    if (
      isRecord(summaryPart) &&
      summaryPart.type === "summary_text" &&
      isString(summaryPart.text)
    ) {
      texts.push(summaryPart.text);
    }
  }
  return texts;
}

/**
 * Get attributes for responses api Items that are not typical messages with role
 * @param item - The item to get attributes for
 * @param prefix - The prefix to use for the attributes
 * @returns The attributes for the item
 */
function getResponseItemAttributes(
  item: Exclude<ResponseInputItem | ResponseOutputItem, { role: string; content: unknown }>,
  prefix = "",
): Attributes {
  const attributes: Attributes = {};
  // all items that are not typical messages with role
  // things like images, files, etc.
  const toolCallPrefix = `${prefix}${SemanticConventions.MESSAGE_TOOL_CALLS}.0.`;

  switch (item.type) {
    case "function_call": {
      attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "assistant";
      // now using tool call prefix to simulate multiple tool calls per message
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_ID}`] = item.call_id;
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`] = item.name;
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`] =
        item.arguments;
      break;
    }
    case "function_call_output": {
      attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "tool";
      attributes[`${prefix}${SemanticConventions.MESSAGE_TOOL_CALL_ID}`] =
        item.call_id ?? undefined;
      if (typeof item.output === "string") {
        attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT}`] = item.output;
      } else {
        // TODO(2410): figure out how to serialize the list of tools
        attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT}`] =
          safelyJSONStringify(item.output) ?? undefined;
      }

      break;
    }
    case "reasoning": {
      attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "assistant";
      const contentPrefix = `${prefix}${SemanticConventions.MESSAGE_CONTENTS}.0.`;
      attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "reasoning";
      const texts = getReasoningSummaryTexts(item.summary);
      if (texts.length > 0) {
        attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] =
          texts.join("\n");
      }
      if (item.encrypted_content && item.encrypted_content.length > 0) {
        attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_ENCRYPTED_CONTENT}`] =
          item.encrypted_content;
      }
      break;
    }
    case "item_reference": {
      break;
    }
    case "file_search_call": {
      if (!item.results) {
        // its a tool call
        attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "assistant";
        // now using tool call prefix to simulate multiple tool calls per message
        attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_ID}`] = item.id;
        attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`] = item.type;
        attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`] =
          JSON.stringify(item.queries);
      } else {
        // its a tool call output
        attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "tool";
        attributes[`${prefix}${SemanticConventions.MESSAGE_TOOL_CALL_ID}`] = item.id;
        attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT}`] = JSON.stringify(
          item.results,
        );
      }
      break;
    }
    case "computer_call": {
      attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "assistant";
      // now using tool call prefix to simulate multiple tool calls per message
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_ID}`] = item.id;
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`] = item.type;
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`] =
        JSON.stringify(item.action);
      break;
    }
    case "computer_call_output": {
      attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "tool";
      attributes[`${prefix}${SemanticConventions.MESSAGE_TOOL_CALL_ID}`] = item.call_id;
      attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT}`] = JSON.stringify(item.output);
      break;
    }
    case "web_search_call": {
      attributes[`${prefix}${SemanticConventions.MESSAGE_ROLE}`] = "assistant";
      // now using tool call prefix to simulate multiple tool calls per message
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_ID}`] = item.id;
      attributes[`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`] = item.type;
      // web search call does not share its arguments with the caller
      // it will show "undefined" in the arguments when traced
      break;
    }
  }
  return attributes;
}

/**
 * Get attributes for responses api Item, input or output
 * Non message items are detected and handled by {@link getResponseItemAttributes}
 * @param itemMessage - The message item to get attributes for
 * @param prefix - The prefix to use for the attributes
 * @returns The attributes for the message item
 */
function getResponseItemMessageAttributes(
  itemMessage: ResponseInputItem | ResponseOutputItem,
  prefix = "",
): Attributes {
  if (!isString(itemMessage) && (!isPresent(itemMessage) || typeof itemMessage !== "object")) {
    return {};
  }
  const message = isString(itemMessage)
    ? ({ content: itemMessage, role: "user" } satisfies ResponseInputItem)
    : itemMessage;
  // Items such as `additional_tools` carry a role but no content, and are
  // handled with the other non-message items.
  if (!("role" in message) || !("content" in message)) {
    return getResponseItemAttributes(message, prefix);
  }
  const role = message.role;
  const attributes: Attributes = {
    [`${prefix}${SemanticConventions.MESSAGE_ROLE}`]: role,
  };
  // add contents from message
  if (isString(message.content)) {
    attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT}`] = message.content;
  } else if (Array.isArray(message.content)) {
    message.content.forEach((part, index) => {
      if (!isPresent(part) || typeof part !== "object") {
        return;
      }
      const contentsIndexPrefix = `${prefix}${SemanticConventions.MESSAGE_CONTENTS}.${index}.`;
      if (part.type === "input_text") {
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] =
          "input_text";
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = part.text;
      } else if (part.type === "output_text") {
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] =
          "output_text";
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = part.text;
      } else if (part.type === "input_image") {
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] =
          "input_image";
        if (part.image_url) {
          attributes[
            `${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_IMAGE}.${SemanticConventions.IMAGE_URL}`
          ] = part.image_url;
        }
      } else if (part.type === "input_file") {
        // TODO: Handle input file
      } else if (part.type === "refusal") {
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "refusal";
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] =
          part.refusal;
      }
    });
  }
  // add role based fields to attributes
  // as of now, there are no role based fields as they are handled by alternatively typed
  // items
  switch (message.role) {
    case "user": {
      break;
    }
    case "assistant": {
      break;
    }
    case "system": {
      break;
    }
    case "developer": {
      break;
    }
  }
  return attributes;
}

export function getResponsesInputMessagesAttributes(body: ResponseCreateParamsBase): Attributes {
  const attributes: Attributes = {};
  const items: ResponseInputItem[] = [];
  if (body.instructions) {
    items.push({ content: body.instructions, role: "system" });
  }
  if (isString(body.input)) {
    items.push({ content: body.input, role: "user" });
  } else if (Array.isArray(body.input)) {
    // Push in a loop instead of spreading so large input arrays do not overflow the call stack.
    for (const item of body.input) {
      items.push(item);
    }
  }
  items.forEach((item, index) => {
    const indexPrefix = `${SemanticConventions.LLM_INPUT_MESSAGES}.${index}.`;
    const itemAttributes = getResponseItemMessageAttributes(item, indexPrefix);
    Object.entries(itemAttributes).forEach(([key, value]) => {
      attributes[key] = value;
    });
  });

  return attributes;
}

export function getResponsesUsageAttributes(response: ResponseType): Attributes {
  if (response.usage) {
    return {
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: response.usage.output_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: response.usage.input_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: response.usage.total_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]:
        response.usage.input_tokens_details?.cached_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]: getNumberProperty(
        response.usage.input_tokens_details,
        "cache_write_tokens",
      ),
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING]:
        response.usage.output_tokens_details?.reasoning_tokens,
      // no audio tokens for response inputs or outputs
    };
  }
  return {};
}

export function getResponsesOutputMessagesAttributes(response: ResponseType): Attributes {
  const attributes: Attributes = {};
  const items = response.output;
  if (!Array.isArray(items)) {
    return attributes;
  }
  items.forEach((item, index) => {
    const indexPrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.${index}.`;
    const itemAttributes = getResponseItemMessageAttributes(item, indexPrefix);
    Object.entries(itemAttributes).forEach(([key, value]) => {
      attributes[key] = value;
    });
  });

  return attributes;
}

function getImageGenerationOutputFormat(body: ResponseCreateParamsBase): string | undefined {
  const imageGenerationTool = body.tools?.find((tool) => tool.type === "image_generation");
  return imageGenerationTool?.output_format;
}

export function getResponsesOutputImageAttributes({
  response,
  body,
}: {
  response: ResponseType;
  body: ResponseCreateParamsBase;
}): Attributes {
  const attributes: Attributes = {};
  if (!Array.isArray(response.output)) {
    return attributes;
  }
  const imageFormat = getImageGenerationOutputFormat(body);
  let imageIndex = 0;
  for (const item of response.output) {
    if (!isPresent(item) || typeof item !== "object") continue;
    if (item.type !== "image_generation_call" || !item.result) continue;
    attributes[
      `${SemanticConventions.OUTPUT_IMAGES}.${imageIndex}.${SemanticConventions.IMAGE_URL}`
    ] = getImageDataURL({
      base64: item.result,
      imageFormat: item.output_format ?? imageFormat,
    });
    imageIndex++;
  }
  return attributes;
}

/**
 * Drops the base64 `result` from the image_generation_call items of a list of
 * Responses items. Other items are returned as they are.
 */
function withoutGeneratedImageResults(
  items: ReadonlyArray<ResponseInputItem | ResponseOutputItem>,
): unknown[] {
  return items.map((item) => {
    if (!isPresent(item) || typeof item !== "object" || item.type !== "image_generation_call") {
      return item;
    }
    const { result: _result, ...imageGenerationCall } = item;
    return imageGenerationCall;
  });
}

/**
 * Serializes a Responses response for output.value without the base64 images of its
 * image_generation_call items. They are recorded on output.images.*, where
 * base64ImageMaxLength applies to them.
 */
export function stringifyResponse(response: ResponseType): string {
  return JSON.stringify({
    ...response,
    output: Array.isArray(response.output)
      ? withoutGeneratedImageResults(response.output)
      : response.output,
  });
}

/**
 * Serializes a Responses request body for input.value without the base64 images of the
 * image_generation_call items it replays from an earlier turn's output. The image was
 * already recorded on the output.images.* of the span that generated it.
 */
export function stringifyResponseCreateParams(body: ResponseCreateParamsBase): string {
  if (!Array.isArray(body.input)) return JSON.stringify(body);
  return JSON.stringify({ ...body, input: withoutGeneratedImageResults(body.input) });
}
