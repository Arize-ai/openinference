import {
  Agent,
  OpenAIResponsesModel,
  run,
  setTracingDisabled,
  setTraceProcessors,
  tool,
} from "@openai/agents";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import OpenAI from "openai";
import { afterEach, describe, expect, it } from "vitest";
import { z } from "zod";

import type { TraceConfigOptions } from "@arizeai/openinference-core";
import {
  IMAGE_URL,
  LLM_INPUT_MESSAGES,
  MESSAGE_CONTENT_IMAGE,
  MESSAGE_CONTENT_TEXT,
  MESSAGE_CONTENT_TYPE,
  MESSAGE_CONTENTS,
} from "@arizeai/openinference-semantic-conventions";

import { OpenInferenceTracingProcessor } from "../src/processor";

const IMAGE_DATA_URL = `data:image/png;base64,${"QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo".repeat(20)}`;

const responseBase = {
  object: "response",
  created_at: 1744987785,
  status: "completed",
  error: null,
  incomplete_details: null,
  instructions: null,
  model: "gpt-4o",
  parallel_tool_calls: true,
  tool_choice: "auto",
  tools: [],
  usage: {
    input_tokens: 12,
    input_tokens_details: { cached_tokens: 0 },
    output_tokens: 6,
    output_tokens_details: { reasoning_tokens: 0 },
    total_tokens: 18,
  },
};

const jsonResponse = (body: unknown) =>
  new Response(JSON.stringify(body), {
    status: 200,
    headers: { "content-type": "application/json" },
  });

/**
 * Runs a real agent whose tool returns an image, answering the model calls with a
 * mock fetch, and returns every attribute on the LLM span that received the tool result.
 */
async function runAgentWithImageTool(
  traceConfig: TraceConfigOptions,
  toolOutput: unknown = { type: "image" as const, image: IMAGE_DATA_URL },
) {
  const exporter = new InMemorySpanExporter();
  const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] });
  setTraceProcessors([
    new OpenInferenceTracingProcessor({ tracerProvider: provider, traceConfig }),
  ]);
  setTracingDisabled(false);

  let calls = 0;
  const client = new OpenAI({
    apiKey: "fake-api-key",
    fetch: async () => {
      calls += 1;
      if (calls === 1) {
        return jsonResponse({
          ...responseBase,
          id: "resp_1",
          output: [
            {
              type: "function_call",
              id: "fc_1",
              call_id: "call_1",
              name: "take_screenshot",
              arguments: "{}",
              status: "completed",
            },
          ],
        });
      }
      return jsonResponse({
        ...responseBase,
        id: "resp_2",
        output: [
          {
            type: "message",
            id: "msg_1",
            role: "assistant",
            status: "completed",
            content: [{ type: "output_text", text: "Done.", annotations: [] }],
          },
        ],
      });
    },
  });
  const screenshotTool = tool({
    name: "take_screenshot",
    description: "Takes a screenshot",
    parameters: z.object({}),
    execute: async () => toolOutput,
  });
  const agent = new Agent({
    name: "Screenshotter",
    instructions: "Take screenshots when asked.",
    model: new OpenAIResponsesModel(client, "gpt-4o"),
    tools: [screenshotTool],
  });

  await run(agent, "Take a screenshot");
  expect(calls).toBe(2);

  const llmSpans = exporter.getFinishedSpans().filter((span) => span.name === "response");
  expect(llmSpans).toHaveLength(2);
  return Object.entries(llmSpans[1].attributes).filter(([key]) =>
    key.startsWith(`${LLM_INPUT_MESSAGES}.`),
  );
}

describe("OpenInferenceTracingProcessor image masking in tool results", () => {
  afterEach(() => {
    setTraceProcessors([]);
    setTracingDisabled(true);
  });

  it("does not export tool-result images in llm.input_messages when hideInputImages is set", async () => {
    const inputMessageAttributes = await runAgentWithImageTool({ hideInputImages: true });

    const leaking = inputMessageAttributes.filter(([, value]) =>
      String(value).includes(IMAGE_DATA_URL),
    );
    expect(leaking.map(([key]) => key)).toEqual([]);
  });

  it("applies base64ImageMaxLength to tool-result images in llm.input_messages", async () => {
    const inputMessageAttributes = await runAgentWithImageTool({ base64ImageMaxLength: 50 });

    const leaking = inputMessageAttributes.filter(([, value]) =>
      String(value).includes(IMAGE_DATA_URL),
    );
    expect(leaking.map(([key]) => key)).toEqual([]);
  });

  it("records a tool-result image as an image content of the tool message", async () => {
    const inputMessageAttributes = Object.fromEntries(await runAgentWithImageTool({}));

    const contentPrefix = `${LLM_INPUT_MESSAGES}.2.${MESSAGE_CONTENTS}.0`;
    expect(inputMessageAttributes[`${contentPrefix}.${MESSAGE_CONTENT_TYPE}`]).toBe("image");
    expect(inputMessageAttributes[`${contentPrefix}.${MESSAGE_CONTENT_IMAGE}.${IMAGE_URL}`]).toBe(
      IMAGE_DATA_URL,
    );
  });

  it("records the parts of an array-valued tool result as message contents", async () => {
    const inputMessageAttributes = Object.fromEntries(
      await runAgentWithImageTool({ hideInputImages: true }, [
        { type: "text", text: "Here is the screenshot" },
        { type: "image", image: { data: IMAGE_DATA_URL.split(",")[1], mediaType: "image/png" } },
      ]),
    );

    const textPrefix = `${LLM_INPUT_MESSAGES}.2.${MESSAGE_CONTENTS}.0`;
    const imagePrefix = `${LLM_INPUT_MESSAGES}.2.${MESSAGE_CONTENTS}.1`;
    expect(inputMessageAttributes[`${textPrefix}.${MESSAGE_CONTENT_TEXT}`]).toBe(
      "Here is the screenshot",
    );
    expect(inputMessageAttributes[`${imagePrefix}.${MESSAGE_CONTENT_TYPE}`]).toBe("image");
    expect(
      Object.values(inputMessageAttributes).some((value) =>
        String(value).includes(IMAGE_DATA_URL.split(",")[1]),
      ),
    ).toBe(false);
  });
});
