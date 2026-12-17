import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import OpenAI from "openai";
import type {
  Response as ResponseType,
  ResponseInputItem,
} from "openai/resources/responses/responses";
import { vi } from "vitest";

import type { TraceConfigOptions } from "@arizeai/openinference-core";

import { OpenAIInstrumentation } from "../src";
import { mockAPIPromise } from "./mockAPIPromise";

const IMAGE_DATA_URL = `data:image/png;base64,${"QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo".repeat(20)}`;

const response = {
  id: "resp_images",
  object: "response",
  created_at: 1744987785,
  status: "completed",
  error: null,
  incomplete_details: null,
  instructions: null,
  max_output_tokens: null,
  metadata: {},
  model: "gpt-4.1",
  output: [
    {
      id: "msg_example",
      type: "message",
      status: "completed",
      role: "assistant",
      content: [{ type: "output_text", annotations: [], text: "Done.", logprobs: [] }],
    },
  ],
  parallel_tool_calls: true,
  temperature: 1,
  tool_choice: "auto",
  tools: [],
  top_p: 1,
  usage: {
    input_tokens: 12,
    input_tokens_details: { cached_tokens: 0 },
    output_tokens: 6,
    output_tokens_details: { reasoning_tokens: 0 },
    total_tokens: 18,
  },
} as unknown as ResponseType;

describe("OpenAIInstrumentation - Responses images in tool results", () => {
  const memoryExporter = new InMemorySpanExporter();
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  let instrumentation: OpenAIInstrumentation;
  let openai: OpenAI;

  /**
   * Sends `input` through `responses.create` under `traceConfig` and returns the
   * `llm.input_messages.*` attributes of the emitted span.
   */
  async function inputMessageAttributes(
    input: ResponseInputItem[],
    traceConfig: TraceConfigOptions,
  ) {
    instrumentation = new OpenAIInstrumentation({ tracerProvider, traceConfig });
    instrumentation.disable();
    // @ts-expect-error moduleExports is private; tests set it for manual module mocking.
    instrumentation._modules[0].moduleExports = OpenAI;
    instrumentation.enable();
    openai = new OpenAI({ apiKey: "fake-api-key" });
    vi.spyOn(openai, "post").mockImplementation(mockAPIPromise(openai, () => response));

    await openai.responses.create({ model: "gpt-4.1", input });

    const [span] = memoryExporter.getFinishedSpans();
    return Object.entries(span.attributes).filter(([key]) => key.startsWith("llm.input_messages."));
  }

  const traceConfigs: [string, TraceConfigOptions][] = [
    ["hideInputImages", { hideInputImages: true }],
    ["base64ImageMaxLength", { base64ImageMaxLength: 50 }],
  ];

  beforeEach(() => memoryExporter.reset());
  afterEach(() => {
    instrumentation.disable();
    vi.restoreAllMocks();
  });

  it("records the parts of tool outputs and screenshots as message contents", async () => {
    const attributes = Object.fromEntries(
      await inputMessageAttributes(
        [
          {
            type: "function_call_output",
            call_id: "call_1",
            output: [
              { type: "input_text", text: "Here is the screenshot" },
              { type: "input_image", image_url: IMAGE_DATA_URL, detail: "auto" },
            ],
          },
          {
            type: "computer_call_output",
            call_id: "call_2",
            output: { type: "computer_screenshot", image_url: IMAGE_DATA_URL },
          },
        ],
        {},
      ),
    );

    expect(attributes).toMatchObject({
      "llm.input_messages.0.message.role": "tool",
      "llm.input_messages.0.message.contents.0.message_content.type": "input_text",
      "llm.input_messages.0.message.contents.0.message_content.text": "Here is the screenshot",
      "llm.input_messages.0.message.contents.1.message_content.type": "image",
      "llm.input_messages.0.message.contents.1.message_content.image.image.url": IMAGE_DATA_URL,
      "llm.input_messages.1.message.role": "tool",
      "llm.input_messages.1.message.tool_call_id": "call_2",
      "llm.input_messages.1.message.contents.0.message_content.type": "image",
      "llm.input_messages.1.message.contents.0.message_content.image.image.url": IMAGE_DATA_URL,
    });
  });

  describe.each(traceConfigs)("with %s", (_name, traceConfig) => {
    it("does not export images in an array-valued function_call_output", async () => {
      const attributes = await inputMessageAttributes(
        [
          { type: "function_call", call_id: "call_1", name: "take_screenshot", arguments: "{}" },
          {
            type: "function_call_output",
            call_id: "call_1",
            output: [
              { type: "input_text", text: "Here is the screenshot" },
              { type: "input_image", image_url: IMAGE_DATA_URL, detail: "auto" },
            ],
          },
        ],
        traceConfig,
      );

      expect(attributes.some(([key]) => key.endsWith("message.role"))).toBe(true);
      const leaking = attributes.filter(([, value]) => String(value).includes(IMAGE_DATA_URL));
      expect(leaking.map(([key]) => key)).toEqual([]);
    });

    it("does not export the screenshot of a computer_call_output", async () => {
      const attributes = await inputMessageAttributes(
        [
          {
            type: "computer_call_output",
            call_id: "call_2",
            output: { type: "computer_screenshot", image_url: IMAGE_DATA_URL },
          },
        ],
        traceConfig,
      );

      expect(attributes.some(([key]) => key.endsWith("message.role"))).toBe(true);
      const leaking = attributes.filter(([, value]) => String(value).includes(IMAGE_DATA_URL));
      expect(leaking.map(([key]) => key)).toEqual([]);
    });
  });
});
