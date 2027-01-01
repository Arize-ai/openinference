import Anthropic from "@anthropic-ai/sdk";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { beforeAll, beforeEach, describe, expect, it } from "vitest";

import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import { AnthropicInstrumentation } from "../src/instrumentation";
import { messageDelta, messageStart, sseFetch } from "./helpers/sse";
import { waitForSpans } from "./helpers/waitForSpans";

const { LLM_OUTPUT_MESSAGES, MESSAGE_CONTENTS, MESSAGE_CONTENT_TEXT } = SemanticConventions;
const memoryExporter = new InMemorySpanExporter();

function textBlock(index: number, text: string) {
  return [
    { type: "content_block_start", index, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index, delta: { type: "text_delta", text } },
    { type: "content_block_stop", index },
  ];
}

describe("AnthropicInstrumentation - stream block index", () => {
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  const instrumentation = new AnthropicInstrumentation({ tracerProvider });
  instrumentation.disable();
  instrumentation._modules[0].moduleExports = Anthropic;

  beforeAll(() => {
    instrumentation.enable();
  });

  beforeEach(() => {
    memoryExporter.reset();
  });

  // Walking a sparse array this long takes minutes, well past the timeout.
  it("records blocks in index order without walking up to a huge index", async () => {
    const events = [
      messageStart(),
      ...textBlock(4294967294, "last"),
      ...textBlock(0, "first"),
      messageDelta(),
      { type: "message_stop" },
    ];
    const client = new Anthropic({ apiKey: "fake-api-key", fetch: sseFetch(events) });
    const stream = await client.messages.create({
      model: "claude-sonnet-4-6",
      max_tokens: 100,
      messages: [{ role: "user", content: "Hello" }],
      stream: true,
    });
    for await (const _event of stream) {
      // drain
    }
    await waitForSpans(memoryExporter, 1);
    const [span] = memoryExporter.getFinishedSpans();
    const prefix = `${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENTS}`;
    expect(span.attributes[`${prefix}.0.${MESSAGE_CONTENT_TEXT}`]).toBe("first");
    expect(span.attributes[`${prefix}.1.${MESSAGE_CONTENT_TEXT}`]).toBe("last");
  }, 5000);
});
