import type { InvokeModelResponse } from "@aws-sdk/client-bedrock-runtime";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

import { LLMSystem, SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import { extractInvokeModelResponseAttributes } from "../src/attributes/invoke-model-response-attributes";
import { consumeBedrockStreamChunks } from "../src/attributes/invoke-model-streaming-response-attributes";

const {
  LLM_TOKEN_COUNT_PROMPT,
  LLM_TOKEN_COUNT_COMPLETION,
  LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
  LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE,
} = SemanticConventions;

describe("InvokeModel token counts", () => {
  let exporter: InMemorySpanExporter;
  let provider: NodeTracerProvider;

  beforeEach(() => {
    exporter = new InMemorySpanExporter();
    provider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(exporter)],
    });
  });

  afterEach(async () => {
    await provider.shutdown();
  });

  /**
   * Runs a non-streaming InvokeModel response body through the extractor.
   * @param params.body The parsed response body
   * @param params.modelType The provider the body comes from
   */
  const runInvokeModel = ({ body, modelType }: { body: object; modelType: LLMSystem }) => {
    const span = provider.getTracer("test").startSpan("invoke_model");
    const response: InvokeModelResponse = {
      body: Buffer.from(JSON.stringify(body)),
      contentType: "application/json",
    };
    extractInvokeModelResponseAttributes({ span, response, modelType });
    span.end();
    return exporter.getFinishedSpans()[0].attributes;
  };

  /**
   * Runs a sequence of InvokeModelWithResponseStream events through the stream consumer.
   * @param params.events The decoded stream events, in order
   * @param params.modelType The provider the events come from
   */
  const runInvokeModelStream = async ({
    events,
    modelType,
  }: {
    events: object[];
    modelType: LLMSystem;
  }) => {
    const span = provider.getTracer("test").startSpan("invoke_model_stream");
    async function* stream() {
      for (const event of events) {
        yield { chunk: { bytes: Buffer.from(JSON.stringify(event)) } };
      }
    }
    await consumeBedrockStreamChunks({ span, stream: stream(), modelType });
    span.end();
    return exporter.getFinishedSpans()[0].attributes;
  };

  // Anthropic's input_tokens excludes the tokens read from and written to the cache.
  const ANTHROPIC_CACHED_USAGE = {
    input_tokens: 9,
    output_tokens: 5,
    cache_read_input_tokens: 8001,
    cache_creation_input_tokens: 120,
  };

  it("folds Anthropic cache tokens into the prompt count", () => {
    const attributes = runInvokeModel({
      modelType: LLMSystem.ANTHROPIC,
      body: {
        id: "msg_1",
        type: "message",
        role: "assistant",
        content: [{ type: "text", text: "Hi." }],
        stop_reason: "end_turn",
        usage: ANTHROPIC_CACHED_USAGE,
      },
    });
    expect(attributes[LLM_TOKEN_COUNT_PROMPT]).toBe(9 + 8001 + 120);
    expect(attributes[LLM_TOKEN_COUNT_COMPLETION]).toBe(5);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]).toBe(8001);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]).toBe(120);
  });

  it("folds Anthropic cache tokens into the streamed prompt count", async () => {
    const { output_tokens: _outputTokens, ...startUsage } = ANTHROPIC_CACHED_USAGE;
    const attributes = await runInvokeModelStream({
      modelType: LLMSystem.ANTHROPIC,
      events: [
        {
          type: "message_start",
          message: { role: "assistant", content: [], usage: { ...startUsage, output_tokens: 1 } },
        },
        { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Hi." } },
        { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 5 } },
      ],
    });
    expect(attributes[LLM_TOKEN_COUNT_PROMPT]).toBe(9 + 8001 + 120);
    expect(attributes[LLM_TOKEN_COUNT_COMPLETION]).toBe(5);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]).toBe(8001);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]).toBe(120);
  });

  // Nova's inputTokens leaves out the cache tokens too, as in Converse.
  const NOVA_CACHED_USAGE = {
    inputTokens: 30,
    outputTokens: 12,
    cacheReadInputTokenCount: 5,
    cacheWriteInputTokenCount: 7,
  };

  it("folds Nova cache tokens into the prompt count", () => {
    const attributes = runInvokeModel({
      modelType: LLMSystem.AMAZON,
      body: {
        output: { message: { role: "assistant", content: [{ text: "Hi." }] } },
        stopReason: "end_turn",
        usage: NOVA_CACHED_USAGE,
      },
    });
    expect(attributes[LLM_TOKEN_COUNT_PROMPT]).toBe(30 + 5 + 7);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]).toBe(5);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]).toBe(7);
  });

  it("folds Nova cache tokens into the streamed prompt count", async () => {
    const attributes = await runInvokeModelStream({
      modelType: LLMSystem.AMAZON,
      events: [
        { contentBlockDelta: { delta: { text: "Hi." }, contentBlockIndex: 0 } },
        { messageStop: { stopReason: "end_turn" } },
        { metadata: { usage: NOVA_CACHED_USAGE } },
      ],
    });
    expect(attributes[LLM_TOKEN_COUNT_PROMPT]).toBe(30 + 5 + 7);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]).toBe(5);
    expect(attributes[LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]).toBe(7);
  });

  it("keeps the prompt count when there are no cache tokens", () => {
    const attributes = runInvokeModel({
      modelType: LLMSystem.ANTHROPIC,
      body: {
        role: "assistant",
        content: [{ type: "text", text: "Hi." }],
        usage: { input_tokens: 9, output_tokens: 5 },
      },
    });
    expect(attributes[LLM_TOKEN_COUNT_PROMPT]).toBe(9);
    expect(attributes[LLM_TOKEN_COUNT_COMPLETION]).toBe(5);
    expect(attributes).not.toHaveProperty(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ);
    expect(attributes).not.toHaveProperty(LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE);
  });
});
