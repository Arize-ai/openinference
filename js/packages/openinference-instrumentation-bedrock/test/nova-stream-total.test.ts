import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

import { LLMSystem } from "@arizeai/openinference-semantic-conventions";

import { consumeBedrockStreamChunks } from "../src/attributes/invoke-model-streaming-response-attributes";

describe("Nova InvokeModelWithResponseStream token counts", () => {
  it("does not derive a total when the prompt was cached", async () => {
    const exporter = new InMemorySpanExporter();
    const provider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(exporter)],
    });
    const span = provider.getTracer("test").startSpan("invoke_model_stream");
    async function* stream() {
      for (const data of [
        { contentBlockDelta: { delta: { text: "hi" }, contentBlockIndex: 0 } },
        {
          metadata: {
            usage: { inputTokens: 13, outputTokens: 114, cacheReadInputTokenCount: 900 },
          },
          "amazon-bedrock-invocationMetrics": {
            inputTokenCount: 13,
            outputTokenCount: 114,
            cacheReadInputTokenCount: 900,
            cacheWriteInputTokenCount: 0,
          },
        },
      ]) {
        yield { chunk: { bytes: Buffer.from(JSON.stringify(data)) } };
      }
    }
    await consumeBedrockStreamChunks({ span, stream: stream(), modelType: LLMSystem.AMAZON });
    span.end();
    const attributes = exporter.getFinishedSpans()[0].attributes;
    expect(attributes["llm.token_count.prompt"]).toBe(13);
    expect(attributes["llm.token_count.completion"]).toBe(114);
    expect(attributes).not.toHaveProperty("llm.token_count.total");
    await provider.shutdown();
  });
});
