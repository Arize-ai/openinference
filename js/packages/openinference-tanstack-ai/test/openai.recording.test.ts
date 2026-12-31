import {
  InMemorySpanExporter,
  SimpleSpanProcessor,
  type ReadableSpan,
} from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { chat, toolDefinition } from "@tanstack/ai";
import { createOpenaiChat } from "@tanstack/ai-openai";
import { afterAll, afterEach, beforeEach, describe, expect, it } from "vitest";
import { z } from "zod";

import {
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import { openInferenceMiddleware } from "../src";
import { getAPIKey, resetRecordings, startRecording } from "./helpers/recordings";

/** Collects the spans of every test. Reset before each test. */
const exporter = new InMemorySpanExporter();

/** A provider with the async-hooks context manager, so active spans propagate. */
const provider = new NodeTracerProvider({
  spanProcessors: [new SimpleSpanProcessor(exporter)],
});
provider.register();

/** The tracer the middleware under test writes to. */
const tracer = provider.getTracer("openinference-tanstack-ai-recording-test");

/** A server tool the model is asked to call. */
const weatherTool = toolDefinition({
  name: "getWeather",
  description: "Get the weather for a city",
  inputSchema: z.object({ city: z.string() }),
  outputSchema: z.object({ forecast: z.string() }),
}).server(async () => ({ forecast: "sunny" }));

/**
 * Finds the finished spans of one OpenInference span kind, in end order.
 *
 * @param kind - The `openinference.span.kind` to look for.
 */
function getSpansOfKind(kind: OpenInferenceSpanKind): ReadableSpan[] {
  return exporter
    .getFinishedSpans()
    .filter((span) => span.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND] === kind);
}

describe("openInferenceMiddleware with the OpenAI adapter", () => {
  beforeEach(() => {
    exporter.reset();
  });

  afterEach(() => {
    resetRecordings();
  });

  afterAll(async () => {
    await provider.shutdown();
  });

  it("traces a streamed tool loop", async () => {
    const recording = await startRecording("openai-tool-loop");
    const adapter = createOpenaiChat("gpt-4o-mini", getAPIKey("OPENAI_API_KEY"));

    for await (const _chunk of chat({
      adapter,
      threadId: "thread-openai",
      messages: [{ role: "user", content: "What is the weather in Boston? Use the tool." }],
      tools: [weatherTool],
      middleware: [openInferenceMiddleware({ tracer })],
    })) {
      // Only the side effects matter.
    }
    recording.stop();

    const [agentSpan] = getSpansOfKind(OpenInferenceSpanKind.AGENT);
    const [toolSpan] = getSpansOfKind(OpenInferenceSpanKind.TOOL);
    const [firstLLMSpan, secondLLMSpan] = getSpansOfKind(OpenInferenceSpanKind.LLM);
    const toolCallKey = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0`;

    expect(agentSpan?.attributes[SemanticConventions.SESSION_ID]).toBe("thread-openai");
    expect(firstLLMSpan?.attributes).toMatchObject({
      [SemanticConventions.LLM_PROVIDER]: "openai",
      [SemanticConventions.LLM_MODEL_NAME]: "gpt-4o-mini",
      [SemanticConventions.LLM_FINISH_REASON]: "tool_calls",
      [`${toolCallKey}.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]: "getWeather",
    });
    expect(
      JSON.parse(
        String(
          firstLLMSpan?.attributes[
            `${toolCallKey}.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`
          ],
        ),
      ),
    ).toEqual({ city: "Boston" });
    expect(firstLLMSpan?.attributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT]).toBeGreaterThan(0);

    expect(toolSpan?.parentSpanId).toBe(agentSpan?.spanContext().spanId);
    expect(toolSpan?.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(
      JSON.stringify({ forecast: "sunny" }),
    );

    expect(secondLLMSpan?.attributes).toMatchObject({
      [SemanticConventions.LLM_FINISH_REASON]: "stop",
      [`${SemanticConventions.LLM_INPUT_MESSAGES}.2.${SemanticConventions.MESSAGE_ROLE}`]: "tool",
    });
    expect(secondLLMSpan?.attributes[SemanticConventions.OUTPUT_VALUE]).toEqual(
      expect.stringContaining("sunny"),
    );
  });
});
