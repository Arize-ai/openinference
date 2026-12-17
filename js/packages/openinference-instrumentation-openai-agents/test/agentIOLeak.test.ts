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
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { z } from "zod";

import { OpenInferenceTracingProcessor } from "../src/processor";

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

describe("OpenInferenceTracingProcessor agentIO release", () => {
  let exporter: InMemorySpanExporter;
  let provider: NodeTracerProvider;
  let processor: OpenInferenceTracingProcessor;

  beforeEach(() => {
    exporter = new InMemorySpanExporter();
    provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] });
    processor = new OpenInferenceTracingProcessor({ tracerProvider: provider });
    setTraceProcessors([processor]);
    setTracingDisabled(false);
  });

  afterEach(() => {
    setTraceProcessors([]);
    setTracingDisabled(true);
    exporter.reset();
  });

  it("releases the input lifted for an agent span when the run is interrupted for tool approval", async () => {
    const requests: number[] = [];
    const client = new OpenAI({
      apiKey: "fake-api-key",
      fetch: async () => {
        requests.push(requests.length + 1);
        return new Response(
          JSON.stringify({
            ...responseBase,
            id: "resp_1",
            output: [
              {
                type: "function_call",
                id: "fc_1",
                call_id: "call_1",
                name: "delete_file",
                arguments: '{"path":"a.txt"}',
                status: "completed",
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      },
    });
    const deleteFile = tool({
      name: "delete_file",
      description: "Deletes a file",
      parameters: z.object({ path: z.string() }),
      needsApproval: true,
      execute: async () => "deleted",
    });
    const agent = new Agent({
      name: "Approver",
      instructions: "Delete files when asked.",
      model: new OpenAIResponsesModel(client, "gpt-4o"),
      tools: [deleteFile],
    });

    const result = await run(agent, "Please delete a.txt");

    expect(requests).toHaveLength(1);
    expect(result.interruptions).toHaveLength(1);

    // The run is paused: the trace has ended but the agent span stays open, so the
    // input lifted for that agent span must not stay buffered in the processor. The
    // buffer is private and never exported, so reading it is the only way to observe the leak.
    const agentIO = (processor as unknown as { agentIO: Map<string, unknown> }).agentIO;
    expect(agentIO.size).toBe(0);
  });
});
