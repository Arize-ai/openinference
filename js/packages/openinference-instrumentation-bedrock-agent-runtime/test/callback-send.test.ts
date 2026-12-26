import {
  BedrockAgentRuntimeClient,
  InvokeAgentCommand,
  RetrieveAndGenerateCommand,
  RetrieveAndGenerateStreamCommand,
  RetrieveCommand,
} from "@aws-sdk/client-bedrock-agent-runtime";
import * as bedrockAgentRuntime from "@aws-sdk/client-bedrock-agent-runtime";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

import { BedrockAgentInstrumentation } from "../src";

const retrieve = new RetrieveCommand({ knowledgeBaseId: "kb", retrievalQuery: { text: "hi" } });

const commands = [
  retrieve,
  new RetrieveAndGenerateCommand({ input: { text: "hi" } }),
  new RetrieveAndGenerateStreamCommand({ input: { text: "hi" } }),
  new InvokeAgentCommand({ agentId: "a", agentAliasId: "b", sessionId: "c", inputText: "hi" }),
];

describe("BedrockAgentInstrumentation - callback-style send()", () => {
  const memoryExporter = new InMemorySpanExporter();
  const provider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  const instrumentation = new BedrockAgentInstrumentation();
  const output = { $metadata: {}, retrievalResults: [] };
  let client: BedrockAgentRuntimeClient;

  beforeAll(() => {
    instrumentation.setTracerProvider(provider);
    instrumentation.manuallyInstrument(bedrockAgentRuntime);
  });

  beforeEach(() => {
    memoryExporter.reset();
    client = new BedrockAgentRuntimeClient({
      region: "us-east-1",
      credentials: { accessKeyId: "test", secretAccessKey: "test" },
    });
    // Answer before the request is sent, so no network is needed.
    client.middlewareStack.add(() => async () => ({ output, response: {} }), {
      step: "initialize",
      priority: "high",
    });
  });

  afterAll(async () => {
    await provider.shutdown();
  });

  it.each(commands)("answers $constructor.name through the callback", async (command) => {
    const received = await new Promise((resolve, reject) => {
      client.send(command as RetrieveCommand, (err, data) => (err ? reject(err) : resolve(data)));
    });
    expect(received).toBe(output);
  });

  it("answers through the callback when options are passed too", async () => {
    const received = await new Promise((resolve, reject) => {
      client.send(retrieve, {}, (err, data) => (err ? reject(err) : resolve(data)));
    });
    expect(received).toBe(output);
  });

  it("still traces promise-style calls", async () => {
    await expect(client.send(retrieve)).resolves.toBe(output);
    expect(memoryExporter.getFinishedSpans()).toHaveLength(1);
  });
});
