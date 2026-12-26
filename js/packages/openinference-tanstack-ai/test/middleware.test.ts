import { context, SpanKind, trace, type Tracer } from "@opentelemetry/api";
import { suppressTracing } from "@opentelemetry/core";
import {
  InMemorySpanExporter,
  SimpleSpanProcessor,
  type ReadableSpan,
  type SpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import {
  chat,
  defineAgent,
  defineInterrupt,
  toolDefinition,
  type ChatMiddleware,
  type ModelMessage,
} from "@tanstack/ai";
import { fakeText } from "@tanstack/ai/testing";
import { afterAll, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";

import { getUser, setMetadata, setSession, setUser } from "@arizeai/openinference-core";
import {
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import { openInferenceMiddleware } from "../src";

/** Collects the spans of every test. Reset before each test. */
const exporter = new InMemorySpanExporter();

/**
 * The span starts and ends of every test, in the order the tracer saw them,
 * as `start <name>` and `end <name>`. Reset before each test. Span timestamps
 * are too coarse to order spans that start and end within a millisecond.
 */
const spanLifecycle: string[] = [];

/** Records each span start and end in `spanLifecycle`. */
const lifecycleProcessor: SpanProcessor = {
  onStart: (span) => {
    spanLifecycle.push(`start ${span.name}`);
  },
  onEnd: (span) => {
    spanLifecycle.push(`end ${span.name}`);
  },
  forceFlush: async () => {},
  shutdown: async () => {},
};

/** A provider with the async-hooks context manager, so active spans propagate. */
const provider = new NodeTracerProvider({
  spanProcessors: [new SimpleSpanProcessor(exporter), lifecycleProcessor],
});
provider.register();

/** The tracer the middleware under test writes to. */
const tracer = provider.getTracer("openinference-tanstack-ai-test");

/** The conversation every test starts from. */
const USER_MESSAGES: ModelMessage[] = [{ role: "user", content: "What is the weather in Paris?" }];

/** A server tool that reports the weather and opens a span of its own. */
const weatherTool = toolDefinition({
  name: "get_weather",
  description: "Get the weather for a city",
  inputSchema: z.object({ city: z.string() }),
  outputSchema: z.object({ forecast: z.string() }),
}).server(async ({ city }) =>
  trace.getTracer("weather-service").startActiveSpan("weather lookup", (span) => {
    span.end();
    return { forecast: `Sunny in ${city}` };
  }),
);

/**
 * Reads every chunk of a streamed run so it runs to the end.
 *
 * @param stream - The stream returned by `chat()`.
 */
async function drain(stream: AsyncIterable<unknown>) {
  for await (const _chunk of stream) {
    // Only the side effects matter.
  }
}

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

/**
 * Finds the one finished span of a kind and fails the test when there is
 * not exactly one.
 *
 * @param kind - The `openinference.span.kind` to look for.
 */
function getOnlySpanOfKind(kind: OpenInferenceSpanKind): ReadableSpan {
  const spans = getSpansOfKind(kind);
  expect(spans).toHaveLength(1);
  return spans[0]!;
}

/**
 * Reads the parent span id of a finished span.
 *
 * @param span - A finished span.
 */
function getParentSpanId(span: ReadableSpan): string | undefined {
  return span.parentSpanId;
}

/**
 * Checks that a model call's LLM span ended with an OK status before the
 * TOOL span of the tool call it asked for started.
 *
 * @param params - The two spans.
 * @param params.llmSpan - The LLM span of the model call.
 * @param params.toolSpan - The TOOL span of the tool call.
 */
function expectEndedBeforeToolStarted({
  llmSpan,
  toolSpan,
}: {
  llmSpan: ReadableSpan | undefined;
  toolSpan: ReadableSpan;
}) {
  expect(llmSpan?.status.code).toBe(1);
  const llmSpanEnd = spanLifecycle.indexOf(`end ${llmSpan?.name}`);
  expect(llmSpanEnd).toBeGreaterThanOrEqual(0);
  expect(llmSpanEnd).toBeLessThan(spanLifecycle.indexOf(`start ${toolSpan.name}`));
}

/**
 * A middleware that moves the fake clock 250 ms ahead when the run starts.
 * Placed after the middleware under test, so the run's duration is 250 ms.
 */
const RUN_TAKES_250_MS: ChatMiddleware = {
  name: "run-takes-250-ms",
  onStart: () => {
    vi.setSystemTime(Date.now() + 250);
  },
};

/**
 * Runs a test body with a fake `Date`, so durations are exact. Timers stay
 * real.
 *
 * @param run - The test body.
 */
async function withFakeClock(run: () => Promise<void>) {
  vi.useFakeTimers({ toFake: ["Date"] });
  try {
    await run();
  } finally {
    vi.useRealTimers();
  }
}

describe("openInferenceMiddleware", () => {
  beforeEach(() => {
    exporter.reset();
    spanLifecycle.length = 0;
  });

  afterAll(async () => {
    await provider.shutdown();
  });

  it("traces a text answer as an AGENT span with one LLM span", async () => {
    const adapter = fakeText({ model: "fake-model" });
    adapter.setResponses([{ text: "It is sunny." }]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        systemPrompts: ["You are a weather bot."],
        messages: USER_MESSAGES,
        modelOptions: { temperature: 0.2 },
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const agentSpan = getOnlySpanOfKind(OpenInferenceSpanKind.AGENT);
    const llmSpan = getOnlySpanOfKind(OpenInferenceSpanKind.LLM);

    expect(agentSpan.name).toBe("ai.chat");
    expect(agentSpan.attributes[SemanticConventions.SESSION_ID]).toBe("thread-1");
    expect(agentSpan.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("It is sunny.");
    expect(JSON.parse(String(agentSpan.attributes[SemanticConventions.INPUT_VALUE]))).toMatchObject(
      {
        systemPrompts: ["You are a weather bot."],
        messages: [{ role: "user" }],
      },
    );
    expect(getParentSpanId(llmSpan)).toBe(agentSpan.spanContext().spanId);

    expect(llmSpan.name).toBe("ai.llm 1");
    expect(llmSpan.attributes).toMatchObject({
      [SemanticConventions.LLM_MODEL_NAME]: "fake-model",
      [SemanticConventions.LLM_INVOCATION_PARAMETERS]: JSON.stringify({ temperature: 0.2 }),
      [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]: "system",
      [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
        "You are a weather bot.",
      [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]: "user",
      [`${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
        "It is sunny.",
      [SemanticConventions.OUTPUT_VALUE]: "It is sunny.",
      [SemanticConventions.LLM_FINISH_REASON]: "stop",
    });
    expect(llmSpan.attributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT]).toBeGreaterThan(0);
    expect(llmSpan.attributes[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]).toBeGreaterThan(0);
    expect(agentSpan.attributes[SemanticConventions.LLM_TOKEN_COUNT_TOTAL]).toBeUndefined();
  });

  it("traces a non-streaming run", async () => {
    const adapter = fakeText();
    adapter.setResponses([{ text: "Done." }]);

    await chat({
      adapter,
      threadId: "thread-1",
      messages: USER_MESSAGES,
      stream: false,
      middleware: [openInferenceMiddleware({ tracer })],
    });

    expect(getOnlySpanOfKind(OpenInferenceSpanKind.AGENT).attributes).toMatchObject({
      [SemanticConventions.OUTPUT_VALUE]: "Done.",
    });
    expect(getOnlySpanOfKind(OpenInferenceSpanKind.LLM).attributes).toMatchObject({
      [SemanticConventions.OUTPUT_VALUE]: "Done.",
    });
  });

  it("records tool calls on LLM spans and traces the tool under the AGENT span", async () => {
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ id: "call-1", name: "get_weather", input: { city: "Paris" } }] },
      { text: "It is sunny in Paris." },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [weatherTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const agentSpan = getOnlySpanOfKind(OpenInferenceSpanKind.AGENT);
    const toolSpan = getOnlySpanOfKind(OpenInferenceSpanKind.TOOL);
    const [firstLLMSpan, secondLLMSpan] = getSpansOfKind(OpenInferenceSpanKind.LLM);

    expect(firstLLMSpan?.name).toBe("ai.llm 1");
    expect(firstLLMSpan?.attributes).toMatchObject({
      [SemanticConventions.LLM_FINISH_REASON]: "tool_calls",
      [`${SemanticConventions.LLM_TOOLS}.0.${SemanticConventions.TOOL_JSON_SCHEMA}`]:
        expect.stringContaining('"name":"get_weather"'),
      [`${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_ID}`]:
        "call-1",
      [`${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]:
        "get_weather",
      [`${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        JSON.stringify({ city: "Paris" }),
    });

    expectEndedBeforeToolStarted({ llmSpan: firstLLMSpan, toolSpan });

    expect(toolSpan.name).toBe("ai.tool get_weather");
    expect(getParentSpanId(toolSpan)).toBe(agentSpan.spanContext().spanId);
    expect(toolSpan.attributes).toMatchObject({
      [SemanticConventions.TOOL_NAME]: "get_weather",
      [SemanticConventions.TOOL_CALL_ID]: "call-1",
      [SemanticConventions.INPUT_VALUE]: JSON.stringify({ city: "Paris" }),
      [SemanticConventions.OUTPUT_VALUE]: JSON.stringify({ forecast: "Sunny in Paris" }),
    });

    const inputMessage = (index: number, key: string) =>
      secondLLMSpan?.attributes[`${SemanticConventions.LLM_INPUT_MESSAGES}.${index}.${key}`];
    expect(secondLLMSpan?.name).toBe("ai.llm 2");
    expect(inputMessage(1, SemanticConventions.MESSAGE_ROLE)).toBe("assistant");
    expect(
      inputMessage(
        1,
        `${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_ID}`,
      ),
    ).toBe("call-1");
    expect(inputMessage(2, SemanticConventions.MESSAGE_ROLE)).toBe("tool");
    expect(inputMessage(2, SemanticConventions.MESSAGE_TOOL_CALL_ID)).toBe("call-1");
    expect(secondLLMSpan?.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(
      "It is sunny in Paris.",
    );
  });

  it("ends the LLM span before the tool runs when the adapter reports no usage", async () => {
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
      { text: "Sunny." },
    ]);
    const fakeChatStream = adapter.chatStream.bind(adapter);
    adapter.chatStream = async function* (options) {
      for await (const chunk of fakeChatStream(options)) {
        yield chunk.type === "RUN_FINISHED" ? { ...chunk, usage: undefined } : chunk;
      }
    };

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [weatherTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const [firstLLMSpan] = getSpansOfKind(OpenInferenceSpanKind.LLM);
    expectEndedBeforeToolStarted({
      llmSpan: firstLLMSpan,
      toolSpan: getOnlySpanOfKind(OpenInferenceSpanKind.TOOL),
    });
    expect(firstLLMSpan?.attributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT]).toBeUndefined();
  });

  it("traces a structured-output model call as an LLM span", async () => {
    const adapter = fakeText();
    adapter.setResponses([{ text: JSON.stringify({ city: "Paris" }) }]);

    const result = await chat({
      adapter,
      threadId: "thread-1",
      messages: USER_MESSAGES,
      outputSchema: z.object({ city: z.string() }),
      middleware: [openInferenceMiddleware({ tracer })],
    });

    expect(result).toEqual({ city: "Paris" });
    const llmSpan = getOnlySpanOfKind(OpenInferenceSpanKind.LLM);
    expect(getParentSpanId(llmSpan)).toBe(
      getOnlySpanOfKind(OpenInferenceSpanKind.AGENT).spanContext().spanId,
    );
    expect(llmSpan.status.code).toBe(1);
    expect(llmSpan.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(
      JSON.stringify({ city: "Paris" }),
    );
  });

  it("makes the TOOL span active while the tool runs", async () => {
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
      { text: "Sunny." },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [weatherTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const toolSpan = getOnlySpanOfKind(OpenInferenceSpanKind.TOOL);
    const lookupSpan = exporter.getFinishedSpans().find((span) => span.name === "weather lookup");
    expect(lookupSpan).toBeDefined();
    expect(getParentSpanId(lookupSpan!)).toBe(toolSpan.spanContext().spanId);
    expect(lookupSpan!.spanContext().traceId).toBe(toolSpan.spanContext().traceId);
  });

  it("nests a child agent run under the tool that started it", async () => {
    const childAdapter = fakeText({ model: "child-model" });
    childAdapter.setResponses([{ text: "Research notes." }]);
    const researchTool = toolDefinition({
      name: "research",
      description: "Ask the research agent",
      inputSchema: z.object({ topic: z.string() }),
    }).server(async ({ topic }) => {
      const { text } = await chat({
        adapter: childAdapter,
        threadId: "thread-1",
        messages: [{ role: "user", content: topic }],
        stream: false,
        middleware: [openInferenceMiddleware({ tracer })],
      });
      return text;
    });

    const adapter = fakeText({ model: "parent-model" });
    adapter.setResponses([
      { toolCalls: [{ name: "research", input: { topic: "Paris" } }] },
      { text: "Here is what I found." },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [researchTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const toolSpan = getOnlySpanOfKind(OpenInferenceSpanKind.TOOL);
    const agentSpans = getSpansOfKind(OpenInferenceSpanKind.AGENT);
    const childAgentSpan = agentSpans.find(
      (span) => getParentSpanId(span) === toolSpan.spanContext().spanId,
    );
    expect(agentSpans).toHaveLength(2);
    expect(childAgentSpan?.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Research notes.");

    const parentLLMOutputs = getSpansOfKind(OpenInferenceSpanKind.LLM)
      .filter((span) => span.attributes[SemanticConventions.LLM_MODEL_NAME] === "parent-model")
      .map((span) => span.attributes[SemanticConventions.OUTPUT_VALUE]);
    expect(parentLLMOutputs).not.toContain("Research notes.");
  });

  it("records a subagent's own model output on its LLM span, not the parent's", async () => {
    const childAdapter = fakeText({ model: "child-model" });
    childAdapter.setResponses([{ text: "Research notes." }]);
    const researcher = defineAgent({
      name: "researcher",
      description: "Research a topic",
      run: (agentContext) =>
        agentContext.chat({
          adapter: childAdapter,
          middleware: [openInferenceMiddleware({ tracer })],
        }),
    });
    const adapter = fakeText({ model: "parent-model" });
    adapter.setResponses([
      { toolCalls: [{ name: "researcher", input: { prompt: "Paris" } }] },
      { text: "Here is what I found." },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        subagents: { agents: [researcher] },
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const llmSpans = getSpansOfKind(OpenInferenceSpanKind.LLM);
    const childLLMSpan = llmSpans.find(
      (span) => span.attributes[SemanticConventions.LLM_MODEL_NAME] === "child-model",
    );
    expect(childLLMSpan?.attributes).toMatchObject({
      [SemanticConventions.OUTPUT_VALUE]: "Research notes.",
      [SemanticConventions.LLM_FINISH_REASON]: "stop",
    });
    const parentOutputs = llmSpans
      .filter((span) => span.attributes[SemanticConventions.LLM_MODEL_NAME] === "parent-model")
      .map((span) => span.attributes[SemanticConventions.OUTPUT_VALUE]);
    expect(parentOutputs).not.toContain("Research notes.");
    const childAgentSpan = getSpansOfKind(OpenInferenceSpanKind.AGENT).find(
      (span) => span.attributes[SemanticConventions.AGENT_NAME] === "researcher",
    );
    expect(childAgentSpan).toBeDefined();
  });

  it.each(["beforeModel", "afterModel"] as const)(
    "ends every span when the run pauses at an interrupt (%s)",
    async (pausePhase) => {
      const confirm = defineInterrupt({
        id: "confirm",
        payloadSchema: z.object({ question: z.string() }),
      });
      const gate: ChatMiddleware<unknown, typeof confirm> = {
        name: "gate",
        onInterruptBoundary: (boundaryContext) =>
          boundaryContext.phase === pausePhase
            ? {
                interrupts: [
                  confirm.interrupt({
                    key: "confirm-1",
                    reason: "confirm",
                    message: "Continue?",
                    payload: { question: "Continue?" },
                  }),
                ],
              }
            : undefined,
      };
      const startedSpanNames: string[] = [];
      const countingTracer: Tracer = {
        startSpan: (...args: Parameters<Tracer["startSpan"]>) => {
          startedSpanNames.push(args[0]);
          return tracer.startSpan(...args);
        },
        startActiveSpan: tracer.startActiveSpan.bind(tracer),
      };
      const adapter = fakeText();
      adapter.setResponses([{ text: "Hello." }]);

      await withFakeClock(() =>
        drain(
          chat({
            adapter,
            threadId: "thread-1",
            messages: USER_MESSAGES,
            interrupts: [confirm],
            middleware: [
              openInferenceMiddleware({ tracer: countingTracer }),
              RUN_TAKES_250_MS,
              gate,
            ],
          }),
        ),
      );

      const finishedSpanNames = exporter.getFinishedSpans().map((span) => span.name);
      expect(startedSpanNames).toContain("ai.chat");
      expect(finishedSpanNames.sort()).toEqual([...startedSpanNames].sort());
      const agentSpan = getOnlySpanOfKind(OpenInferenceSpanKind.AGENT);
      expect(agentSpan.status.code).toBe(1);
      expect(agentSpan.attributes["tanstack.ai.duration_ms"]).toBe(250);
      expect(agentSpan.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(
        pausePhase === "afterModel" ? "Hello." : undefined,
      );
    },
  );

  it("ends every span when a tool call waits for approval", async () => {
    const approvalTool = toolDefinition({
      name: "get_weather",
      description: "Get the weather for a city",
      inputSchema: z.object({ city: z.string() }),
      needsApproval: true,
    }).server(async () => ({ forecast: "Sunny" }));
    const adapter = fakeText();
    adapter.setResponses([
      { text: "Let me check.", toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
    ]);

    await withFakeClock(() =>
      drain(
        chat({
          adapter,
          threadId: "thread-1",
          messages: USER_MESSAGES,
          tools: [approvalTool],
          middleware: [openInferenceMiddleware({ tracer }), RUN_TAKES_250_MS],
        }),
      ),
    );

    const agentSpan = getOnlySpanOfKind(OpenInferenceSpanKind.AGENT);
    expect(agentSpan.status.code).toBe(1);
    expect(agentSpan.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Let me check.");
    expect(agentSpan.attributes["tanstack.ai.duration_ms"]).toBe(250);
    expect(getOnlySpanOfKind(OpenInferenceSpanKind.LLM).ended).toBe(true);
  });

  it("ends a tool that pauses for user input with an unset status", async () => {
    const formTool = toolDefinition({
      name: "book_trip",
      description: "Book a trip after the user fills in a form",
      inputSchema: z.object({ city: z.string() }),
    }).server(async () => {
      throw Object.assign(new Error("Input required"), {
        name: "MCPInputRequiredError",
        kind: "form",
        request: { message: "Which dates?" },
      });
    });
    const adapter = fakeText();
    adapter.setResponses([{ toolCalls: [{ name: "book_trip", input: { city: "Paris" } }] }]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [formTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    expect(getOnlySpanOfKind(OpenInferenceSpanKind.TOOL).status.code).toBe(0);
    expect(getOnlySpanOfKind(OpenInferenceSpanKind.AGENT).status.code).toBe(1);
  });

  it("traces no TOOL span for a client tool", async () => {
    const clientTool = toolDefinition({
      name: "get_location",
      description: "Read the user's location in the browser",
      inputSchema: z.object({}),
    }).client();
    const adapter = fakeText();
    adapter.setResponses([{ toolCalls: [{ name: "get_location", input: {} }] }]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [clientTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    expect(getSpansOfKind(OpenInferenceSpanKind.TOOL)).toHaveLength(0);
    expect(getOnlySpanOfKind(OpenInferenceSpanKind.LLM).attributes).toMatchObject({
      [`${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]:
        "get_location",
    });
  });

  it("makes the TOOL span active for a tool call resumed from the conversation", async () => {
    const adapter = fakeText();
    adapter.setResponses([{ text: "Sunny." }]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        tools: [weatherTool],
        messages: [
          ...USER_MESSAGES,
          {
            role: "assistant",
            content: null,
            toolCalls: [
              {
                id: "call-1",
                type: "function",
                function: { name: "get_weather", arguments: JSON.stringify({ city: "Paris" }) },
              },
            ],
          },
        ],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const toolSpan = getOnlySpanOfKind(OpenInferenceSpanKind.TOOL);
    const lookupSpan = exporter.getFinishedSpans().find((span) => span.name === "weather lookup");
    expect(getParentSpanId(lookupSpan!)).toBe(toolSpan.spanContext().spanId);
  });

  it("marks LLM and AGENT spans as errors when the model call fails", async () => {
    const adapter = fakeText();
    adapter.setResponses([{ error: "The model is overloaded" }]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    ).catch(() => {});

    const llmSpan = getOnlySpanOfKind(OpenInferenceSpanKind.LLM);
    const agentSpan = getOnlySpanOfKind(OpenInferenceSpanKind.AGENT);
    expect(llmSpan.status).toMatchObject({ code: 2, message: "The model is overloaded" });
    expect(llmSpan.events.map((event) => event.name)).toEqual(["exception"]);
    expect(agentSpan.status.code).toBe(2);
  });

  it("marks the TOOL span as an error when the tool throws", async () => {
    const failingTool = toolDefinition({
      name: "get_weather",
      description: "Get the weather for a city",
      inputSchema: z.object({ city: z.string() }),
    }).server(async () => {
      throw new Error("Weather service down");
    });
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
      { text: "I could not get the weather." },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [failingTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    expect(getOnlySpanOfKind(OpenInferenceSpanKind.TOOL).status).toMatchObject({
      code: 2,
      message: "Weather service down",
    });
    expect(getOnlySpanOfKind(OpenInferenceSpanKind.AGENT).status.code).toBe(1);
  });

  it("ends the spans as errors when the consumer stops reading", async () => {
    const adapter = fakeText();
    adapter.setResponses([{ text: "A long answer that the reader never finishes." }]);

    for await (const _chunk of chat({
      adapter,
      threadId: "thread-1",
      messages: USER_MESSAGES,
      middleware: [openInferenceMiddleware({ tracer })],
    })) {
      break;
    }

    expect(getOnlySpanOfKind(OpenInferenceSpanKind.AGENT).status.code).toBe(2);
  });

  it("propagates OpenInference context attributes, preferring the context session", async () => {
    const adapter = fakeText();
    adapter.setResponses([{ text: "Hello." }]);
    const activeContext = setUser(
      setMetadata(setSession(context.active(), { sessionId: "session-1" }), { feature: "chat" }),
      { userId: "user-1" },
    );

    await context.with(activeContext, () =>
      drain(
        chat({
          adapter,
          threadId: "thread-1",
          messages: USER_MESSAGES,
          middleware: [openInferenceMiddleware({ tracer })],
        }),
      ),
    );

    for (const span of [
      getOnlySpanOfKind(OpenInferenceSpanKind.AGENT),
      getOnlySpanOfKind(OpenInferenceSpanKind.LLM),
    ]) {
      expect(span.attributes).toMatchObject({
        [SemanticConventions.SESSION_ID]: "session-1",
        [SemanticConventions.USER_ID]: "user-1",
        [SemanticConventions.METADATA]: JSON.stringify({ feature: "chat" }),
      });
    }
  });

  it("keeps the context of the first read when another request reads the rest of the run", async () => {
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ id: "call-1", name: "get_weather", input: { city: "Paris" } }] },
      { text: "It is sunny in Paris." },
    ]);
    const bob = setUser(context.active(), { userId: "bob" });
    const alice = setUser(context.active(), { userId: "alice" });
    const usersSeenByTool: unknown[] = [];
    const tool = toolDefinition({
      name: "get_weather",
      description: "Get the weather for a city",
      inputSchema: z.object({ city: z.string() }),
    }).server(async () => {
      usersSeenByTool.push(getUser(context.active())?.userId);
      return "sunny";
    });

    const stream = context.with(bob, () =>
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [tool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );
    const reader = stream[Symbol.asyncIterator]();
    await context.with(bob, () => reader.next());
    await context.with(alice, () => drain({ [Symbol.asyncIterator]: () => reader }));

    const spans = [
      getOnlySpanOfKind(OpenInferenceSpanKind.AGENT),
      ...getSpansOfKind(OpenInferenceSpanKind.LLM),
      getOnlySpanOfKind(OpenInferenceSpanKind.TOOL),
    ];
    expect(spans).toHaveLength(4);
    expect(spans.map((span) => span.attributes[SemanticConventions.USER_ID])).toEqual([
      "bob",
      "bob",
      "bob",
      "bob",
    ]);
    expect(usersSeenByTool).toEqual(["bob"]);
  });

  it("records the whole run when a later read suppresses tracing", async () => {
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ id: "call-1", name: "get_weather", input: { city: "Paris" } }] },
      { text: "It is sunny in Paris." },
    ]);
    const tool = toolDefinition({
      name: "get_weather",
      description: "Get the weather for a city",
      inputSchema: z.object({ city: z.string() }),
    }).server(async () => "sunny");

    const stream = chat({
      adapter,
      threadId: "thread-1",
      messages: USER_MESSAGES,
      tools: [tool],
      middleware: [openInferenceMiddleware({ tracer })],
    });
    const reader = stream[Symbol.asyncIterator]();
    await reader.next();
    await context.with(suppressTracing(context.active()), () =>
      drain({ [Symbol.asyncIterator]: () => reader }),
    );

    expect(getSpansOfKind(OpenInferenceSpanKind.LLM)).toHaveLength(2);
    expect(getSpansOfKind(OpenInferenceSpanKind.TOOL)).toHaveLength(1);
  });

  it("respects traceConfig masking", async () => {
    const adapter = fakeText();
    adapter.setResponses([{ text: "A secret answer." }]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        middleware: [
          openInferenceMiddleware({ tracer, traceConfig: { hideInputs: true, hideOutputs: true } }),
        ],
      }),
    );

    const llmSpan = getOnlySpanOfKind(OpenInferenceSpanKind.LLM);
    expect(llmSpan.attributes[SemanticConventions.INPUT_VALUE]).toBe("__REDACTED__");
    expect(llmSpan.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("__REDACTED__");
    expect(
      llmSpan.attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`
      ],
    ).toBeUndefined();
  });

  it("records the model names, cached tokens and the CLIENT kind on LLM spans", async () => {
    const adapter = fakeText({ model: "fake-model", cache: true });
    adapter.setResponses([
      { toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
      { text: "Sunny." },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [weatherTool],
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    );

    const llmSpans = getSpansOfKind(OpenInferenceSpanKind.LLM);
    expect(llmSpans).toHaveLength(2);
    for (const span of llmSpans) {
      expect(span.kind).toBe(SpanKind.CLIENT);
      expect(span.attributes).toMatchObject({
        [SemanticConventions.LLM_REQUEST_MODEL_NAME]: "fake-model",
        [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: "fake-model",
      });
    }
    const secondCall = llmSpans[1]!.attributes;
    expect(
      secondCall[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ],
    ).toBeGreaterThan(0);
    expect(
      secondCall[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE],
    ).toBeDefined();
  });

  it("records the exception on the LLM span when the adapter throws", async () => {
    const adapter = fakeText();
    adapter.setResponses([
      () => {
        throw new Error("Socket closed");
      },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        middleware: [openInferenceMiddleware({ tracer })],
      }),
    ).catch(() => {});

    const llmSpan = getOnlySpanOfKind(OpenInferenceSpanKind.LLM);
    expect(llmSpan.status).toMatchObject({ code: 2, message: "Socket closed" });
    expect(llmSpan.events).toHaveLength(1);
    expect(llmSpan.events[0]?.attributes?.["exception.message"]).toBe("Socket closed");
  });

  it("ends a running tool's span as an error when the consumer stops reading", async () => {
    const slowTool = toolDefinition({
      name: "get_weather",
      description: "Get the weather for a city",
      inputSchema: z.object({ city: z.string() }),
    }).server(async (_input, toolContext) => {
      toolContext?.emitCustomEvent("progress", { step: 1 });
      await new Promise((resolve) => setTimeout(resolve, 20));
      return { forecast: "Sunny" };
    });
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
      { text: "Sunny." },
    ]);

    for await (const chunk of chat({
      adapter,
      threadId: "thread-1",
      messages: USER_MESSAGES,
      tools: [slowTool],
      middleware: [openInferenceMiddleware({ tracer })],
    })) {
      if (chunk.type === "CUSTOM") {
        break;
      }
    }

    expect(getOnlySpanOfKind(OpenInferenceSpanKind.TOOL).status.code).toBe(2);
    expect(getOnlySpanOfKind(OpenInferenceSpanKind.AGENT).status.code).toBe(2);
  });

  it("ends a running tool's span as an error when the run fails", async () => {
    const failsBeforeTools: ChatMiddleware = {
      name: "fails-before-tools",
      onBeforeToolCall: () => {
        throw new Error("Tool policy failed");
      },
    };
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
      { text: "Sunny." },
    ]);

    await drain(
      chat({
        adapter,
        threadId: "thread-1",
        messages: USER_MESSAGES,
        tools: [weatherTool],
        middleware: [openInferenceMiddleware({ tracer }), failsBeforeTools],
      }),
    ).catch(() => {});

    expect(getOnlySpanOfKind(OpenInferenceSpanKind.TOOL).status).toMatchObject({
      code: 2,
      message: "Tool policy failed",
    });
    expect(getOnlySpanOfKind(OpenInferenceSpanKind.AGENT).status.code).toBe(2);
  });

  it("starts no spans when tracing is suppressed", async () => {
    const startedSpanNames: string[] = [];
    const countingTracer: Tracer = {
      startSpan: (...args: Parameters<Tracer["startSpan"]>) => {
        startedSpanNames.push(args[0]);
        return tracer.startSpan(...args);
      },
      startActiveSpan: tracer.startActiveSpan.bind(tracer),
    };
    const adapter = fakeText();
    adapter.setResponses([
      { toolCalls: [{ name: "get_weather", input: { city: "Paris" } }] },
      { text: "Sunny." },
    ]);

    await context.with(suppressTracing(context.active()), () =>
      drain(
        chat({
          adapter,
          threadId: "thread-1",
          messages: USER_MESSAGES,
          tools: [weatherTool],
          middleware: [openInferenceMiddleware({ tracer: countingTracer })],
        }),
      ),
    );

    expect(startedSpanNames).toEqual([]);
  });

  it("never fails the run when tracing itself throws", async () => {
    const brokenTracer: Tracer = {
      startSpan: () => {
        throw new Error("tracer is broken");
      },
      startActiveSpan: () => {
        throw new Error("tracer is broken");
      },
    };
    const adapter = fakeText();
    adapter.setResponses([{ text: "Still works." }]);

    const result = await chat({
      adapter,
      threadId: "thread-1",
      messages: USER_MESSAGES,
      stream: false,
      middleware: [openInferenceMiddleware({ tracer: brokenTracer })],
    });

    expect(result).toBeDefined();
  });
});
