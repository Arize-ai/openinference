import Anthropic from "@anthropic-ai/sdk";
import { betaTool } from "@anthropic-ai/sdk/helpers/beta/json-schema";
import type { BetaRunnableTool } from "@anthropic-ai/sdk/lib/tools/BetaRunnableTool";
import { BetaToolRunner } from "@anthropic-ai/sdk/lib/tools/BetaToolRunner";
import { SpanStatusCode } from "@opentelemetry/api";
import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import {
  MimeType,
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import { AnthropicInstrumentation } from "../src/instrumentation";
import type { StreamEvent } from "./helpers/sse";
import { messageDelta, messageStart, toSSE } from "./helpers/sse";
import { waitForSpans as waitForSpansOn } from "./helpers/waitForSpans";

const {
  INPUT_MIME_TYPE,
  INPUT_VALUE,
  LLM_INPUT_MESSAGES,
  LLM_MODEL_NAME,
  LLM_OUTPUT_MESSAGES,
  LLM_TOKEN_COUNT_PROMPT,
  LLM_TOKEN_COUNT_TOTAL,
  MESSAGE_CONTENT,
  MESSAGE_CONTENT_TEXT,
  MESSAGE_CONTENTS,
  MESSAGE_ROLE,
  OPENINFERENCE_SPAN_KIND,
  OUTPUT_MIME_TYPE,
  OUTPUT_VALUE,
  TOOL_DESCRIPTION,
  TOOL_NAME,
  TOOL_PARAMETERS,
} = SemanticConventions;

const memoryExporter = new InMemorySpanExporter();
const waitForSpans = (count: number) => waitForSpansOn(memoryExporter, count);

const request = {
  model: "claude-sonnet-4-6",
  max_tokens: 100,
  messages: [{ role: "user" as const, content: "What is the weather in Paris?" }],
};

function jsonResponse(body: unknown) {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

/** A `fetch` that answers each request with the next of the given responses. */
function sequenceFetch(responses: Array<() => Response>): typeof fetch {
  let call = 0;
  return async () => responses[Math.min(call++, responses.length - 1)]();
}

function message(content: unknown[], stopReason: string) {
  return {
    id: `msg_${stopReason}`,
    type: "message",
    role: "assistant",
    model: "claude-sonnet-4-6",
    content,
    stop_reason: stopReason,
    stop_sequence: null,
    usage: { input_tokens: 10, output_tokens: 5 },
  };
}

const toolUseMessage = message(
  [{ type: "tool_use", id: "toolu_1", name: "get_weather", input: { city: "Paris" } }],
  "tool_use",
);
const finalMessage = message([{ type: "text", text: "It is sunny in Paris." }], "end_turn");

const inputSchema = {
  type: "object" as const,
  properties: { city: { type: "string" } },
  required: ["city"],
};

function weatherTool(run: (args: { city: string }) => string): BetaRunnableTool<{ city: string }> {
  return {
    name: "get_weather",
    description: "Get the weather for a city",
    input_schema: inputSchema,
    parse: (input: unknown) => input as { city: string },
    run,
  };
}

function byKind(spans: ReadableSpan[], kind: OpenInferenceSpanKind) {
  return spans.filter((span) => span.attributes[OPENINFERENCE_SPAN_KIND] === kind);
}

describe("AnthropicInstrumentation - other Messages methods", () => {
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();
  const instrumentation = new AnthropicInstrumentation({ tracerProvider });
  instrumentation.disable();
  instrumentation._modules[0].moduleExports = Anthropic;

  beforeAll(() => {
    instrumentation.enable();
  });

  beforeEach(() => {
    memoryExporter.reset();
  });

  afterEach(() => {
    instrumentation.disable();
    instrumentation.enable();
  });

  describe("countTokens", () => {
    it.each([
      {
        name: "messages.countTokens",
        count: (client: Anthropic) => client.messages.countTokens(request),
      },
      {
        name: "beta.messages.countTokens",
        count: (client: Anthropic) => client.beta.messages.countTokens(request),
      },
    ])("traces $name as an LLM span with the count as output", async ({ count }) => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: async () => jsonResponse({ input_tokens: 12 }),
      });
      const result = await count(client);
      expect(result.input_tokens).toBe(12);

      await waitForSpans(1);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      const [span] = spans;
      expect(span.name).toBe("Anthropic Count Tokens");
      expect(span.status.code).toBe(SpanStatusCode.OK);
      expect(span.attributes[OPENINFERENCE_SPAN_KIND]).toBe(OpenInferenceSpanKind.LLM);
      expect(span.attributes[LLM_MODEL_NAME]).toBe("claude-sonnet-4-6");
      expect(span.attributes[INPUT_MIME_TYPE]).toBe(MimeType.JSON);
      expect(span.attributes[`${LLM_INPUT_MESSAGES}.0.${MESSAGE_ROLE}`]).toBe("user");
      expect(span.attributes[`${LLM_INPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]).toBe(
        "What is the weather in Paris?",
      );
      expect(span.attributes[OUTPUT_VALUE]).toBe(JSON.stringify({ input_tokens: 12 }));
      expect(span.attributes[OUTPUT_MIME_TYPE]).toBe(MimeType.JSON);
      // Counting is free, so it records no token usage to be priced.
      expect(span.attributes[LLM_TOKEN_COUNT_PROMPT]).toBeUndefined();
      expect(span.attributes[LLM_TOKEN_COUNT_TOTAL]).toBeUndefined();
    });

    it("records a failed count", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        maxRetries: 0,
        fetch: async () =>
          new Response(
            JSON.stringify({ type: "error", error: { type: "invalid_request_error" } }),
            {
              status: 400,
              headers: { "content-type": "application/json" },
            },
          ),
      });
      await expect(client.messages.countTokens(request)).rejects.toThrow();

      await waitForSpans(1);
      const [span] = memoryExporter.getFinishedSpans();
      expect(span.status.code).toBe(SpanStatusCode.ERROR);
    });
  });

  describe("beta.messages.thread", () => {
    beforeAll(() => {
      vi.stubEnv("ANTHROPIC_OPEN_TELEMETRY", "false");
    });

    afterAll(() => {
      vi.unstubAllEnvs();
    });

    const sunnyEvents: StreamEvent[] = [
      messageStart(),
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "It is" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: " sunny." } },
      { type: "content_block_stop", index: 0 },
      messageDelta(),
      { type: "message_stop" },
    ];

    function sseResponse(body: string | ReadableStream<Uint8Array>) {
      return new Response(body, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      });
    }

    /**
     * A `fetch` whose body sends one event per read, so a turn can be left
     * before the body ends, and fails when the request is aborted, as a real
     * connection does.
     */
    const eventPerReadFetch: typeof fetch = async (_url, init) => {
      const encoder = new TextEncoder();
      let next = 0;
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          init?.signal?.addEventListener("abort", () => controller.error(init.signal?.reason));
        },
        pull(controller) {
          if (next < sunnyEvents.length) {
            controller.enqueue(encoder.encode(toSSE([sunnyEvents[next++]])));
          } else {
            controller.close();
          }
        },
      });
      return sseResponse(body);
    };

    function createThread(fetch: typeof fetch) {
      const client = new Anthropic({ apiKey: "fake-api-key", maxRetries: 0, fetch });
      return client.beta.messages.thread({
        model: request.model,
        max_tokens: request.max_tokens,
      });
    }

    function getLLMSpan() {
      const [llm] = byKind(memoryExporter.getFinishedSpans(), OpenInferenceSpanKind.LLM);
      return llm;
    }

    const outputText = `${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENTS}.0.${MESSAGE_CONTENT_TEXT}`;

    it("records the output of a streamed turn", async () => {
      const thread = createThread(async () => sseResponse(toSSE(sunnyEvents)));

      const reply = await thread.stream(request.messages).finalMessage();
      expect(reply.content[0]).toMatchObject({ type: "text", text: "It is sunny." });

      await waitForSpans(1);
      const llm = getLLMSpan();
      expect(llm.status.code).toBe(SpanStatusCode.OK);
      expect(llm.attributes[LLM_MODEL_NAME]).toBe("claude-sonnet-4-6");
      expect(llm.attributes[outputText]).toBe("It is sunny.");
      expect(llm.attributes[LLM_TOKEN_COUNT_PROMPT]).toBe(10);
      expect(llm.attributes[LLM_TOKEN_COUNT_TOTAL]).toBe(15);
    });

    it("records an error event in a streamed turn as the SDK throws it", async () => {
      const thread = createThread(async () =>
        sseResponse(
          toSSE([
            ...sunnyEvents.slice(0, 3),
            { type: "error", error: { type: "overloaded_error", message: "Overloaded" } },
          ]),
        ),
      );

      const error: unknown = await thread
        .stream(request.messages)
        .finalMessage()
        .catch((caught: unknown) => caught);
      expect(error).toBeInstanceOf(Anthropic.APIError);

      await waitForSpans(1);
      const llm = getLLMSpan();
      expect(llm.status.code).toBe(SpanStatusCode.ERROR);
      expect(llm.status.message).toContain("Overloaded");
      expect(llm.status.message).toBe(error instanceof Error ? error.message : undefined);
      expect(llm.attributes[outputText]).toBe("It is");
    });

    it("records an error event without data in a streamed turn as the SDK throws it", async () => {
      const thread = createThread(async () =>
        sseResponse(`${toSSE(sunnyEvents.slice(0, 3))}event: error\n\n`),
      );

      const error: unknown = await thread
        .stream(request.messages)
        .finalMessage()
        .catch((caught: unknown) => caught);
      expect(error).toBeInstanceOf(Anthropic.APIError);

      await waitForSpans(1);
      const llm = getLLMSpan();
      expect(llm.status.code).toBe(SpanStatusCode.ERROR);
      expect(llm.status.message).toBe(error instanceof Error ? error.message : undefined);
    });

    it("ignores an unterminated event at the end of a streamed turn, as the SDK does", async () => {
      const error = { type: "error", error: { type: "overloaded_error", message: "Overloaded" } };
      const thread = createThread(async () =>
        sseResponse(`${toSSE(sunnyEvents)}event: error\ndata: ${JSON.stringify(error)}\n`),
      );

      const reply = await thread.stream(request.messages).finalMessage();
      expect(reply.content[0]).toMatchObject({ type: "text", text: "It is sunny." });

      await waitForSpans(1);
      expect(getLLMSpan().status.code).toBe(SpanStatusCode.OK);
    });

    it("leaves the status of an aborted streamed turn unset", async () => {
      const thread = createThread(eventPerReadFetch);

      const stream = thread.stream(request.messages);
      stream.on("text", () => stream.abort());
      await expect(stream.finalMessage()).rejects.toThrow();

      await waitForSpans(1);
      const llm = getLLMSpan();
      expect(llm.status.code).toBe(SpanStatusCode.UNSET);
      expect(llm.attributes[outputText]).toBe("It is");
    });

    it("leaves the status of a streamed turn the caller leaves early unset", async () => {
      const thread = createThread(eventPerReadFetch);

      const stream = thread.stream(request.messages);
      for await (const event of stream) {
        if (event.type === "content_block_delta") {
          break;
        }
      }

      await waitForSpans(1);
      const llm = getLLMSpan();
      expect(llm.status.code).toBe(SpanStatusCode.UNSET);
      // The thread reads on its own, so it may be a few events past the caller.
      expect(llm.attributes[outputText]).toMatch(/^It is/);
    });

    it("ends the span of a streamed turn whose connect listener throws", async () => {
      // The whole body is available at once, and the thread aborts the
      // request without reading it.
      const thread = createThread(async () => sseResponse(toSSE(sunnyEvents)));

      const stream = thread.stream(request.messages);
      stream.on("connect", () => {
        throw new Error("boom");
      });
      await expect(stream.finalMessage()).rejects.toThrow("boom");

      await waitForSpans(1);
      const llm = getLLMSpan();
      expect(llm).toBeDefined();
      expect(llm.status.code).toBe(SpanStatusCode.UNSET);
    });

    it("leaves a streamed turn whose response cannot be changed to the SDK", async () => {
      const thread = createThread(async () => Object.freeze(sseResponse(toSSE(sunnyEvents))));

      const reply = await thread.stream(request.messages).finalMessage();
      expect(reply.content[0]).toMatchObject({ type: "text", text: "It is sunny." });

      await waitForSpans(1);
      expect(getLLMSpan()).toBeDefined();
    });

    it("records the output of a turn that is not streamed", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: async () =>
          jsonResponse({
            id: "msg_1",
            type: "message",
            role: "assistant",
            model: "claude-sonnet-4-6",
            content: [{ type: "text", text: "It is sunny." }],
            stop_reason: "end_turn",
            stop_sequence: null,
            usage: { input_tokens: 10, output_tokens: 5 },
          }),
      });
      const thread = client.beta.messages.thread({
        model: request.model,
        max_tokens: request.max_tokens,
      });

      const reply = await thread.send(request.messages);
      expect(reply.content[0]).toMatchObject({ type: "text", text: "It is sunny." });

      await waitForSpans(1);
      const [llm] = byKind(memoryExporter.getFinishedSpans(), OpenInferenceSpanKind.LLM);
      expect(llm.status.code).toBe(SpanStatusCode.OK);
      expect(
        llm.attributes[`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENTS}.0.${MESSAGE_CONTENT_TEXT}`],
      ).toBe("It is sunny.");
      expect(llm.attributes[LLM_TOKEN_COUNT_PROMPT]).toBe(10);
      expect(llm.attributes[LLM_TOKEN_COUNT_TOTAL]).toBe(15);
    });
  });

  describe("beta.messages.toolRunner", () => {
    // The SDK's own spans of a run (`@anthropic-ai/sdk` >= 0.134.0) are left
    // out, so that these tests see only the instrumentation's.
    beforeAll(() => {
      vi.stubEnv("ANTHROPIC_OPEN_TELEMETRY", "false");
    });

    afterAll(() => {
      vi.unstubAllEnvs();
    });

    it("parents the LLM and TOOL spans of a run with a CHAIN span", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          () => jsonResponse(toolUseMessage),
          () => jsonResponse(finalMessage),
        ]),
      });
      const tool = weatherTool(() => "sunny");

      const result = await client.beta.messages.toolRunner({ ...request, tools: [tool] });
      expect(result.content).toEqual(finalMessage.content);

      await waitForSpans(4);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(4);
      const [chain] = byKind(spans, OpenInferenceSpanKind.CHAIN);
      const llms = byKind(spans, OpenInferenceSpanKind.LLM);
      const [toolSpan] = byKind(spans, OpenInferenceSpanKind.TOOL);

      expect(chain.name).toBe("beta.messages.tool_runner");
      expect(chain.parentSpanId).toBeUndefined();
      expect(chain.status.code).toBe(SpanStatusCode.OK);
      expect(JSON.parse(chain.attributes[INPUT_VALUE] as string).messages).toEqual(
        request.messages,
      );
      expect(JSON.parse(chain.attributes[OUTPUT_VALUE] as string).id).toBe("msg_end_turn");
      expect(
        chain.attributes[`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENTS}.0.${MESSAGE_CONTENT_TEXT}`],
      ).toBe("It is sunny in Paris.");

      expect(llms).toHaveLength(2);
      for (const llm of llms) {
        expect(llm.parentSpanId).toBe(chain.spanContext().spanId);
      }

      expect(toolSpan.name).toBe("get_weather");
      expect(toolSpan.parentSpanId).toBe(chain.spanContext().spanId);
      expect(toolSpan.status.code).toBe(SpanStatusCode.OK);
      expect(toolSpan.attributes[TOOL_NAME]).toBe("get_weather");
      expect(toolSpan.attributes[TOOL_DESCRIPTION]).toBe("Get the weather for a city");
      expect(toolSpan.attributes[TOOL_PARAMETERS]).toBe(JSON.stringify(inputSchema));
      expect(toolSpan.attributes[INPUT_VALUE]).toBe(JSON.stringify({ city: "Paris" }));
      expect(toolSpan.attributes[OUTPUT_VALUE]).toBe("sunny");
      expect(toolSpan.attributes[OUTPUT_MIME_TYPE]).toBe(MimeType.TEXT);
    });

    it("keeps the CHAIN span on an SDK whose runner has no addTools()", async () => {
      // SDKs before 0.133 have no addTools().
      const addTools = Object.getOwnPropertyDescriptor(BetaToolRunner.prototype, "addTools");
      Reflect.deleteProperty(BetaToolRunner.prototype, "addTools");
      try {
        const client = new Anthropic({
          apiKey: "fake-api-key",
          fetch: sequenceFetch([
            () => jsonResponse(toolUseMessage),
            () => jsonResponse(finalMessage),
          ]),
        });
        await client.beta.messages.toolRunner({
          ...request,
          tools: [weatherTool(() => "sunny")],
        });
      } finally {
        if (addTools != null) {
          Object.defineProperty(BetaToolRunner.prototype, "addTools", addTools);
        }
      }

      await waitForSpans(4);
      const spans = memoryExporter.getFinishedSpans();
      const [chain] = byKind(spans, OpenInferenceSpanKind.CHAIN);
      expect(chain.status.code).toBe(SpanStatusCode.OK);
      for (const span of [
        ...byKind(spans, OpenInferenceSpanKind.LLM),
        ...byKind(spans, OpenInferenceSpanKind.TOOL),
      ]) {
        expect(span.parentSpanId).toBe(chain.spanContext().spanId);
      }
    });

    it("records a failing tool, which the runner reports to the model", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          () => jsonResponse(toolUseMessage),
          () => jsonResponse(finalMessage),
        ]),
      });
      const tool = weatherTool(() => {
        throw new Error("weather service down");
      });

      await client.beta.messages.toolRunner({ ...request, tools: [tool] }).runUntilDone();

      await waitForSpans(4);
      const spans = memoryExporter.getFinishedSpans();
      const [toolSpan] = byKind(spans, OpenInferenceSpanKind.TOOL);
      expect(toolSpan.status.code).toBe(SpanStatusCode.ERROR);
      expect(toolSpan.status.message).toBe("weather service down");
      const [chain] = byKind(spans, OpenInferenceSpanKind.CHAIN);
      expect(chain.status.code).toBe(SpanStatusCode.OK);
    });

    it("ends the CHAIN span when the caller leaves the run early", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          () => jsonResponse(toolUseMessage),
          () => jsonResponse(finalMessage),
        ]),
      });
      const runner = client.beta.messages.toolRunner({
        ...request,
        tools: [weatherTool(() => "sunny")],
      });

      for await (const _message of runner) {
        break;
      }

      await waitForSpans(2);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(2);
      const [chain] = byKind(spans, OpenInferenceSpanKind.CHAIN);
      expect(chain.status.code).toBe(SpanStatusCode.UNSET);
      expect(byKind(spans, OpenInferenceSpanKind.TOOL)).toHaveLength(0);
    });

    it("records a failed run on the CHAIN span", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        maxRetries: 0,
        fetch: async () =>
          new Response(JSON.stringify({ type: "error", error: { type: "api_error" } }), {
            status: 500,
            headers: { "content-type": "application/json" },
          }),
      });

      await expect(
        client.beta.messages.toolRunner({ ...request, tools: [weatherTool(() => "sunny")] }),
      ).rejects.toThrow();

      await waitForSpans(2);
      const spans = memoryExporter.getFinishedSpans();
      const [chain] = byKind(spans, OpenInferenceSpanKind.CHAIN);
      expect(chain.status.code).toBe(SpanStatusCode.ERROR);
      const [llm] = byKind(spans, OpenInferenceSpanKind.LLM);
      expect(llm.parentSpanId).toBe(chain.spanContext().spanId);
    });

    it("parents the spans of a streaming run", async () => {
      const sse = (events: StreamEvent[]) => () =>
        new Response(toSSE(events), {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          sse([
            messageStart(),
            {
              type: "content_block_start",
              index: 0,
              content_block: { type: "tool_use", id: "toolu_1", name: "get_weather", input: {} },
            },
            {
              type: "content_block_delta",
              index: 0,
              delta: { type: "input_json_delta", partial_json: '{"city":"Paris"}' },
            },
            { type: "content_block_stop", index: 0 },
            messageDelta({ stopReason: "tool_use" }),
            { type: "message_stop" },
          ]),
          sse([
            messageStart(),
            { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
            {
              type: "content_block_delta",
              index: 0,
              delta: { type: "text_delta", text: "It is sunny." },
            },
            { type: "content_block_stop", index: 0 },
            messageDelta(),
            { type: "message_stop" },
          ]),
        ]),
      });
      const runner = client.beta.messages.toolRunner({
        ...request,
        stream: true,
        tools: [weatherTool(() => "sunny")],
      });

      for await (const stream of runner) {
        for await (const _event of stream) {
          // drain
        }
      }

      await waitForSpans(4);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(4);
      const [chain] = byKind(spans, OpenInferenceSpanKind.CHAIN);
      expect(chain.status.code).toBe(SpanStatusCode.OK);
      for (const span of spans.filter((span) => span !== chain)) {
        expect(span.parentSpanId, span.name).toBe(chain.spanContext().spanId);
      }
    });

    it("does not modify the caller's tools", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([() => jsonResponse(finalMessage)]),
      });
      const tool = weatherTool(() => "sunny");
      const run = tool.run;
      const params = { ...request, tools: [tool] };

      await client.beta.messages.toolRunner(params);

      expect(params.tools[0]).toBe(tool);
      expect(tool.run).toBe(run);
    });

    it("runs a class tool that uses private fields", async () => {
      class WeatherTool {
        #forecast = "sunny";
        #parse = (input: unknown) => input as { city: string };
        name = "get_weather";
        description = "Get the weather for a city";
        input_schema = inputSchema;
        parse(input: unknown) {
          return this.#parse(input);
        }
        run(args: { city: string }) {
          return `${this.#forecast} in ${args.city}`;
        }
      }
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          () => jsonResponse(toolUseMessage),
          () => jsonResponse(finalMessage),
        ]),
      });

      const runner = client.beta.messages.toolRunner({ ...request, tools: [new WeatherTool()] });
      await runner;

      // The model got the tool's result, not an error.
      const toolResult = runner.params.messages.at(-2);
      expect(toolResult?.content).toEqual([
        { type: "tool_result", tool_use_id: "toolu_1", content: "sunny in Paris" },
      ]);
      await waitForSpans(4);
      const [toolSpan] = byKind(memoryExporter.getFinishedSpans(), OpenInferenceSpanKind.TOOL);
      expect(toolSpan.status.code).toBe(SpanStatusCode.OK);
      expect(toolSpan.attributes[OUTPUT_VALUE]).toBe("sunny in Paris");
    });

    class FrozenWeatherTool {
      #forecast = "sunny";
      name = "get_weather";
      description = "Get the weather for a city";
      input_schema = inputSchema;
      constructor() {
        Object.freeze(this);
      }
      parse(input: unknown) {
        return input as { city: string };
      }
      run(args: { city: string }) {
        return `${this.#forecast} in ${args.city}`;
      }
    }

    it.each([
      {
        name: "a frozen betaTool()",
        tool: () =>
          Object.freeze(
            betaTool({
              name: "get_weather",
              description: "Get the weather for a city",
              inputSchema,
              run: (args) => `sunny in ${String(args.city)}`,
            }),
          ),
      },
      { name: "a frozen class instance", tool: () => new FrozenWeatherTool() },
    ])("traces $name", async ({ tool }) => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          () => jsonResponse(toolUseMessage),
          () => jsonResponse(finalMessage),
        ]),
      });
      const frozen = tool();

      const runner = client.beta.messages.toolRunner({ ...request, tools: [frozen] });
      await runner;

      expect(runner.params.tools[0]).toBe(frozen);
      expect(runner.params.messages.at(-2)?.content).toEqual([
        { type: "tool_result", tool_use_id: "toolu_1", content: "sunny in Paris" },
      ]);
      await waitForSpans(4);
      const [toolSpan] = byKind(memoryExporter.getFinishedSpans(), OpenInferenceSpanKind.TOOL);
      expect(toolSpan.status.code).toBe(SpanStatusCode.OK);
      expect(toolSpan.attributes[OUTPUT_VALUE]).toBe("sunny in Paris");
      expect(toolSpan.attributes[TOOL_DESCRIPTION]).toBe("Get the weather for a city");
    });

    it("records no parameters for a tool without an input schema", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          () => jsonResponse(toolUseMessage),
          () => jsonResponse(finalMessage),
        ]),
      });
      const { input_schema: _schema, ...schemaless } = weatherTool(() => "sunny");

      await client.beta.messages.toolRunner({
        ...request,
        tools: [schemaless as unknown as BetaRunnableTool<{ city: string }>],
      });

      await waitForSpans(4);
      const [toolSpan] = byKind(memoryExporter.getFinishedSpans(), OpenInferenceSpanKind.TOOL);
      expect(toolSpan.attributes[TOOL_NAME]).toBe("get_weather");
      expect(toolSpan.attributes[TOOL_DESCRIPTION]).toBe("Get the weather for a city");
      expect(toolSpan.attributes[TOOL_PARAMETERS]).toBeUndefined();
    });

    it("traces a run retried after a failure under a new CHAIN span", async () => {
      const responses = [
        () =>
          new Response(
            JSON.stringify({ type: "error", error: { type: "invalid_request_error" } }),
            {
              status: 400,
              headers: { "content-type": "application/json" },
            },
          ),
        () => jsonResponse(toolUseMessage),
        () => jsonResponse(finalMessage),
      ];
      const client = new Anthropic({
        apiKey: "fake-api-key",
        maxRetries: 0,
        fetch: sequenceFetch(responses),
      });
      const runner = client.beta.messages.toolRunner({
        ...request,
        tools: [weatherTool(() => "sunny")],
      });

      await expect(runner.runUntilDone()).rejects.toThrow();
      await waitForSpans(2);
      const [failedRun] = byKind(memoryExporter.getFinishedSpans(), OpenInferenceSpanKind.CHAIN);
      expect(failedRun.status.code).toBe(SpanStatusCode.ERROR);
      memoryExporter.reset();

      await runner.runUntilDone();
      await waitForSpans(4);
      const spans = memoryExporter.getFinishedSpans();
      const chains = byKind(spans, OpenInferenceSpanKind.CHAIN);
      expect(chains).toHaveLength(1);
      const [retry] = chains;
      expect(retry.spanContext().spanId).not.toBe(failedRun.spanContext().spanId);
      expect(retry.status.code).toBe(SpanStatusCode.OK);
      for (const span of spans.filter((span) => span !== retry)) {
        expect(span.parentSpanId, span.name).toBe(retry.spanContext().spanId);
      }
    });

    it("shows the caller's own tools, and traces tools added later", async () => {
      const client = new Anthropic({
        apiKey: "fake-api-key",
        fetch: sequenceFetch([
          () =>
            jsonResponse(
              message(
                [{ type: "tool_use", id: "toolu_2", name: "get_time", input: {} }],
                "tool_use",
              ),
            ),
          () => jsonResponse(finalMessage),
        ]),
      });
      const weather = weatherTool(() => "sunny");
      const time: BetaRunnableTool<Record<string, never>> = {
        name: "get_time",
        description: "Get the time",
        input_schema: { type: "object", properties: {} },
        parse: (input: unknown) => input as Record<string, never>,
        run: () => "noon",
      };
      const runner = client.beta.messages.toolRunner({ ...request, tools: [weather] });

      expect(runner.params.tools[0]).toBe(weather);
      let seen: unknown[] = [];
      runner.setMessagesParams((params) => {
        seen = [...params.tools];
        return { ...params, tools: params.tools.filter((tool) => tool !== weather) };
      });
      expect(seen).toEqual([weather]);
      expect(runner.params.tools).toEqual([]);
      runner.addTools(time);

      await runner;

      await waitForSpans(4);
      const [toolSpan] = byKind(memoryExporter.getFinishedSpans(), OpenInferenceSpanKind.TOOL);
      expect(toolSpan.name).toBe("get_time");
      expect(toolSpan.attributes[OUTPUT_VALUE]).toBe("noon");
    });
  });
});
