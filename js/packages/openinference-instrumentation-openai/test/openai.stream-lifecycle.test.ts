import v8 from "node:v8";
import vm from "node:vm";

import { SpanStatusCode } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import OpenAI from "openai";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import { OpenAIInstrumentation } from "../src";

/**
 * Exposes V8's garbage collector in Node tests without requiring `--expose-gc`
 * on the test runner command line.
 *
 * @returns A function that triggers a garbage-collection cycle
 */
function getGarbageCollector(): () => void {
  v8.setFlagsFromString("--expose_gc");
  return vm.runInNewContext("gc") as () => void;
}

/**
 * Triggers GC cycles across event-loop turns until `predicate` becomes true so
 * `FinalizationRegistry` callbacks for abandoned streams can execute.
 *
 * @param params.predicate - Condition expected to become true once finalizers run
 * @param params.maxAttempts - Maximum GC cycles to run before giving up
 */
async function collectGarbageUntil({
  predicate,
  maxAttempts = 10,
}: {
  predicate: () => boolean;
  maxAttempts?: number;
}): Promise<void> {
  const triggerGC = getGarbageCollector();
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    if (predicate()) {
      return;
    }
    triggerGC();
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

/**
 * Encodes an array of SSE frames into a pull-driven `ReadableStream` so tests
 * can observe backpressure and verify whether the stream was cancelled early.
 *
 * @param frames - Pre-formatted SSE frame strings (including trailing blank lines)
 * @returns The body stream along with counters for pulls and cancellation
 */
function createControllableSSEBody(frames: ReadonlyArray<string>): {
  body: ReadableStream<Uint8Array>;
  getPulledCount: () => number;
  isCancelled: () => boolean;
} {
  const encoder = new TextEncoder();
  let nextIndex = 0;
  let pulledCount = 0;
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        if (nextIndex >= frames.length) {
          controller.close();
          return;
        }
        pulledCount += 1;
        controller.enqueue(encoder.encode(frames[nextIndex]));
        nextIndex += 1;
      },
      cancel() {
        cancelled = true;
      },
    },
    new CountQueuingStrategy({ highWaterMark: 0 }),
  );
  return {
    body,
    getPulledCount: () => pulledCount,
    isCancelled: () => cancelled,
  };
}

/**
 * Formats a JSON payload as a server-sent event frame.
 *
 * @param params.data - JSON-serializable event payload
 * @param params.event - Optional SSE event name
 * @returns A single SSE frame string
 */
function formatSSEFrame({ data, event }: { data: unknown; event?: string }): string {
  const eventLine = event ? `event: ${event}\n` : "";
  return `${eventLine}data: ${JSON.stringify(data)}\n\n`;
}

/**
 * Creates a fetch stub that serves a JSON body.
 *
 * @param payload - Response object to serialize as JSON
 * @returns A fetch implementation compatible with the OpenAI client
 */
function createJSONFetch(payload: unknown): typeof globalThis.fetch {
  return async () =>
    new Response(JSON.stringify(payload), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
}

/**
 * Creates an OpenAI client wired to a custom fetch implementation with retries disabled.
 *
 * @param fetch - Custom fetch stub
 * @returns Configured OpenAI client
 */
function createClient(fetch: typeof globalThis.fetch): OpenAI {
  return new OpenAI({ apiKey: "fake-api-key", maxRetries: 0, fetch });
}

/**
 * Builds a sequence of Chat Completions SSE frames for testing streaming lifecycle.
 *
 * @param pieces - Text deltas to stream
 * @returns Formatted SSE frames ending with `finish_reason: "stop"` and `[DONE]`
 */
function buildChatSSEFrames(pieces: ReadonlyArray<string>): string[] {
  const frames = pieces.map((piece) =>
    formatSSEFrame({
      data: {
        id: "chatcmpl-lifecycle",
        object: "chat.completion.chunk",
        created: 1705535755,
        model: "gpt-4o-mini",
        choices: [{ index: 0, delta: { content: piece }, finish_reason: null }],
      },
    }),
  );
  frames.push(
    formatSSEFrame({
      data: {
        id: "chatcmpl-lifecycle",
        object: "chat.completion.chunk",
        created: 1705535755,
        model: "gpt-4o-mini",
        choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
      },
    }),
  );
  frames.push("data: [DONE]\n\n");
  return frames;
}

describe("OpenAIInstrumentation - stream lifecycle and malformed payload resilience", () => {
  const memoryExporter = new InMemorySpanExporter();
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();
  const instrumentation = new OpenAIInstrumentation({ tracerProvider });

  beforeAll(() => {
    instrumentation.disable();
    // @ts-expect-error moduleExports is private; tests set it for manual module mocking.
    instrumentation._modules[0].moduleExports = OpenAI;
    instrumentation.enable();
  });

  afterAll(() => {
    instrumentation.disable();
  });

  beforeEach(() => {
    memoryExporter.reset();
  });

  describe("stream backpressure, early exit, and cancellation", () => {
    it("does not read ahead or end the Chat Completions span before the caller iterates", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", ", ", "world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(sse.getPulledCount()).toBe(0);
      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);

      for await (const _chunk of stream) {
        // drain
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello, world");
    });

    it("aborts the Chat Completions stream and stops pulling when the caller breaks early", async () => {
      const pieces = Array.from({ length: 50 }, (_unused, index) => `chunk-${index} `);
      const sse = createControllableSSEBody(buildChatSSEFrames(pieces));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Count" }],
        stream: true,
      });

      let received = 0;
      for await (const _chunk of stream) {
        received += 1;
        if (received === 2) {
          break;
        }
      }

      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(stream.controller.signal.aborted).toBe(true);
      expect(sse.isCancelled()).toBe(true);
      expect(sse.getPulledCount()).toBeLessThan(10);

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("chunk-0 chunk-1 ");
    });

    it("aborts and ends the Chat Completions span when toReadableStream() is cancelled", async () => {
      const pieces = Array.from({ length: 50 }, (_unused, index) => `chunk-${index} `);
      const sse = createControllableSSEBody(buildChatSSEFrames(pieces));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Count" }],
        stream: true,
      });

      const reader = stream.toReadableStream().getReader();
      await reader.read();
      await reader.cancel();

      expect(stream.controller.signal.aborted).toBe(true);
      expect(sse.isCancelled()).toBe(true);
      expect(sse.getPulledCount()).toBeLessThan(10);

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("chunk-0 ");
    });

    it("traces a Chat Completions stream read through toReadableStream()", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const reader = stream.toReadableStream().getReader();
      while (!(await reader.read()).done) {
        // drain
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello world");
    });

    it("traces a Chat Completions stream split by the caller with tee() without duplicating events", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const [left, right] = stream.tee();
      const leftChunks = [];
      for await (const chunk of left) {
        leftChunks.push(chunk);
      }
      const rightChunks = [];
      for await (const chunk of right) {
        rightChunks.push(chunk);
      }
      expect(rightChunks).toEqual(leftChunks);

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello world");
    });

    it("ends the span once with ERROR when toReadableStream() errors mid-stream", async () => {
      const frames = [
        formatSSEFrame({
          data: {
            id: "chatcmpl-err",
            object: "chat.completion.chunk",
            created: 1705535755,
            model: "gpt-4o-mini",
            choices: [{ index: 0, delta: { content: "partial" }, finish_reason: null }],
          },
        }),
        formatSSEFrame({
          event: "error",
          data: { error: { message: "stream exploded" } },
        }),
      ];
      const sse = createControllableSSEBody(frames);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const reader = stream.toReadableStream().getReader();
      await reader.read();
      await expect(reader.read()).rejects.toThrow("stream exploded");

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.ERROR);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("partial");
    });

    it("observes only the first iterator so a second consumed-stream error does not end the span", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const first = stream[Symbol.asyncIterator]();
      await first.next();
      await expect(
        (async () => {
          for await (const _chunk of stream) {
            // already consumed by first iterator
          }
        })(),
      ).rejects.toThrow("Cannot iterate over a consumed stream");
      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);

      while (!(await first.next()).done) {
        // drain
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello world");
    });

    it("aborts the Responses stream and stops pulling when the caller breaks early", async () => {
      const frames = Array.from({ length: 50 }, (_unused, index) =>
        formatSSEFrame({
          event: "response.output_text.delta",
          data: { type: "response.output_text.delta", delta: `delta-${index}` },
        }),
      );
      const sse = createControllableSSEBody(frames);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.responses.create({
        model: "gpt-4.1",
        input: "Stream lots of deltas",
        stream: true,
      });

      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(sse.getPulledCount()).toBe(0);
      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);

      let received = 0;
      for await (const _event of stream) {
        received += 1;
        if (received === 2) {
          break;
        }
      }

      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(stream.controller.signal.aborted).toBe(true);
      expect(sse.isCancelled()).toBe(true);
      expect(sse.getPulledCount()).toBeLessThan(10);

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("aborts the Images stream and stops pulling when the caller breaks early", async () => {
      const frames = Array.from({ length: 50 }, (_unused, index) =>
        formatSSEFrame({
          event: "image_generation.partial_image",
          data: {
            type: "image_generation.partial_image",
            b64_json: "cGFydGlhbA==",
            partial_image_index: index,
          },
        }),
      );
      const sse = createControllableSSEBody(frames);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.images.generate({
        prompt: "a lighthouse",
        stream: true,
      });

      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(sse.getPulledCount()).toBe(0);
      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);

      let received = 0;
      for await (const _event of stream) {
        received += 1;
        if (received === 1) {
          break;
        }
      }

      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(stream.controller.signal.aborted).toBe(true);
      expect(sse.isCancelled()).toBe(true);
      expect(sse.getPulledCount()).toBeLessThan(10);

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Chat Completions span once with UNSET when aborted before iterating", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      stream.controller.abort();

      expect(sse.getPulledCount()).toBe(0);
      const spansAfterAbort = memoryExporter.getFinishedSpans();
      expect(spansAfterAbort).toHaveLength(1);
      expect(spansAfterAbort[0].status.code).toBe(SpanStatusCode.UNSET);

      stream.controller.abort();
      for await (const _chunk of stream) {
        // draining after abort should not emit a second span
      }
      expect(memoryExporter.getFinishedSpans()).toHaveLength(1);
    });

    it("ends the Responses span with UNSET when aborted before iterating", async () => {
      const sse = createControllableSSEBody([
        formatSSEFrame({
          event: "response.output_text.delta",
          data: { type: "response.output_text.delta", delta: "Hello" },
        }),
      ]);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.responses.create({
        model: "gpt-4.1",
        input: "Hi",
        stream: true,
      });

      stream.controller.abort();

      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Images span with UNSET when aborted before iterating", async () => {
      const sse = createControllableSSEBody([
        formatSSEFrame({
          event: "image_generation.partial_image",
          data: {
            type: "image_generation.partial_image",
            b64_json: "cGFydGlhbA==",
            partial_image_index: 0,
          },
        }),
      ]);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.images.generate({
        prompt: "a lighthouse",
        stream: true,
      });

      stream.controller.abort();

      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Chat Completions span with UNSET when return() is called before next()", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const iterator = stream[Symbol.asyncIterator]();
      const result = await iterator.return?.();

      expect(result?.done).toBe(true);
      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Responses span with UNSET when return() is called before next()", async () => {
      const sse = createControllableSSEBody([
        formatSSEFrame({
          event: "response.output_text.delta",
          data: { type: "response.output_text.delta", delta: "Hello" },
        }),
      ]);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.responses.create({
        model: "gpt-4.1",
        input: "Hi",
        stream: true,
      });

      const iterator = stream[Symbol.asyncIterator]();
      const result = await iterator.return?.();

      expect(result?.done).toBe(true);
      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Images span with UNSET when return() is called before next()", async () => {
      const sse = createControllableSSEBody([
        formatSSEFrame({
          event: "image_generation.partial_image",
          data: {
            type: "image_generation.partial_image",
            b64_json: "cGFydGlhbA==",
            partial_image_index: 0,
          },
        }),
      ]);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.images.generate({
        prompt: "a lighthouse",
        stream: true,
      });

      const iterator = stream[Symbol.asyncIterator]();
      const result = await iterator.return?.();

      expect(result?.done).toBe(true);
      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Chat Completions span with UNSET when controller signal is already aborted on return", async () => {
      const callerController = new AbortController();
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(async () => {
        callerController.abort();
        return new Response(sse.body, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      });

      await client.chat.completions.create(
        {
          model: "gpt-4o-mini",
          messages: [{ role: "user", content: "Hi" }],
          stream: true,
        },
        { signal: callerController.signal },
      );

      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Chat Completions span with UNSET and partial output when aborted during an in-flight next()", async () => {
      const encoder = new TextEncoder();
      const firstFrame = formatSSEFrame({
        data: {
          id: "chatcmpl-stalled",
          object: "chat.completion.chunk",
          created: 1705535755,
          model: "gpt-4o-mini",
          choices: [{ index: 0, delta: { content: "first" }, finish_reason: null }],
        },
      });
      let pullCount = 0;
      const body = new ReadableStream<Uint8Array>(
        {
          pull(controller) {
            pullCount += 1;
            if (pullCount === 1) {
              controller.enqueue(encoder.encode(firstFrame));
            }
          },
        },
        new CountQueuingStrategy({ highWaterMark: 0 }),
      );
      const client = createClient(
        async () =>
          new Response(body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const iterator = stream[Symbol.asyncIterator]();
      const firstResult = await iterator.next();
      expect(firstResult.done).toBe(false);

      const pendingNext = iterator.next();
      stream.controller.abort();
      const abortedResult = await pendingNext;

      expect(abortedResult.done).toBe(true);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("first");
    });

    it("ends the Chat Completions span with UNSET when a stream is dropped without iterating, returning, or aborting", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      await (async () => {
        await client.chat.completions.create({
          model: "gpt-4o-mini",
          messages: [{ role: "user", content: "Hi" }],
          stream: true,
        });
      })();

      await collectGarbageUntil({
        predicate: () => memoryExporter.getFinishedSpans().length === 1,
      });

      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Responses span with UNSET when a stream is dropped without iterating", async () => {
      const sse = createControllableSSEBody([
        formatSSEFrame({
          event: "response.output_text.delta",
          data: { type: "response.output_text.delta", delta: "Hello" },
        }),
      ]);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      await (async () => {
        await client.responses.create({
          model: "gpt-4.1",
          input: "Hi",
          stream: true,
        });
      })();

      await collectGarbageUntil({
        predicate: () => memoryExporter.getFinishedSpans().length === 1,
      });

      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Images span with UNSET when a stream is dropped without iterating", async () => {
      const sse = createControllableSSEBody([
        formatSSEFrame({
          event: "image_generation.partial_image",
          data: {
            type: "image_generation.partial_image",
            b64_json: "cGFydGlhbA==",
            partial_image_index: 0,
          },
        }),
      ]);
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      await (async () => {
        await client.images.generate({
          prompt: "a lighthouse",
          stream: true,
        });
      })();

      await collectGarbageUntil({
        predicate: () => memoryExporter.getFinishedSpans().length === 1,
      });

      expect(sse.getPulledCount()).toBe(0);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
    });

    it("ends the Chat Completions span once an abandoned tee() branch is collected after the sibling breaks", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["first", " second", " third"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      let leftBranch: typeof stream | undefined;
      await (async () => {
        const [left, _right] = stream.tee();
        leftBranch = left;
        for await (const _chunk of left) {
          break;
        }
      })();

      await collectGarbageUntil({
        predicate: () => memoryExporter.getFinishedSpans().length === 1,
      });

      // Keep `stream` and `leftBranch` alive across GC to verify that collecting
      // only the abandoned sibling branch settles the span.
      expect(leftBranch).toBeDefined();
      expect(stream.controller.signal.aborted).toBe(false);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("first");
    });

    it("keeps the span open after one tee() branch breaks until the live sibling drains", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const [left, right] = stream.tee();
      for await (const _chunk of left) {
        break;
      }

      const triggerGC = getGarbageCollector();
      triggerGC();
      await new Promise((resolve) => setTimeout(resolve, 10));
      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);

      for await (const _chunk of right) {
        // drain surviving sibling
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello world");
    });

    it("ends the Chat Completions span immediately with UNSET when both tee() branches break early", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["first", " second", " third"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const stream = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Hi" }],
        stream: true,
      });

      const [left, right] = stream.tee();
      for await (const _chunk of left) {
        break;
      }
      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);

      for await (const _chunk of right) {
        break;
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("first");
    });

    it("does not prematurely end the span when the Stream object is dropped while its iterator is still active", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["Hello", " world"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      const iterator = await (async () => {
        const stream = await client.chat.completions.create({
          model: "gpt-4o-mini",
          messages: [{ role: "user", content: "Hi" }],
          stream: true,
        });
        return stream[Symbol.asyncIterator]();
      })();

      const triggerGC = getGarbageCollector();
      triggerGC();
      await new Promise((resolve) => setTimeout(resolve, 10));
      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);

      while (!(await iterator.next()).done) {
        // drain
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello world");
    });

    it("ends the span with partial output when a partially read iterator is dropped without return()", async () => {
      const sse = createControllableSSEBody(buildChatSSEFrames(["partial", " remaining"]));
      const client = createClient(
        async () =>
          new Response(sse.body, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          }),
      );

      await (async () => {
        const stream = await client.chat.completions.create({
          model: "gpt-4o-mini",
          messages: [{ role: "user", content: "Hi" }],
          stream: true,
        });
        const iterator = stream[Symbol.asyncIterator]();
        const first = await iterator.next();
        expect(first.done).toBe(false);
      })();

      await collectGarbageUntil({
        predicate: () => memoryExporter.getFinishedSpans().length === 1,
      });

      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("partial");
    });
  });

  describe("malformed request and response containment", () => {
    it("does not trigger an unhandled rejection on a streamed Responses reasoning item without summary", async () => {
      const unhandledRejections: unknown[] = [];
      const onUnhandledRejection = (reason: unknown) => {
        unhandledRejections.push(reason);
      };
      process.on("unhandledRejection", onUnhandledRejection);

      try {
        const frames = [
          formatSSEFrame({
            event: "response.output_text.delta",
            data: { type: "response.output_text.delta", delta: "hello" },
          }),
          formatSSEFrame({
            event: "response.completed",
            data: {
              type: "response.completed",
              response: {
                id: "resp_malformed_reasoning",
                object: "response",
                status: "completed",
                model: "o4-mini",
                output: [
                  // Malformed gateway item: missing `summary` array on reasoning item.
                  { id: "rs_1", type: "reasoning" },
                  {
                    id: "msg_1",
                    type: "message",
                    role: "assistant",
                    status: "completed",
                    content: [{ type: "output_text", text: "hello", annotations: [] }],
                  },
                ],
                usage: { input_tokens: 4, output_tokens: 2, total_tokens: 6 },
              },
            },
          }),
        ];
        const sse = createControllableSSEBody(frames);
        const client = createClient(
          async () =>
            new Response(sse.body, {
              status: 200,
              headers: { "content-type": "text/event-stream" },
            }),
        );

        const stream = await client.responses.create({
          model: "o4-mini",
          input: "Think and reply",
          stream: true,
        });
        const events = [];
        for await (const event of stream) {
          events.push(event);
        }
        await new Promise((resolve) => setTimeout(resolve, 20));

        expect(events).toHaveLength(2);
        expect(unhandledRejections).toEqual([]);
        const spans = memoryExporter.getFinishedSpans();
        expect(spans).toHaveLength(1);
        expect(spans[0].status.code).toBe(SpanStatusCode.OK);
        expect(spans[0].attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("o4-mini");
        expect(spans[0].attributes[SemanticConventions.LLM_TOKEN_COUNT_TOTAL]).toBe(6);
      } finally {
        process.off("unhandledRejection", onUnhandledRejection);
      }
    });

    it("survives streamed Responses replies with missing or null output items and content parts", async () => {
      const unhandledRejections: unknown[] = [];
      const onUnhandledRejection = (reason: unknown) => {
        unhandledRejections.push(reason);
      };
      process.on("unhandledRejection", onUnhandledRejection);

      try {
        const malformedResponses = [
          { id: "resp_no_output", object: "response", status: "completed", model: "gpt-4.1" },
          {
            id: "resp_null_output",
            object: "response",
            status: "completed",
            model: "gpt-4.1",
            output: [null],
          },
          {
            id: "resp_null_content",
            object: "response",
            status: "completed",
            model: "gpt-4.1",
            output: [{ id: "msg_1", type: "message", role: "assistant", content: [null] }],
          },
        ];

        for (const malformedResponse of malformedResponses) {
          memoryExporter.reset();
          const sse = createControllableSSEBody([
            formatSSEFrame({
              event: "response.completed",
              data: { type: "response.completed", response: malformedResponse },
            }),
          ]);
          const client = createClient(
            async () =>
              new Response(sse.body, {
                status: 200,
                headers: { "content-type": "text/event-stream" },
              }),
          );

          const stream = await client.responses.create({
            model: "gpt-4.1",
            input: "Hi",
            stream: true,
          });
          for await (const _event of stream) {
            // drain
          }
          await new Promise((resolve) => setTimeout(resolve, 10));

          expect(unhandledRejections).toEqual([]);
          const spans = memoryExporter.getFinishedSpans();
          expect(spans).toHaveLength(1);
          expect(spans[0].status.code).toBe(SpanStatusCode.OK);
          expect(spans[0].attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("gpt-4.1");
        }
      } finally {
        process.off("unhandledRejection", onUnhandledRejection);
      }
    });

    it("does not reject the caller or leak the span when a non-streamed Chat Completion has a malformed tool call", async () => {
      const malformedPayload = {
        id: "chatcmpl-malformed",
        object: "chat.completion",
        created: 1705535755,
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            finish_reason: "tool_calls",
            message: {
              role: "assistant",
              content: null,
              tool_calls: [{ id: "call_1", type: "function", function: null }],
            },
          },
        ],
      };
      const client = createClient(createJSONFetch(malformedPayload));

      const response = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [{ role: "user", content: "Call a tool" }],
      });

      expect(response.id).toBe("chatcmpl-malformed");
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("gpt-4o-mini");
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe(
        JSON.stringify(malformedPayload),
      );
    });

    it("does not throw synchronously on malformed Chat Completions request messages", async () => {
      const client = createClient(
        createJSONFetch({
          id: "chatcmpl-ok",
          object: "chat.completion",
          created: 1705535755,
          model: "gpt-4o-mini",
          choices: [
            { index: 0, finish_reason: "stop", message: { role: "assistant", content: "ok" } },
          ],
        }),
      );

      const response = await client.chat.completions.create({
        model: "gpt-4o-mini",
        // Unknown role and null message would previously throw synchronously before sending.
        messages: [{ role: "custom_role", content: "hi" }, null] as never,
      });

      expect(response.id).toBe("chatcmpl-ok");
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("gpt-4o-mini");
    });

    it("does not throw a stack overflow on a Responses request with 130,000 input items", async () => {
      const client = createClient(
        createJSONFetch({
          id: "resp-large-input",
          object: "response",
          status: "completed",
          model: "gpt-4.1",
          output: [],
        }),
      );
      const largeInput = Array.from({ length: 130_000 }, () => ({
        role: "user" as const,
        content: "x",
      }));

      const response = await client.responses.create({
        model: "gpt-4.1",
        input: largeInput,
      });

      expect(response.id).toBe("resp-large-input");
      const spans = memoryExporter.getFinishedSpans();
      expect(spans).toHaveLength(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
    });

    it("traces responses.stream() cleanly even when response.completed has a malformed reasoning item", async () => {
      const unhandledRejections: unknown[] = [];
      const onUnhandledRejection = (reason: unknown) => {
        unhandledRejections.push(reason);
      };
      process.on("unhandledRejection", onUnhandledRejection);

      try {
        const frames = [
          formatSSEFrame({
            event: "response.created",
            data: {
              type: "response.created",
              response: {
                id: "resp_stream_helper",
                object: "response",
                status: "in_progress",
                model: "o4-mini",
                output: [],
              },
            },
          }),
          formatSSEFrame({
            event: "response.completed",
            data: {
              type: "response.completed",
              response: {
                id: "resp_stream_helper",
                object: "response",
                status: "completed",
                model: "o4-mini",
                output: [{ id: "rs_1", type: "reasoning" }],
                usage: { input_tokens: 3, output_tokens: 1, total_tokens: 4 },
              },
            },
          }),
        ];
        const sse = createControllableSSEBody(frames);
        const client = createClient(
          async () =>
            new Response(sse.body, {
              status: 200,
              headers: { "content-type": "text/event-stream" },
            }),
        );

        const stream = client.responses.stream({
          model: "o4-mini",
          input: "Think",
        });
        const finalResponse = await stream.finalResponse();
        await new Promise((resolve) => setTimeout(resolve, 20));

        expect(finalResponse.id).toBe("resp_stream_helper");
        expect(unhandledRejections).toEqual([]);
        const spans = memoryExporter.getFinishedSpans();
        expect(spans).toHaveLength(1);
        expect(spans[0].status.code).toBe(SpanStatusCode.OK);
        expect(spans[0].attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("o4-mini");
      } finally {
        process.off("unhandledRejection", onUnhandledRejection);
      }
    });
  });
});
