import type { RetrieveAndGenerateStreamResponseOutput } from "@aws-sdk/client-bedrock-agent-runtime";
import { SpanStatusCode } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

import { OITracer } from "@arizeai/openinference-core";
import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import { CallbackHandler, RagCallbackHandler } from "../src/callbackHandler";
import { interceptAgentResponse, interceptRagResponse } from "../src/streamUtils";

/** An event of the InvokeAgent response stream: an output chunk or a trace event. */
type AgentEvent = { chunk?: { bytes?: Uint8Array }; trace?: object };

/** The error the fake streams throw to simulate a failure mid-stream. */
const STREAM_ERROR = new Error("stream failed");

/**
 * Builds an output chunk event, encoded the way the agent response stream carries it.
 * @param text - The output text of the chunk
 */
function getChunkEvent(text: string): AgentEvent {
  return { chunk: { bytes: new TextEncoder().encode(text) } };
}

/**
 * Yields the given events, then throws STREAM_ERROR if asked to.
 * @param params.events - The events to yield
 * @param params.shouldFail - Whether to throw after the last event
 */
async function* getEventStream<T>({
  events,
  shouldFail = false,
}: {
  events: T[];
  shouldFail?: boolean;
}): AsyncGenerator<T> {
  for (const event of events) {
    yield event;
  }
  if (shouldFail) {
    throw STREAM_ERROR;
  }
}

describe("stream interceptors end the span on every exit path", () => {
  const memoryExporter = new InMemorySpanExporter();
  const provider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  const oiTracer = new OITracer({ tracer: provider.getTracer("test") });

  beforeEach(() => {
    memoryExporter.reset();
  });

  afterAll(async () => {
    await provider.shutdown();
  });

  describe("interceptAgentResponse", () => {
    /**
     * Wraps the given agent events the way the instrumentation wraps `response.completion`.
     * @param params.events - The events of the fake response stream
     * @param params.shouldFail - Whether the fake stream throws after its last event
     */
    function getInterceptedAgentStream({
      events,
      shouldFail = false,
    }: {
      events: AgentEvent[];
      shouldFail?: boolean;
    }): AsyncIterable<AgentEvent> {
      const span = oiTracer.startSpan("bedrock.invoke_agent");
      return interceptAgentResponse(
        getEventStream({ events, shouldFail }),
        new CallbackHandler(oiTracer, span),
      );
    }

    it("ends the span with the output read so far when the caller breaks early", async () => {
      const stream = getInterceptedAgentStream({
        events: [getChunkEvent("Hello"), getChunkEvent(", world")],
      });
      for await (const event of stream) {
        expect(event.chunk).toBeDefined();
        break;
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      const [span] = spans;
      expect(span.name).toBe("bedrock.invoke_agent");
      // The output may be incomplete, so the span is neither OK nor ERROR
      expect(span.status.code).toBe(SpanStatusCode.UNSET);
      expect(span.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello");
      expect(
        span.attributes[
          `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`
        ],
      ).toBe("Hello");
    });

    it("ends the span when the caller returns from inside the loop", async () => {
      /**
       * Returns the first output chunk of the stream, leaving the loop with `return`.
       * @param stream - The stream to read
       */
      async function getFirstChunkText(stream: AsyncIterable<AgentEvent>): Promise<string> {
        for await (const event of stream) {
          return new TextDecoder().decode(event.chunk?.bytes);
        }
        return "";
      }

      const text = await getFirstChunkText(
        getInterceptedAgentStream({ events: [getChunkEvent("Hello"), getChunkEvent(", world")] }),
      );

      expect(text).toBe("Hello");
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.UNSET);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello");
    });

    it("exports the agent trace spans collected before an early exit", async () => {
      const traceEvent: AgentEvent = {
        trace: {
          trace: {
            orchestrationTrace: {
              modelInvocationInput: {
                traceId: "trace-1",
                text: '{"system":"You are an agent","messages":[{"role":"user","content":"Hi"}]}',
                type: "ORCHESTRATION",
              },
            },
          },
        },
      };
      const stream = getInterceptedAgentStream({
        events: [traceEvent, getChunkEvent("Hello"), getChunkEvent(", world")],
      });
      for await (const event of stream) {
        if (event.chunk) {
          break;
        }
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.map((span) => span.name).sort()).toEqual([
        "LLM",
        "bedrock.invoke_agent",
        "orchestrationTrace",
      ]);
      const agentSpan = spans.find((span) => span.name === "bedrock.invoke_agent");
      const orchestrationSpan = spans.find((span) => span.name === "orchestrationTrace");
      const llmSpan = spans.find((span) => span.name === "LLM");
      expect(agentSpan?.status.code).toBe(SpanStatusCode.UNSET);
      expect(agentSpan?.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello");
      expect(orchestrationSpan?.parentSpanId).toBe(agentSpan?.spanContext().spanId);
      expect(llmSpan?.parentSpanId).toBe(orchestrationSpan?.spanContext().spanId);
    });

    it("ends the span with status OK when the stream is read to its end", async () => {
      const chunks: string[] = [];
      for await (const event of getInterceptedAgentStream({
        events: [getChunkEvent("Hello"), getChunkEvent(", world")],
      })) {
        chunks.push(new TextDecoder().decode(event.chunk?.bytes));
      }

      expect(chunks).toEqual(["Hello", ", world"]);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Hello, world");
    });

    it("ends the span with status ERROR when the stream fails", async () => {
      const stream = getInterceptedAgentStream({
        events: [getChunkEvent("Hello")],
        shouldFail: true,
      });
      await expect(async () => {
        for await (const event of stream) {
          expect(event.chunk).toBeDefined();
        }
      }).rejects.toThrow(STREAM_ERROR);

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.ERROR);
      expect(spans[0].status.message).toBe("stream failed");
    });
  });

  describe("interceptRagResponse", () => {
    /**
     * Wraps the given RAG events the way the instrumentation wraps `response.stream`.
     * @param params.events - The events of the fake response stream
     * @param params.shouldFail - Whether the fake stream throws after its last event
     */
    function getInterceptedRagStream({
      events,
      shouldFail = false,
    }: {
      events: RetrieveAndGenerateStreamResponseOutput[];
      shouldFail?: boolean;
    }): AsyncIterable<RetrieveAndGenerateStreamResponseOutput> {
      const span = oiTracer.startSpan("bedrock.retrieve_and_generate_stream");
      return interceptRagResponse(
        getEventStream({ events, shouldFail }),
        new RagCallbackHandler(span),
      );
    }

    /** Two output events of a RAG response stream. */
    const ragEvents: RetrieveAndGenerateStreamResponseOutput[] = [
      { output: { text: "Task decomposition" } },
      { output: { text: " splits a task into steps." } },
    ];

    it("ends the span with the output read so far when the caller breaks early", async () => {
      for await (const event of getInterceptedRagStream({ events: ragEvents })) {
        expect(event.output).toBeDefined();
        break;
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      const [span] = spans;
      expect(span.name).toBe("bedrock.retrieve_and_generate_stream");
      expect(span.status.code).toBe(SpanStatusCode.UNSET);
      expect(span.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("Task decomposition");
    });

    it("ends the span with status OK when the stream is read to its end", async () => {
      for await (const event of getInterceptedRagStream({ events: ragEvents })) {
        expect(event.output).toBeDefined();
      }

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.OK);
      expect(spans[0].attributes[SemanticConventions.OUTPUT_VALUE]).toBe(
        "Task decomposition splits a task into steps.",
      );
    });

    it("ends the span with status ERROR when the stream fails", async () => {
      const stream = getInterceptedRagStream({ events: ragEvents, shouldFail: true });
      await expect(async () => {
        for await (const event of stream) {
          expect(event.output).toBeDefined();
        }
      }).rejects.toThrow(STREAM_ERROR);

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].status.code).toBe(SpanStatusCode.ERROR);
    });
  });
});
