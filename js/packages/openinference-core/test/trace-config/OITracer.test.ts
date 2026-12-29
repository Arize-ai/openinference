import type { ContextManager, Span, SpanOptions, Tracer } from "@opentelemetry/api";
import { context, createContextKey, SpanKind, trace } from "@opentelemetry/api";
import { AsyncHooksContextManager } from "@opentelemetry/context-async-hooks";
import { isTracingSuppressed, suppressTracing } from "@opentelemetry/core";
import {
  InMemorySpanExporter,
  NodeTracerProvider,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it, type Mocked, vi } from "vitest";

import {
  OpenInferenceSpanKind,
  SemanticConventions,
  SESSION_ID,
} from "@arizeai/openinference-semantic-conventions";

import { getLLMAttributes, OITracer, REDACTED_VALUE, setSession } from "../../src";
import { OISpan } from "../../src/trace/trace-config/OISpan";

const getMockMethod = <T, K extends keyof T>(mock: T, method: K) => mock[method];

describe("OITracer", () => {
  let mockTracer: Mocked<Tracer>;
  let mockSpan: Mocked<Span>;
  let contextManager: ContextManager;
  const memoryExporter = new InMemorySpanExporter();
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();

  beforeEach(() => {
    contextManager = new AsyncHooksContextManager().enable();
    context.setGlobalContextManager(contextManager);
    mockSpan = {
      setAttribute: vi.fn().mockReturnThis(),
      setAttributes: vi.fn().mockReturnThis(),
      spanContext: vi.fn(),
      addEvent: vi.fn().mockReturnThis(),
      addLink: vi.fn().mockReturnThis(),
      addLinks: vi.fn().mockReturnThis(),
      end: vi.fn().mockReturnThis(),
      isRecording: vi.fn().mockReturnThis(),
      recordException: vi.fn().mockReturnThis(),
      updateName: vi.fn().mockReturnThis(),
      setStatus: vi.fn().mockReturnThis(),
    };
    mockTracer = {
      startSpan: vi.fn().mockReturnValue(mockSpan),
      startActiveSpan: vi.fn().mockImplementation((name, options, context, fn) => {
        return fn(mockSpan);
      }),
    };
  });
  beforeEach(() => {
    memoryExporter.reset();
  });
  afterEach(() => {
    context.disable();
  });

  describe("startSpan", () => {
    it("should create an OISpan with start span and set attributes according to the trace config", () => {
      const oiTracer = new OITracer({
        tracer: mockTracer,
        traceConfig: {
          hideInputs: true,
        },
      });
      const name = "test-span";
      const options = {
        attributes: { key1: "value1", "input.value": "sensitiveValue" },
      };

      const span = oiTracer.startSpan(name, options);

      expect(getMockMethod(mockTracer, "startSpan")).toHaveBeenCalledWith(
        name,
        { attributes: undefined },
        context.active(),
      );
      expect(getMockMethod(mockSpan, "setAttributes")).toHaveBeenCalledWith({
        key1: "value1",
        "input.value": REDACTED_VALUE,
      });

      expect(span).toBeInstanceOf(OISpan);
    });

    it("should apply masking from environment variables when no trace config is passed", () => {
      process.env.OPENINFERENCE_HIDE_INPUTS = "true";
      try {
        const oiTracer = new OITracer({ tracer: mockTracer });
        oiTracer.startSpan("test-span", {
          attributes: { key1: "value1", "input.value": "sensitiveValue" },
        });
        expect(getMockMethod(mockSpan, "setAttributes")).toHaveBeenCalledWith({
          key1: "value1",
          "input.value": REDACTED_VALUE,
        });
      } finally {
        delete process.env.OPENINFERENCE_HIDE_INPUTS;
      }
    });

    it("should add OpenInference context attributes to spans", () => {
      const oiTracer = new OITracer({
        tracer: mockTracer,
        traceConfig: {
          hideInputs: true,
        },
      });
      const name = "test-span";
      const options = {
        attributes: { key1: "value1", "input.value": "sensitiveValue" },
      };
      context.with(setSession(context.active(), { sessionId: "my-session-id" }), () => {
        const span = oiTracer.startSpan(name, options, context.active());

        expect(getMockMethod(mockTracer, "startSpan")).toHaveBeenCalledWith(
          name,
          { attributes: undefined },
          context.active(),
        );
        expect(getMockMethod(mockSpan, "setAttributes")).toHaveBeenCalledWith({
          key1: "value1",
          [SESSION_ID]: "my-session-id",
          "input.value": REDACTED_VALUE,
        });

        expect(span).toBeInstanceOf(OISpan);
      });
    });
  });

  describe("startActiveSpan", () => {
    it("should create an OISpan with startActiveSpan and set attributes according to the trace config", () => {
      const oiTracer = new OITracer({
        tracer: mockTracer,
        traceConfig: {
          hideInputs: true,
        },
      });
      const name = "test-span";
      const options = {
        attributes: { key1: "value1", "input.value": "sensitiveValue" },
      };

      const span = oiTracer.startActiveSpan(name, options, (span) => {
        return span;
      });

      expect(getMockMethod(mockTracer, "startActiveSpan")).toHaveBeenCalledWith(
        name,
        {
          attributes: undefined,
        },
        expect.any(Object),
        expect.any(Function),
      );
      expect(getMockMethod(mockSpan, "setAttributes")).toHaveBeenCalledWith({
        key1: "value1",
        "input.value": REDACTED_VALUE,
      });

      expect(span).toBeInstanceOf(OISpan);
    });

    it("should handle overloads correctly", () => {
      const oiTracer = new OITracer({
        tracer: mockTracer,
        traceConfig: {
          hideInputs: true,
        },
      });
      const name = "test-span";
      const mockFn = vi.fn();

      oiTracer.startActiveSpan(name, mockFn);
      expect(getMockMethod(mockTracer, "startActiveSpan")).toHaveBeenCalledWith(
        name,
        { attributes: undefined },
        context.active(),
        expect.any(Function),
      );

      const options: SpanOptions = {
        kind: SpanKind.INTERNAL,
        attributes: { key: "value" },
      };
      oiTracer.startActiveSpan(name, options, mockFn);
      expect(getMockMethod(mockTracer, "startActiveSpan")).toHaveBeenCalledWith(
        name,
        { kind: SpanKind.INTERNAL, attributes: undefined },
        context.active(),
        expect.any(Function),
      );

      const newContext = context.active().setValue(Symbol("test"), "test");

      oiTracer.startActiveSpan(name, options, newContext, mockFn);
      expect(getMockMethod(mockTracer, "startActiveSpan")).toHaveBeenCalledWith(
        name,
        { kind: SpanKind.INTERNAL, attributes: undefined },
        newContext,
        expect.any(Function),
      );
    });

    it("should add OpenInference context attributes to spans", () => {
      const oiTracer = new OITracer({
        tracer: mockTracer,
        traceConfig: {
          hideInputs: true,
        },
      });
      const name = "test-span";
      const options = {
        attributes: { key1: "value1", "input.value": "sensitiveValue" },
      };
      context.with(setSession(context.active(), { sessionId: "my-session-id" }), () => {
        const span = oiTracer.startActiveSpan(name, options, (span) => span);

        expect(getMockMethod(mockTracer, "startActiveSpan")).toHaveBeenCalledWith(
          name,
          {
            attributes: undefined,
          },
          context.active(),
          expect.any(Function),
        );
        expect(getMockMethod(mockSpan, "setAttributes")).toHaveBeenCalledWith({
          key1: "value1",
          [SESSION_ID]: "my-session-id",
          "input.value": REDACTED_VALUE,
        });

        expect(span).toBeInstanceOf(OISpan);
      });
    });
    it("should properly nest spans", () => {
      const tracer = tracerProvider.getTracer("test");

      const oiTracer = new OITracer({
        tracer,
        traceConfig: {
          hideInputs: true,
        },
      });

      oiTracer.startActiveSpan("parent", (parentSpan) => {
        const childSpan = oiTracer.startSpan("child");
        childSpan.end();
        parentSpan.end();
      });

      oiTracer.startSpan("parent2").end();

      const spans = memoryExporter.getFinishedSpans();
      const parentSpan = spans.find((span) => span.name === "parent");
      const childSpan = spans.find((span) => span.name === "child");
      const parent2 = spans.find((span) => span.name === "parent2");

      expect(parentSpan).toBeDefined();
      expect(childSpan).toBeDefined();
      const parentSpanId = parentSpan?.spanContext().spanId;
      expect(parentSpanId).toBeDefined();
      const childSpanParentId = childSpan?.parentSpanContext?.spanId;
      expect(childSpanParentId).toBeDefined();
      expect(childSpanParentId).toBe(parentSpanId);
      expect(childSpan?.spanContext().traceId).toBe(parentSpan?.spanContext().traceId);
      expect(parent2?.spanContext().traceId).not.toBe(childSpan?.spanContext().traceId);
    });

    it("should activate the masking OISpan so trace.getActiveSpan() honors TraceConfig", () => {
      const tracer = tracerProvider.getTracer("test");
      const oiTracer = new OITracer({
        tracer,
        traceConfig: {
          hideInputs: true,
          hideOutputs: true,
        },
      });
      const secretPrompt = "secret prompt";
      const secretAnswer = "secret answer";
      const rawSecret = "raw secret";

      oiTracer.startActiveSpan("masked-active", (span) => {
        const activeSpan = trace.getActiveSpan();
        expect(activeSpan).toBe(span);
        expect(activeSpan).toBeInstanceOf(OISpan);
        activeSpan?.setAttributes(
          getLLMAttributes({
            provider: "openai",
            modelName: "gpt-4o",
            inputMessages: [{ role: "user", content: secretPrompt }],
            outputMessages: [{ role: "assistant", content: secretAnswer }],
          }),
        );
        activeSpan?.setAttribute(SemanticConventions.INPUT_VALUE, rawSecret);
        span.end();
      });

      expect(trace.getActiveSpan()).toBeUndefined();
      const [finishedSpan] = memoryExporter.getFinishedSpans();
      expect(finishedSpan).toBeDefined();
      expect(finishedSpan.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(finishedSpan.attributes[SemanticConventions.LLM_PROVIDER]).toBe("openai");
      expect(finishedSpan.attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("gpt-4o");
      const attributeKeys = Object.keys(finishedSpan.attributes);
      expect(
        attributeKeys.some((key) => key.startsWith(`${SemanticConventions.LLM_INPUT_MESSAGES}.`)),
      ).toBe(false);
      expect(
        attributeKeys.some((key) => key.startsWith(`${SemanticConventions.LLM_OUTPUT_MESSAGES}.`)),
      ).toBe(false);
      const serializedAttributes = JSON.stringify(finishedSpan.attributes);
      expect(serializedAttributes).not.toContain(secretPrompt);
      expect(serializedAttributes).not.toContain(secretAnswer);
      expect(serializedAttributes).not.toContain(rawSecret);
    });

    it("should preserve explicit context values and restore the active span on throw", () => {
      const tracer = tracerProvider.getTracer("test");
      const oiTracer = new OITracer({
        tracer,
        traceConfig: {
          hideInputs: true,
        },
      });
      const customKey = createContextKey("test-custom-key");
      const customContext = setSession(context.active(), { sessionId: "session-42" }).setValue(
        customKey,
        "preserved",
      );

      expect(() =>
        oiTracer.startActiveSpan("throwing-active", { attributes: {} }, customContext, (span) => {
          expect(trace.getActiveSpan()).toBe(span);
          expect(context.active().getValue(customKey)).toBe("preserved");
          trace.getActiveSpan()?.setAttribute(SemanticConventions.INPUT_VALUE, "hidden");
          span.end();
          throw new Error("boom");
        }),
      ).toThrow("boom");

      expect(trace.getActiveSpan()).toBeUndefined();
      const [finishedSpan] = memoryExporter.getFinishedSpans();
      expect(finishedSpan).toBeDefined();
      expect(finishedSpan.attributes[SESSION_ID]).toBe("session-42");
      expect(finishedSpan.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
    });

    it("should restore outer OISpan and link nested OITracer and raw OTel child spans", () => {
      const tracer = tracerProvider.getTracer("test");
      const oiTracer = new OITracer({
        tracer,
        traceConfig: {
          hideInputs: true,
        },
      });

      oiTracer.startActiveSpan("outer", (outerSpan) => {
        expect(trace.getActiveSpan()).toBe(outerSpan);
        oiTracer.startActiveSpan("inner-oi", (innerSpan) => {
          expect(trace.getActiveSpan()).toBe(innerSpan);
          innerSpan.end();
        });
        expect(trace.getActiveSpan()).toBe(outerSpan);
        const rawChildSpan = tracer.startSpan("inner-raw");
        rawChildSpan.end();
        outerSpan.end();
      });

      const finishedSpans = memoryExporter.getFinishedSpans();
      const outerSpan = finishedSpans.find((span) => span.name === "outer");
      const innerOiSpan = finishedSpans.find((span) => span.name === "inner-oi");
      const innerRawSpan = finishedSpans.find((span) => span.name === "inner-raw");

      expect(outerSpan).toBeDefined();
      expect(innerOiSpan).toBeDefined();
      expect(innerRawSpan).toBeDefined();
      expect(innerOiSpan?.parentSpanContext?.spanId).toBe(outerSpan?.spanContext().spanId);
      expect(innerOiSpan?.spanContext().traceId).toBe(outerSpan?.spanContext().traceId);
      expect(innerRawSpan?.parentSpanContext?.spanId).toBe(outerSpan?.spanContext().spanId);
      expect(innerRawSpan?.spanContext().traceId).toBe(outerSpan?.spanContext().traceId);
    });

    it("should preserve tracing suppression while activating the non-recording OISpan", () => {
      const tracer = tracerProvider.getTracer("test");
      const oiTracer = new OITracer({
        tracer,
        traceConfig: {
          hideInputs: true,
        },
      });

      context.with(suppressTracing(context.active()), () => {
        oiTracer.startActiveSpan("suppressed", (span) => {
          expect(isTracingSuppressed(context.active())).toBe(true);
          expect(trace.getActiveSpan()).toBe(span);
          expect(trace.getActiveSpan()?.isRecording()).toBe(false);
          const childSpan = oiTracer.startSpan("suppressed-child");
          childSpan.end();
          span.end();
        });
      });

      expect(memoryExporter.getFinishedSpans()).toHaveLength(0);
    });

    it("should derive masked gen_ai attributes from attributes set via trace.getActiveSpan()", () => {
      const tracer = tracerProvider.getTracer("test");
      const oiTracer = new OITracer({
        tracer,
        traceConfig: {
          enableGenAISemconv: true,
          hideInputText: true,
        },
      });
      const secretQuestion = "secret question";

      oiTracer.startActiveSpan(
        "genai-active",
        {
          attributes: {
            [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
          },
        },
        (span) => {
          trace.getActiveSpan()?.setAttributes(
            getLLMAttributes({
              provider: "openai",
              modelName: "gpt-4o",
              inputMessages: [{ role: "user", content: secretQuestion }],
            }),
          );
          span.end();
        },
      );

      const [finishedSpan] = memoryExporter.getFinishedSpans();
      expect(finishedSpan).toBeDefined();
      expect(finishedSpan.attributes).toMatchObject({
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "gpt-4o",
        "gen_ai.input.messages": JSON.stringify([
          { role: "user", parts: [{ type: "text", content: REDACTED_VALUE }] },
        ]),
      });
      expect(JSON.stringify(finishedSpan.attributes)).not.toContain(secretQuestion);
    });
  });
});
