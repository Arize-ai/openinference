import { SpanKind, trace } from "@opentelemetry/api";
import { resourceFromAttributes } from "@opentelemetry/resources";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import {
  defaultProcessInput,
  defaultProcessOutput,
  getLLMAttributes,
  traceAgent,
  traceChain,
  traceDecision,
  traceEmbedding,
  traceEvaluator,
  traceGuardrail,
  traceLLM,
  tracePrompt,
  traceReranker,
  traceRetriever,
  traceTool,
  withSpan,
} from "../../src/helpers";
import {
  OITracer,
  OPENINFERENCE_HIDE_INPUTS,
  OPENINFERENCE_HIDE_OUTPUTS,
  REDACTED_VALUE,
} from "../../src/trace";

let spanExporter: InMemorySpanExporter;
let tracerProvider: NodeTracerProvider;

describe("withSpan", () => {
  beforeEach(() => {
    // Set up in-memory span exporter and tracer provider
    spanExporter = new InMemorySpanExporter();
    tracerProvider = new NodeTracerProvider({
      resource: resourceFromAttributes({
        "service.name": "test-service",
      }),
      spanProcessors: [new SimpleSpanProcessor(spanExporter)],
    });

    tracerProvider.register();
  });

  afterEach(async () => {
    // Clean up after each test
    spanExporter.reset();
    await tracerProvider.shutdown();
    trace.disable();
  });

  it("should wrap synchronous functions and create spans", () => {
    const testFn = (...args: unknown[]) => (args[0] as number) + (args[1] as number);

    // Use the tracer from our test provider
    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(testFn, {
      name: "add-numbers",
      tracer,
    });

    const result = wrappedFn(2, 3);

    expect(result).toBe(5);

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("add-numbers");
    expect(span.kind).toBe(SpanKind.INTERNAL);
    expect(span.attributes["openinference.span.kind"]).toBe(OpenInferenceSpanKind.CHAIN);
    expect(span.status.code).toBe(1); // OK
  });

  it("should handle async functions and promises", async () => {
    const asyncFn = async (...args: unknown[]) => {
      await new Promise((resolve) => setTimeout(resolve, 10));
      return `processed: ${args[0] as string}`;
    };

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(asyncFn, {
      name: "async-process",
      tracer,
    });
    const result = await wrappedFn("test");

    expect(result).toBe("processed: test");

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("async-process");
    expect(span.status.code).toBe(1); // OK
    expect(span.attributes["output.value"]).toBe("processed: test");
  });

  it("should resolve the default tracer when invoked", async () => {
    const wrappedFn = withSpan(() => "dynamic tracer", {
      name: "dynamic-tracer",
    });
    const updatedSpanExporter = new InMemorySpanExporter();
    const updatedTracerProvider = new NodeTracerProvider({
      resource: resourceFromAttributes({
        "service.name": "updated-test-service",
      }),
      spanProcessors: [new SimpleSpanProcessor(updatedSpanExporter)],
    });

    trace.disable();
    updatedTracerProvider.register();

    expect(wrappedFn()).toBe("dynamic tracer");

    expect(spanExporter.getFinishedSpans()).toHaveLength(0);
    const spans = updatedSpanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    expect(spans[0].name).toBe("dynamic-tracer");

    updatedSpanExporter.reset();
    await updatedTracerProvider.shutdown();
  });

  it("should continue using an explicit tracer after the global provider changes", async () => {
    const wrappedFn = withSpan(() => "explicit tracer", {
      name: "explicit-tracer",
      tracer: tracerProvider.getTracer("test"),
    });
    const updatedSpanExporter = new InMemorySpanExporter();
    const updatedTracerProvider = new NodeTracerProvider({
      resource: resourceFromAttributes({
        "service.name": "updated-test-service",
      }),
      spanProcessors: [new SimpleSpanProcessor(updatedSpanExporter)],
    });

    trace.disable();
    updatedTracerProvider.register();

    expect(wrappedFn()).toBe("explicit tracer");

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    expect(spans[0].name).toBe("explicit-tracer");
    expect(updatedSpanExporter.getFinishedSpans()).toHaveLength(0);

    updatedSpanExporter.reset();
    await updatedTracerProvider.shutdown();
  });

  it("should handle promise rejections and record exceptions", async () => {
    const errorFn = async () => {
      throw new Error("Test error");
    };

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(errorFn, {
      name: "error-function",
      tracer,
    });

    await expect(wrappedFn()).rejects.toThrow("Test error");

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("error-function");
    expect(span.status.code).toBe(2); // ERROR
    expect(span.status.message).toBe("Test error");
    expect(span.events).toHaveLength(1);
    expect(span.events[0].name).toBe("exception");
  });

  it("should handle synchronous throws and record exceptions", () => {
    const errorFn = () => {
      throw new Error("Synchronous test error");
    };

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(errorFn, {
      name: "sync-error-function",
      tracer,
    });

    expect(() => wrappedFn()).toThrow("Synchronous test error");

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("sync-error-function");
    expect(span.status.code).toBe(2); // ERROR
    expect(span.status.message).toBe("Synchronous test error");
    expect(span.events).toHaveLength(1);
    expect(span.events[0].name).toBe("exception");
  });

  it("should use base attributes when provided", () => {
    const testFn = () => "result";
    const baseAttributes = {
      "service.name": "test-service",
      "service.version": "1.0.0",
    };

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(testFn, {
      name: "test-function",
      attributes: baseAttributes,
      tracer,
    });

    wrappedFn();

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("test-function");
    expect(span.attributes["service.name"]).toBe("test-service");
    expect(span.attributes["service.version"]).toBe("1.0.0");
  });

  it("should support model name attributes composed via getLLMAttributes", async () => {
    const asyncFn = async (prompt: string) => `response to ${prompt}`;

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(asyncFn, {
      name: "llm-call",
      kind: "LLM",
      processInput: (prompt) => ({
        ...defaultProcessInput(prompt),
        ...getLLMAttributes({ requestModelName: "gpt-4" }),
      }),
      processOutput: (result) => ({
        ...defaultProcessOutput(result),
        ...getLLMAttributes({ responseModelName: "gpt-4-0613" }),
      }),
      tracer,
    });

    await wrappedFn("hello");

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.attributes[SemanticConventions.LLM_REQUEST_MODEL_NAME]).toBe("gpt-4");
    expect(span.attributes[SemanticConventions.LLM_RESPONSE_MODEL_NAME]).toBe("gpt-4-0613");
    // The response model overrides the request-derived llm.model_name
    expect(span.attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("gpt-4-0613");
    // Spreading defaultProcessInput keeps the default input capture
    expect(span.attributes[SemanticConventions.INPUT_VALUE]).toBe("hello");
    // Spreading defaultProcessOutput keeps the default output capture
    expect(span.attributes[SemanticConventions.OUTPUT_VALUE]).toBe("response to hello");
  });

  it("should not apply processOutput attributes when the wrapped function throws", async () => {
    const errorFn = async () => {
      throw new Error("Test error");
    };

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(errorFn, {
      name: "failing-llm-call",
      processOutput: () => getLLMAttributes({ responseModelName: "gpt-4-0613" }),
      tracer,
    });

    await expect(wrappedFn()).rejects.toThrow("Test error");

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    expect(spans[0].attributes[SemanticConventions.LLM_RESPONSE_MODEL_NAME]).toBeUndefined();
  });

  it("should use custom input and output processors", () => {
    const testFn = (query: string) => {
      return query.length;
    };

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(testFn, {
      processInput: () => ({ "custom.input": "processed" }),
      processOutput: () => ({ "custom.output": "processed" }),
      tracer,
    });

    const result = wrappedFn("12345");

    expect(result).toEqual(5);

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.attributes["custom.input"]).toBe("processed");
    expect(span.attributes["custom.output"]).toBe("processed");
  });

  it("should use function name as span name when no name provided", () => {
    function namedFunction() {
      return "test";
    }

    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(namedFunction, { tracer });
    wrappedFn();

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("namedFunction");
  });

  it("should provide a meaningful function name for arrow functions", () => {
    const arrowFunc = () => "hello";
    const wrappedFn = withSpan(arrowFunc, {
      tracer: tracerProvider.getTracer("test"),
    });
    wrappedFn();
  });
  it("should set the span as active so as to allow for adding attributes to the span", () => {
    const testFn = () => {
      const span = trace.getActiveSpan();
      if (span) {
        span.setAttribute("test-attribute", "test-value");
      }
      return "result";
    };
    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = withSpan(testFn, { tracer });

    wrappedFn();

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.attributes["test-attribute"]).toBe("test-value");
  });

  it("should mask attributes set via trace.getActiveSpan() after await when hide env vars are set", async () => {
    const secretPrompt = "secret prompt";
    const secretAnswer = "secret answer";
    process.env[OPENINFERENCE_HIDE_INPUTS] = "true";
    process.env[OPENINFERENCE_HIDE_OUTPUTS] = "true";

    try {
      const chat = withSpan(
        async (prompt: string) => {
          await new Promise((resolve) => setTimeout(resolve, 10));
          trace.getActiveSpan()?.setAttributes(
            getLLMAttributes({
              provider: "openai",
              modelName: "gpt-4o",
              inputMessages: [{ role: "user", content: prompt }],
              outputMessages: [{ role: "assistant", content: secretAnswer }],
            }),
          );
          return secretAnswer;
        },
        { name: "chat", kind: "LLM" },
      );

      await chat(secretPrompt);

      const [finishedSpan] = spanExporter.getFinishedSpans();
      expect(finishedSpan).toBeDefined();
      expect(finishedSpan.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(finishedSpan.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(finishedSpan.attributes[SemanticConventions.LLM_PROVIDER]).toBe("openai");
      expect(finishedSpan.attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("gpt-4o");
      const serializedAttributes = JSON.stringify(finishedSpan.attributes);
      expect(serializedAttributes).not.toContain(secretPrompt);
      expect(serializedAttributes).not.toContain(secretAnswer);
      const attributeKeys = Object.keys(finishedSpan.attributes);
      expect(
        attributeKeys.some((key) => key.startsWith(`${SemanticConventions.LLM_INPUT_MESSAGES}.`)),
      ).toBe(false);
      expect(
        attributeKeys.some((key) => key.startsWith(`${SemanticConventions.LLM_OUTPUT_MESSAGES}.`)),
      ).toBe(false);
    } finally {
      delete process.env[OPENINFERENCE_HIDE_INPUTS];
      delete process.env[OPENINFERENCE_HIDE_OUTPUTS];
    }
  });

  it("should redact message text set via trace.getActiveSpan() with an explicit OITracer", () => {
    const oiTracer = new OITracer({
      tracer: tracerProvider.getTracer("test"),
      traceConfig: {
        hideInputText: true,
        hideOutputText: true,
      },
    });
    const secretPrompt = "secret user message";
    const secretAnswer = "secret assistant message";

    const wrappedFn = withSpan(
      (prompt: string) => {
        trace.getActiveSpan()?.setAttributes(
          getLLMAttributes({
            provider: "openai",
            modelName: "gpt-4o",
            inputMessages: [{ role: "user", content: prompt }],
            outputMessages: [{ role: "assistant", content: secretAnswer }],
          }),
        );
        return secretAnswer;
      },
      { name: "redact-text", kind: "LLM", tracer: oiTracer },
    );

    wrappedFn(secretPrompt);

    const [finishedSpan] = spanExporter.getFinishedSpans();
    expect(finishedSpan).toBeDefined();
    expect(
      finishedSpan.attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`
      ],
    ).toBe("user");
    expect(
      finishedSpan.attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`
      ],
    ).toBe(REDACTED_VALUE);
    expect(
      finishedSpan.attributes[
        `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`
      ],
    ).toBe("assistant");
    expect(
      finishedSpan.attributes[
        `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`
      ],
    ).toBe(REDACTED_VALUE);
  });

  it("should preserve this when the traced wrapper is invoked as a method", () => {
    class Service {
      prefix = "svc";

      run() {
        return `${this.prefix}:done`;
      }
    }

    const service = new Service();
    const tracer = tracerProvider.getTracer("test");
    // oxlint-disable-next-line typescript/unbound-method -- this behavior is under test.
    service.run = withSpan(service.run, {
      name: "service-run",
      tracer,
    });

    expect(service.run()).toBe("svc:done");

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    expect(spans[0].name).toBe("service-run");
    expect(spans[0].status.code).toBe(1); // OK
    expect(spans[0].attributes["output.value"]).toBe("svc:done");
  });
  it.skip("should handle generator functions", async () => {
    // TODO(mikeldking): it might be the case that generators are common in genAI applications
    function* generatorFunction() {
      yield "result";
    }
    const wrappedFn = withSpan(generatorFunction);
    const result = wrappedFn();
    const value = result.next().value;
    expect(value).toBe("result");
    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("generatorFunction");
    expect(span.attributes["output.value"]).toBe("result");
  });
});

describe("traceChain", () => {
  beforeEach(() => {
    spanExporter = new InMemorySpanExporter();
    tracerProvider = new NodeTracerProvider({
      resource: resourceFromAttributes({ "service.name": "test-service" }),
      spanProcessors: [new SimpleSpanProcessor(spanExporter)],
    });
    tracerProvider.register();
  });

  afterEach(async () => {
    spanExporter.reset();
    await tracerProvider.shutdown();
    trace.disable();
  });

  it("should create spans with CHAIN kind", () => {
    const testFn = () => "chain result";
    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = traceChain(testFn, {
      name: "chain-operation",
      tracer,
    });

    wrappedFn();

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("chain-operation");
    expect(span.attributes["openinference.span.kind"]).toBe(OpenInferenceSpanKind.CHAIN);
  });
});

describe("withAgentSpan", () => {
  beforeEach(() => {
    spanExporter = new InMemorySpanExporter();
    tracerProvider = new NodeTracerProvider({
      resource: resourceFromAttributes({ "service.name": "test-service" }),
      spanProcessors: [new SimpleSpanProcessor(spanExporter)],
    });
    tracerProvider.register();
  });

  afterEach(async () => {
    spanExporter.reset();
    await tracerProvider.shutdown();
    trace.disable();
  });

  it("should create spans with AGENT kind", () => {
    const testFn = () => "agent result";
    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = traceAgent(testFn, {
      name: "agent-operation",
      tracer,
    });

    wrappedFn();

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("agent-operation");
    expect(span.attributes["openinference.span.kind"]).toBe(OpenInferenceSpanKind.AGENT);
  });
});

describe("traceTool", () => {
  beforeEach(() => {
    spanExporter = new InMemorySpanExporter();
    tracerProvider = new NodeTracerProvider({
      resource: resourceFromAttributes({ "service.name": "test-service" }),
      spanProcessors: [new SimpleSpanProcessor(spanExporter)],
    });
    tracerProvider.register();
  });

  afterEach(async () => {
    spanExporter.reset();
    await tracerProvider.shutdown();
    trace.disable();
  });

  it("should create spans with TOOL kind", () => {
    const testFn = () => "tool result";
    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = traceTool(testFn, {
      name: "tool-operation",
      tracer,
    });

    wrappedFn();

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe("tool-operation");
    expect(span.attributes["openinference.span.kind"]).toBe(OpenInferenceSpanKind.TOOL);
  });
});

describe.each([
  { name: "traceLLM", wrapper: traceLLM, kind: OpenInferenceSpanKind.LLM },
  {
    name: "traceRetriever",
    wrapper: traceRetriever,
    kind: OpenInferenceSpanKind.RETRIEVER,
  },
  {
    name: "traceReranker",
    wrapper: traceReranker,
    kind: OpenInferenceSpanKind.RERANKER,
  },
  {
    name: "traceEmbedding",
    wrapper: traceEmbedding,
    kind: OpenInferenceSpanKind.EMBEDDING,
  },
  {
    name: "traceGuardrail",
    wrapper: traceGuardrail,
    kind: OpenInferenceSpanKind.GUARDRAIL,
  },
  {
    name: "traceEvaluator",
    wrapper: traceEvaluator,
    kind: OpenInferenceSpanKind.EVALUATOR,
  },
  {
    name: "tracePrompt",
    wrapper: tracePrompt,
    kind: OpenInferenceSpanKind.PROMPT,
  },
  {
    name: "traceDecision",
    wrapper: traceDecision,
    kind: OpenInferenceSpanKind.DECISION,
  },
])("$name", ({ name, wrapper, kind }) => {
  beforeEach(() => {
    spanExporter = new InMemorySpanExporter();
    tracerProvider = new NodeTracerProvider({
      resource: resourceFromAttributes({ "service.name": "test-service" }),
      spanProcessors: [new SimpleSpanProcessor(spanExporter)],
    });
    tracerProvider.register();
  });

  afterEach(async () => {
    spanExporter.reset();
    await tracerProvider.shutdown();
    trace.disable();
  });

  it(`should create spans with ${kind} kind`, () => {
    const testFn = () => `${name} result`;
    const tracer = tracerProvider.getTracer("test");
    const wrappedFn = wrapper(testFn, {
      name: `${name}-operation`,
      tracer,
    });

    const result = wrappedFn();

    expect(result).toBe(`${name} result`);

    const spans = spanExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);

    const span = spans[0];
    expect(span.name).toBe(`${name}-operation`);
    expect(span.attributes["openinference.span.kind"]).toBe(kind);
  });
});
