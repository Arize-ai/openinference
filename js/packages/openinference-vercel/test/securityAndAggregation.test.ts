import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { context, SpanStatusCode, trace } from "@opentelemetry/api";
import { BasicTracerProvider, InMemorySpanExporter } from "@opentelemetry/sdk-trace-base";
import { afterEach, describe, expect, it } from "vitest";

import {
  OITracer,
  REDACTED_VALUE,
  setAttributes,
  setSession,
  setUser,
  type TraceConfigOptions,
} from "@arizeai/openinference-core";
import {
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import {
  isOpenInferenceSpan,
  OpenInferenceBatchSpanProcessor,
  OpenInferenceSimpleSpanProcessor,
  type SpanFilter,
} from "../src/index.js";
import { TraceAggregateManager } from "../src/TraceAggregateManager.js";

const PROCESSORS = [
  ["OpenInferenceSimpleSpanProcessor", OpenInferenceSimpleSpanProcessor],
  ["OpenInferenceBatchSpanProcessor", OpenInferenceBatchSpanProcessor],
] as const;

const createSetup = (
  Processor: typeof OpenInferenceSimpleSpanProcessor | typeof OpenInferenceBatchSpanProcessor,
  options?: {
    spanFilter?: SpanFilter;
    reparentOrphanedSpans?: boolean;
    propagateContextAttributes?: boolean;
    traceConfig?: TraceConfigOptions;
  },
) => {
  const exporter = new InMemorySpanExporter();
  const processor = new Processor({ exporter, ...options });
  const provider = new BasicTracerProvider({ spanProcessors: [processor] });
  const tracer = provider.getTracer("test-tracer");
  return { exporter, processor, provider, tracer };
};

const HIDE_ENV_KEYS = [
  "OPENINFERENCE_HIDE_INPUTS",
  "OPENINFERENCE_HIDE_OUTPUTS",
  "OPENINFERENCE_HIDE_INPUT_MESSAGES",
  "OPENINFERENCE_HIDE_OUTPUT_MESSAGES",
  "OPENINFERENCE_HIDE_INPUT_TEXT",
  "OPENINFERENCE_HIDE_OUTPUT_TEXT",
  "OPENINFERENCE_HIDE_INPUT_IMAGES",
  "OPENINFERENCE_HIDE_EMBEDDING_VECTORS",
  "OPENINFERENCE_HIDE_LLM_TOOLS",
  "OPENINFERENCE_HIDE_PROMPTS",
  "OPENINFERENCE_BASE64_IMAGE_MAX_LENGTH",
] as const;

describe("openinference-vercel security and aggregate fixes (#4739)", () => {
  afterEach(() => {
    for (const key of HIDE_ENV_KEYS) {
      delete process.env[key];
    }
    trace.disable();
  });

  describe("ANT-2026-M7UJUFYC: TraceAggregateManager releases abandoned retry state and caps roots", () => {
    it("releases root state and error messages immediately when root ends despite unended retry children", () => {
      const provider = new BasicTracerProvider();
      const tracer = provider.getTracer("retry-test");
      const manager = new TraceAggregateManager();

      for (let i = 0; i < 50; i += 1) {
        const root = tracer.startSpan("ai.streamText", {
          attributes: { "operation.name": "ai.streamText" },
        });
        const rootCtx = trace.setSpan(context.active(), root);
        // Simulate abandoned child retry spans that never call onEnd.
        const abandoned1 = tracer.startSpan(
          "chat",
          { attributes: { "gen_ai.operation.name": "chat" } },
          rootCtx,
        );
        const abandoned2 = tracer.startSpan(
          "chat",
          { attributes: { "gen_ai.operation.name": "chat" } },
          rootCtx,
        );
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        manager.onStart(root as any);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        manager.onStart(abandoned1 as any);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        manager.onStart(abandoned2 as any);

        const failedAttempt = tracer.startSpan(
          "chat",
          { attributes: { "gen_ai.operation.name": "chat" } },
          rootCtx,
        );
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        manager.onStart(failedAttempt as any);
        failedAttempt.setStatus({ code: SpanStatusCode.ERROR, message: "x".repeat(1024) });
        failedAttempt.end();
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        manager.onEnd(failedAttempt as any);

        root.end();
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        manager.onEnd(root as any);
      }

      expect(manager.size).toBe(0);
      expect(manager.trackedSpanCount).toBe(0);
    });

    it("caps tracked local roots at maxTrackedRoots", () => {
      const provider = new BasicTracerProvider();
      const tracer = provider.getTracer("cap-test");
      const manager = new TraceAggregateManager({ maxTrackedRoots: 5 });

      for (let i = 0; i < 12; i += 1) {
        const root = tracer.startSpan("ai.generateText", {
          attributes: { "operation.name": "ai.generateText" },
        });
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        manager.onStart(root as any);
      }

      expect(manager.size).toBe(5);
      expect(manager.trackedSpanCount).toBe(5);
      manager.clear();
      expect(manager.size).toBe(0);
    });
  });

  describe.each(PROCESSORS)("%s", (_name, Processor) => {
    it("ANT-2026-W56TDZ85: honors OPENINFERENCE_HIDE_INPUTS/OUTPUTS and strips raw source attributes", async () => {
      process.env["OPENINFERENCE_HIDE_INPUTS"] = "true";
      process.env["OPENINFERENCE_HIDE_OUTPUTS"] = "true";

      const { exporter, provider, tracer } = createSetup(Processor);
      const span = tracer.startSpan(
        "chat gpt-4o-mini",
        {
          attributes: {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "gpt-4o-mini",
            "gen_ai.usage.input_tokens": 12,
            "gen_ai.usage.output_tokens": 8,
            "gen_ai.system_instructions": JSON.stringify([{ type: "text", content: "SECRET_SYS" }]),
            "gen_ai.input.messages": JSON.stringify([
              { role: "user", parts: [{ type: "text", content: "IBAN DE89370400440532013000" }] },
            ]),
            "gen_ai.output.messages": JSON.stringify([
              { role: "assistant", parts: [{ type: "text", content: "PRIVATE_REPLY" }] },
            ]),
            "gen_ai.tool.definitions": JSON.stringify([
              { name: "lookup", inputSchema: { type: "object" } },
            ]),
            "ai.prompt": JSON.stringify({ prompt: "IBAN DE89370400440532013000" }),
            "ai.prompt.messages": JSON.stringify([{ role: "user", content: "IBAN" }]),
            "ai.prompt.tools": "[]",
            "ai.response.text": "PRIVATE_REPLY",
            "ai.response.toolCalls": "[]",
          },
        },
        setSession(context.active(), { sessionId: "sess-1" }),
      );
      span.end();

      await provider.forceFlush();
      const [exported] = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(exported.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(exported.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(exported.attributes[SemanticConventions.LLM_MODEL_NAME]).toBe("gpt-4o-mini");
      expect(exported.attributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT]).toBe(12);
      expect(exported.attributes[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]).toBe(8);
      expect(exported.attributes[SemanticConventions.SESSION_ID]).toBe("sess-1");

      // Converted hidden fields and raw source fields must be gone
      expect(exported.attributes["llm.input_messages.0.message.role"]).toBeUndefined();
      expect(exported.attributes["llm.output_messages.0.message.role"]).toBeUndefined();
      expect(exported.attributes["llm.tools.0.tool.json_schema"]).toBeUndefined();
      expect(exported.attributes["metadata.gen_ai.system_instructions"]).toBeUndefined();
      expect(exported.attributes["gen_ai.input.messages"]).toBeUndefined();
      expect(exported.attributes["gen_ai.output.messages"]).toBeUndefined();
      expect(exported.attributes["gen_ai.system_instructions"]).toBeUndefined();
      expect(exported.attributes["gen_ai.tool.definitions"]).toBeUndefined();
      expect(exported.attributes["ai.prompt"]).toBeUndefined();
      expect(exported.attributes["ai.prompt.messages"]).toBeUndefined();
      expect(exported.attributes["ai.prompt.tools"]).toBeUndefined();
      expect(exported.attributes["ai.response.text"]).toBeUndefined();
      expect(exported.attributes["ai.response.toolCalls"]).toBeUndefined();
    });

    it("ANT-2026-W56TDZ85: honors programmatic traceConfig for tools, vectors, text, and oversized base64 images", async () => {
      const { exporter, provider, tracer } = createSetup(Processor, {
        traceConfig: {
          hideLLMTools: true,
          hideEmbeddingVectors: true,
          hideInputText: true,
          hideOutputText: true,
          base64ImageMaxLength: 20,
        },
      });

      const embedSpan = tracer.startSpan("ai.embed.doEmbed", {
        attributes: {
          "operation.name": "ai.embed.doEmbed",
          "ai.value": "hello",
          "ai.embedding": "[0.1, 0.2]",
          "ai.embeddings": ["[0.3, 0.4]"],
        },
      });
      embedSpan.end();

      const llmSpan = tracer.startSpan("chat gpt-4o", {
        attributes: {
          "gen_ai.operation.name": "chat",
          "gen_ai.tool.definitions": JSON.stringify([{ name: "secret_tool", inputSchema: {} }]),
          "gen_ai.input.messages": JSON.stringify([
            { role: "user", parts: [{ type: "text", content: "secret prompt" }] },
          ]),
          "gen_ai.output.messages": JSON.stringify([
            { role: "assistant", parts: [{ type: "text", content: "secret output" }] },
          ]),
          "gen_ai.system_instructions": JSON.stringify([
            { type: "text", content: "system secret" },
          ]),
          "ai.response.text": "secret output",
          "input.images.0.image.url": "data:image/png;base64," + "A".repeat(40),
          "ai.prompt": "should be stripped due to oversized image",
        },
      });
      llmSpan.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const exportedEmbed = spans.find((s) => s.name === "ai.embed.doEmbed")!;
      expect(exportedEmbed.attributes["embedding.embeddings.0.embedding.vector"]).toBeUndefined();
      expect(exportedEmbed.attributes["ai.embedding"]).toBeUndefined();
      expect(exportedEmbed.attributes["ai.embeddings"]).toBeUndefined();
      expect(exportedEmbed.attributes["embedding.embeddings.0.embedding.text"]).toBe("hello");

      const exportedLlm = spans.find((s) => s.name === "chat gpt-4o")!;
      expect(exportedLlm.attributes["llm.tools.0.tool.json_schema"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.tool.definitions"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.input.messages"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.output.messages"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.system_instructions"]).toBeUndefined();
      expect(exportedLlm.attributes["metadata.gen_ai.system_instructions"]).toBeUndefined();
      expect(exportedLlm.attributes["ai.response.text"]).toBeUndefined();
      expect(exportedLlm.attributes["ai.prompt"]).toBeUndefined();
      expect(exportedLlm.attributes["input.images.0.image.url"]).toBe(REDACTED_VALUE);
      expect(
        exportedLlm.attributes["llm.input_messages.0.message.contents.0.message_content.text"],
      ).toBe(REDACTED_VALUE);
    });

    it("ANT-2026-W56TDZ85: strips tool parameters, reranker docs/query, and decision fields when hidden", async () => {
      const { exporter, provider, tracer } = createSetup(Processor, {
        traceConfig: { hideInputs: true, hideOutputs: true },
      });

      const toolSpan = tracer.startSpan("execute_tool refund", {
        attributes: {
          "gen_ai.operation.name": "execute_tool",
          "gen_ai.tool.name": "refund",
          "gen_ai.tool.call.arguments": '{"account":"secret"}',
          "gen_ai.tool.call.result": '{"status":"ok"}',
          "ai.decision.state": "secret-state",
          "ai.decision.questions": "secret-q",
          "ai.decision.answers": "secret-a",
          "reranker.query": "secret query",
          "reranker.input_documents.0.document.content": "secret doc",
          "reranker.output_documents.0.document.content": "secret ranked doc",
        },
      });
      toolSpan.end();

      await provider.forceFlush();
      const [exported] = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(exported.attributes[SemanticConventions.TOOL_PARAMETERS]).toBeUndefined();
      expect(exported.attributes["gen_ai.tool.call.arguments"]).toBeUndefined();
      expect(exported.attributes["gen_ai.tool.call.result"]).toBeUndefined();
      expect(exported.attributes["ai.decision.state"]).toBeUndefined();
      expect(exported.attributes["ai.decision.questions"]).toBeUndefined();
      expect(exported.attributes["ai.decision.answers"]).toBeUndefined();
      expect(exported.attributes["reranker.query"]).toBeUndefined();
      expect(exported.attributes["reranker.input_documents.0.document.content"]).toBeUndefined();
      expect(exported.attributes["reranker.output_documents.0.document.content"]).toBeUndefined();
    });

    it("ANT-2026-I2F8GA48: ignores errors on non-AI spans and strips error messages from filtered-out AI spans", async () => {
      const { exporter, provider, tracer } = createSetup(Processor, {
        spanFilter: isOpenInferenceSpan,
      });

      const root = tracer.startSpan("invoke_agent support-bot", {
        attributes: { "gen_ai.operation.name": "invoke_agent" },
      });
      const rootCtx = trace.setSpan(context.active(), root);

      // AI child succeeds first (marking trace as AI-related in the old buggy logic)
      const llm = tracer.startSpan(
        "chat gpt-4o-mini",
        {
          attributes: { "gen_ai.operation.name": "chat" },
        },
        rootCtx,
      );
      llm.end();

      // Non-AI child fails with PII that spanFilter drops
      const payment = tracer.startSpan(
        "payment.refund",
        { attributes: { "db.system": "postgres" } },
        rootCtx,
      );
      payment.setStatus({
        code: SpanStatusCode.ERROR,
        message: "refund to jane.doe@example.com rejected: account closed",
      });
      payment.end();

      root.end();
      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const exportedRoot = spans.find((s) => s.name === "invoke_agent support-bot");
      expect(exportedRoot).toBeDefined();
      expect(exportedRoot?.status.code).toBe(SpanStatusCode.OK);
      expect(exportedRoot?.status.message).toBeUndefined();

      // Custom spanFilter dropping a failing AI child keeps ERROR status but omits its message
      const customSetup = createSetup(Processor, {
        spanFilter: (s) => isOpenInferenceSpan(s) && s.attributes["ai.drop"] !== true,
      });
      const root2 = customSetup.tracer.startSpan("ai.generateText", {
        attributes: { "operation.name": "ai.generateText" },
      });
      const filteredChild = customSetup.tracer.startSpan(
        "ai.generateText.doGenerate",
        { attributes: { "operation.name": "ai.generateText.doGenerate", "ai.drop": true } },
        trace.setSpan(context.active(), root2),
      );
      filteredChild.setStatus({ code: SpanStatusCode.ERROR, message: "secret internal token" });
      filteredChild.end();
      root2.end();

      await customSetup.provider.forceFlush();
      const customSpans = customSetup.exporter.getFinishedSpans();
      await customSetup.provider.shutdown();

      const exportedRoot2 = customSpans.find((s) => s.name === "ai.generateText");
      expect(exportedRoot2).toBeDefined();
      expect(exportedRoot2?.status.code).toBe(SpanStatusCode.ERROR);
      expect(exportedRoot2?.status.message).toBeUndefined();
    });

    it("ANT-2026-DL9D2HPF: isolates error state per local root when reparentOrphanedSpans is enabled", async () => {
      const { exporter, provider, tracer } = createSetup(Processor, {
        spanFilter: isOpenInferenceSpan,
        reparentOrphanedSpans: true,
      });

      const http = tracer.startSpan("POST /chat", { attributes: { "http.method": "POST" } });
      const httpCtx = trace.setSpan(context.active(), http);

      // Sibling A fails
      const aiA = tracer.startSpan(
        "ai.generateText call-a",
        {
          attributes: { "operation.name": "ai.generateText call-a" },
        },
        httpCtx,
      );
      const aiAChild = tracer.startSpan(
        "ai.generateText.doGenerate",
        { attributes: { "operation.name": "ai.generateText.doGenerate" } },
        trace.setSpan(httpCtx, aiA),
      );
      aiAChild.setStatus({ code: SpanStatusCode.ERROR, message: "Bob request refused" });
      aiAChild.end();

      // Sibling B succeeds inside the same HTTP parent / traceId
      const aiB = tracer.startSpan(
        "ai.generateText call-b",
        {
          attributes: { "operation.name": "ai.generateText call-b" },
        },
        httpCtx,
      );
      const aiBChild = tracer.startSpan(
        "ai.generateText.doGenerate",
        { attributes: { "operation.name": "ai.generateText.doGenerate" } },
        trace.setSpan(httpCtx, aiB),
      );
      aiBChild.end();

      aiB.end();
      aiA.end();
      http.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const rootA = spans.find((s) => s.name === "ai.generateText call-a");
      const rootB = spans.find((s) => s.name === "ai.generateText call-b");
      expect(rootA?.status).toEqual({ code: SpanStatusCode.ERROR, message: "Bob request refused" });
      expect(rootB?.status.code).toBe(SpanStatusCode.OK);
      expect(rootB?.status.message).toBeUndefined();
    });

    it("ANT-2026-EK7SD2HM: masks context attributes on start so hideInputs removes them on OITracer spans while keeping session.id on plain spans", async () => {
      process.env["OPENINFERENCE_HIDE_INPUTS"] = "true";

      const { exporter, provider, tracer } = createSetup(Processor);
      const oiTracer = new OITracer({ tracer });

      const ctx = setUser(
        setSession(
          setAttributes(context.active(), {
            "llm.input_messages.0.message.content": "TOP_SECRET_QUESTION",
            [SemanticConventions.INPUT_VALUE]: "TOP_SECRET_QUESTION",
          }),
          { sessionId: "session-keep" },
        ),
        { userId: "user-keep" },
      );

      const oiSpan = oiTracer.startSpan(
        "oi-llm",
        {
          attributes: { [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM },
        },
        ctx,
      );
      oiSpan.end();

      const manualSpan = tracer.startSpan("manual-otel-span", undefined, ctx);
      manualSpan.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const exportedOi = spans.find((s) => s.name === "oi-llm")!;
      expect(exportedOi.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(exportedOi.attributes["llm.input_messages.0.message.content"]).toBeUndefined();
      expect(exportedOi.attributes[SemanticConventions.SESSION_ID]).toBe("session-keep");
      expect(exportedOi.attributes[SemanticConventions.USER_ID]).toBe("user-keep");

      const exportedManual = spans.find((s) => s.name === "manual-otel-span")!;
      expect(exportedManual.attributes[SemanticConventions.SESSION_ID]).toBe("session-keep");
      expect(exportedManual.attributes[SemanticConventions.USER_ID]).toBe("user-keep");
      expect(exportedManual.attributes["llm.input_messages.0.message.content"]).toBeUndefined();
    });
  });

  it("ANT-2026-AXPLMZM2: README and example setup do not enable headers: true", () => {
    const pkgRoot = process.cwd();
    const readme = readFileSync(resolve(pkgRoot, "README.md"), "utf-8");
    const example = readFileSync(resolve(pkgRoot, "examples/instrumentation.ts"), "utf-8");
    expect(readme).not.toMatch(/^\s*headers:\s*true\s*,?/m);
    expect(example).not.toMatch(/^\s*headers:\s*true\s*,?/m);
  });
});
