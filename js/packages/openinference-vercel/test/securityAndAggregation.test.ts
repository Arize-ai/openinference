import { context, SpanStatusCode, trace } from "@opentelemetry/api";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import { ATTR_GEN_AI_OPERATION_NAME } from "@opentelemetry/semantic-conventions/incubating";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  OITracer,
  REDACTED_VALUE,
  setAttributes,
  setSession,
  setUser,
} from "@arizeai/openinference-core";
import {
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import {
  isOpenInferenceSpan,
  OpenInferenceBatchSpanProcessor,
  OpenInferenceSimpleSpanProcessor,
} from "../src/index.js";
import { TraceAggregateManager } from "../src/TraceAggregateManager.js";
import { VercelAISemanticConventions } from "../src/VercelAISemanticConventions.js";

/** Run the same export assertions with synchronous and batched processing. */
const PROCESSORS = [
  ["OpenInferenceSimpleSpanProcessor", OpenInferenceSimpleSpanProcessor],
  ["OpenInferenceBatchSpanProcessor", OpenInferenceBatchSpanProcessor],
] as const;

/**
 * Capture spans after the selected Vercel processor has applied its export policy.
 * @param params.Processor - Processor constructor under test.
 * @param params.options - Processor settings applied alongside the in-memory exporter.
 */
const createSetup = ({
  Processor,
  options,
}: {
  Processor: typeof OpenInferenceSimpleSpanProcessor | typeof OpenInferenceBatchSpanProcessor;
  options?: Omit<ConstructorParameters<typeof OpenInferenceSimpleSpanProcessor>[0], "exporter">;
}) => {
  const exporter = new InMemorySpanExporter();
  const processor = new Processor({ exporter, ...options });
  const provider = new BasicTracerProvider({ spanProcessors: [processor] });
  return { exporter, provider, tracer: provider.getTracer("test-tracer") };
};

/**
 * Run the manager on real SDK spans before export so cleanup can be checked before flush.
 * @param maxTrackedRoots - Number of concurrent local roots to keep before eviction.
 */
const createAggregateSetup = (maxTrackedRoots?: number) => {
  const manager = new TraceAggregateManager({ maxTrackedRoots });
  const exporter = new InMemorySpanExporter();
  const provider = new BasicTracerProvider({
    spanProcessors: [
      {
        onStart: (span) => manager.onStart(span),
        onEnd: (span) => manager.onEnd(span),
        forceFlush: async () => manager.clear(),
        shutdown: async () => manager.clear(),
      },
      new SimpleSpanProcessor(exporter),
    ],
  });
  return { manager, exporter, provider, tracer: provider.getTracer("aggregate-test") };
};

describe("openinference-vercel security and aggregate fixes (#4739)", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  describe("ANT-2026-M7UJUFYC: TraceAggregateManager", () => {
    it("keeps the failure but releases pending retries as soon as the root ends", async () => {
      const { manager, exporter, provider, tracer } = createAggregateSetup();
      const root = tracer.startSpan("ai.streamText", {
        attributes: { [VercelAISemanticConventions.OPERATION_NAME]: "ai.streamText" },
      });
      const parent = trace.setSpan(context.active(), root);
      const options = { attributes: { [ATTR_GEN_AI_OPERATION_NAME]: "chat" } };
      // This retry never ends, even after the root has finished.
      tracer.startSpan("abandoned", options, parent);
      const failed = tracer.startSpan("failed", options, parent);
      failed.setStatus({ code: SpanStatusCode.ERROR, message: "retry failed" });
      failed.end();
      expect(manager.trackedSpanCount).toBe(2);

      root.end();
      expect(manager.size).toBe(0);
      expect(manager.trackedSpanCount).toBe(0);
      await provider.forceFlush();
      const exported = exporter.getFinishedSpans().find((span) => span.name === "ai.streamText");
      await provider.shutdown();
      expect(exported?.status).toEqual({ code: SpanStatusCode.ERROR, message: "retry failed" });
    });

    it("bounds outstanding children and reuses a slot before the root ends", async () => {
      const { manager, exporter, provider, tracer } = createAggregateSetup();
      const options = { attributes: { [ATTR_GEN_AI_OPERATION_NAME]: "chat" } };
      const root = tracer.startSpan("root", options);
      const parent = trace.setSpan(context.active(), root);
      const first = tracer.startSpan("first", options, parent);
      for (let index = 0; index < 10_000; index++) {
        tracer.startSpan("abandoned", options, parent);
      }
      expect(manager.trackedSpanCount).toBe(10_000);

      first.end();
      const retry = tracer.startSpan("retry", options, parent);
      retry.setStatus({ code: SpanStatusCode.ERROR, message: "retry failed" });
      retry.end();
      root.end();
      expect(manager.trackedSpanCount).toBe(0);

      await provider.forceFlush();
      const exported = exporter.getFinishedSpans().find((span) => span.name === "root");
      await provider.shutdown();
      expect(exported?.status).toEqual({ code: SpanStatusCode.ERROR, message: "retry failed" });
    });

    it("evicts the oldest root and its children without losing a newer root's errors", async () => {
      const { manager, exporter, provider, tracer } = createAggregateSetup(2);
      const options = { attributes: { [ATTR_GEN_AI_OPERATION_NAME]: "chat" } };
      const oldest = tracer.startSpan("oldest", options);
      tracer.startSpan("abandoned", options, trace.setSpan(context.active(), oldest));
      const retained = tracer.startSpan("retained", options);
      const failed = tracer.startSpan("failed", options, trace.setSpan(context.active(), retained));
      failed.setStatus({ code: SpanStatusCode.ERROR, message: "retained error" });
      failed.end();
      const newest = tracer.startSpan("newest", options);
      expect(manager.size).toBe(2);
      expect(manager.trackedSpanCount).toBe(2);

      oldest.end();
      retained.end();
      newest.end();
      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();
      expect(spans.find((span) => span.name === "oldest")?.status.code).toBe(SpanStatusCode.UNSET);
      expect(spans.find((span) => span.name === "retained")?.status).toEqual({
        code: SpanStatusCode.ERROR,
        message: "retained error",
      });
      expect(spans.find((span) => span.name === "newest")?.status.code).toBe(SpanStatusCode.OK);
    });
  });

  describe.each(PROCESSORS)("%s", (_name, Processor) => {
    it("propagates a late error after more than 10,000 completed AI children", async () => {
      const { exporter, provider, tracer } = createSetup({
        Processor,
        // Keep the batch queue free for the failing child and the root.
        options: { spanFilter: (span) => span.name !== "success" },
      });
      const options = { attributes: { [ATTR_GEN_AI_OPERATION_NAME]: "chat" } };
      const root = tracer.startSpan("root", options);
      const parent = trace.setSpan(context.active(), root);
      for (let index = 0; index < 10_005; index++) {
        tracer.startSpan("success", options, parent).end();
      }
      const late = tracer.startSpan("late", options, parent);
      late.setStatus({ code: SpanStatusCode.ERROR, message: "late boom" });
      late.end();
      root.end();

      await provider.forceFlush();
      const exported = exporter.getFinishedSpans().find((span) => span.name === "root");
      await provider.shutdown();
      expect(exported?.status).toEqual({ code: SpanStatusCode.ERROR, message: "late boom" });
    });

    it.each([
      [VercelAISemanticConventions.REQUEST_TEXT, "hideInputs", "private speech"],
      [VercelAISemanticConventions.SCHEMA, "hideInputs", '{"description":"private schema"}'],
      [VercelAISemanticConventions.RESPONSE_REASONING, "hideOutputs", "private reasoning"],
      [
        VercelAISemanticConventions.RESPONSE_FILES,
        "hideOutputs",
        '[{"type":"file","mediaType":"image/png","data":"aGlkZQ=="}]',
      ],
    ] as const)("strips %s under %s and preserves the finish reason", async (key, flag, value) => {
      const { exporter, provider, tracer } = createSetup({
        Processor,
        options: { traceConfig: { [flag]: true } },
      });
      tracer
        .startSpan("ai.generateText", {
          attributes: {
            [key]: value,
            [VercelAISemanticConventions.RESPONSE_FINISH_REASON]: "stop",
          },
        })
        .end();
      await provider.forceFlush();
      const [exported] = exporter.getFinishedSpans();
      await provider.shutdown();
      expect(exported.attributes[key]).toBeUndefined();
      expect(Object.values(exported.attributes)).not.toContain(value);
      expect(exported.attributes[VercelAISemanticConventions.RESPONSE_FINISH_REASON]).toBe("stop");
    });

    it.each([
      [SemanticConventions.INPUT_IMAGES, VercelAISemanticConventions.PROMPT],
      [SemanticConventions.OUTPUT_IMAGES, VercelAISemanticConventions.RESPONSE_FILES],
    ] as const)("strips %s sources only above the base64 limit", async (namespace, source) => {
      const imageKey = `${namespace}.0.${SemanticConventions.IMAGE_URL}`;
      const image = "data:image/png;base64,AAAA";
      const { exporter, provider, tracer } = createSetup({
        Processor,
        options: { traceConfig: { base64ImageMaxLength: image.length } },
      });
      for (const payload of [image, image + "BBBB"]) {
        tracer
          .startSpan("ai.generateText", {
            attributes: { [imageKey]: payload, [source]: JSON.stringify([payload]) },
          })
          .end();
      }

      await provider.forceFlush();
      const [atLimit, oversized] = exporter.getFinishedSpans();
      await provider.shutdown();
      expect(atLimit.attributes[imageKey]).toBe(image);
      expect(atLimit.attributes[source]).toBe(JSON.stringify([image]));
      expect(oversized.attributes[imageKey]).toBe(REDACTED_VALUE);
      expect(oversized.attributes[source]).toBeUndefined();
      expect(JSON.stringify(oversized.attributes)).not.toContain(image + "BBBB");
    });

    it("ANT-2026-W56TDZ85: honors OPENINFERENCE_HIDE_INPUTS/OUTPUTS and strips raw source attributes", async () => {
      vi.stubEnv("OPENINFERENCE_HIDE_INPUTS", "true");
      vi.stubEnv("OPENINFERENCE_HIDE_OUTPUTS", "true");

      const { exporter, provider, tracer } = createSetup({ Processor });
      const span = tracer.startSpan(
        "chat gpt-4o-mini",
        {
          attributes: {
            [ATTR_GEN_AI_OPERATION_NAME]: "chat",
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
            [VercelAISemanticConventions.PROMPT]: JSON.stringify({
              prompt: "IBAN DE89370400440532013000",
            }),
            [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
              { role: "user", content: "IBAN" },
            ]),
            [VercelAISemanticConventions.PROMPT_TOOLS]: "[]",
            [VercelAISemanticConventions.RESPONSE_TEXT]: "PRIVATE_REPLY",
            [VercelAISemanticConventions.RESPONSE_TOOL_CALLS]: "[]",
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
      expect(exported.attributes[VercelAISemanticConventions.PROMPT]).toBeUndefined();
      expect(exported.attributes[VercelAISemanticConventions.PROMPT_MESSAGES]).toBeUndefined();
      expect(exported.attributes[VercelAISemanticConventions.PROMPT_TOOLS]).toBeUndefined();
      expect(exported.attributes[VercelAISemanticConventions.RESPONSE_TEXT]).toBeUndefined();
      expect(exported.attributes[VercelAISemanticConventions.RESPONSE_TOOL_CALLS]).toBeUndefined();
    });

    it("ANT-2026-W56TDZ85: honors programmatic traceConfig for tools, vectors, and text", async () => {
      const { exporter, provider, tracer } = createSetup({
        Processor,
        options: {
          traceConfig: {
            hideLLMTools: true,
            hideEmbeddingVectors: true,
            hideInputText: true,
            hideOutputText: true,
          },
        },
      });

      const embedSpan = tracer.startSpan("ai.embed.doEmbed", {
        attributes: {
          [VercelAISemanticConventions.OPERATION_NAME]: "ai.embed.doEmbed",
          [VercelAISemanticConventions.EMBEDDING_TEXT]: "hello",
          [VercelAISemanticConventions.EMBEDDING_VECTOR]: "[0.1, 0.2]",
          [VercelAISemanticConventions.EMBEDDING_VECTORS]: ["[0.3, 0.4]"],
        },
      });
      embedSpan.end();

      const llmSpan = tracer.startSpan("chat gpt-4o", {
        attributes: {
          [ATTR_GEN_AI_OPERATION_NAME]: "chat",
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
          [VercelAISemanticConventions.RESPONSE_TEXT]: "secret output",
        },
      });
      llmSpan.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const exportedEmbed = spans.find((span) => span.name === "ai.embed.doEmbed")!;
      expect(exportedEmbed.attributes["embedding.embeddings.0.embedding.vector"]).toBeUndefined();
      expect(
        exportedEmbed.attributes[VercelAISemanticConventions.EMBEDDING_VECTOR],
      ).toBeUndefined();
      expect(
        exportedEmbed.attributes[VercelAISemanticConventions.EMBEDDING_VECTORS],
      ).toBeUndefined();
      expect(exportedEmbed.attributes["embedding.embeddings.0.embedding.text"]).toBe("hello");

      const exportedLlm = spans.find((span) => span.name === "chat gpt-4o")!;
      expect(exportedLlm.attributes["llm.tools.0.tool.json_schema"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.tool.definitions"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.input.messages"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.output.messages"]).toBeUndefined();
      expect(exportedLlm.attributes["gen_ai.system_instructions"]).toBeUndefined();
      expect(exportedLlm.attributes["metadata.gen_ai.system_instructions"]).toBeUndefined();
      expect(exportedLlm.attributes[VercelAISemanticConventions.RESPONSE_TEXT]).toBeUndefined();
      expect(exportedLlm.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(exportedLlm.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(
        exportedLlm.attributes["llm.input_messages.0.message.contents.0.message_content.text"],
      ).toBe(REDACTED_VALUE);
    });

    it("redacts decision IO and removes its raw SDK sources", async () => {
      const { exporter, provider, tracer } = createSetup({
        Processor,
        options: { traceConfig: { hideInputs: true, hideOutputs: true } },
      });
      tracer
        .startSpan("ai.decide.doDecide", {
          attributes: {
            [VercelAISemanticConventions.OPERATION_NAME]: "ai.decide.doDecide",
            [VercelAISemanticConventions.DECISION_STATE]: '{"order":"private"}',
            [VercelAISemanticConventions.DECISION_QUESTIONS]: '["approve?"]',
            [VercelAISemanticConventions.DECISION_ANSWERS]: "[true]",
          },
        })
        .end();
      await provider.forceFlush();
      const [exported] = exporter.getFinishedSpans();
      await provider.shutdown();
      expect(exported.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(exported.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(exported.attributes[VercelAISemanticConventions.DECISION_STATE]).toBeUndefined();
      expect(exported.attributes[VercelAISemanticConventions.DECISION_QUESTIONS]).toBeUndefined();
      expect(exported.attributes[VercelAISemanticConventions.DECISION_ANSWERS]).toBeUndefined();
    });

    it("ANT-2026-W56TDZ85: strips tool parameters and reranker documents and query when hidden", async () => {
      const { exporter, provider, tracer } = createSetup({
        Processor,
        options: {
          traceConfig: { hideInputs: true, hideOutputs: true },
        },
      });

      const toolSpan = tracer.startSpan("execute_tool refund", {
        attributes: {
          [ATTR_GEN_AI_OPERATION_NAME]: "execute_tool",
          "gen_ai.tool.name": "refund",
          "gen_ai.tool.call.arguments": '{"account":"secret"}',
          "gen_ai.tool.call.result": '{"status":"ok"}',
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
      expect(exported.attributes["reranker.query"]).toBeUndefined();
      expect(exported.attributes["reranker.input_documents.0.document.content"]).toBeUndefined();
      expect(exported.attributes["reranker.output_documents.0.document.content"]).toBeUndefined();
    });

    it("ANT-2026-I2F8GA48: ignores errors on non-AI spans and strips error messages from filtered-out AI spans", async () => {
      const { exporter, provider, tracer } = createSetup({
        Processor,
        options: {
          spanFilter: isOpenInferenceSpan,
        },
      });

      const root = tracer.startSpan("invoke_agent support-bot", {
        attributes: { [ATTR_GEN_AI_OPERATION_NAME]: "invoke_agent" },
      });
      const rootCtx = trace.setSpan(context.active(), root);

      // AI child succeeds first (marking trace as AI-related in the old buggy logic)
      const llm = tracer.startSpan(
        "chat gpt-4o-mini",
        {
          attributes: { [ATTR_GEN_AI_OPERATION_NAME]: "chat" },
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

      const exportedRoot = spans.find((span) => span.name === "invoke_agent support-bot");
      expect(exportedRoot).toBeDefined();
      expect(exportedRoot?.status.code).toBe(SpanStatusCode.OK);
      expect(exportedRoot?.status.message).toBeUndefined();

      // Custom spanFilter dropping a failing AI child keeps ERROR status but omits its message
      const customSetup = createSetup({
        Processor,
        options: {
          spanFilter: (span) =>
            isOpenInferenceSpan(span) && span.name !== "ai.generateText.doGenerate",
        },
      });
      const root2 = customSetup.tracer.startSpan("ai.generateText", {
        attributes: { [VercelAISemanticConventions.OPERATION_NAME]: "ai.generateText" },
      });
      const filteredChild = customSetup.tracer.startSpan(
        "ai.generateText.doGenerate",
        {
          attributes: {
            [VercelAISemanticConventions.OPERATION_NAME]: "ai.generateText.doGenerate",
          },
        },
        trace.setSpan(context.active(), root2),
      );
      filteredChild.setStatus({ code: SpanStatusCode.ERROR, message: "secret internal token" });
      filteredChild.end();
      root2.end();

      await customSetup.provider.forceFlush();
      const customSpans = customSetup.exporter.getFinishedSpans();
      await customSetup.provider.shutdown();

      const exportedRoot2 = customSpans.find((span) => span.name === "ai.generateText");
      expect(exportedRoot2).toBeDefined();
      expect(exportedRoot2?.status.code).toBe(SpanStatusCode.ERROR);
      expect(exportedRoot2?.status.message).toBeUndefined();
    });

    it("ANT-2026-DL9D2HPF: isolates error state per local root when reparentOrphanedSpans is enabled", async () => {
      const { exporter, provider, tracer } = createSetup({
        Processor,
        options: {
          spanFilter: isOpenInferenceSpan,
          reparentOrphanedSpans: true,
        },
      });

      const http = tracer.startSpan("POST /chat", { attributes: { "http.method": "POST" } });
      const httpCtx = trace.setSpan(context.active(), http);

      // Sibling A fails
      const aiA = tracer.startSpan(
        "ai.generateText call-a",
        {
          attributes: { [VercelAISemanticConventions.OPERATION_NAME]: "ai.generateText call-a" },
        },
        httpCtx,
      );
      const aiAChild = tracer.startSpan(
        "ai.generateText.doGenerate",
        {
          attributes: {
            [VercelAISemanticConventions.OPERATION_NAME]: "ai.generateText.doGenerate",
          },
        },
        trace.setSpan(httpCtx, aiA),
      );
      aiAChild.setStatus({ code: SpanStatusCode.ERROR, message: "Bob request refused" });
      aiAChild.end();

      // Sibling B succeeds inside the same HTTP parent / traceId
      const aiB = tracer.startSpan(
        "ai.generateText call-b",
        {
          attributes: { [VercelAISemanticConventions.OPERATION_NAME]: "ai.generateText call-b" },
        },
        httpCtx,
      );
      const aiBChild = tracer.startSpan(
        "ai.generateText.doGenerate",
        {
          attributes: {
            [VercelAISemanticConventions.OPERATION_NAME]: "ai.generateText.doGenerate",
          },
        },
        trace.setSpan(httpCtx, aiB),
      );
      aiBChild.end();

      aiB.end();
      aiA.end();
      http.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const rootA = spans.find((span) => span.name === "ai.generateText call-a");
      const rootB = spans.find((span) => span.name === "ai.generateText call-b");
      expect(rootA?.status).toEqual({ code: SpanStatusCode.ERROR, message: "Bob request refused" });
      expect(rootB?.status.code).toBe(SpanStatusCode.OK);
      expect(rootB?.status.message).toBeUndefined();
    });

    it("ANT-2026-EK7SD2HM: masks context attributes on start so hideInputs removes them on OITracer spans while keeping session.id on plain spans", async () => {
      vi.stubEnv("OPENINFERENCE_HIDE_INPUTS", "true");

      const { exporter, provider, tracer } = createSetup({ Processor });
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

      const exportedOi = spans.find((span) => span.name === "oi-llm")!;
      expect(exportedOi.attributes[SemanticConventions.INPUT_VALUE]).toBe(REDACTED_VALUE);
      expect(exportedOi.attributes["llm.input_messages.0.message.content"]).toBeUndefined();
      expect(exportedOi.attributes[SemanticConventions.SESSION_ID]).toBe("session-keep");
      expect(exportedOi.attributes[SemanticConventions.USER_ID]).toBe("user-keep");

      const exportedManual = spans.find((span) => span.name === "manual-otel-span")!;
      expect(exportedManual.attributes[SemanticConventions.SESSION_ID]).toBe("session-keep");
      expect(exportedManual.attributes[SemanticConventions.USER_ID]).toBe("user-keep");
      expect(exportedManual.attributes["llm.input_messages.0.message.content"]).toBeUndefined();
    });
  });
});
