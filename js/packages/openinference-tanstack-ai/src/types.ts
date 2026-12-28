import type { Context, Tracer } from "@opentelemetry/api";
import type { TokenUsage, Tool as TanStackTool } from "@tanstack/ai";

import type {
  OISpan,
  ToolCall as OpenInferenceToolCall,
  TraceConfigOptions,
} from "@arizeai/openinference-core";

/**
 * Options of {@link openInferenceMiddleware}.
 */
export type OpenInferenceTanStackAIMiddlewareOptions = {
  /**
   * The OpenTelemetry tracer to create spans with. Defaults to the global
   * tracer named after this package.
   */
  tracer?: Tracer;
  /** Masking and size limits for the recorded inputs and outputs. */
  traceConfig?: TraceConfigOptions;
};

/**
 * The open LLM span of the model call in progress, with the output streamed
 * so far.
 */
export type CurrentLLMSpanState = {
  /** The LLM span of the model call. */
  span: OISpan;
  /** The assistant text streamed so far. */
  outputText: string;
  /** The tool calls streamed so far, by tool-call id, in stream order. */
  outputToolCalls: Map<string, OpenInferenceToolCall>;
  /** The usage of the call, once TanStack reports it. */
  usage?: TokenUsage;
  /**
   * How the call ended, once its `RUN_FINISHED` or `RUN_ERROR` chunk arrives.
   * TanStack can report the call's usage after that chunk, so the span stays
   * open until `onUsage` or the next boundary of the run.
   */
  outcome?: { finishReason?: string | null; errorMessage?: string };
};

/**
 * The spans of one `chat()` run.
 */
export type RequestState = {
  /** The AGENT span that covers the whole run. */
  agentSpan: OISpan;
  /**
   * The context active when the run started, at the first read of the stream.
   * Child spans use it because `chat()` is an async generator: `context.active()`
   * belongs to whoever reads the next chunk.
   */
  runContext: Context;
  /** The open TOOL spans, by tool-call id. */
  toolSpans: Map<string, OISpan>;
  /** The LLM span of the model call in progress, if any. */
  currentLLMSpan?: CurrentLLMSpanState;
  /** How many LLM spans this run has started, used to number them. */
  llmSpanCount: number;
  /** When the run started, in epoch milliseconds. */
  startTime: number;
};

/**
 * The traced copies of one run's server tools. A copy runs `execute` with the
 * tool call's TOOL span active, so spans created inside the tool (including a
 * child agent's spans) nest under it.
 */
export type TracedToolRegistry = {
  /** The traced copy of each server tool, by original tool. */
  copies: WeakMap<TanStackTool, TanStackTool>;
  /** The traced copies themselves, so a copy is never wrapped twice. */
  copySet: WeakSet<TanStackTool>;
};
