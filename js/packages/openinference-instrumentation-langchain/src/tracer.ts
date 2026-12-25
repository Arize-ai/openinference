import type { Run } from "@langchain/core/tracers/base";
import { BaseTracer } from "@langchain/core/tracers/base";
import type { Span } from "@opentelemetry/api";
import { context, SpanKind, SpanStatusCode, trace } from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";

import type { OITracer } from "@arizeai/openinference-core";
import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import { isGraphBubbleUp } from "./typeUtils";
import {
  safelyFlattenAttributes,
  safelyFormatFinishReason,
  safelyFormatFunctionCalls,
  safelyFormatInputMessages,
  safelyFormatIO,
  safelyFormatLLMParams,
  safelyFormatLLMProvider,
  safelyFormatMetadata,
  safelyFormatModelName,
  safelyFormatOutputMessages,
  safelyFormatPromptTemplate,
  safelyFormatRetrievalDocuments,
  safelyFormatSessionId,
  safelyFormatTokenCounts,
  safelyFormatToolCalls,
  safelyGetOpenInferenceSpanKindFromRunType,
} from "./utils";

type RunWithSpan = {
  run: Run;
  span: Span;
  /** Whether the run ended on a LangGraph control-flow signal rather than a failure */
  isGraphBubbleUp?: boolean;
};

export class LangChainTracer extends BaseTracer {
  private tracer: OITracer;
  private runs: Record<string, RunWithSpan | undefined> = {};
  constructor(tracer: OITracer) {
    super();
    this.tracer = tracer;
  }
  name: string = "OpenInferenceLangChainTracer";
  protected persistRun(_run: Run): Promise<void> {
    return Promise.resolve();
  }

  /**
   * Called when a new run is created on v0.1.0 of langchain see {@link BaseTracer}
   * @param run the langchain {@link Run} object
   *
   * This method is only available on langchain ^0.1.0 BaseTracer and has been replaced in 0.2 by onRunCreate
   * we support both 0.1 and 0.2 so we need to check if the method exists on the super class before calling it
   */
  protected async _startTrace(run: Run) {
    // @ts-expect-error
    if (typeof super._startTrace === "function") {
      // @ts-expect-error
      await super._startTrace(run);
    }
    await this.startTracing(run);
  }

  /**
   * Called when a new run is created on v0.2.0 of langchain see {@link BaseTracer}
   * @param run the langchain {@link Run} object
   *
   * This method is only available on the langchain ^0.2.0 {@link BaseTracer}
   */
  async onRunCreate(run: Run) {
    if (typeof super.onRunCreate === "function") {
      await super.onRunCreate(run);
    }
    await this.startTracing(run);
  }

  async startTracing(run: Run) {
    if (isTracingSuppressed(context.active())) {
      return;
    }

    /**
     * If the parent span context is available, use it as the active context for the new span.
     * This will allow the new span to be a child of the parent span.
     */
    let activeContext = context.active();
    const parentCtx = this.getParentSpanContext(run);
    if (parentCtx != null) {
      activeContext = trace.setSpanContext(context.active(), parentCtx);
    }

    const span = this.tracer.startSpan(
      run.name,
      {
        kind: SpanKind.INTERNAL,
        attributes: {
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]:
            safelyGetOpenInferenceSpanKindFromRunType(run.run_type) ?? undefined,
        },
      },
      activeContext,
    );

    this.runs[run.id] = { run, span };
  }

  /**
   * Notes whether a model call ended on a LangGraph control-flow signal before the error is recorded.
   * @param args - The arguments of `BaseTracer.handleLLMError`, starting with the error and run id
   * @returns The ended run
   */
  async handleLLMError(...args: Parameters<BaseTracer["handleLLMError"]>): Promise<Run> {
    const [error, runId] = args;
    this.recordGraphBubbleUp(error, runId);
    return super.handleLLMError(...args);
  }

  /**
   * Notes whether a chain ended on a LangGraph control-flow signal before the error is recorded.
   * @param args - The arguments of `BaseTracer.handleChainError`, starting with the error and run id
   * @returns The ended run
   */
  async handleChainError(...args: Parameters<BaseTracer["handleChainError"]>): Promise<Run> {
    const [error, runId] = args;
    this.recordGraphBubbleUp(error, runId);
    return super.handleChainError(...args);
  }

  /**
   * Notes whether a tool call ended on a LangGraph control-flow signal before the error is recorded.
   * @param args - The arguments of `BaseTracer.handleToolError`, starting with the error and run id
   * @returns The ended run
   */
  async handleToolError(...args: Parameters<BaseTracer["handleToolError"]>): Promise<Run> {
    const [error, runId] = args;
    this.recordGraphBubbleUp(error, runId);
    return super.handleToolError(...args);
  }

  /**
   * Notes whether a retriever call ended on a LangGraph control-flow signal before the error is recorded.
   * @param args - The arguments of `BaseTracer.handleRetrieverError`, starting with the error and run id
   * @returns The ended run
   */
  async handleRetrieverError(
    ...args: Parameters<BaseTracer["handleRetrieverError"]>
  ): Promise<Run> {
    const [error, runId] = args;
    this.recordGraphBubbleUp(error, runId);
    return super.handleRetrieverError(...args);
  }

  /**
   * Remembers that a run ended on a LangGraph control-flow signal. `BaseTracer` turns the error into
   * a string before `_endTrace` runs, so it has to be recognized here.
   * @param error - The value that ended the run
   * @param runId - The id of the run that ended
   */
  private recordGraphBubbleUp(error: unknown, runId: string) {
    const runWithSpan = this.runs[runId];
    if (runWithSpan && isGraphBubbleUp(error)) {
      runWithSpan.isGraphBubbleUp = true;
    }
  }

  protected async _endTrace(run: Run) {
    await super._endTrace(run);
    if (isTracingSuppressed(context.active())) {
      return;
    }
    const runWithSpan = this.runs[run.id];
    if (!runWithSpan) {
      return;
    }
    const { span } = runWithSpan;
    if (run.error != null && !runWithSpan.isGraphBubbleUp) {
      span.recordException(run.error);
      span.setStatus({
        code: SpanStatusCode.ERROR,
        message: run.error,
      });
    } else {
      span.setStatus({ code: SpanStatusCode.OK });
    }

    // OpenTelemetry drops later attributes at the span limit; keep
    // session/model/token-count/metadata and IO ahead of verbose history.
    const attributes = safelyFlattenAttributes({
      ...safelyFormatIO({ io: run.inputs, ioType: "input" }),
      ...safelyFormatIO({ io: run.outputs, ioType: "output" }),
      ...safelyFormatModelName(run),
      ...safelyFormatLLMProvider(run.extra),
      ...safelyFormatLLMParams(run.extra),
      ...safelyFormatPromptTemplate(run),
      ...safelyFormatTokenCounts(run.outputs),
      ...safelyFormatFinishReason(run.outputs),
      ...safelyFormatMetadata(run),
      ...safelyFormatSessionId(run),
      ...safelyFormatInputMessages(run.inputs),
      ...safelyFormatOutputMessages(run.outputs),
      ...safelyFormatRetrievalDocuments(run),
      ...safelyFormatFunctionCalls(run.outputs),
      ...safelyFormatToolCalls(run),
    });
    if (attributes != null) {
      span.setAttributes(attributes);
    }

    runWithSpan.span.end();
    delete this.runs[run.id];
  }

  private getParentSpanContext(run: Run) {
    if (run.parent_run_id == null) {
      return undefined;
    }
    const maybeParent = this.runs[run.parent_run_id];
    if (maybeParent == null) {
      return undefined;
    }

    return maybeParent.span.spanContext();
  }
}
