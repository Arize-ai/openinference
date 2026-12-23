import { SpanStatusCode } from "@opentelemetry/api";
import type { ReadableSpan, Span } from "@opentelemetry/sdk-trace-base";

import type { TraceConfig } from "@arizeai/openinference-core";

import type { SpanFilter } from "./types.js";
import { getParentSpanId, isLikelyAISDKSpan } from "./typeUtils.js";
import { addOpenInferenceAttributesToSpan, shouldExportSpan } from "./utils.js";

const DEFAULT_MAX_TRACKED_ROOTS = 10_000;
const MAX_SPANS_PER_ROOT = 10_000;

type RootAggregate = {
  rootSpanId: string;
  activeSpans: number;
  hadError: boolean;
  firstErrorMessage?: string;
  spanKeys: Set<string>;
};

export type TraceAggregateManagerOptions = {
  spanFilter?: SpanFilter;
  maxTrackedRoots?: number;
  traceConfig?: TraceConfig;
};

const makeSpanKey = (traceId: string, spanId: string): string => `${traceId}:${spanId}`;

const spanHasErrorSignal = (span: ReadableSpan): { error: boolean; message?: string } => {
  if (span.status.code === SpanStatusCode.ERROR) {
    return { error: true, message: span.status.message };
  }

  const attributes = span.attributes as Record<string, unknown>;
  const finishReason = attributes["ai.response.finishReason"];
  if (finishReason === "error") {
    return { error: true, message: "ai.response.finishReason=error" };
  }

  const genAIFinishReasons = attributes["gen_ai.response.finish_reasons"];
  if (Array.isArray(genAIFinishReasons) && genAIFinishReasons.includes("error")) {
    return {
      error: true,
      message: "gen_ai.response.finish_reasons includes error",
    };
  }

  const hasExceptionEvent = span.events?.some((event) => event.name === "exception");
  if (hasExceptionEvent) {
    return { error: true, message: "exception" };
  }

  return { error: false };
};

const maybeSetRootStatus = ({
  span,
  aggregate,
}: {
  span: ReadableSpan;
  aggregate: RootAggregate;
}): void => {
  // Called only for root spans; only set status when it's currently UNSET.
  if (!isLikelyAISDKSpan(span)) return;
  if (span.status.code !== SpanStatusCode.UNSET) return;

  // ReadableSpan is typed as readonly; runtime Span objects are mutable.
  Reflect.set(
    span,
    "status",
    aggregate.hadError
      ? { code: SpanStatusCode.ERROR, message: aggregate.firstErrorMessage }
      : { code: SpanStatusCode.OK },
  );
};

const maybeSetSpanOkStatus = (span: ReadableSpan): void => {
  // Set OK status on AI SDK spans that completed without error
  if (!isLikelyAISDKSpan(span)) return;
  if (span.status.code !== SpanStatusCode.UNSET) return;

  // ReadableSpan is typed as readonly; runtime Span objects are mutable.
  Reflect.set(span, "status", { code: SpanStatusCode.OK });
};

const maybeRenameRootSpan = ({
  span,
  isRootSpan,
}: {
  span: ReadableSpan;
  isRootSpan: boolean;
}): void => {
  if (!isRootSpan) return;
  if (!isLikelyAISDKSpan(span)) return;

  const attributes = span.attributes as Record<string, unknown>;
  const operationName = attributes["operation.name"];
  if (typeof operationName !== "string" || operationName.length === 0) return;
  if (span.name === operationName) return;
  // Preserve a framework wrapper's own ai.* span name (e.g. "ai.eve.turn") when its
  // operation.name is something unrelated (e.g. "eve") — renaming would clobber the meaningful
  // name with a worse one. This is narrow: it only skips when the span name is itself ai.* and
  // the operation.name is not. Native AI SDK spans (operation.name "ai.generateText <fnId>")
  // and gen_ai spans keep their existing rename behavior.
  if (span.name.startsWith("ai.") && !operationName.startsWith("ai.")) return;

  // NOTE: Span.updateName() refuses to update after end(); by the time span processors
  // run, spans are already ended. Assign directly.
  Reflect.set(span, "name", operationName);
};

/**
 * Manages per-local-root aggregate state for error propagation and span tracking.
 *
 * Tracking strategy:
 * - State is keyed by local root span (`traceId:rootSpanId`) so re-rooted sibling
 *   AI spans in the same trace never inherit each other's errors.
 * - Error state is collected only from AI SDK spans, and error text is retained
 *   only when the failing span passes `spanFilter`.
 * - A root's aggregate (and all descendant lookup entries) is released as soon as
 *   that root ends — even if abandoned retry child spans never ended — and the
 *   number of tracked roots is capped to prevent unbounded memory growth.
 */
export class TraceAggregateManager {
  private readonly rootAggregates = new Map<string, RootAggregate>();
  private readonly spanToRootKey = new Map<string, string>();
  private readonly spanFilter?: SpanFilter;
  private readonly maxTrackedRoots: number;
  private readonly traceConfig?: TraceConfig;

  constructor(options?: TraceAggregateManagerOptions) {
    this.spanFilter = options?.spanFilter;
    this.maxTrackedRoots = options?.maxTrackedRoots ?? DEFAULT_MAX_TRACKED_ROOTS;
    this.traceConfig = options?.traceConfig;
  }

  /**
   * Number of currently tracked local roots.
   */
  get size(): number {
    return this.rootAggregates.size;
  }

  /**
   * Number of currently tracked span-to-root lookup entries.
   */
  get trackedSpanCount(): number {
    return this.spanToRootKey.size;
  }

  /**
   * Track a span starting under its local root.
   */
  onStart(span: Span): void {
    const { traceId, spanId } = span.spanContext();
    const spanKey = makeSpanKey(traceId, spanId);
    const parentSpanId = getParentSpanId(span);

    if (parentSpanId == null) {
      while (this.rootAggregates.size >= this.maxTrackedRoots) {
        const oldestKey = this.rootAggregates.keys().next().value;
        if (oldestKey === undefined) break;
        this.deleteRoot(oldestKey);
      }
      this.rootAggregates.set(spanKey, {
        rootSpanId: spanId,
        activeSpans: 1,
        hadError: false,
        spanKeys: new Set([spanKey]),
      });
      this.spanToRootKey.set(spanKey, spanKey);
      return;
    }

    const rootKey = this.spanToRootKey.get(makeSpanKey(traceId, parentSpanId));
    if (rootKey == null) {
      return;
    }
    const aggregate = this.rootAggregates.get(rootKey);
    if (aggregate == null) {
      return;
    }

    aggregate.activeSpans += 1;
    if (aggregate.spanKeys.size < MAX_SPANS_PER_ROOT) {
      aggregate.spanKeys.add(spanKey);
      this.spanToRootKey.set(spanKey, rootKey);
    }
  }

  /**
   * Process a span ending: convert/mask attributes, update error state, rename
   * root span, set status, and release aggregate state when the root ends.
   */
  onEnd(span: ReadableSpan): void {
    addOpenInferenceAttributesToSpan(span, this.traceConfig);

    const { traceId, spanId } = span.spanContext();
    const spanKey = makeSpanKey(traceId, spanId);
    const isRootSpan = getParentSpanId(span) == null;
    const isAISpan = isLikelyAISDKSpan(span);
    const rootKey = isRootSpan ? spanKey : this.spanToRootKey.get(spanKey);
    const aggregate = rootKey != null ? this.rootAggregates.get(rootKey) : undefined;

    if (aggregate == null || rootKey == null) {
      maybeRenameRootSpan({ span, isRootSpan });
      if (!isRootSpan && isAISpan) {
        maybeSetSpanOkStatus(span);
      }
      return;
    }

    // Only collect error signals from AI SDK spans, and retain error text only
    // from spans that pass spanFilter so filtered-out spans never leak messages.
    if (isAISpan) {
      const { error, message } = spanHasErrorSignal(span);
      if (error) {
        aggregate.hadError = true;
        if (
          aggregate.firstErrorMessage == null &&
          message != null &&
          shouldExportSpan({ span, spanFilter: this.spanFilter })
        ) {
          aggregate.firstErrorMessage = message;
        }
      }
    }

    maybeRenameRootSpan({ span, isRootSpan });

    if (isAISpan) {
      if (isRootSpan) {
        maybeSetRootStatus({ span, aggregate });
      } else {
        maybeSetSpanOkStatus(span);
      }
    }

    aggregate.activeSpans = Math.max(0, aggregate.activeSpans - 1);
    if (isRootSpan || aggregate.activeSpans === 0) {
      this.deleteRoot(rootKey);
    }
  }

  /**
   * Clear all tracked aggregates. Called during shutdown/forceFlush to prevent leaks.
   */
  clear(): void {
    this.rootAggregates.clear();
    this.spanToRootKey.clear();
  }

  private deleteRoot(rootKey: string): void {
    const aggregate = this.rootAggregates.get(rootKey);
    if (aggregate != null) {
      for (const spanKey of aggregate.spanKeys) {
        this.spanToRootKey.delete(spanKey);
      }
      this.rootAggregates.delete(rootKey);
    }
  }
}
