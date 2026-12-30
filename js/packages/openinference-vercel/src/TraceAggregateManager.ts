import { type SpanContext, type SpanStatus, SpanStatusCode } from "@opentelemetry/api";
import type { ReadableSpan, Span } from "@opentelemetry/sdk-trace-base";
import { ATTR_GEN_AI_RESPONSE_FINISH_REASONS } from "@opentelemetry/semantic-conventions/incubating";

import {
  isArray,
  isDefined,
  isString,
  isUndefined,
  type TraceConfig,
} from "@arizeai/openinference-core";

import type { SpanFilter } from "./types.js";
import { getParentSpanId, isLikelyAISDKSpan } from "./typeUtils.js";
import { addOpenInferenceAttributesToSpan, shouldExportSpan } from "./utils.js";
import { VercelAISemanticConventions } from "./VercelAISemanticConventions.js";

/** Bound retained error state when local roots never end. */
const DEFAULT_MAX_TRACKED_ROOTS = 10_000;

/** Limit concurrent lookups per root, including the root and abandoned retries. */
const MAX_SPANS_PER_ROOT = 10_000;

/** State shared only by spans under the same local root, even after reparenting. */
type RootAggregate = {
  /** Records any AI failure and the first message that passes the export filter. */
  error?: SpanStatus;
  /** Lookups to release if the root ends or is evicted before its children. */
  spanKeys: Set<string>;
};

/** Controls how processors collect failures and bound unfinished traces. */
type TraceAggregateManagerOptions = {
  /** Filtered AI failures still affect status, but their messages must stay private. */
  spanFilter?: SpanFilter;
  /** Evict the oldest unfinished root when admitting another would exceed this limit. */
  maxTrackedRoots?: number;
  /** Resolved masking policy, falling back to environment settings when omitted. */
  traceConfig?: TraceConfig;
};

/**
 * Scope a span ID to its trace so independent traces cannot share an aggregate.
 * @param params.traceId - Trace containing the span.
 * @param params.spanId - Local span ID or its parent's ID.
 */
const makeSpanKey = ({ traceId, spanId }: Pick<SpanContext, "traceId" | "spanId">): string =>
  `${traceId}:${spanId}`;

/**
 * Prefer explicit failures over SDK finish reasons and exception events.
 * @param span - Completed AI SDK span.
 * @returns An error status, or `undefined` if the span has no failure signal.
 */
const getSpanError = (span: ReadableSpan): SpanStatus | undefined => {
  if (span.status.code === SpanStatusCode.ERROR) {
    return span.status;
  }

  const finishReasonKey = VercelAISemanticConventions.RESPONSE_FINISH_REASON;
  if (span.attributes[finishReasonKey] === "error") {
    return { code: SpanStatusCode.ERROR, message: `${finishReasonKey}=error` };
  }

  const finishReasons = span.attributes[ATTR_GEN_AI_RESPONSE_FINISH_REASONS];
  if (isArray(finishReasons) && finishReasons.some((reason) => reason === "error")) {
    return {
      code: SpanStatusCode.ERROR,
      message: `${ATTR_GEN_AI_RESPONSE_FINISH_REASONS} includes error`,
    };
  }

  if (span.events.some((event) => event.name === "exception")) {
    return { code: SpanStatusCode.ERROR, message: "exception" };
  }
  return undefined;
};

/**
 * Use the SDK operation label unless it would replace a framework's `ai.*`
 * wrapper name with a generic label such as `eve`.
 * @param span - Completed local AI root.
 */
const maybeRenameRootSpan = (span: ReadableSpan): void => {
  const operationName = span.attributes[VercelAISemanticConventions.OPERATION_NAME];
  if (!isString(operationName) || operationName.length === 0 || span.name === operationName) return;
  if (span.name.startsWith("ai.") && !operationName.startsWith("ai.")) return;

  // Span.updateName() ignores changes after end().
  Reflect.set(span, "name", operationName);
};

/**
 * Propagates AI failures within each local root. Re-rooted siblings can share
 * a trace ID without inheriting one another's errors. Ending a child frees its
 * tracking slot, and ending the root also releases any abandoned retries.
 */
export class TraceAggregateManager {
  /** Insertion order identifies the oldest root for eviction. */
  private readonly rootAggregates = new Map<string, RootAggregate>();
  /** Resolve a new child's local root through its still-tracked parent. */
  private readonly spanToRootKey = new Map<string, string>();
  /** Only exported spans may contribute error text. */
  private readonly spanFilter?: SpanFilter;
  /** Upper bound on retained local roots across all traces. */
  private readonly maxTrackedRoots: number;
  /** Mask the completed span before the filter sees it. */
  private readonly traceConfig?: TraceConfig;

  /**
   * Start with independent tracking state for one span processor.
   * @param options - Export filter, root limit, and resolved trace configuration.
   */
  constructor(options?: TraceAggregateManagerOptions) {
    this.spanFilter = options?.spanFilter;
    this.maxTrackedRoots = options?.maxTrackedRoots ?? DEFAULT_MAX_TRACKED_ROOTS;
    this.traceConfig = options?.traceConfig;
  }

  /** Number of unfinished local roots still eligible for error propagation. */
  get size(): number {
    return this.rootAggregates.size;
  }

  /** Number of outstanding lookups, including roots and abandoned children. */
  get trackedSpanCount(): number {
    return this.spanToRootKey.size;
  }

  /**
   * Register a local root or attach a child while its parent is tracked and
   * the root has capacity. Untracked children are still converted at export.
   * @param span - Newly started span after optional reparenting.
   */
  onStart(span: Span): void {
    const spanContext = span.spanContext();
    const spanKey = makeSpanKey(spanContext);
    const parentSpanId = getParentSpanId(span);

    if (isUndefined(parentSpanId)) {
      if (this.rootAggregates.size >= this.maxTrackedRoots) {
        const oldestKey = this.rootAggregates.keys().next().value;
        if (isDefined(oldestKey)) this.deleteRoot(oldestKey);
      }
      this.rootAggregates.set(spanKey, { spanKeys: new Set([spanKey]) });
      this.spanToRootKey.set(spanKey, spanKey);
      return;
    }

    const parentKey = makeSpanKey({ traceId: spanContext.traceId, spanId: parentSpanId });
    const rootKey = this.spanToRootKey.get(parentKey);
    if (isUndefined(rootKey)) return;
    const aggregate = this.rootAggregates.get(rootKey);
    if (isUndefined(aggregate) || aggregate.spanKeys.size >= MAX_SPANS_PER_ROOT) return;

    aggregate.spanKeys.add(spanKey);
    this.spanToRootKey.set(spanKey, rootKey);
  }

  /**
   * Release lookups on completion while retaining a child's failure on the root.
   * Explicit statuses take precedence over the aggregate and the default OK.
   * @param span - Ended span to convert and mask before export.
   */
  onEnd(span: ReadableSpan): void {
    // Masking may remove the last attribute that identifies an AI span.
    const isAISpan = isLikelyAISDKSpan(span);
    addOpenInferenceAttributesToSpan(span, this.traceConfig);

    const spanKey = makeSpanKey(span.spanContext());
    const isRootSpan = isUndefined(getParentSpanId(span));
    const rootKey = this.spanToRootKey.get(spanKey);
    const aggregate = isDefined(rootKey) ? this.rootAggregates.get(rootKey) : undefined;
    if (isDefined(rootKey) && isDefined(aggregate)) {
      if (isRootSpan) {
        this.deleteRoot(rootKey);
      } else {
        aggregate.spanKeys.delete(spanKey);
        this.spanToRootKey.delete(spanKey);
      }
    }

    if (!isAISpan) return;
    if (isDefined(aggregate) && isUndefined(aggregate.error?.message)) {
      const error = getSpanError(span);
      if (isDefined(error)) {
        const canShareMessage =
          isDefined(error.message) && shouldExportSpan({ span, spanFilter: this.spanFilter });
        aggregate.error = {
          code: SpanStatusCode.ERROR,
          message: canShareMessage ? error.message : undefined,
        };
      }
    }

    if (isRootSpan) {
      maybeRenameRootSpan(span);
      if (isUndefined(aggregate)) return;
    }
    if (span.status.code === SpanStatusCode.UNSET) {
      // The SDK ignores setStatus() after end(). Only the root inherits child errors.
      const error = isRootSpan ? aggregate?.error : undefined;
      Reflect.set(span, "status", error ?? { code: SpanStatusCode.OK });
    }
  }

  /** Discard unfinished traces when the processor flushes or shuts down. */
  clear(): void {
    this.rootAggregates.clear();
    this.spanToRootKey.clear();
  }

  /**
   * Release a finished or evicted root and all of its outstanding lookups.
   * @param rootKey - Trace-qualified span key identifying the local root.
   */
  private deleteRoot(rootKey: string): void {
    const aggregate = this.rootAggregates.get(rootKey);
    if (isUndefined(aggregate)) return;
    for (const spanKey of aggregate.spanKeys) {
      this.spanToRootKey.delete(spanKey);
    }
    this.rootAggregates.delete(rootKey);
  }
}
