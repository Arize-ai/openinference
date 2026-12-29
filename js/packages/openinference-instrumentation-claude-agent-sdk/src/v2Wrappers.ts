import type {
  SDKMessage,
  SDKResultMessage,
  SDKSession,
  SDKSessionOptions,
  SDKUserMessage,
} from "@anthropic-ai/claude-agent-sdk";
import type { Span } from "@opentelemetry/api";
import { context, SpanStatusCode, trace, TraceFlags } from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";

import type { OITracer } from "@arizeai/openinference-core";
import { isDefined } from "@arizeai/openinference-core";
import {
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import { ToolSpanTracker, mergeHooks } from "./hookInjector";
import {
  extractAssistantStopReason,
  extractInitAttributes,
  extractResultErrorAttributes,
  extractResultSuccessAttributes,
  formatPromptAttributes,
  getResultErrorMessage,
  isAssistantMessage,
  isResultErrorMessage,
  isResultSuccessMessage,
  isSystemInitMessage,
} from "./messageProcessor";

type CreateSessionFn = (options: SDKSessionOptions) => SDKSession;
type ResumeSessionFn = (sessionId: string, options: SDKSessionOptions) => SDKSession;
type PromptFn = (message: string, options: SDKSessionOptions) => Promise<SDKResultMessage>;

/**
 * Wraps the `unstable_v2_prompt()` function.
 * Creates a single AGENT span for the entire prompt -> result lifecycle.
 *
 * @param options.original - The original SDK `unstable_v2_prompt()` function
 * @param options.oiTracer - OITracer instance for creating spans
 * @returns A wrapped prompt function with identical signature
 */
export function wrapPrompt({
  original,
  oiTracer,
}: {
  original: PromptFn;
  oiTracer: OITracer;
}): PromptFn {
  return async function wrappedPrompt(
    message: string,
    options: SDKSessionOptions,
  ): Promise<SDKResultMessage> {
    const activeContext = context.active();
    if (isTracingSuppressed(activeContext)) {
      return original(message, options);
    }

    const inputAttrs = formatPromptAttributes(message);
    const toolTracker = new ToolSpanTracker(oiTracer);

    return oiTracer.startActiveSpan(
      `ClaudeAgent.prompt`,
      {
        attributes: {
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
          // Unlike query(), unstable_v2_prompt() never yields a system-init message,
          // so the model has to come from the caller-supplied options up front.
          ...(options?.model != null
            ? { [SemanticConventions.LLM_MODEL_NAME]: options.model }
            : {}),
          ...inputAttrs,
        },
      },
      async (span: Span) => {
        try {
          const modifiedOptions = mergeHooks({
            options,
            toolTracker,
            parentSpan: span,
          });
          const result = await original(message, modifiedOptions);

          // SDK versions before 0.2.31 expose stop_reason only on streamed
          // assistant messages. unstable_v2_prompt() returns only a result, so
          // the finish reason is unavailable for those versions.
          if (isResultSuccessMessage(result)) {
            span.setAttributes(extractResultSuccessAttributes(result));
          } else if (isResultErrorMessage(result)) {
            span.setAttributes(extractResultErrorAttributes(result));
          }
          const errorMessage = getResultErrorMessage(result);
          if (isDefined(errorMessage)) {
            span.setStatus({ code: SpanStatusCode.ERROR, message: errorMessage });
          } else if (isResultSuccessMessage(result)) {
            span.setStatus({ code: SpanStatusCode.OK });
          }

          toolTracker.endAllInFlight();
          span.end();
          return result;
        } catch (error) {
          toolTracker.endAllInFlight();
          if (error instanceof Error) {
            span.recordException(error);
            span.setStatus({
              code: SpanStatusCode.ERROR,
              message: error.message,
            });
          }
          span.end();
          throw error;
        }
      },
    );
  };
}

/**
 * Wraps `unstable_v2_createSession()` to return a proxied session
 * that instruments `send()` + `stream()` with AGENT and TOOL spans.
 *
 * @param options.original - The original SDK `unstable_v2_createSession()` function
 * @param options.oiTracer - OITracer instance for creating spans
 * @returns A wrapped createSession function that returns an instrumented session
 */
export function wrapCreateSession({
  original,
  oiTracer,
}: {
  original: CreateSessionFn;
  oiTracer: OITracer;
}): CreateSessionFn {
  return function wrappedCreateSession(options: SDKSessionOptions): SDKSession {
    const { session, delegatingTracker } = createInstrumentedSession(
      oiTracer,
      options,
      (modifiedOptions) => original(modifiedOptions),
    );
    return createSessionProxy(session, oiTracer, delegatingTracker);
  };
}

/**
 * Wraps `unstable_v2_resumeSession()` to return a proxied session.
 *
 * @param options.original - The original SDK `unstable_v2_resumeSession()` function
 * @param options.oiTracer - OITracer instance for creating spans
 * @returns A wrapped resumeSession function that returns an instrumented session
 */
export function wrapResumeSession({
  original,
  oiTracer,
}: {
  original: ResumeSessionFn;
  oiTracer: OITracer;
}): ResumeSessionFn {
  return function wrappedResumeSession(sessionId: string, options: SDKSessionOptions): SDKSession {
    const { session, delegatingTracker } = createInstrumentedSession(
      oiTracer,
      options,
      (modifiedOptions) => original(sessionId, modifiedOptions),
    );
    return createSessionProxy(session, oiTracer, delegatingTracker);
  };
}

/**
 * A delegating ToolSpanTracker that forwards calls to whichever
 * per-turn tracker is currently active and injects the correct
 * parent span context for tool spans.
 */
interface DelegatingTracker extends ToolSpanTracker {
  /** Update the delegate target and parent span for the current turn. */
  setDelegate(tracker: ToolSpanTracker, parentSpan: Span): void;
  /** Clear the delegate (falls back to no-op). */
  clearDelegate(): void;
}

class DelegatingToolSpanTracker extends ToolSpanTracker implements DelegatingTracker {
  private readonly fallbackTracker: ToolSpanTracker;
  private activeTracker: ToolSpanTracker;
  private currentParentSpan?: Span;

  constructor(oiTracer: OITracer) {
    super(oiTracer);
    this.fallbackTracker = new ToolSpanTracker(oiTracer);
    this.activeTracker = this.fallbackTracker;
  }

  setDelegate(tracker: ToolSpanTracker, parentSpan: Span): void {
    this.activeTracker = tracker;
    this.currentParentSpan = parentSpan;
  }

  clearDelegate(): void {
    this.activeTracker = this.fallbackTracker;
    this.currentParentSpan = undefined;
  }

  override startToolSpan(
    toolName: string,
    toolInput: unknown,
    toolUseId: string,
    parentContext?: ReturnType<typeof context.active>,
  ): void {
    const parentCtx = this.currentParentSpan
      ? trace.setSpan(context.active(), this.currentParentSpan)
      : parentContext;
    this.activeTracker.startToolSpan(toolName, toolInput, toolUseId, parentCtx);
  }

  override endToolSpan(...args: Parameters<ToolSpanTracker["endToolSpan"]>): void {
    this.activeTracker.endToolSpan(...args);
  }

  override endToolSpanWithError(
    ...args: Parameters<ToolSpanTracker["endToolSpanWithError"]>
  ): void {
    this.activeTracker.endToolSpanWithError(...args);
  }

  override endAllInFlight(): void {
    this.activeTracker.endAllInFlight();
  }
}

/**
 * Creates a delegating ToolSpanTracker, merges hooks into session options,
 * and calls the factory to produce the real SDK session.
 *
 * The delegating tracker forwards tool span operations to whichever per-turn
 * tracker is set via `setDelegate()`, allowing hooks registered at session
 * creation to route to the correct per-turn parent span.
 */
function createInstrumentedSession(
  oiTracer: OITracer,
  options: SDKSessionOptions,
  factory: (modifiedOptions: SDKSessionOptions) => SDKSession,
): { session: SDKSession; delegatingTracker: DelegatingTracker } {
  // Forward hooks registered at session creation to the active turn tracker.
  const delegatingTracker = new DelegatingToolSpanTracker(oiTracer);

  // Create a non-recording sentinel span for hook registration.
  // The hooks themselves use the delegating tracker, so the sentinel is
  // only needed to satisfy the mergeHooks signature. Using a non-recording
  // span avoids polluting the exported trace with an internal-only span.
  const sentinelSpan = trace.wrapSpanContext({
    traceId: "0".repeat(32),
    spanId: "0".repeat(16),
    traceFlags: TraceFlags.NONE,
  });

  const modifiedOptions = mergeHooks({
    options,
    toolTracker: delegatingTracker,
    parentSpan: sentinelSpan,
  });

  const session = factory(modifiedOptions);
  return { session, delegatingTracker };
}

/**
 * Creates a Proxy around an SDKSession that:
 * - On `send(msg)`: Starts a per-turn AGENT span
 * - On `stream()`: Wraps the generator to process messages and end the span
 * - On `close()`: Ends any in-flight span
 *
 * **Hook injection:** Tool hooks are injected at session creation time via
 * `createInstrumentedSession`. Because the tracker and parent span change per
 * turn, the hooks use a delegating tracker whose target is updated on each
 * `send()`.
 *
 * **Sequential assumption:** The SDK's session API is inherently sequential —
 * `send()` queues a message and `stream()` drains it. Concurrent `send()`/`stream()`
 * calls on the same session are not supported by the SDK. The `currentTurnSpan` and
 * `currentToolTracker` shared state is therefore safe without synchronization.
 */
function createSessionProxy(
  session: SDKSession,
  oiTracer: OITracer,
  delegatingTracker: DelegatingTracker,
): SDKSession {
  let currentTurnSpan: Span | undefined;
  let currentToolTracker: ToolSpanTracker | undefined;
  let hasError = false;

  return new Proxy(session, {
    get(target, prop, receiver) {
      if (prop === "send") {
        return async function wrappedSend(message: string | SDKUserMessage): Promise<void> {
          const activeContext = context.active();
          if (isTracingSuppressed(activeContext)) {
            return target.send(message);
          }

          // End any previous turn span
          if (currentTurnSpan) {
            currentToolTracker?.endAllInFlight();
            if (!hasError) {
              currentTurnSpan.setStatus({ code: SpanStatusCode.OK });
            }
            currentTurnSpan.end();
          }

          hasError = false;
          const inputAttrs = formatPromptAttributes(message);
          currentToolTracker = new ToolSpanTracker(oiTracer);

          currentTurnSpan = oiTracer.startSpan(`ClaudeAgent.turn`, {
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
              ...inputAttrs,
            },
          });

          delegatingTracker.setDelegate(currentToolTracker, currentTurnSpan);

          try {
            return await target.send(message);
          } catch (error) {
            currentToolTracker?.endAllInFlight();
            if (error instanceof Error) {
              currentTurnSpan.recordException(error);
              currentTurnSpan.setStatus({
                code: SpanStatusCode.ERROR,
                message: error.message,
              });
            }
            currentTurnSpan.end();
            currentTurnSpan = undefined;
            currentToolTracker = undefined;
            delegatingTracker.clearDelegate();
            throw error;
          }
        };
      }

      if (prop === "stream") {
        return function wrappedStream(): AsyncGenerator<SDKMessage, void> {
          const innerGen = target.stream();
          const span = currentTurnSpan;
          const toolTracker = currentToolTracker;

          if (!span) {
            return innerGen;
          }

          const parentContext = trace.setSpan(context.active(), span);

          async function* wrappedGenerator(): AsyncGenerator<SDKMessage, void> {
            let spanEnded = false;
            try {
              for await (const msg of innerGen) {
                processSessionMessage(msg, span!);
                if (isDefined(getResultErrorMessage(msg))) {
                  hasError = true;
                }
                yield msg;
              }
              // Stream completed normally
              toolTracker?.endAllInFlight();
              if (!hasError) {
                span!.setStatus({ code: SpanStatusCode.OK });
              }
              span!.end();
              spanEnded = true;
              currentTurnSpan = undefined;
              currentToolTracker = undefined;
              delegatingTracker.clearDelegate();
            } catch (error) {
              toolTracker?.endAllInFlight();
              if (error instanceof Error) {
                span!.recordException(error);
                span!.setStatus({
                  code: SpanStatusCode.ERROR,
                  message: error.message,
                });
              }
              span!.end();
              spanEnded = true;
              currentTurnSpan = undefined;
              currentToolTracker = undefined;
              delegatingTracker.clearDelegate();
              throw error;
            } finally {
              // Handle early termination (break / return())
              if (!spanEnded && span) {
                toolTracker?.endAllInFlight();
                if (!hasError) {
                  span.setStatus({ code: SpanStatusCode.OK });
                }
                span.end();
                currentTurnSpan = undefined;
                currentToolTracker = undefined;
                delegatingTracker.clearDelegate();
              }
            }
          }

          // Calling an async generator only creates it; its body runs on each
          // next()/return()/throw(). Run every step inside the turn context so
          // SDK work done while iterating is parented on ClaudeAgent.turn.
          const generator = wrappedGenerator();
          const next = generator.next.bind(generator);
          const returnFn = generator.return.bind(generator);
          const throwFn = generator.throw.bind(generator);
          generator.next = (...args) => context.with(parentContext, () => next(...args));
          generator.return = (value) => context.with(parentContext, () => returnFn(value));
          generator.throw = (error) => context.with(parentContext, () => throwFn(error));
          return generator;
        };
      }

      if (prop === "close") {
        return function wrappedClose(): void {
          if (currentTurnSpan) {
            currentToolTracker?.endAllInFlight();
            if (!hasError) {
              currentTurnSpan.setStatus({ code: SpanStatusCode.OK });
            }
            currentTurnSpan.end();
            currentTurnSpan = undefined;
            currentToolTracker = undefined;
            delegatingTracker.clearDelegate();
          }
          return target.close();
        };
      }

      return Reflect.get(target, prop, receiver);
    },
  });
}

/**
 * Processes a message from the V2 session stream, setting span attributes.
 */
function processSessionMessage(msg: SDKMessage, span: Span): void {
  if (isAssistantMessage(msg)) {
    const stopReason = extractAssistantStopReason(msg);
    if (stopReason != null) {
      span.setAttribute(SemanticConventions.LLM_FINISH_REASON, stopReason);
    }
  } else if (isSystemInitMessage(msg)) {
    const { sessionId, model } = extractInitAttributes(msg);
    span.setAttributes({
      [SemanticConventions.SESSION_ID]: sessionId,
      [SemanticConventions.LLM_MODEL_NAME]: model,
    });
  } else if (isResultSuccessMessage(msg)) {
    span.setAttributes(extractResultSuccessAttributes(msg));
  } else if (isResultErrorMessage(msg)) {
    span.setAttributes(extractResultErrorAttributes(msg));
  }

  const errorMessage = getResultErrorMessage(msg);
  if (isDefined(errorMessage)) {
    span.setStatus({ code: SpanStatusCode.ERROR, message: errorMessage });
  }
}
