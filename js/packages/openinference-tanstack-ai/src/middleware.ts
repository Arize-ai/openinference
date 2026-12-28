import { context, SpanKind, SpanStatusCode, trace } from "@opentelemetry/api";
import type { Context } from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";
import {
  EventType,
  type ChatMiddleware,
  type ChatMiddlewareConfig,
  type ChatMiddlewareContext,
  type StreamChunk,
  type Tool as TanStackTool,
} from "@tanstack/ai";

import {
  getAttributesFromContext,
  getInputAttributes,
  getLLMAttributes,
  getMetadataAttributes,
  getOutputAttributes,
  getToolAttributes,
  isDefined,
  isPresent,
  isString,
  OITracer,
  safelyJSONStringify,
} from "@arizeai/openinference-core";
import {
  MimeType,
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import {
  AGENT_SPAN_NAME,
  INSTRUMENTATION_NAME,
  LLM_SPAN_PREFIX,
  TOOL_SPAN_PREFIX,
} from "./constants";
import {
  getInputMessages,
  getInvocationParameters,
  getLLMInputValue,
  getLLMOutput,
  getSystemPromptText,
  toOpenInferenceMessage,
  toOpenInferenceTools,
  toTokenCount,
} from "./converters";
import type {
  OpenInferenceTanStackAIMiddlewareOptions,
  CurrentLLMSpanState,
  RequestState,
  TracedToolRegistry,
} from "./types";
import { getErrorMessage, isServerTool, runSafely, toRecord } from "./utils";
import { VERSION } from "./version";

/**
 * The span status message of an LLM span that the next model call replaced.
 * A call that another middleware retries with `ctx.retry()` ends with it:
 * TanStack drops the failed call's `RUN_ERROR` from the stream. Only an
 * `onModelError` hook sees that error, and registering one makes TanStack
 * hold back every model call's `RUN_STARTED`, so this middleware has none.
 */
const LLM_SPAN_NOT_FINISHED_MESSAGE = "The next model call started before this one finished";

/**
 * Ends the LLM span of the model call in progress, with its output, usage,
 * finish reason and status.
 *
 * When the call already reported how it ended (see
 * `CurrentLLMSpanState.outcome`), that outcome sets the status. Otherwise the
 * given status is used, for a call cut short by the end of the run.
 *
 * @param params - The run and the fallback status.
 * @param params.state - The run whose current LLM span is ended.
 * @param params.status - The span status of a call that did not report its end.
 */
function endCurrentLLMSpan({
  state,
  status,
}: {
  state: RequestState;
  status: { code: SpanStatusCode; message?: string };
}) {
  const llmState = state.currentLLMSpan;
  if (!isDefined(llmState)) {
    return;
  }
  state.currentLLMSpan = undefined;
  const { span } = llmState;

  const output = getLLMOutput(llmState);
  if (isDefined(output)) {
    span.setAttributes({
      ...getOutputAttributes({ value: output.value, mimeType: output.mimeType }),
      ...getLLMAttributes({ outputMessages: output.outputMessages }),
    });
  }
  if (isDefined(llmState.usage)) {
    span.setAttributes(getLLMAttributes({ tokenCount: toTokenCount(llmState.usage) }));
  }
  const { outcome } = llmState;
  if (isPresent(outcome?.finishReason)) {
    span.setAttribute(SemanticConventions.LLM_FINISH_REASON, outcome.finishReason);
  }

  if (isDefined(outcome?.errorMessage)) {
    span.setStatus({ code: SpanStatusCode.ERROR, message: outcome.errorMessage });
  } else if (isDefined(outcome)) {
    span.setStatus({ code: SpanStatusCode.OK });
  } else {
    span.setStatus(status);
  }
  span.end();
}

/**
 * Ends every open TOOL span of a run. Used when the run stops before
 * TanStack reports the tool results.
 *
 * @param params - The run and the status to end the spans with.
 * @param params.state - The run whose TOOL spans are ended.
 * @param params.status - The span status.
 */
function endOpenToolSpans({
  state,
  status,
}: {
  state: RequestState;
  status: { code: SpanStatusCode; message?: string };
}) {
  state.toolSpans.forEach((span) => {
    span.setStatus(status);
    span.end();
  });
  state.toolSpans.clear();
}

/**
 * Ends the spans of a run that paused at an interrupt, such as a tool call
 * waiting for approval.
 *
 * The last chunk of a paused run is a `RUN_FINISHED` with an `interrupt`
 * outcome, and the spans are ended at that chunk. TanStack versions before
 * 1.10 call no terminal hook after an `onInterruptBoundary` pause, so this is
 * the only place those spans end. From 1.10, `onFinish` runs after every
 * pause, but it would end a tool call that paused for input as an error;
 * here it ends with an unset status. Resuming starts a new `chat()` run, which
 * gets its own AGENT span. A model call that was opened but not sent before
 * the pause also ends with an unset status.
 *
 * @param params - The paused run.
 * @param params.state - The spans of the run.
 * @param params.ctx - The middleware context of the run.
 */
function endPausedRun({ state, ctx }: { state: RequestState; ctx: ChatMiddlewareContext }) {
  endCurrentLLMSpan({ state, status: { code: SpanStatusCode.UNSET } });
  endOpenToolSpans({ state, status: { code: SpanStatusCode.UNSET } });
  endAgentSpan({
    state,
    content: ctx.accumulatedContent,
    duration: Date.now() - state.startTime,
  });
}

/**
 * Ends the AGENT span of a run that finished or paused.
 *
 * @param params - The run and its result.
 * @param params.state - The spans of the run.
 * @param params.content - The text the run produced.
 * @param params.duration - How long the run took, in milliseconds.
 */
function endAgentSpan({
  state,
  content,
  duration,
}: {
  state: RequestState;
  content: string;
  duration: number;
}) {
  const { agentSpan } = state;
  if (content.length > 0) {
    agentSpan.setAttributes(getOutputAttributes(content));
  }
  agentSpan.setAttribute("tanstack.ai.duration_ms", duration);
  agentSpan.setStatus({ code: SpanStatusCode.OK });
  agentSpan.end();
}

/**
 * Records a failed model call on its LLM span: the exception event and the
 * error message the span ends with. A failed call usually reports its error
 * twice, as a `RUN_ERROR` chunk and then through `onError`. A call already
 * marked as failed is left as it is, so the exception is recorded once.
 *
 * @param params - The model call and its error.
 * @param params.llmState - The LLM span of the failed call.
 * @param params.error - The error the call failed with.
 */
function recordModelError({ llmState, error }: { llmState: CurrentLLMSpanState; error: Error }) {
  if (isDefined(llmState.outcome?.errorMessage)) {
    return;
  }
  llmState.span.recordException(error);
  llmState.outcome = { errorMessage: error.message };
}

/**
 * Builds the attributes of the AGENT span of a run.
 *
 * `session.id` is set from the TanStack `threadId`, unless the caller already
 * set a session id on the OpenInference context.
 *
 * @param params - The run.
 * @param params.ctx - The middleware context of the run.
 * @param params.activeContext - The OpenTelemetry context the run started in.
 */
function getAgentAttributes({
  ctx,
  activeContext,
}: {
  ctx: ChatMiddlewareContext;
  activeContext: Context;
}) {
  const input = safelyJSONStringify({
    systemPrompts: ctx.systemPrompts.map(getSystemPromptText),
    messages: ctx.messages.map(toOpenInferenceMessage),
  });
  const hasContextSession = isDefined(
    getAttributesFromContext(activeContext)[SemanticConventions.SESSION_ID],
  );
  return {
    [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
    ...(hasContextSession ? {} : { [SemanticConventions.SESSION_ID]: ctx.threadId }),
    ...(isDefined(ctx.subagentName) ? { [SemanticConventions.AGENT_NAME]: ctx.subagentName } : {}),
    "tanstack.ai.request.id": ctx.requestId,
    "tanstack.ai.stream.id": ctx.streamId,
    "tanstack.ai.source": ctx.source,
    "tanstack.ai.streaming": ctx.streaming,
    ...(isPresent(input) ? getInputAttributes({ value: input, mimeType: MimeType.JSON }) : {}),
    ...(isDefined(ctx.options) ? getMetadataAttributes(ctx.options) : {}),
  };
}

/**
 * Returns a copy of a server tool whose `execute` runs with the tool call's
 * TOOL span active.
 *
 * Without this, spans created inside the tool (an HTTP call, a database
 * query, a child agent's `chat()`) would attach to whatever context called
 * `chat()` instead of nesting under the TOOL span. The copy keeps every other
 * field of the tool. The TOOL span is looked up when the tool runs, so a copy
 * made before the run's AGENT span exists still works. A tool call with no
 * open TOOL span runs unchanged.
 *
 * @param params - The tool and where to find its spans.
 * @param params.tool - A server tool of the run.
 * @param params.registry - The run's traced copies.
 * @param params.getToolContext - Returns the run's context with the open TOOL span of a tool call.
 */
function getTracedTool({
  tool,
  registry,
  getToolContext,
}: {
  tool: TanStackTool & { execute: NonNullable<TanStackTool["execute"]> };
  registry: TracedToolRegistry;
  getToolContext: (toolCallId: string) => Context | undefined;
}): TanStackTool {
  const cached = registry.copies.get(tool);
  if (isDefined(cached)) {
    return cached;
  }
  const originalExecute = tool.execute;
  const tracedTool: TanStackTool = {
    ...tool,
    execute: (...args: Parameters<typeof originalExecute>) => {
      const toolCallId = args[1]?.toolCallId;
      const toolContext = isDefined(toolCallId) ? getToolContext(toolCallId) : undefined;
      if (!isDefined(toolContext)) {
        return originalExecute.apply(tool, args);
      }
      return context.with(toolContext, () => originalExecute.apply(tool, args));
    },
  };
  registry.copies.set(tool, tracedTool);
  registry.copySet.add(tracedTool);
  return tracedTool;
}

/**
 * Replaces the server tools of a run with traced copies.
 *
 * @param params - The config and where to find the tool spans.
 * @param params.config - The resolved config of the run or model call.
 * @param params.registry - The run's traced copies.
 * @param params.getToolContext - Returns the run's context with the open TOOL span of a tool call.
 * @returns The new tool list, or `undefined` when no tool needed a copy.
 */
function getTracedTools({
  config,
  registry,
  getToolContext,
}: {
  config: ChatMiddlewareConfig;
  registry: TracedToolRegistry;
  getToolContext: (toolCallId: string) => Context | undefined;
}): TanStackTool[] | undefined {
  let hasNewCopy = false;
  const tools = config.tools.map((tool) => {
    if (!isServerTool(tool) || registry.copySet.has(tool)) {
      return tool;
    }
    hasNewCopy = true;
    return getTracedTool({ tool, registry, getToolContext });
  });
  return hasNewCopy ? tools : undefined;
}

/**
 * Starts the LLM span of a model call. Ends the previous model call's span
 * first if TanStack never reported its end.
 *
 * @param params - The run, its middleware context and the call config.
 * @param params.oiTracer - The tracer that creates the span.
 * @param params.state - The run.
 * @param params.ctx - The middleware context of the run.
 * @param params.config - The resolved config of the model call.
 */
function startLLMSpan({
  oiTracer,
  state,
  ctx,
  config,
}: {
  oiTracer: OITracer;
  state: RequestState;
  ctx: ChatMiddlewareContext;
  config: ChatMiddlewareConfig;
}): void {
  endCurrentLLMSpan({
    state,
    status: { code: SpanStatusCode.ERROR, message: LLM_SPAN_NOT_FINISHED_MESSAGE },
  });

  const inputMessages = getInputMessages(config);
  const tools = toOpenInferenceTools(config.tools);
  const invocationParameters = getInvocationParameters(config);
  const inputValue = getLLMInputValue({ inputMessages, tools, invocationParameters });
  state.llmSpanCount += 1;

  const span = oiTracer.startSpan(
    `${LLM_SPAN_PREFIX}${state.llmSpanCount}`,
    {
      kind: SpanKind.CLIENT,
      attributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        ...(isDefined(inputValue)
          ? getInputAttributes({ value: inputValue, mimeType: MimeType.JSON })
          : {}),
        ...getLLMAttributes({
          provider: ctx.provider,
          system: ctx.provider,
          modelName: ctx.model,
          requestModelName: ctx.model,
          invocationParameters,
          inputMessages,
          tools,
        }),
      },
    },
    trace.setSpan(state.runContext, state.agentSpan),
  );
  state.currentLLMSpan = { span, outputText: "", outputToolCalls: new Map() };
}

/**
 * Records one stream chunk of the run's own model call on its LLM span.
 *
 * `RUN_FINISHED` and `RUN_ERROR` only record the outcome: the span is ended
 * by `onUsage`, the next model call, a tool call or the end of the run.
 *
 * @param params - The run and the chunk.
 * @param params.state - The run.
 * @param params.chunk - A chunk of the run itself (not of a child agent).
 */
function recordChunk({ state, chunk }: { state: RequestState; chunk: StreamChunk }) {
  const llmState = state.currentLLMSpan;
  if (!isDefined(llmState)) {
    return;
  }
  switch (chunk.type) {
    case EventType.TEXT_MESSAGE_CONTENT: {
      llmState.outputText += chunk.delta;
      break;
    }
    case "TOOL_CALL_START": {
      llmState.outputToolCalls.set(chunk.toolCallId, {
        id: chunk.toolCallId,
        function: { name: chunk.toolCallName, arguments: "" },
      });
      break;
    }
    case EventType.TOOL_CALL_ARGS: {
      const toolCall = llmState.outputToolCalls.get(chunk.toolCallId);
      const streamedArguments = toolCall?.function?.arguments;
      if (isDefined(toolCall?.function) && isString(streamedArguments)) {
        toolCall.function.arguments = streamedArguments + chunk.delta;
      }
      break;
    }
    case "TOOL_CALL_END": {
      const toolCall = llmState.outputToolCalls.get(chunk.toolCallId);
      const parsedArguments = isDefined(chunk.input) ? safelyJSONStringify(chunk.input) : null;
      if (isDefined(toolCall?.function) && isPresent(parsedArguments)) {
        toolCall.function.arguments = parsedArguments;
      }
      break;
    }
    case EventType.RUN_FINISHED: {
      if (isDefined(chunk.model)) {
        llmState.span.setAttribute(SemanticConventions.LLM_RESPONSE_MODEL_NAME, chunk.model);
      }
      llmState.outcome = { finishReason: chunk.finishReason };
      break;
    }
    case EventType.RUN_ERROR: {
      recordModelError({ llmState, error: new Error(chunk.error?.message ?? chunk.message) });
      break;
    }
  }
}

/**
 * Creates a TanStack AI chat middleware that traces each `chat()` run as
 * OpenInference spans:
 *
 * - one AGENT span for the run,
 * - one LLM span per model call, with the input messages (including tool
 *   calls and tool results), tool definitions, output text and tool calls,
 *   token counts and finish reason,
 * - one TOOL span per server tool call, with arguments and result.
 *
 * TOOL spans are active while the tool runs, so spans created inside a tool
 * nest under it. A child agent that runs `chat()` inside a tool with this
 * middleware nests under that tool's span.
 *
 * Errors inside the middleware are reported with `diag.warn` and never fail
 * the run.
 *
 * @param options - The tracer and trace config to use.
 * @example
 * ```ts
 * import { chat } from "@tanstack/ai";
 * import { openInferenceMiddleware } from "@arizeai/openinference-tanstack-ai";
 *
 * const stream = chat({
 *   adapter,
 *   threadId: conversationId,
 *   messages,
 *   middleware: [openInferenceMiddleware()],
 * });
 * ```
 */
export function openInferenceMiddleware({
  tracer,
  traceConfig,
}: OpenInferenceTanStackAIMiddlewareOptions = {}): ChatMiddleware {
  const oiTracer = new OITracer({
    tracer: tracer ?? trace.getTracer(INSTRUMENTATION_NAME, VERSION),
    traceConfig,
  });
  /** The traced runs. A run started with tracing suppressed has no entry. */
  const requestStates = new WeakMap<ChatMiddlewareContext, RequestState>();
  /**
   * The traced tool copies of each run. Kept apart from `requestStates`
   * because the tools are first wrapped in the `init` config, before
   * `onStart` creates the run's state.
   */
  const toolRegistries = new WeakMap<ChatMiddlewareContext, TracedToolRegistry>();

  /**
   * Returns the traced tool copies of a run, creating the registry on first use.
   *
   * @param ctx - The middleware context of the run.
   */
  const getToolRegistry = (ctx: ChatMiddlewareContext): TracedToolRegistry => {
    const existing = toolRegistries.get(ctx);
    if (isDefined(existing)) {
      return existing;
    }
    const registry: TracedToolRegistry = { copies: new WeakMap(), copySet: new WeakSet() };
    toolRegistries.set(ctx, registry);
    return registry;
  };

  return {
    name: INSTRUMENTATION_NAME,

    onStart(ctx) {
      runSafely({
        hookName: "onStart",
        run: () => {
          const activeContext = context.active();
          if (isTracingSuppressed(activeContext)) {
            return;
          }
          const agentSpan = oiTracer.startSpan(
            AGENT_SPAN_NAME,
            {
              kind: SpanKind.INTERNAL,
              attributes: getAgentAttributes({ ctx, activeContext }),
            },
            activeContext,
          );
          requestStates.set(ctx, {
            agentSpan,
            runContext: activeContext,
            toolSpans: new Map(),
            llmSpanCount: 0,
            startTime: Date.now(),
          });
        },
      });
    },

    onConfig(ctx, config) {
      return runSafely({
        hookName: "onConfig",
        run: (): Partial<ChatMiddlewareConfig> | undefined => {
          const state = requestStates.get(ctx);
          // `init` runs before `onStart`. Wrapping the tools here covers tool
          // calls resumed from the conversation, which run before any model call.
          const isTracedRun = isDefined(state) || ctx.phase === "init";
          if (!isTracedRun || isTracingSuppressed(state?.runContext ?? context.active())) {
            return undefined;
          }
          const tools = getTracedTools({
            config,
            registry: getToolRegistry(ctx),
            getToolContext: (toolCallId) => {
              const runState = requestStates.get(ctx);
              const toolSpan = runState?.toolSpans.get(toolCallId);
              return isDefined(runState) && isDefined(toolSpan)
                ? trace.setSpan(runState.runContext, toolSpan)
                : undefined;
            },
          });
          const isModelCall = ctx.phase === "beforeModel" || ctx.phase === "structuredOutput";
          if (isModelCall && isDefined(state)) {
            startLLMSpan({ oiTracer, state, ctx, config });
          }
          return isDefined(tools) ? { tools } : undefined;
        },
      });
    },

    onChunk(ctx, chunk) {
      runSafely({
        hookName: "onChunk",
        run: () => {
          const state = requestStates.get(ctx);
          if (!isDefined(state)) {
            return;
          }
          const isPause =
            chunk.type === EventType.RUN_FINISHED && chunk.outcome?.type === "interrupt";
          if (isPause) {
            requestStates.delete(ctx);
            endPausedRun({ state, ctx });
            return;
          }
          recordChunk({ state, chunk });
        },
      });
    },

    onUsage(ctx, usage) {
      runSafely({
        hookName: "onUsage",
        run: () => {
          const state = requestStates.get(ctx);
          const llmState = state?.currentLLMSpan;
          if (!isDefined(state) || !isDefined(llmState)) {
            return;
          }
          llmState.usage = usage;
          if (isDefined(llmState.outcome)) {
            endCurrentLLMSpan({ state, status: { code: SpanStatusCode.OK } });
          }
        },
      });
    },

    onBeforeToolCall(ctx, hookCtx) {
      runSafely({
        hookName: "onBeforeToolCall",
        run: () => {
          const state = requestStates.get(ctx);
          if (!isDefined(state)) {
            return;
          }
          if (isDefined(state.currentLLMSpan?.outcome)) {
            endCurrentLLMSpan({ state, status: { code: SpanStatusCode.OK } });
          }
          if (!isServerTool(hookCtx.tool)) {
            return;
          }
          const serializedInput = safelyJSONStringify(hookCtx.args);
          const toolSpan = oiTracer.startSpan(
            `${TOOL_SPAN_PREFIX}${hookCtx.toolName}`,
            {
              kind: SpanKind.INTERNAL,
              attributes: {
                [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
                [SemanticConventions.TOOL_CALL_ID]: hookCtx.toolCallId,
                ...getToolAttributes({
                  name: hookCtx.toolName,
                  description: hookCtx.tool.description,
                  parameters: toRecord(hookCtx.args),
                }),
                ...(isPresent(serializedInput)
                  ? getInputAttributes({ value: serializedInput, mimeType: MimeType.JSON })
                  : {}),
              },
            },
            trace.setSpan(state.runContext, state.agentSpan),
          );
          state.toolSpans.set(hookCtx.toolCallId, toolSpan);
        },
      });
    },

    onAfterToolCall(ctx, info) {
      runSafely({
        hookName: "onAfterToolCall",
        run: () => {
          const state = requestStates.get(ctx);
          const toolSpan = state?.toolSpans.get(info.toolCallId);
          if (!isDefined(state) || !isDefined(toolSpan)) {
            return;
          }
          state.toolSpans.delete(info.toolCallId);
          toolSpan.setAttribute("tanstack.ai.tool.duration_ms", info.duration);
          if (info.ok) {
            const serializedOutput = safelyJSONStringify(info.result);
            if (isPresent(serializedOutput)) {
              toolSpan.setAttributes(
                getOutputAttributes({ value: serializedOutput, mimeType: MimeType.JSON }),
              );
            }
            toolSpan.setStatus({ code: SpanStatusCode.OK });
          } else {
            const message = getErrorMessage({ error: info.error, fallback: "Tool call failed" });
            if (info.error instanceof Error) {
              toolSpan.recordException(info.error);
            }
            toolSpan.setStatus({ code: SpanStatusCode.ERROR, message });
          }
          toolSpan.end();
        },
      });
    },

    onFinish(ctx, info) {
      runSafely({
        hookName: "onFinish",
        run: () => {
          const state = requestStates.get(ctx);
          if (!isDefined(state)) {
            return;
          }
          requestStates.delete(ctx);
          endCurrentLLMSpan({ state, status: { code: SpanStatusCode.OK } });
          endOpenToolSpans({
            state,
            status: {
              code: SpanStatusCode.ERROR,
              message: "The run finished before the tool returned",
            },
          });
          endAgentSpan({ state, content: info.content, duration: info.duration });
        },
      });
    },

    onAbort(ctx, info) {
      runSafely({
        hookName: "onAbort",
        run: () => {
          const state = requestStates.get(ctx);
          if (!isDefined(state)) {
            return;
          }
          requestStates.delete(ctx);
          const message = info.reason ?? "TanStack AI run aborted";
          endCurrentLLMSpan({ state, status: { code: SpanStatusCode.ERROR, message } });
          endOpenToolSpans({ state, status: { code: SpanStatusCode.ERROR, message } });
          const { agentSpan } = state;
          agentSpan.setAttributes({
            "tanstack.ai.abort.reason": info.reason ?? "",
            "tanstack.ai.duration_ms": info.duration,
          });
          agentSpan.setStatus({ code: SpanStatusCode.ERROR, message });
          agentSpan.end();
        },
      });
    },

    onError(ctx, info) {
      runSafely({
        hookName: "onError",
        run: () => {
          const state = requestStates.get(ctx);
          if (!isDefined(state)) {
            return;
          }
          requestStates.delete(ctx);
          const message = getErrorMessage({
            error: info.error,
            fallback: "TanStack AI run failed",
          });
          if (isDefined(state.currentLLMSpan) && info.error instanceof Error) {
            recordModelError({ llmState: state.currentLLMSpan, error: info.error });
          }
          endCurrentLLMSpan({ state, status: { code: SpanStatusCode.ERROR, message } });
          endOpenToolSpans({ state, status: { code: SpanStatusCode.ERROR, message } });
          const { agentSpan } = state;
          if (info.error instanceof Error) {
            agentSpan.recordException(info.error);
          }
          agentSpan.setAttribute("tanstack.ai.duration_ms", info.duration);
          agentSpan.setStatus({ code: SpanStatusCode.ERROR, message });
          agentSpan.end();
        },
      });
    },
  };
}
