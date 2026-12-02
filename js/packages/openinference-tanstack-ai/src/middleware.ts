import { context, SpanKind, SpanStatusCode, trace } from "@opentelemetry/api";
import type { Context } from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";
import {
  EventType,
  type ChatMiddleware,
  type ChatMiddlewareConfig,
  type ChatMiddlewareContext,
  type FetchWrapper,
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
  OITracer,
  safelyJSONStringify,
} from "@arizeai/openinference-core";
import type { OISpan } from "@arizeai/openinference-core";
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
import type { OpenInferenceTanStackAIMiddlewareOptions, RequestState } from "./types";
import {
  getChunkSubagentRunId,
  getErrorMessage,
  isServerTool,
  runSafely,
  toRecord,
} from "./utils";
import { VERSION } from "./version";

/** The span status message of an LLM span that the next model call replaced. */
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
 * Ends every open TOOL span of a run as failed. Used when the run stops
 * before TanStack reports the tool results.
 *
 * @param params - The run and the failure message.
 * @param params.state - The run whose TOOL spans are ended.
 * @param params.message - The span status message.
 */
function endToolSpansWithError({ state, message }: { state: RequestState; message: string }) {
  state.toolSpans.forEach((span) => {
    span.setStatus({ code: SpanStatusCode.ERROR, message });
    span.end();
  });
  state.toolSpans.clear();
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
    "tanstack.ai.run.id": ctx.runId,
    "tanstack.ai.thread.id": ctx.threadId,
    ...(isDefined(ctx.parentRunId) ? { "tanstack.ai.parent_run.id": ctx.parentRunId } : {}),
    ...(isDefined(ctx.subagentRunId) ? { "tanstack.ai.subagent_run.id": ctx.subagentRunId } : {}),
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
 * field of the tool. A tool call with no open TOOL span runs unchanged.
 *
 * @param params - The tool and the run.
 * @param params.tool - A server tool of the run.
 * @param params.state - The run, which holds the open TOOL spans.
 */
function getTracedTool({
  tool,
  state,
}: {
  tool: TanStackTool & { execute: NonNullable<TanStackTool["execute"]> };
  state: RequestState;
}): TanStackTool {
  const cached = state.tracedTools.get(tool);
  if (isDefined(cached)) {
    return cached;
  }
  const originalExecute = tool.execute;
  const tracedTool: TanStackTool = {
    ...tool,
    execute: (...args: Parameters<typeof originalExecute>) => {
      const toolCallId = args[1]?.toolCallId;
      const toolSpan = isDefined(toolCallId) ? state.toolSpans.get(toolCallId) : undefined;
      if (!isDefined(toolSpan)) {
        return originalExecute.apply(tool, args);
      }
      return context.with(trace.setSpan(context.active(), toolSpan), () =>
        originalExecute.apply(tool, args),
      );
    },
  };
  state.tracedTools.set(tool, tracedTool);
  state.tracedToolCopies.add(tracedTool);
  return tracedTool;
}

/**
 * Replaces the server tools of a model call with traced copies.
 *
 * @param params - The config and the run.
 * @param params.config - The resolved config of the model call.
 * @param params.state - The run.
 * @returns The new tool list, or `undefined` when no tool needed a copy.
 */
function getTracedTools({
  config,
  state,
}: {
  config: ChatMiddlewareConfig;
  state: RequestState;
}): TanStackTool[] | undefined {
  let hasNewCopy = false;
  const tools = config.tools.map((tool) => {
    if (!isServerTool(tool) || state.tracedToolCopies.has(tool)) {
      return tool;
    }
    hasNewCopy = true;
    return getTracedTool({ tool, state });
  });
  return hasNewCopy ? tools : undefined;
}

/**
 * Builds a fetch wrapper that sends the model request with the LLM span
 * active, so HTTP client spans nest under the LLM span.
 *
 * @param span - The LLM span of the model call.
 */
function getLLMFetchWrapper(span: OISpan): FetchWrapper {
  return (next) =>
    (...args: Parameters<typeof fetch>) =>
      context.with(trace.setSpan(context.active(), span), () => next(...args));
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
}): OISpan {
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
        "tanstack.ai.iteration": ctx.iteration,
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
    trace.setSpan(context.active(), state.agentSpan),
  );
  state.currentLLMSpan = { span, outputText: "", outputToolCalls: new Map() };
  return span;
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
      if (isDefined(toolCall?.function)) {
        toolCall.function.arguments = `${toolCall.function.arguments ?? ""}${chunk.delta}`;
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
      const errorMessage = chunk.error?.message ?? chunk.message;
      llmState.span.recordException(new Error(errorMessage));
      llmState.outcome = { errorMessage };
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
 * TOOL spans are active while the tool runs and LLM spans are active while
 * the model request is sent, so spans created there nest correctly. A child
 * agent that runs `chat()` inside a tool with this middleware nests under that
 * tool's span.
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
            toolSpans: new Map(),
            llmSpanCount: 0,
            tracedTools: new WeakMap(),
            tracedToolCopies: new WeakSet(),
          });
        },
      });
    },

    onConfig(ctx, config) {
      return runSafely({
        hookName: "onConfig",
        run: (): Partial<ChatMiddlewareConfig> | undefined => {
          const state = requestStates.get(ctx);
          if (!isDefined(state)) {
            return undefined;
          }
          const tools = getTracedTools({ config, state });
          const isModelCall = ctx.phase === "beforeModel" || ctx.phase === "structuredOutput";
          if (!isModelCall) {
            return isDefined(tools) ? { tools } : undefined;
          }
          const llmSpan = startLLMSpan({ oiTracer, state, ctx, config });
          return {
            ...(isDefined(tools) ? { tools } : {}),
            wrapFetch: getLLMFetchWrapper(llmSpan),
          };
        },
      });
    },

    onChunk(ctx, chunk) {
      runSafely({
        hookName: "onChunk",
        run: () => {
          const state = requestStates.get(ctx);
          const isChildChunk = getChunkSubagentRunId(chunk) !== ctx.subagentRunId;
          if (!isDefined(state) || isChildChunk) {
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
            trace.setSpan(context.active(), state.agentSpan),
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
          endToolSpansWithError({ state, message: "The run finished before the tool returned" });
          const { agentSpan } = state;
          if (info.content.length > 0) {
            agentSpan.setAttributes(getOutputAttributes(info.content));
          }
          agentSpan.setAttribute("tanstack.ai.duration_ms", info.duration);
          agentSpan.setStatus({ code: SpanStatusCode.OK });
          agentSpan.end();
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
          endToolSpansWithError({ state, message });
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
          const message = getErrorMessage({ error: info.error, fallback: "TanStack AI run failed" });
          endCurrentLLMSpan({ state, status: { code: SpanStatusCode.ERROR, message } });
          endToolSpansWithError({ state, message });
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
