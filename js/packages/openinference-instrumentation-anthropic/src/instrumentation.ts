import type Anthropic from "@anthropic-ai/sdk";
import type { APIPromise } from "@anthropic-ai/sdk";
import type { Stream } from "@anthropic-ai/sdk/streaming";
import type { Attributes, Span, Tracer, TracerProvider } from "@opentelemetry/api";
import {
  context,
  diag,
  INVALID_SPAN_CONTEXT,
  SpanKind,
  SpanStatusCode,
  trace,
} from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";
import type {
  InstrumentationConfig,
  InstrumentationModuleDefinition,
} from "@opentelemetry/instrumentation";
import {
  InstrumentationBase,
  InstrumentationNodeModuleDefinition,
  safeExecuteInTheMiddle,
} from "@opentelemetry/instrumentation";

import type {
  Metadata,
  SpanOutput,
  TraceConfig,
  TraceConfigOptions,
} from "@arizeai/openinference-core";
import {
  generateTraceConfig,
  REDACTED_VALUE,
  getInputAttributes,
  getMetadata,
  getMetadataAttributes,
  getOutputAttributes,
  getToolAttributes,
  isRecord,
  isString,
  OITracer,
  safelyJSONStringify,
} from "@arizeai/openinference-core";
import {
  LLMProvider,
  LLMSystem,
  MimeType,
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

// oxlint-disable-next-line typescript/prefer-ts-expect-error
// @ts-ignore - No version file until build
import { VERSION } from "./version";

const MODULE_NAME = "@anthropic-ai/sdk";

const INSTRUMENTATION_NAME = "@arizeai/openinference-instrumentation-anthropic";

/**
 * The name of the span of a `beta.messages.toolRunner()` run. The Python
 * instrumentation has no tool runner span yet; this follows the naming
 * proposed for it in PR #3531 (`beta.messages.tool_runner`).
 */
const TOOL_RUNNER_SPAN_NAME = "beta.messages.tool_runner";

type MessageCreateParams =
  | Parameters<typeof Anthropic.Messages.prototype.create>[0]
  | Parameters<typeof Anthropic.Beta.Messages.prototype.create>[0];
/** The params of a request with messages: a messages create or a token count */
type MessageRequestParams =
  | MessageCreateParams
  | Parameters<typeof Anthropic.Messages.prototype.countTokens>[0]
  | Parameters<typeof Anthropic.Beta.Messages.prototype.countTokens>[0];
type TokensCount =
  | Anthropic.Messages.MessageTokensCount
  | Anthropic.Beta.Messages.BetaMessageTokensCount;
type ToolRunnerParams = Parameters<typeof Anthropic.Beta.Messages.prototype.toolRunner>[0];
type ToolRunner = ReturnType<typeof Anthropic.Beta.Messages.prototype.toolRunner>;
type RunnableTool = Extract<ToolRunnerParams["tools"][number], { parse: unknown }>;
type MessageParam = Anthropic.Messages.MessageParam | Anthropic.Beta.Messages.BetaMessageParam;
type ToolResultBlockParam =
  | Anthropic.Messages.ToolResultBlockParam
  | Anthropic.Beta.Messages.BetaToolResultBlockParam;
type Message = Anthropic.Messages.Message | Anthropic.Beta.Messages.BetaMessage;
type ContentBlock = Anthropic.Messages.ContentBlock | Anthropic.Beta.Messages.BetaContentBlock;
type ContentBlockParam =
  | Anthropic.Messages.ContentBlockParam
  | Anthropic.Beta.Messages.BetaContentBlockParam;
type ToolUseContentBlock = Extract<
  ContentBlock | ContentBlockParam,
  { type: "tool_use" | "server_tool_use" | "mcp_tool_use" }
>;
type ImageBlockParam =
  | Anthropic.Messages.ImageBlockParam
  | Anthropic.Beta.Messages.BetaImageBlockParam;
type ToolDefinition = NonNullable<MessageRequestParams["tools"]>[number];
/**
 * The parts of a message the output attributes are read from, shared by a
 * parsed message and one rebuilt from a stream.
 */
type OutputMessage = Pick<Message, "role"> & { content: ContentBlock[] };
type RawMessageStreamEvent =
  | Anthropic.Messages.RawMessageStreamEvent
  | Anthropic.Beta.Messages.BetaRawMessageStreamEvent;
type MessageUsage =
  | Anthropic.Messages.Usage
  | Anthropic.Messages.MessageDeltaUsage
  | Anthropic.Beta.Messages.BetaUsage
  | Anthropic.Beta.Messages.BetaMessageDeltaUsage
  | Anthropic.Beta.Messages.BetaFallbackMessageIterationUsage;
type MessageUsageCounts = Partial<
  Pick<
    MessageUsage,
    "input_tokens" | "output_tokens" | "cache_creation_input_tokens" | "cache_read_input_tokens"
  >
>;
type AnthropicModuleWithOptionalBeta = Omit<typeof Anthropic, "Beta"> & {
  Beta?: { Messages?: typeof Anthropic.Beta.Messages };
};

/**
 * Resolves the Anthropic namespace and its optional `Beta.Messages` from a
 * module export, unwrapping the ES-module default. `patch` and `unpatch` must
 * agree on the object they (un)wrap, so they share this one resolution.
 */
function resolveAnthropicModule(moduleExports: typeof Anthropic) {
  const anthropicModule =
    (moduleExports as typeof Anthropic & { default?: typeof Anthropic }).default || moduleExports;
  return {
    anthropicModule,
    betaMessages: (anthropicModule as AnthropicModuleWithOptionalBeta).Beta?.Messages,
  };
}

/**
 * Flag to check if the anthropic module has been patched
 * Note: This is a fallback in case the module is made immutable (e.x. Deno, webpack, etc.)
 */
let _isOpenInferencePatched = false;

/**
 * The Anthropic classes that have already been patched, tracked by identity.
 * The SDK ships separate CJS and ESM builds with separate class objects, so a
 * module-global boolean cannot guard them independently: whichever build was
 * patched first would block the other one forever (#3557). A Set is
 * scoped to the object, and needs no write to the module, so it also keeps
 * the double-patch guard working when the module is immutable (e.g. Deno,
 * webpack) and the `openInferencePatched` property cannot be set. Entries
 * are removed when their wrappers are removed, so the Set does not retain
 * unpatched SDK builds.
 */
const _patchedModules = new Set<object>();

/**
 * function to check if instrumentation is enabled / disabled
 */
export function isPatched() {
  return _isOpenInferencePatched;
}

/**
 * Resolves the execution context for the current span
 * If tracing is suppressed, the span is dropped and the current context is returned
 * @param span
 */
function getExecContext(span: Span) {
  const activeContext = context.active();
  const suppressTracing = isTracingSuppressed(activeContext);
  const execContext = suppressTracing ? trace.setSpan(context.active(), span) : activeContext;
  // Drop the span from the context
  if (suppressTracing) {
    trace.deleteSpan(activeContext);
  }
  return execContext;
}

/**
 * An auto instrumentation class for Anthropic that creates {@link https://github.com/Arize-ai/openinference/blob/main/spec/attributes/semantic-conventions.md|OpenInference} Compliant spans for the Anthropic API
 * @param instrumentationConfig The config for the instrumentation @see {@link InstrumentationConfig}
 * @param traceConfig The OpenInference trace configuration. Can be used to mask or redact sensitive information on spans. @see {@link TraceConfigOptions}
 */
export class AnthropicInstrumentation extends InstrumentationBase<typeof Anthropic> {
  /**
   * Whether the instrumentation is on. {@link AnthropicInstrumentation.enable} sets it to
   * `true` and {@link AnthropicInstrumentation.disable} sets it to `false`.
   *
   * Do not give this field a default value. `InstrumentationBase` calls
   * `enable()` from its constructor, which sets the field to `true`. A default
   * such as `= false` is applied after that call and would reset the field, so
   * `isEnabled()` would return `false` for a new, enabled instrumentor.
   * Keep `declare` as well: without it, TypeScript can emit the field as
   * `undefined`, which resets it in the same way. Until `enable()` runs, the
   * field is `undefined` and `isEnabled()` returns `false`.
   */
  declare private openInferenceEnabled?: boolean;
  private oiTracer: OITracer;
  private tracerProvider?: TracerProvider;
  private traceConfig?: TraceConfigOptions;
  /** The trace config with its defaults and environment variables applied */
  private resolvedTraceConfig: TraceConfig = generateTraceConfig({});
  private readonly patchedModuleExports = new Map<
    typeof Anthropic,
    typeof Anthropic & { openInferencePatched?: boolean }
  >();

  constructor({
    instrumentationConfig,
    traceConfig,
    tracerProvider,
  }: {
    /**
     * The config for the instrumentation
     * @see {@link InstrumentationConfig}
     */
    instrumentationConfig?: InstrumentationConfig;
    /**
     * The OpenInference trace configuration. Can be used to mask or redact sensitive information on spans.
     * @see {@link TraceConfigOptions}
     */
    traceConfig?: TraceConfigOptions;
    /**
     * An optional custom trace provider to be used for tracing. If not provided, a tracer will be created using the global tracer provider.
     * This is useful if you want to use a non-global tracer provider.
     *
     * @see {@link TracerProvider}
     */
    tracerProvider?: TracerProvider;
  } = {}) {
    super(INSTRUMENTATION_NAME, VERSION, Object.assign({}, instrumentationConfig));
    this.tracerProvider = tracerProvider;
    this.traceConfig = traceConfig;
    this.resolvedTraceConfig = generateTraceConfig(traceConfig ?? {});
    this.oiTracer = new OITracer({
      tracer: this.tracerProvider?.getTracer(INSTRUMENTATION_NAME, VERSION) ?? this.tracer,
      traceConfig,
    });
  }

  protected init(): InstrumentationModuleDefinition<typeof Anthropic> {
    const module = new InstrumentationNodeModuleDefinition<typeof Anthropic>(
      "@anthropic-ai/sdk",
      ["*"], // Try accepting any version
      this.patch.bind(this),
      this.unpatch.bind(this),
    );
    return module;
  }

  /**
   * Turns the instrumentation on.
   *
   * In Node.js this runs `InstrumentationBase.enable()`, which patches the SDK
   * when it is loaded with `require`. In browser bundles, such as web apps and
   * Electron renderer processes, `InstrumentationBase` has no `enable()` and
   * calls this method from its constructor; there this only records that the
   * instrumentation is on. In a browser bundle, patch the SDK with
   * {@link AnthropicInstrumentation.manuallyInstrument}.
   */
  enable(): void {
    super.enable?.();
    this.openInferenceEnabled = true;
  }

  /**
   * Manually instruments the Anthropic module. This is needed when the module is not loaded via require (commonjs)
   * @param {Anthropic} module
   */
  manuallyInstrument(module: typeof Anthropic) {
    diag.debug(`Manually instrumenting ${MODULE_NAME}`);
    this.patch(module);
  }

  disable(): void {
    // InstrumentationBase has no disable() in browser bundles.
    super.disable?.();
    this.openInferenceEnabled = false;
    for (const moduleExports of [...this.patchedModuleExports.values()]) {
      this.unpatch(moduleExports);
    }
  }

  /**
   * Reports whether the instrumentation is on. It is on after construction,
   * unless `instrumentationConfig.enabled` is `false`, and until
   * {@link AnthropicInstrumentation.disable}. In browser bundles, `InstrumentationBase` has
   * no `isEnabled()`, so the instrumentor tracks the state itself, the same
   * way on every platform.
   *
   * @returns `true` between `enable()` and `disable()`.
   */
  isEnabled(): boolean {
    return this.openInferenceEnabled === true;
  }

  get tracer(): Tracer {
    if (this.tracerProvider) {
      return this.tracerProvider.getTracer(this.instrumentationName, this.instrumentationVersion);
    }
    return super.tracer;
  }

  setTracerProvider(tracerProvider: TracerProvider): void {
    super.setTracerProvider(tracerProvider);
    this.tracerProvider = tracerProvider;
    this.oiTracer = new OITracer({
      tracer: this.tracer,
      traceConfig: this.traceConfig,
    });
  }

  /**
   * Patches the Anthropic module
   */
  private patch(
    module: typeof Anthropic & { openInferencePatched?: boolean },
    moduleVersion?: string,
  ) {
    diag.debug(`Applying patch for ${MODULE_NAME}@${moduleVersion}`);

    if (module?.openInferencePatched) {
      return module;
    }

    const { anthropicModule, betaMessages } = resolveAnthropicModule(module);

    if (anthropicModule && _patchedModules.has(anthropicModule)) {
      return module;
    }

    if (!anthropicModule?.Messages?.prototype?.create) {
      diag.warn(`Cannot find Messages.prototype.create in ${MODULE_NAME}@${moduleVersion}`);
      return module;
    }

    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const instrumentation: AnthropicInstrumentation = this;

    // Patch stable and beta messages.create using the same span lifecycle.
    type MessagesCreateType = typeof anthropicModule.Messages.prototype.create;
    type BetaMessagesCreateType = typeof anthropicModule.Beta.Messages.prototype.create;
    type AnyMessagesCreateType = MessagesCreateType | BetaMessagesCreateType;

    const patchCreate =
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      <CreateType extends AnyMessagesCreateType>(original: CreateType): any => {
        return function patchedCreate(this: unknown, ...args: Parameters<CreateType>) {
          const body = args[0];
          const metadataSources: MetadataSources = {
            context: getMetadata(context.active()),
            requestToolCalls: safelyGetToolCallMetadata(body),
          };
          const span = instrumentation.oiTracer.startSpan(`Anthropic Messages`, {
            kind: SpanKind.INTERNAL,
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
              [SemanticConventions.LLM_SYSTEM]: LLMSystem.ANTHROPIC,
              [SemanticConventions.LLM_PROVIDER]: getAnthropicProvider(this),
              ...safelyGetAttributes(() =>
                getAnthropicRequestAttributes(body, instrumentation.resolvedTraceConfig),
              ),
            },
          });
          const [, options, ...rest] = args;
          const callArgs = [
            body,
            withSDKCallSpan(options, SDK_MESSAGES_CREATE_SPAN_NAME, span),
            ...rest,
          ];
          return traceAnthropicAPIPromise<Message | Stream<RawMessageStreamEvent>>({
            span,
            // oxlint-disable-next-line typescript/no-unsafe-type-assertion
            invoke: () => Reflect.apply(original, this, callArgs) as ReturnType<CreateType>,
            onResult: (result, { endSpan, recordError }) => {
              if (isAnthropicMessageResponse(result)) {
                // Record the results
                span.setAttributes(
                  safelyGetAttributes(() =>
                    getAnthropicResponseAttributes(
                      result,
                      metadataSources,
                      instrumentation.resolvedTraceConfig,
                    ),
                  ),
                );
                span.setStatus({ code: SpanStatusCode.OK });
                endSpan();
              } else if (isAnthropicStream(result)) {
                // Observe the events as the caller reads them, so the caller's
                // stream keeps its own iterator (break / abort still cancel the
                // request) and nothing is read ahead or buffered on its behalf.
                instrumentAnthropicStream({
                  stream: result,
                  span,
                  endSpan,
                  recordError,
                  metadataSources,
                  traceConfig: instrumentation.resolvedTraceConfig,
                });
              } else {
                endSpan();
              }
              return result;
            },
            onStreamResponse: (response, signal, { endSpan, recordError }) =>
              observeAnthropicResponseBody({
                response,
                signal,
                APIError: anthropicModule.APIError,
                observer: createAnthropicStreamObserver({
                  span,
                  endSpan,
                  recordError,
                  metadataSources,
                  traceConfig: instrumentation.resolvedTraceConfig,
                  signal,
                }),
              }),
          });
        };
      };

    this._wrap(anthropicModule.Messages.prototype, "create", patchCreate);
    if (betaMessages?.prototype?.create) {
      this._wrap(betaMessages.prototype, "create", patchCreate);
    } else {
      // Beta instrumentation is optional: the stable Messages patch still applies.
      diag.debug(`Cannot find Beta.Messages.prototype.create in ${MODULE_NAME}@${moduleVersion}`);
    }

    this.patchStreams(anthropicModule, betaMessages);

    // Patch stable and beta messages.countTokens: an LLM span with the
    // request and the counted tokens as its output.
    type CountTokensType =
      | typeof anthropicModule.Messages.prototype.countTokens
      | typeof anthropicModule.Beta.Messages.prototype.countTokens;
    const patchCountTokens = <CountType extends CountTokensType>(
      original: CountType,
    ): CountType => {
      const patched = function patchedCountTokens(this: unknown, ...args: Parameters<CountType>) {
        const body = args[0];
        const span = instrumentation.oiTracer.startSpan(`Anthropic Count Tokens`, {
          kind: SpanKind.INTERNAL,
          attributes: {
            [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
            [SemanticConventions.LLM_SYSTEM]: LLMSystem.ANTHROPIC,
            [SemanticConventions.LLM_PROVIDER]: getAnthropicProvider(this),
            ...safelyGetAttributes(() =>
              getAnthropicRequestAttributes(body, instrumentation.resolvedTraceConfig),
            ),
          },
        });
        const [, options, ...rest] = args;
        const callArgs = [
          body,
          withSDKCallSpan(options, SDK_MESSAGES_COUNT_TOKENS_SPAN_NAME, span),
          ...rest,
        ];
        return traceAnthropicAPIPromise<TokensCount>({
          span,
          // oxlint-disable-next-line typescript/no-unsafe-type-assertion
          invoke: () => Reflect.apply(original, this, callArgs) as PromiseLike<TokensCount>,
          onResult: (result, { endSpan }) => {
            span.setAttributes(
              safelyGetAttributes(() => getOutputAttributes(toJSONOutput(result))),
            );
            span.setStatus({ code: SpanStatusCode.OK });
            endSpan();
            return result;
          },
        });
      };
      return isPatchOf(original, patched) ? patched : original;
    };
    if (typeof anthropicModule.Messages.prototype.countTokens === "function") {
      this._wrap(anthropicModule.Messages.prototype, "countTokens", patchCountTokens);
    }
    if (betaMessages?.prototype?.countTokens) {
      this._wrap(betaMessages.prototype, "countTokens", patchCountTokens);
    }

    // Patch beta.messages.toolRunner: a CHAIN span for the run, parenting the
    // LLM span of each request and a TOOL span for each tool it runs.
    type ToolRunnerType = typeof anthropicModule.Beta.Messages.prototype.toolRunner;
    const patchToolRunner = (original: ToolRunnerType): ToolRunnerType => {
      const patched = function patchedToolRunner(
        this: unknown,
        ...args: Parameters<ToolRunnerType>
      ) {
        const [params, ...rest] = args;
        const tools = new RunnableToolTracer(instrumentation.oiTracer);
        const runner: ReturnType<ToolRunnerType> = Reflect.apply(original, this, [
          tools.traceParams(params),
          ...rest,
        ]);
        const provider = getAnthropicProvider(this);
        try {
          instrumentToolRunnerTools({ runner, tools });
        } catch (error) {
          diag.warn(`Failed to instrument a ${MODULE_NAME} tool runner's tools`, error);
        }
        // Instrumented on its own, so the run keeps its CHAIN span even when
        // the runner's tool methods could not be wrapped.
        try {
          instrumentToolRunner({
            runner,
            traceConfig: instrumentation.resolvedTraceConfig,
            // Started for each run, with the params as they are then.
            startRunSpan: () =>
              instrumentation.oiTracer.startSpan(TOOL_RUNNER_SPAN_NAME, {
                kind: SpanKind.INTERNAL,
                attributes: {
                  [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
                  [SemanticConventions.LLM_SYSTEM]: LLMSystem.ANTHROPIC,
                  [SemanticConventions.LLM_PROVIDER]: provider,
                  ...safelyGetAttributes(() => getInputAttributes(toJSONOutput(runner.params))),
                },
              }),
          });
        } catch (error) {
          diag.warn(`Failed to instrument a ${MODULE_NAME} tool runner`, error);
        }
        return runner;
      };
      return isPatchOf(original, patched) ? patched : original;
    };
    if (betaMessages?.prototype?.toolRunner) {
      this._wrap(betaMessages.prototype, "toolRunner", patchToolRunner);
    }

    _isOpenInferencePatched = true;
    _patchedModules.add(anthropicModule);
    this.patchedModuleExports.set(anthropicModule, module);
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      module.openInferencePatched = true;
    } catch (e) {
      diag.debug(`Failed to set ${MODULE_NAME} patched flag on the module`, e);
    }

    return module;
  }

  /**
   * Patches stable and beta messages.stream: the helper starts the SDK's span
   * of the call before it calls the patched create(), so it is handed the call
   * span that create() then gives the LLM span's context. Only an SDK with
   * spans of its own (0.134.0 and later) is patched.
   */
  private patchStreams(
    anthropicModule: ReturnType<typeof resolveAnthropicModule>["anthropicModule"],
    betaMessages: ReturnType<typeof resolveAnthropicModule>["betaMessages"],
  ) {
    type StreamType =
      | typeof anthropicModule.Messages.prototype.stream
      | typeof anthropicModule.Beta.Messages.prototype.stream;
    const patchStream = <AnyStreamType extends StreamType>(
      original: AnyStreamType,
    ): AnyStreamType => {
      const patched = function patchedStream(this: unknown, ...args: Parameters<AnyStreamType>) {
        const [body, options, ...rest] = args;
        if (isTracingSuppressed(context.active()) || hasSDKCallSpan(options)) {
          return Reflect.apply(original, this, args);
        }
        const call = makeSDKCallSpan(SDK_MESSAGES_CREATE_SPAN_NAME);
        return Reflect.apply(original, this, [body, { ...options, __span: call }, ...rest]);
      };
      return isPatchOf(original, patched) ? patched : original;
    };
    if (!startsOwnSpans(anthropicModule)) {
      return;
    }
    if (typeof anthropicModule.Messages.prototype.stream === "function") {
      this._wrap(anthropicModule.Messages.prototype, "stream", patchStream);
    }
    if (betaMessages?.prototype?.stream) {
      this._wrap(betaMessages.prototype, "stream", patchStream);
    }
  }

  /**
   * Un-patches the Anthropic module's messages API
   */
  private unpatch(
    moduleExports: typeof Anthropic & { openInferencePatched?: boolean },
    moduleVersion?: string,
  ) {
    diag.debug(`Removing patch for ${MODULE_NAME}@${moduleVersion}`);
    const { anthropicModule, betaMessages } = resolveAnthropicModule(moduleExports);
    this._unwrap(anthropicModule.Messages.prototype, "create");
    if (typeof anthropicModule.Messages.prototype.countTokens === "function") {
      this._unwrap(anthropicModule.Messages.prototype, "countTokens");
    }
    if (startsOwnSpans(anthropicModule)) {
      if (typeof anthropicModule.Messages.prototype.stream === "function") {
        this._unwrap(anthropicModule.Messages.prototype, "stream");
      }
      if (betaMessages?.prototype?.stream) {
        this._unwrap(betaMessages.prototype, "stream");
      }
    }
    if (betaMessages?.prototype?.create) {
      this._unwrap(betaMessages.prototype, "create");
    }
    if (betaMessages?.prototype?.countTokens) {
      this._unwrap(betaMessages.prototype, "countTokens");
    }
    if (betaMessages?.prototype?.toolRunner) {
      this._unwrap(betaMessages.prototype, "toolRunner");
    }

    // Keyed the same way patch() keys it, so a re-patch is possible after.
    _patchedModules.delete(anthropicModule);
    this.patchedModuleExports.delete(anthropicModule);
    _isOpenInferencePatched = _patchedModules.size > 0;
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      moduleExports.openInferencePatched = false;
    } catch (e) {
      diag.warn(`Failed to unset ${MODULE_NAME} patched flag on the module`, e);
    }
  }
}

/**
 * `@anthropic-ai/sdk` >= 0.134.0 starts a span of its own for each API call,
 * so a call traced here would have two spans for one model call, and the
 * SDK's span of a `messages.stream()` call would not be under the LLM span.
 *
 * An SDK method uses the call span it finds in its request options (`__span`)
 * instead of starting one; the SDK's stream helpers pass theirs to `create()`
 * that way. A traced call passes a non-recording span with the LLM span's
 * context there, which is what the SDK has when a sampler drops its span:
 * nothing is recorded, the request carries the LLM span's trace context if
 * the client propagates one, and HTTP instrumentation spans are children of
 * the LLM span. A client whose spans are disabled ignores the option, and so
 * does an SDK without spans of its own.
 */
interface SDKCallSpan {
  span: Span;
  name: string;
  startTime: number;
}

/** Whether the SDK's client starts spans of its own, which its `openTelemetry` option says. */
function startsOwnSpans(anthropicModule: typeof Anthropic): boolean {
  return "openTelemetry" in anthropicModule.prototype;
}

const SDK_MESSAGES_CREATE_SPAN_NAME = "anthropic.messages.create";
const SDK_MESSAGES_COUNT_TOKENS_SPAN_NAME = "anthropic.messages.count_tokens";

/** The call spans made here, which a later `create()` of the same call takes over. */
const sdkCallSpans = new WeakSet<object>();

function makeSDKCallSpan(name: string): SDKCallSpan {
  // The caller's context until the LLM span takes the call span over.
  const span = trace.wrapSpanContext(trace.getActiveSpan()?.spanContext() ?? INVALID_SPAN_CONTEXT);
  const call = { span, name, startTime: Date.now() };
  sdkCallSpans.add(call);
  return call;
}

function isSDKCallSpanMadeHere(value: unknown): value is SDKCallSpan {
  return typeof value === "object" && value !== null && sdkCallSpans.has(value);
}

function hasSDKCallSpan(options: object | undefined): boolean {
  return options !== undefined && Reflect.get(options, "__span") !== undefined;
}

function withoutSDKCallSpan<Options extends object>(options: Options | undefined) {
  if (options === undefined) {
    return options;
  }
  const copy = Object.assign({}, options);
  Reflect.deleteProperty(copy, "__span");
  return copy;
}

/**
 * The request options of a call traced by `llmSpan`, with a call span for the
 * SDK that has the LLM span's context. Options that have a call span made
 * elsewhere are left as they are.
 */
function withSDKCallSpan<Options extends object>(
  options: Options | undefined,
  name: string,
  llmSpan: Span,
): Options | undefined {
  try {
    const spanContext = llmSpan.spanContext();
    const existing: unknown = options === undefined ? undefined : Reflect.get(options, "__span");
    if (!trace.isSpanContextValid(spanContext)) {
      // No LLM span was recorded, e.g. the instrumentation's tracer provider
      // makes none, so the SDK starts its span as it would without us.
      return isSDKCallSpanMadeHere(existing) ? withoutSDKCallSpan(options) : options;
    }
    if (isSDKCallSpanMadeHere(existing)) {
      existing.span = trace.wrapSpanContext(spanContext);
      return options;
    }
    if (existing !== undefined) {
      return options;
    }
    const call = makeSDKCallSpan(name);
    call.span = trace.wrapSpanContext(spanContext);
    return Object.assign({}, options, { __span: call });
  } catch (error) {
    diag.debug(`Failed to give the ${MODULE_NAME} call the LLM span`, error);
    return options;
  }
}

/**
 * Ends a span at most once, and records an error on it before it ends.
 */
interface SpanLifecycle {
  endSpan: () => void;
  recordError: (error: unknown) => void;
}

/**
 * Calls an SDK method returning an `APIPromise` in the span's context, and
 * hands its parsed result to `onResult`, which records it and ends the span.
 *
 * The result stays an `APIPromise` (through `_thenUnwrap`) so `withResponse()`
 * and `asResponse()` keep working, which `client.messages.stream()` relies on.
 * A request failure is recorded without triggering the parse, and a caller
 * that takes the raw response ends the span, as nothing is parsed for it.
 *
 * `onStreamResponse` is given the response of a streaming request whose body
 * is parsed outside this promise, and returns whether it will end the span.
 */
function traceAnthropicAPIPromise<T>({
  span,
  invoke,
  onResult,
  onStreamResponse,
}: {
  span: Span;
  invoke: () => PromiseLike<T>;
  onResult: (result: T, lifecycle: SpanLifecycle) => T;
  onStreamResponse?: (
    response: Response,
    signal: AbortSignal | undefined,
    lifecycle: SpanLifecycle,
  ) => boolean;
}) {
  const execContext = getExecContext(span);
  // The span can be ended by the parse path, the asResponse() override, or
  // an error, so guard against ending it more than once.
  let spanEnded = false;
  const endSpan = () => {
    if (spanEnded) {
      return;
    }
    spanEnded = true;
    span.end();
  };
  const recordError = (error: unknown) => {
    if (spanEnded) {
      return;
    }
    recordSpanError(span, error);
    endSpan();
  };
  const lifecycle: SpanLifecycle = { endSpan, recordError };

  const execPromise = safeExecuteInTheMiddle(
    () => context.with(trace.setSpan(execContext, span), invoke),
    (error: Error | undefined) => {
      // Push the error to the span
      if (error) {
        recordError(error);
      }
    },
  );
  const handleResult = (result: T) => onResult(result, lifecycle);

  if (hasThenUnwrap(execPromise)) {
    const wrappedPromise = execPromise._thenUnwrap(handleResult);
    const rawResponse = wrappedPromise.asResponse.bind(wrappedPromise);

    // Record request failures without triggering parse (which would consume
    // the body). Covers the await/withResponse and asResponse paths.
    rawResponse().catch(recordError);

    // Wrap asResponse() itself so the span is finalized only when the caller
    // actually chooses the raw-response path. Those callers bypass parsing,
    // so no parsed output attributes are available.
    wrappedPromise.asResponse = async () => {
      const response = await rawResponse();
      span.setStatus({ code: SpanStatusCode.OK });
      endSpan();
      return response;
    };

    // withResponse() calls this.asResponse() internally; reimplement it
    // against the raw response so the override above doesn't end the span
    // before the result is recorded.
    wrappedPromise.withResponse = async () => {
      const [data, response] = await Promise.all([
        wrappedPromise.then((value) => value),
        rawResponse(),
      ]);
      return {
        data,
        response,
        request_id: response.headers.get("request-id"),
        workspace_id: response.headers.get("anthropic-workspace-id"),
      };
    };

    // SDK 1.x message threads (and `beta.messages.toolRunner()` on top of
    // them) read a streaming reply through `_responseProps()` and parse it on
    // a promise of their own, so the parse path above never runs for it. The
    // events are observed on the response body as that promise reads it.
    const rawResponseProps: unknown = Reflect.get(wrappedPromise, "_responseProps");
    if (typeof rawResponseProps === "function") {
      Reflect.set(wrappedPromise, "_responseProps", async () => {
        const props: unknown = await Reflect.apply(rawResponseProps, wrappedPromise, []);
        if (isStreamingResponseProps(props)) {
          const response: unknown = Reflect.get(Object(props), "response");
          const observed =
            isFetchResponse(response) &&
            onStreamResponse?.(response, getResponsePropsSignal(props), lifecycle);
          if (!observed) {
            endSpan();
          }
        }
        return props;
      });
    }

    return context.bind(execContext, wrappedPromise);
  }

  const wrappedPromise = Promise.resolve(execPromise)
    .then(handleResult)
    .catch((error: unknown) => {
      recordError(error);
      throw error;
    });
  return context.bind(execContext, wrappedPromise);
}

/**
 * Narrows a patched method to the type of the SDK method it replaces. A patch
 * takes the same arguments and returns what the original returns (through
 * `traceAnthropicAPIPromise` or the original call itself), which TypeScript
 * cannot check against the SDK's overloads.
 */
function isPatchOf<Method extends (...args: never[]) => unknown>(
  _original: Method,
  patched: unknown,
): patched is Method {
  return typeof patched === "function";
}

/** Whether the response props of an `APIPromise` belong to a streaming request. */
function isStreamingResponseProps(props: unknown): boolean {
  return isRecord(props) && isRecord(props.options) && props.options.stream === true;
}

/** The abort signal of the request whose response props these are. */
function getResponsePropsSignal(props: unknown): AbortSignal | undefined {
  const controller = isRecord(props) ? props.controller : undefined;
  const signal = isRecord(controller) ? controller.signal : undefined;
  return signal instanceof AbortSignal ? signal : undefined;
}

/**
 * Whether a value of the response props is a fetch `Response`, whose body the
 * SDK parses. A custom `fetch` may return any object of that shape, so this
 * checks the shape rather than the class.
 * @param value - the `response` of an `APIPromise`'s response props
 * @returns true when the value has a body, headers and a numeric status
 */
function isFetchResponse(value: unknown): value is Response {
  return (
    isRecord(value) && "body" in value && "headers" in value && typeof value.status === "number"
  );
}

/**
 * True when create() returned an APIPromise we can transform with _thenUnwrap.
 */
function hasThenUnwrap<T>(promise: PromiseLike<T>): promise is APIPromise<T> {
  return "_thenUnwrap" in promise && typeof promise._thenUnwrap === "function";
}

/**
 * Identifies the cloud serving a request from the client the patched resource
 * belongs to: the Bedrock (including Mantle), Vertex and Foundry SDK clients
 * reuse this SDK's `Messages` resource, so the same patch traces them.
 * Detected by class name (AWS / Google Cloud named clients included), and by
 * the fields the Bedrock and Vertex clients carry for when a bundler renames
 * classes.
 */
function getAnthropicProvider(resource: unknown): LLMProvider {
  try {
    const client: unknown =
      resource != null && typeof resource === "object" ? Reflect.get(resource, "_client") : null;
    if (client == null || typeof client !== "object") {
      return LLMProvider.ANTHROPIC;
    }
    const name = client.constructor?.name ?? "";
    if (/Bedrock|AWS/.test(name) || "awsRegion" in client) {
      return LLMProvider.AWS;
    }
    if (/Vertex|GoogleCloud/.test(name) || "projectId" in client) {
      return LLMProvider.GOOGLE;
    }
    if (/Foundry|Azure/.test(name)) {
      return LLMProvider.AZURE;
    }
  } catch (error) {
    diag.debug(`Failed to identify the ${MODULE_NAME} client's provider`, error);
  }
  return LLMProvider.ANTHROPIC;
}

/**
 * Runs an attribute extractor so that a malformed request or response can never
 * make the instrumentation throw into the caller's code. A failure costs the
 * attributes it would have produced, and is reported through `diag`.
 */
function safelyGetAttributes(getAttributes: () => Attributes): Attributes {
  try {
    return getAttributes();
  } catch (error) {
    diag.warn(`Failed to extract ${MODULE_NAME} span attributes`, error);
    return {};
  }
}

/**
 * Records an error on the span and sets its status, without ending it.
 */
function recordSpanError(span: Span, error: unknown) {
  if (error instanceof Error) {
    span.recordException(error);
    span.setStatus({ code: SpanStatusCode.ERROR, message: error.message });
  } else {
    span.recordException(String(error));
    span.setStatus({ code: SpanStatusCode.ERROR, message: String(error) });
  }
}

/**
 * Builds the request attributes of an Anthropic messages request.
 */
function getAnthropicRequestAttributes(
  body: MessageRequestParams,
  traceConfig: TraceConfig,
): Attributes {
  // The system prompt is input message 0, so it is left out of the invocation
  // parameters, which hideInputs does not hide.
  const { messages: _messages, system: _system, ...invocationParameters } = body;
  // Each part is extracted on its own, so a malformed message or tool costs
  // only its own attributes.
  const attributes: Attributes = {
    [SemanticConventions.LLM_MODEL_NAME]: body.model,
    [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model,
    ...safelyGetAttributes(() => getAnthropicInputMessagesAttributes(body, traceConfig)),
    ...safelyGetAttributes(() => getAnthropicToolsJSONSchema(body)),
  };
  Object.assign(attributes, getInputAttributes(toJSONOutput(body)));
  const invocationParametersJSON = safelyJSONStringify(invocationParameters);
  if (invocationParametersJSON != null) {
    attributes[SemanticConventions.LLM_INVOCATION_PARAMETERS] = invocationParametersJSON;
  }
  return attributes;
}

/**
 * Builds the response attributes of a non-streaming Anthropic message.
 */
function getAnthropicResponseAttributes(
  result: Message,
  metadataSources: MetadataSources,
  traceConfig: TraceConfig,
): Attributes {
  const attributes: Attributes = {
    // Override the model from the value sent by the server
    [SemanticConventions.LLM_MODEL_NAME]: result.model,
    [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: result.model,
    ...getAnthropicFinishReasonAttributes(result.stop_reason),
    ...getAnthropicOutputMessagesAttributes(result, traceConfig),
    ...getAnthropicUsageAttributes(result.usage ?? {}),
    ...getAnthropicReasoningTokenAttributes(result.usage ?? {}),
    ...getAnthropicMetadataAttributes({
      metadata: getAnthropicResponseMetadata(result, traceConfig, metadataSources.requestToolCalls),
      contextMetadata: metadataSources.context,
    }),
  };
  Object.assign(attributes, getOutputAttributes(toJSONOutput(result)));
  return attributes;
}

/**
 * Observes an Anthropic stream through the iterator its caller reads, and ends
 * the span when the caller is done with it:
 *
 * - read to the end: the span ends with status OK;
 * - left early (`break`, `return()`, `toReadableStream()` cancel) or aborted
 *   through `stream.controller`: the span ends with what was read so far and
 *   the status left unset, as the request did not run to completion;
 * - failed (a network error or an `error` event): the error is recorded on
 *   the span, which ends with status ERROR, and the error still reaches the
 *   caller.
 *
 * The SDK `Stream` builds every iterator it hands out (`for await`, `tee()`,
 * `toReadableStream()`) from its `iterator` factory, so wrapping that factory
 * observes all of them while leaving the stream's own controller, early-exit
 * abort and helpers untouched.
 */
function instrumentAnthropicStream({
  stream,
  span,
  endSpan,
  recordError,
  metadataSources,
  traceConfig,
}: {
  stream: Stream<RawMessageStreamEvent>;
  span: Span;
  endSpan: () => void;
  recordError: (error: unknown) => void;
  metadataSources: MetadataSources;
  traceConfig: TraceConfig;
}) {
  const observer = createAnthropicStreamObserver({
    span,
    endSpan,
    recordError,
    metadataSources,
    traceConfig,
    signal: stream.controller.signal,
  });

  // Only the first iterator is observed: the response can be read once, so a
  // later one only gets the SDK's "consumed stream" error, which belongs to
  // that caller and must not end the span while the first is still reading.
  let observing = false;
  const observeFirst = (iterator: AsyncIterator<RawMessageStreamEvent>) => {
    if (observing) {
      return iterator;
    }
    observing = true;
    return wrapAnthropicStreamIterator({ iterator, observer });
  };

  const iteratorFactory: unknown = Reflect.get(stream, "iterator");
  if (typeof iteratorFactory === "function") {
    Reflect.set(stream, "iterator", () =>
      observeFirst(getAsyncIterator(Reflect.apply(iteratorFactory, stream, []))),
    );
    return;
  }
  // Fall back to the async iterator protocol should the SDK stop building its
  // iterators from `iterator`.
  const asyncIterator = stream[Symbol.asyncIterator].bind(stream);
  Object.defineProperty(stream, Symbol.asyncIterator, {
    configurable: true,
    writable: true,
    value: () => observeFirst(asyncIterator()),
  });
}

/**
 * Narrows the value returned by the SDK stream's iterator factory.
 */
function getAsyncIterator(value: unknown): AsyncIterator<RawMessageStreamEvent> {
  if (isAsyncIterator(value)) {
    return value;
  }
  throw new TypeError(`${MODULE_NAME} stream iterator factory did not return an iterator`);
}

function isAsyncIterator(value: unknown): value is AsyncIterator<RawMessageStreamEvent> {
  return (
    value != null &&
    typeof value === "object" &&
    "next" in value &&
    typeof value.next === "function"
  );
}

/** Receives the events of a message stream and how the stream ended. */
interface AnthropicStreamObserver {
  /** Applies one stream event to the recorded state. */
  onEvent: (event: RawMessageStreamEvent) => void;
  /** The stream was read to its end: records the output and ends the span OK. */
  onDone: () => void;
  /** The stream was left early or aborted: records the output so far and ends the span. */
  onReturn: () => void;
  /** The stream failed: records the output so far and the error, and ends the span. */
  onError: (error: unknown) => void;
}

/**
 * Records the events of a stream on its LLM span and ends the span the way
 * `instrumentAnthropicStream` describes.
 * @param params.span - the LLM span of the request
 * @param params.endSpan - ends the span once, whichever path gets there first
 * @param params.recordError - records an error on the span and ends it
 * @param params.metadataSources - where the request's metadata comes from
 * @param params.traceConfig - the trace config that masks inputs and outputs
 * @param params.signal - the request's abort signal; an aborted stream that
 *   still reaches its end does not get an OK status
 * @returns the observer to report the stream's events to
 */
function createAnthropicStreamObserver({
  span,
  endSpan,
  recordError,
  metadataSources,
  traceConfig,
  signal,
}: {
  span: Span;
  endSpan: () => void;
  recordError: (error: unknown) => void;
  metadataSources: MetadataSources;
  traceConfig: TraceConfig;
  signal: AbortSignal | undefined;
}): AnthropicStreamObserver {
  const state = createAnthropicStreamState();
  const recordStreamAttributes = () => {
    span.setAttributes(
      safelyGetAttributes(() => getAnthropicStreamAttributes(state, metadataSources, traceConfig)),
    );
  };
  return {
    onEvent: (event) => {
      try {
        applyAnthropicStreamEvent({ chunk: event, state });
      } catch (error) {
        diag.warn(`Failed to record a ${MODULE_NAME} stream event`, error);
      }
    },
    onDone: () => {
      recordStreamAttributes();
      if (!signal?.aborted) {
        span.setStatus({ code: SpanStatusCode.OK });
      }
      endSpan();
    },
    onReturn: () => {
      recordStreamAttributes();
      endSpan();
    },
    onError: (error) => {
      recordStreamAttributes();
      recordError(error);
    },
  };
}

/** The server-sent events whose data the SDK's `Stream` yields as message stream events. */
const MESSAGE_STREAM_EVENTS = new Set([
  "message_start",
  "message_delta",
  "message_stop",
  "content_block_start",
  "content_block_delta",
  "content_block_stop",
]);

/**
 * Observes the server-sent events of a streaming response through its body,
 * for a reply the SDK parses into a `Stream` of its own (a message thread
 * turn). The body is replaced with one that reads the original only when its
 * reader asks for more, so nothing is read ahead, and:
 *
 * - read to the end: the observer is done;
 * - cancelled by its reader, or the request's signal aborts (whether or not
 *   the body is being read at the time): the observer returns early;
 * - failed, or sent an `error` event: the observer records the error, built
 *   the way the SDK builds the one it throws to the caller.
 *
 * @param params.response - the response of the streaming request
 * @param params.signal - the request's abort signal
 * @param params.APIError - the SDK's `APIError` class, when the module has one
 * @param params.observer - receives the events and the way the stream ended
 * @returns false when the body cannot be replaced (no body, an aborted
 *   request, or a response that cannot be changed), and nothing is observed
 */
function observeAnthropicResponseBody({
  response,
  signal,
  APIError,
  observer,
}: {
  response: Response;
  signal: AbortSignal | undefined;
  APIError: typeof Anthropic.APIError | undefined;
  observer: AnthropicStreamObserver;
}): boolean {
  const body = response.body;
  const ownBody = Object.getOwnPropertyDescriptor(response, "body");
  if (
    body == null ||
    body.locked ||
    signal?.aborted ||
    !Object.isExtensible(response) ||
    (ownBody != null && !ownBody.configurable)
  ) {
    return false;
  }
  let reader: ReadableStreamDefaultReader<Uint8Array>;
  try {
    reader = body.getReader();
  } catch (error) {
    diag.debug(`Failed to observe a ${MODULE_NAME} response body`, error);
    return false;
  }
  const decoder = new TextDecoder();
  let settled = false;
  const onAbort = () => settle(() => observer.onReturn());
  const settle = (report: () => void) => {
    if (!settled) {
      settled = true;
      signal?.removeEventListener("abort", onAbort);
      report();
    }
  };
  const parser = createServerSentEventParser((event, data) => {
    if (settled) {
      return;
    }
    if (event === "error") {
      settle(() =>
        observer.onError(createStreamEventError({ data, headers: response.headers, APIError })),
      );
      return;
    }
    if (event != null && MESSAGE_STREAM_EVENTS.has(event)) {
      const parsed = safelyJSONParse(data);
      if (isRawMessageStreamEvent(parsed)) {
        observer.onEvent(parsed);
      }
    }
  });
  const observed = new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        let result: Awaited<ReturnType<typeof reader.read>>;
        try {
          result = await reader.read();
        } catch (error) {
          // An abort has already settled through the signal.
          settle(() => observer.onError(error));
          throw error;
        }
        if (result.done) {
          parser.push(decoder.decode());
          parser.end();
          settle(() => observer.onDone());
          controller.close();
          return;
        }
        parser.push(decoder.decode(result.value, { stream: true }));
        controller.enqueue(result.value);
      },
      async cancel(reason) {
        settle(() => observer.onReturn());
        await reader.cancel(reason);
      },
    },
    // Read the original body only when the SDK reads this one.
    { highWaterMark: 0 },
  );
  try {
    Object.defineProperty(response, "body", { configurable: true, value: observed });
  } catch (error) {
    reader.releaseLock();
    diag.debug(`Failed to observe a ${MODULE_NAME} response body`, error);
    return false;
  }
  // The SDK can abort the request without reading or cancelling the body (a
  // thread does when a `connect` listener throws), so the signal settles too.
  signal?.addEventListener("abort", onAbort, { once: true });
  return true;
}

/**
 * Splits server-sent event text, given in pieces, into events the way the
 * SDK's decoder does: an event is dispatched on the blank line after it, so an
 * unterminated event at the end of the body is dropped, as the SDK drops it.
 * @param onEvent - called with the name (null when unnamed) and the data of
 *   each event
 * @returns `push` to add text and `end` to call at the end of the body
 */
function createServerSentEventParser(onEvent: (event: string | null, data: string) => void) {
  let buffer = "";
  let event: string | null = null;
  let data: string[] = [];
  const dispatch = () => {
    if (data.length > 0) {
      onEvent(event, data.join("\n"));
    }
    event = null;
    data = [];
  };
  const processLine = (line: string) => {
    if (line === "") {
      dispatch();
      return;
    }
    if (line.startsWith(":")) {
      return;
    }
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      event = value;
    } else if (field === "data") {
      data.push(value);
    }
  };
  return {
    push(text: string) {
      buffer += text;
      let match: RegExpExecArray | null;
      const lineEnd = /\r\n|\r|\n/g;
      let start = 0;
      while ((match = lineEnd.exec(buffer)) !== null) {
        // A "\r" at the end may be the first half of a "\r\n".
        if (match[0] === "\r" && match.index === buffer.length - 1) {
          break;
        }
        processLine(buffer.slice(start, match.index));
        start = match.index + match[0].length;
      }
      buffer = buffer.slice(start);
    },
    end() {
      if (buffer !== "") {
        processLine(buffer);
        buffer = "";
      }
    },
  };
}

/**
 * Parses JSON without throwing.
 * @param text - the JSON text
 * @returns the parsed value, or undefined when the text is not valid JSON
 */
function safelyJSONParse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

/**
 * Whether the data of a message stream event parsed into an event object.
 * The event types are not checked one by one: the stream state ignores types
 * it does not know, as the SDK's own accumulator does.
 * @param value - the parsed data of a server-sent event
 * @returns true when the value is an object with a string `type`
 */
function isRawMessageStreamEvent(value: unknown): value is RawMessageStreamEvent {
  return isRecord(value) && isString(value.type);
}

/**
 * Builds the error the SDK's `Stream` throws for an `error` event, so the span
 * records the same error as on `messages.create({ stream: true })`.
 * @param params.data - the data of the `error` event
 * @param params.headers - the headers of the response
 * @param params.APIError - the SDK's `APIError` class, when the module has one
 * @returns an `APIError` with the event's body, or a plain `Error` with the
 *   same message when the class is not available
 */
function createStreamEventError({
  data,
  headers,
  APIError,
}: {
  data: string;
  headers: Headers;
  APIError: typeof Anthropic.APIError | undefined;
}): Error {
  const body = safelyJSONParse(data) ?? data;
  if (typeof APIError === "function") {
    return new APIError(undefined, Object(body), undefined, headers);
  }
  return new Error(JSON.stringify(body));
}

/**
 * Wraps a stream iterator so that each event, the end of the stream, an early
 * return and a failure are reported to the observer. Calls are forwarded to the
 * SDK iterator unchanged, so its `return()` still aborts the HTTP request when
 * the caller leaves the loop early.
 */
function wrapAnthropicStreamIterator({
  iterator,
  observer,
}: {
  iterator: AsyncIterator<RawMessageStreamEvent>;
  observer: AnthropicStreamObserver;
}): AsyncIterator<RawMessageStreamEvent> {
  return {
    async next() {
      let result: IteratorResult<RawMessageStreamEvent>;
      try {
        result = await iterator.next();
      } catch (error) {
        observer.onError(error);
        throw error;
      }
      if (result.done) {
        observer.onDone();
      } else {
        observer.onEvent(result.value);
      }
      return result;
    },
    async return(value?: unknown) {
      try {
        const result: IteratorResult<RawMessageStreamEvent> = iterator.return
          ? await iterator.return(value)
          : { done: true, value };
        observer.onReturn();
        return result;
      } catch (error) {
        observer.onError(error);
        throw error;
      }
    },
  };
}

/**
 * type-guard that checks if the response is an Anthropic message response
 */
function isAnthropicMessageResponse(response: unknown): response is Message {
  return (
    response != null && typeof response === "object" && "content" in response && "role" in response
  );
}

/**
 * type-guard that checks if the response is an Anthropic stream
 */
function isAnthropicStream(response: unknown): response is Stream<RawMessageStreamEvent> {
  return response != null && typeof response === "object" && "tee" in response;
}

/**
 * Records the reason the model stopped generating tokens. `"refusal"` is the
 * signal that a safety classifier declined the request.
 *
 * @see https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
 */
function getAnthropicFinishReasonAttributes(stopReason: string | null | undefined): Attributes {
  if (stopReason == null) {
    return {};
  }
  return { [SemanticConventions.LLM_FINISH_REASON]: stopReason };
}

/**
 * Summarizes a server-side fallback handoff so the boundary is visible on the
 * span. Without this the block would occupy an index in the flattened
 * `message_contents` list while contributing no attributes, leaving a hole in
 * the list and dropping which model declined and why.
 *
 * @see https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#server-side-fallback
 */
function getAnthropicFallbackContentAttributes(
  prefix: string,
  block: Anthropic.Beta.Messages.BetaFallbackBlock | Anthropic.Beta.Messages.BetaFallbackBlockParam,
): Attributes {
  // The response block types `trigger` as a refusal trigger, but the param
  // variant echoed back on a later turn declares it `unknown` — the server
  // accepts and ignores any object there — so it has to be narrowed.
  const trigger: unknown = block.trigger;
  const category =
    typeof trigger === "object" && trigger !== null && "category" in trigger
      ? trigger.category
      : undefined;
  const reason = typeof category === "string" ? ` (refusal: ${category})` : "";
  return {
    [`${prefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`]: "fallback",
    [`${prefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`]: `${block.from?.model} -> ${block.to?.model}${reason}`,
  };
}

/**
 * Converts the body of an Anthropic messages request to LLM input messages
 */
function getAnthropicInputMessagesAttributes(
  body: MessageRequestParams,
  traceConfig: TraceConfig,
): Attributes {
  // The top-level system prompt is the first input message, ahead of the
  // conversation, so the prompt the model saw is recorded in order.
  // An empty system prompt is no message, as in the Python instrumentation.
  const system = body.system;
  const hasSystem =
    typeof system === "string" ? system !== "" : Array.isArray(system) && system.length > 0;
  const messages = Array.isArray(body.messages) ? body.messages : [];
  // Each message is mapped on its own, so a malformed one keeps its index
  // without dropping the others.
  const messagesAttributes = [
    ...(hasSystem && system != null
      ? [safelyGetAttributes(() => getAnthropicSystemMessageAttributes(system))]
      : []),
    ...messages.flatMap((message: MessageParam) =>
      safelyGetAttributesList(() => getAnthropicInputMessageListAttributes(message, traceConfig)),
    ),
  ];
  return messagesAttributes.reduce<Attributes>((acc, messageAttributes, index) => {
    const indexPrefix = `${SemanticConventions.LLM_INPUT_MESSAGES}.${index}.`;
    // Flatten the attributes on the index prefix
    for (const [key, value] of Object.entries(messageAttributes)) {
      acc[`${indexPrefix}${key}`] = value;
    }
    return acc;
  }, {});
}

/**
 * Like `safelyGetAttributes`, for a request message that maps to several
 * input messages. A malformed message still takes up one index.
 */
function safelyGetAttributesList(getAttributes: () => Attributes[]): Attributes[] {
  try {
    return getAttributes();
  } catch (error) {
    diag.warn(`Failed to extract ${MODULE_NAME} span attributes`, error);
    return [{}];
  }
}

/**
 * Maps one request message to its input messages. Each tool_result part
 * becomes its own message with role "tool", so several results in one
 * message are all kept. The API requires tool_result parts to lead a user
 * message, so the tool messages come before the rest of the message, which
 * keeps the original order.
 */
function getAnthropicInputMessageListAttributes(
  message: MessageParam,
  traceConfig: TraceConfig,
): Attributes[] {
  const content = message.content;
  if (!Array.isArray(content)) {
    return [getAnthropicInputMessageAttributes(message, traceConfig)];
  }
  const toolResultParts: ToolResultBlockParam[] = [];
  const remainingParts: ContentBlockParam[] = [];
  for (const part of content) {
    if (part != null && typeof part === "object" && part.type === "tool_result") {
      toolResultParts.push(part);
    } else {
      remainingParts.push(part);
    }
  }
  if (toolResultParts.length === 0) {
    return [getAnthropicInputMessageAttributes(message, traceConfig)];
  }
  const toolMessages = toolResultParts.map((part) =>
    getAnthropicToolResultMessageAttributes(part, traceConfig),
  );
  // A message made up only of tool_result parts is just the wrapper around
  // the tool messages, so it has no content of its own to record
  if (remainingParts.length === 0) {
    return toolMessages;
  }
  // Dropping the tool_result parts keeps the remaining content-part indices contiguous
  return [
    ...toolMessages,
    getAnthropicInputMessageAttributes(
      { role: message.role, content: remainingParts },
      traceConfig,
    ),
  ];
}

/**
 * Converts a tool_result part to an input message with the tool role.
 */
function getAnthropicToolResultMessageAttributes(
  part: ToolResultBlockParam,
  traceConfig: TraceConfig,
): Attributes {
  const attributes: Attributes = {
    [SemanticConventions.MESSAGE_ROLE]: "tool",
    [SemanticConventions.MESSAGE_TOOL_CALL_ID]: part.tool_use_id,
  };
  if (typeof part.content === "string") {
    attributes[SemanticConventions.MESSAGE_CONTENT] = part.content;
  } else if (Array.isArray(part.content)) {
    // Handle complex tool result content, with its base64 data redacted
    const contentJSON = getRedactedBlockJSON(part.content, traceConfig);
    if (contentJSON != null) {
      attributes[SemanticConventions.MESSAGE_CONTENT] = contentJSON;
    }
  }
  return attributes;
}

/**
 * Converts the top-level `system` request param, a string or a list of text
 * blocks, to a message with the system role.
 */
function getAnthropicSystemMessageAttributes(
  system: NonNullable<MessageRequestParams["system"]>,
): Attributes {
  const attributes: Attributes = { [SemanticConventions.MESSAGE_ROLE]: "system" };
  if (typeof system === "string") {
    attributes[SemanticConventions.MESSAGE_CONTENT] = system;
    return attributes;
  }
  system.forEach((block, index) => {
    const contentsIndexPrefix = `${SemanticConventions.MESSAGE_CONTENTS}.${index}.`;
    attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "text";
    attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = block.text;
  });
  return attributes;
}

/**
 * Lists the tools offered to the model at the end of a request's messages: the
 * `tools` param, plus the tools a beta request's `tool_addition` blocks define
 * inline, minus those its `tool_removal` blocks withdraw, in conversation
 * order. A compaction's `tool_changes`, which stand in for the compacted turns',
 * count too. A `tool_addition` that references a tool by name offers again a
 * tool that was removed, and a tool is listed once however often it is added.
 */
function getAnthropicToolDefinitions(body: MessageRequestParams): ToolDefinition[] {
  const tools: ToolDefinition[] = Array.isArray(body.tools) ? body.tools : [];
  // Maps keep insertion order, so offered lists the tools in the order offered.
  const offered = new Map<string, ToolDefinition>();
  tools.forEach((tool, index) => offered.set(getToolKey(tool, index), tool));
  const defined = new Map(offered);
  const apply = (change: AnthropicToolChange) => {
    if (change?.type === "tool_addition") {
      const tool = change.tool;
      if (tool?.type === "tool_definition") {
        if (tool.definition != null) {
          const key = getToolKey(tool.definition, defined.size);
          // Deleting first moves a redefined tool to the end.
          offered.delete(key);
          offered.set(key, tool.definition);
          defined.set(key, tool.definition);
        }
      } else {
        const key = getToolReferenceKey(tool);
        const definition = key != null ? defined.get(key) : undefined;
        if (key != null && definition != null && !offered.has(key)) {
          offered.set(key, definition);
        }
      }
    } else if (change?.type === "tool_removal") {
      const key = getToolReferenceKey(change.tool);
      if (key != null) {
        offered.delete(key);
      }
    }
  };
  const messages = Array.isArray(body.messages) ? body.messages : [];
  for (const message of messages) {
    if (!Array.isArray(message?.content)) {
      continue;
    }
    for (const part of message.content) {
      if (part?.type === "tool_addition" || part?.type === "tool_removal") {
        apply(part);
      } else if (part?.type === "compaction" && Array.isArray(part.tool_changes)) {
        // A compaction carries the tool changes of the turns it replaced.
        for (const change of part.tool_changes) {
          apply(change);
        }
      }
    }
  }
  return [...offered.values()];
}

type AnthropicToolChange =
  | Anthropic.Beta.Messages.BetaRequestToolAdditionBlock
  | Anthropic.Beta.Messages.BetaRequestToolRemovalBlock;

/**
 * Identifies a tool for the tool changes: an MCP toolset by its server, any
 * other tool by its name, and a tool with neither by its position.
 */
function getToolKey(tool: unknown, index: number): string {
  if (tool != null && typeof tool === "object") {
    if ("type" in tool && tool.type === "mcp_toolset" && "mcp_server_name" in tool) {
      return `mcp_toolset:${String(tool.mcp_server_name)}`;
    }
    if ("name" in tool && typeof tool.name === "string") {
      return `name:${tool.name}`;
    }
  }
  return `index:${index}`;
}

/**
 * The key of the tool a tool change references, as `getToolKey` gives it.
 */
function getToolReferenceKey(tool: AnthropicToolChange["tool"] | undefined): string | undefined {
  if (tool?.type === "tool_reference") {
    return `name:${tool.name}`;
  }
  if (tool?.type === "mcp_toolset_reference") {
    return `mcp_toolset:${tool.server_name}`;
  }
  return undefined;
}

/**
 * Converts each tool definition into the `llm.tools` attributes: its JSON
 * schema, plus the name and description the spec defines next to it. Built
 * here rather than with core's `getLLMAttributes({ tools })`, which records
 * only the JSON schema.
 */
function getAnthropicToolsJSONSchema(body: MessageRequestParams): Attributes {
  return getAnthropicToolDefinitions(body).reduce((acc: Attributes, tool, index) => {
    const toolPrefix = `${SemanticConventions.LLM_TOOLS}.${index}.`;
    if (tool == null || typeof tool !== "object") {
      return acc;
    }
    const toolJsonSchema = safelyJSONStringify(tool);
    if (toolJsonSchema) {
      acc[`${toolPrefix}${SemanticConventions.TOOL_JSON_SCHEMA}`] = toolJsonSchema;
    }
    if ("name" in tool && typeof tool.name === "string" && tool.name) {
      acc[`${toolPrefix}${SemanticConventions.TOOL_NAME}`] = tool.name;
    }
    if ("description" in tool && typeof tool.description === "string" && tool.description) {
      acc[`${toolPrefix}${SemanticConventions.TOOL_DESCRIPTION}`] = tool.description;
    }
    return acc;
  }, {});
}

function getAnthropicInputMessageAttributes(
  message: { role: MessageParam["role"]; content?: MessageParam["content"] | ContentBlockParam[] },
  traceConfig: TraceConfig,
): Attributes {
  const role = message.role;
  const attributes: Attributes = {
    [SemanticConventions.MESSAGE_ROLE]: role,
  };

  // Add the content based on type
  if (typeof message.content === "string") {
    attributes[SemanticConventions.MESSAGE_CONTENT] = message.content;
  } else if (Array.isArray(message.content)) {
    let toolIndex = 0;
    message.content.forEach((part, index) => {
      const contentsIndexPrefix = `${SemanticConventions.MESSAGE_CONTENTS}.${index}.`;
      if (part == null || typeof part !== "object") {
        return;
      }
      if (part.type === "tool_result") {
        // tool_result parts are recorded as their own tool messages by
        // getAnthropicInputMessageListAttributes, so they are skipped here
        return;
      }
      const block = getAnthropicContentBlockAttributes({
        block: part,
        contentPrefix: contentsIndexPrefix,
        toolCallPrefix: `${SemanticConventions.MESSAGE_TOOL_CALLS}.${toolIndex}.`,
        traceConfig,
      });
      Object.assign(attributes, block.attributes);
      if (block.isToolCall) {
        toolIndex++;
      }
    });
  }

  return attributes;
}

/**
 * Converts the Anthropic message result to LLM output attributes
 */
function getAnthropicOutputMessagesAttributes(
  message: OutputMessage,
  traceConfig: TraceConfig,
): Attributes {
  const attributes: Attributes = {};
  const indexPrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.`;

  attributes[`${indexPrefix}${SemanticConventions.MESSAGE_ROLE}`] = message.role;
  let toolIndex = 0;
  // Handle content array
  message.content.forEach((content, contentIndex) => {
    const block = getAnthropicContentBlockAttributes({
      block: content,
      contentPrefix: `${indexPrefix}${SemanticConventions.MESSAGE_CONTENTS}.${contentIndex}.`,
      toolCallPrefix: `${indexPrefix}${SemanticConventions.MESSAGE_TOOL_CALLS}.${toolIndex}.`,
      traceConfig,
    });
    Object.assign(attributes, block.attributes);
    if (block.isToolCall) {
      toolIndex++;
    }
  });

  return attributes;
}

/**
 * Maps one content block, of a request or of a response, to its
 * `message_content` attributes, and a tool call to its `message.tool_calls`
 * entry too. Server and MCP tool calls are recorded as tool calls, so every
 * call the model made is visible, whoever ran it.
 */
function getAnthropicContentBlockAttributes({
  block,
  contentPrefix,
  toolCallPrefix,
  traceConfig,
}: {
  block: ContentBlock | ContentBlockParam;
  contentPrefix: string;
  toolCallPrefix: string;
  traceConfig: TraceConfig;
}): { attributes: Attributes; isToolCall: boolean } {
  try {
    return mapAnthropicContentBlock({ block, contentPrefix, toolCallPrefix, traceConfig });
  } catch (error) {
    // A malformed block is recorded as its type and JSON, so it keeps its
    // index and the blocks after it are still mapped.
    diag.debug(`Failed to map a ${MODULE_NAME} content block`, error);
    return {
      attributes: safelyGetAttributes(() =>
        getAnthropicGenericContentAttributes(contentPrefix, block, traceConfig),
      ),
      isToolCall: false,
    };
  }
}

function mapAnthropicContentBlock({
  block,
  contentPrefix,
  toolCallPrefix,
  traceConfig,
}: {
  block: ContentBlock | ContentBlockParam;
  contentPrefix: string;
  toolCallPrefix: string;
  traceConfig: TraceConfig;
}): { attributes: Attributes; isToolCall: boolean } {
  if (isToolUseContentBlock(block)) {
    return {
      attributes: getAnthropicToolUseContentAttributes({ block, contentPrefix, toolCallPrefix }),
      isToolCall: true,
    };
  }
  const attributes: Attributes = {};
  if (block.type === "text") {
    attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "text";
    attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = block.text;
  } else if (block.type === "image" && block.source.type !== "file") {
    // A Files API image has no URL, so it takes the generic mapping below.
    Object.assign(attributes, getAnthropicImageContentAttributes(contentPrefix, block));
  } else if (block.type === "thinking") {
    attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "reasoning";
    attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = block.thinking;
    if (block.signature) {
      attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_SIGNATURE}`] =
        block.signature;
    }
  } else if (block.type === "redacted_thinking") {
    attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "reasoning";
    attributes[`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_DATA}`] = block.data;
  } else if (block.type === "fallback") {
    // On input, a prior turn's fallback boundary echoed back to the API
    Object.assign(attributes, getAnthropicFallbackContentAttributes(contentPrefix, block));
  } else {
    Object.assign(
      attributes,
      getAnthropicOtherContentAttributes(contentPrefix, block, traceConfig),
    );
  }
  return { attributes, isToolCall: false };
}

/**
 * Collects the response details that have no semantic convention of their
 * own, for the span's `metadata`:
 *
 * - `stop_details`: why the model stopped, e.g. the category of a refusal;
 * - `cache_miss_reason`: why the prompt cache was not read;
 * - `container_id`: the container a code execution tool ran in;
 * - `context_management_applied_edits`: the context edits applied to the request;
 * - `input_transformations`: the input blocks the API dropped or let through;
 * - `usage_iterations`: the usage of each sampling iteration. A compaction
 *   iteration's tokens are not part of the top-level usage, so they are not
 *   added to the token counts either;
 * - `server_tool_use`: the number of server tool requests by tool;
 * - `citations`: the citations of each text block, by content index;
 * - `mcp_server_names`: the MCP server of each `mcp_tool_use` call, by id;
 * - `tool_callers` and `toolset_names`: the caller (unless the default direct
 *   one) and toolset of each tool call, by id, from the request's messages and
 *   the response, whose entries win.
 */
function getAnthropicResponseMetadata(
  message: AnthropicResponseDetails,
  traceConfig: TraceConfig,
  requestToolCalls: ToolCallMetadata = createToolCallMetadata(),
): Metadata {
  const toolCalls = createToolCallMetadata();
  for (const block of message.content) {
    collectToolCallMetadata(block, toolCalls);
  }
  const toolCallers = { ...requestToolCalls.tool_callers, ...toolCalls.tool_callers };
  const toolsetNames = { ...requestToolCalls.toolset_names, ...toolCalls.toolset_names };
  return {
    ...getAnthropicContentMetadata(message, traceConfig),
    ...(Object.keys(toolCallers).length > 0 && { tool_callers: toolCallers }),
    ...(Object.keys(toolsetNames).length > 0 && { toolset_names: toolsetNames }),
  };
}

/**
 * What a response's metadata is merged with: the metadata set on the context
 * (whose keys win) and the tool call details read from the request.
 */
interface MetadataSources {
  context?: Metadata;
  requestToolCalls: ToolCallMetadata;
}

function safelyGetToolCallMetadata(body: MessageRequestParams): ToolCallMetadata {
  try {
    return getAnthropicRequestToolCallMetadata(body);
  } catch (error) {
    diag.debug(`Failed to read a ${MODULE_NAME} request's tool calls`, error);
    return createToolCallMetadata();
  }
}

/**
 * The caller and toolset of each tool call, by tool call id.
 */
interface ToolCallMetadata {
  tool_callers: Record<string, unknown>;
  toolset_names: Record<string, string>;
}

function createToolCallMetadata(): ToolCallMetadata {
  return { tool_callers: {}, toolset_names: {} };
}

/**
 * Records the caller and toolset of a tool call block, and the toolset of a
 * tool result. The default `{"type": "direct"}` caller is left out.
 */
function collectToolCallMetadata(block: ContentBlock | ContentBlockParam, into: ToolCallMetadata) {
  if (block == null || typeof block !== "object") {
    return;
  }
  let id: string | undefined;
  if (isToolUseContentBlock(block)) {
    id = block.id;
    const caller: unknown = "caller" in block ? block.caller : undefined;
    const isDirect =
      caller != null && typeof caller === "object" && "type" in caller && caller.type === "direct";
    if (caller != null && !isDirect) {
      into.tool_callers[id] = caller;
    }
  } else if (block.type === "tool_result") {
    id = block.tool_use_id;
  }
  const toolsetName: unknown = "toolset_name" in block ? block.toolset_name : undefined;
  if (id != null && typeof toolsetName === "string") {
    into.toolset_names[id] = toolsetName;
  }
}

/**
 * Collects the caller and toolset of each tool call and tool result in a
 * request's messages.
 */
function getAnthropicRequestToolCallMetadata(body: MessageRequestParams): ToolCallMetadata {
  const toolCalls = createToolCallMetadata();
  const messages = Array.isArray(body?.messages) ? body.messages : [];
  for (const message of messages) {
    if (!Array.isArray(message?.content)) {
      continue;
    }
    for (const block of message.content) {
      try {
        collectToolCallMetadata(block, toolCalls);
      } catch (error) {
        diag.debug(`Failed to read a ${MODULE_NAME} tool call's metadata`, error);
      }
    }
  }
  return toolCalls;
}

function getAnthropicContentMetadata(
  message: AnthropicResponseDetails,
  traceConfig: TraceConfig,
): Metadata {
  const metadata: Metadata = {
    ...getAnthropicResponseDetailsMetadata(message, traceConfig),
    ...getAnthropicUsageMetadata(message.usage),
  };
  const { content } = message;
  const citations: Record<string, unknown> = {};
  const mcpServerNames: Record<string, string> = {};
  // Citations name and quote the cited sources, so they are left out when the
  // input or output messages are hidden. A citation's cited_text quotes the
  // prompt's documents and is part of the output text, so it alone is left out
  // when just the input text or the output text is hidden.
  const hideCitations =
    traceConfig.hideInputs ||
    traceConfig.hideInputMessages ||
    traceConfig.hideOutputs ||
    traceConfig.hideOutputMessages;
  const hideCitedText = traceConfig.hideInputText || hidesOutputText(traceConfig);
  content.forEach((block, index) => {
    if (
      !hideCitations &&
      block.type === "text" &&
      block.citations != null &&
      block.citations.length > 0
    ) {
      citations[String(index)] = hideCitedText
        ? block.citations.map((citation) => omitKey(citation, "cited_text"))
        : block.citations;
    } else if (block.type === "mcp_tool_use") {
      mcpServerNames[block.id] = block.server_name;
    }
  });
  if (Object.keys(citations).length > 0) {
    metadata.citations = citations;
  }
  if (Object.keys(mcpServerNames).length > 0) {
    metadata.mcp_server_names = mcpServerNames;
  }
  return metadata;
}

/**
 * True when the trace config hides the model's output text.
 */
function hidesOutputText(traceConfig: TraceConfig): boolean {
  return traceConfig.hideOutputs || traceConfig.hideOutputMessages || traceConfig.hideOutputText;
}

/**
 * Copies an object without one of its keys.
 */
function omitKey(value: object, key: string): Record<string, unknown> {
  return Object.fromEntries(Object.entries(value).filter(([entryKey]) => entryKey !== key));
}

/**
 * The response fields metadata is read from, shared by a parsed message and
 * one rebuilt from a stream, whose fields are only known once they arrive.
 */
type AnthropicResponseDetails = { content: ContentBlock[]; usage?: unknown } & Partial<
  Record<
    "stop_details" | "diagnostics" | "container" | "context_management" | "input_transformations",
    unknown
  >
>;

function getAnthropicResponseDetailsMetadata(
  message: AnthropicResponseDetails,
  traceConfig: TraceConfig,
): Metadata {
  const metadata: Metadata = {};
  const stopDetails = message.stop_details;
  if (stopDetails != null && typeof stopDetails === "object") {
    // A refusal's explanation is model output, hidden with the outputs.
    metadata.stop_details = hidesOutputText(traceConfig)
      ? omitKey(stopDetails, "explanation")
      : stopDetails;
  }
  const diagnostics = message.diagnostics;
  if (
    diagnostics != null &&
    typeof diagnostics === "object" &&
    "cache_miss_reason" in diagnostics &&
    diagnostics.cache_miss_reason != null
  ) {
    metadata.cache_miss_reason = diagnostics.cache_miss_reason;
  }
  const container = message.container;
  if (
    container != null &&
    typeof container === "object" &&
    "id" in container &&
    typeof container.id === "string"
  ) {
    metadata.container_id = container.id;
  }
  const contextManagement = message.context_management;
  if (
    contextManagement != null &&
    typeof contextManagement === "object" &&
    "applied_edits" in contextManagement &&
    Array.isArray(contextManagement.applied_edits) &&
    contextManagement.applied_edits.length > 0
  ) {
    // The same key as the Python instrumentation
    metadata.context_management_applied_edits = contextManagement.applied_edits;
  }
  if (Array.isArray(message.input_transformations) && message.input_transformations.length > 0) {
    metadata.input_transformations = message.input_transformations;
  }
  return metadata;
}

function getAnthropicUsageMetadata(usage: unknown): Metadata {
  const metadata: Metadata = {};
  if (usage == null || typeof usage !== "object") {
    return metadata;
  }
  if ("iterations" in usage && usage.iterations != null) {
    metadata.usage_iterations = usage.iterations;
  }
  // only when a server tool was used, since the API returns zero counts on most responses
  if (
    "server_tool_use" in usage &&
    usage.server_tool_use != null &&
    typeof usage.server_tool_use === "object" &&
    Object.values(usage.server_tool_use).some((count) => typeof count === "number" && count > 0)
  ) {
    metadata.server_tool_use = usage.server_tool_use;
  }
  return metadata;
}

/**
 * Records response metadata merged into the metadata set on the context, so
 * setting `metadata` again does not drop it. Keys the caller set win.
 */
function getAnthropicMetadataAttributes({
  metadata,
  contextMetadata,
}: {
  metadata: Metadata;
  contextMetadata?: Metadata;
}): Attributes {
  if (Object.keys(metadata).length === 0) {
    return {};
  }
  return getMetadataAttributes({ ...metadata, ...contextMetadata });
}

/**
 * type-guard for the content blocks that call a tool: a client tool
 * (`tool_use`), a server tool (`server_tool_use`) or an MCP tool
 * (`mcp_tool_use`).
 */
function isToolUseContentBlock(
  block: ContentBlock | ContentBlockParam,
): block is ToolUseContentBlock {
  return (
    block.type === "tool_use" || block.type === "server_tool_use" || block.type === "mcp_tool_use"
  );
}

/**
 * Records a tool call both as a `tool_use` content item and as an entry of
 * `message.tool_calls`. Streamed input is kept as the raw JSON received when
 * it could not be parsed, as for a stream the caller left early.
 */
function getAnthropicToolUseContentAttributes({
  block,
  contentPrefix,
  toolCallPrefix,
}: {
  block: ToolUseContentBlock;
  contentPrefix: string;
  toolCallPrefix: string;
}): Attributes {
  const input: unknown = block.input;
  const argumentsJSON = typeof input === "string" ? input : (safelyJSONStringify(input) ?? "");
  return {
    [`${toolCallPrefix}${SemanticConventions.TOOL_CALL_ID}`]: block.id,
    [`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]: block.name,
    [`${toolCallPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]: argumentsJSON,
    [`${contentPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`]: "tool_use",
    [`${contentPrefix}${SemanticConventions.TOOL_CALL_ID}`]: block.id,
    [`${contentPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]: block.name,
    [`${contentPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]: argumentsJSON,
  };
}

/**
 * Records an image input. A base64 image becomes a data URI (which trace
 * config can truncate or hide) and a URL image its URL. A Files API image has
 * no URL, so it is recorded as its JSON, see {@link getAnthropicContentBlockAttributes}.
 */
function getAnthropicImageContentAttributes(prefix: string, block: ImageBlockParam): Attributes {
  const imagePrefix = `${prefix}${SemanticConventions.MESSAGE_CONTENT_IMAGE}.`;
  const attributes: Attributes = {
    [`${prefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`]: "image",
  };
  const source = block.source;
  if (source.type === "base64") {
    attributes[`${imagePrefix}type`] = "base64";
    attributes[`${imagePrefix}media_type`] = source.media_type;
    attributes[`${imagePrefix}${SemanticConventions.IMAGE_URL}`] =
      `data:${source.media_type};base64,${source.data}`;
  } else if (source.type === "url") {
    attributes[`${imagePrefix}${SemanticConventions.IMAGE_URL}`] = source.url;
  }
  return attributes;
}

/**
 * Records a content block without a dedicated mapping. A compaction summary
 * is text the model reads in place of the conversation it replaced. Any other
 * block (server tool results, MCP results and listings, container uploads,
 * documents, tool changes, and types this version does not know) is recorded
 * as its type and its JSON, so it still occupies its index in the contents
 * list rather than leaving a hole. Embedded base64 data (a PDF document, a
 * nested image) is replaced by a placeholder before the block is encoded, and
 * nested images are hidden with `hideInputImages`, so the JSON never carries
 * what the image and size rules would mask.
 */
function getAnthropicOtherContentAttributes(
  prefix: string,
  block: ContentBlock | ContentBlockParam,
  traceConfig: TraceConfig,
): Attributes {
  if (block.type === "compaction") {
    const attributes: Attributes = {
      [`${prefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`]: "text",
    };
    if (block.content != null) {
      attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = block.content;
    }
    if (block.signature != null) {
      attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT_SIGNATURE}`] = block.signature;
    }
    if (block.encrypted_content != null) {
      attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT_ENCRYPTED_CONTENT}`] =
        block.encrypted_content;
    }
    return attributes;
  }
  return getAnthropicGenericContentAttributes(prefix, block, traceConfig);
}

/**
 * Records a content block as its type and its redacted JSON.
 */
function getAnthropicGenericContentAttributes(
  prefix: string,
  block: ContentBlock | ContentBlockParam,
  traceConfig: TraceConfig,
): Attributes {
  const attributes: Attributes = {
    [`${prefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`]: String(block.type),
  };
  const blockJSON = getRedactedBlockJSON(block, traceConfig);
  if (blockJSON != null) {
    attributes[`${prefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = blockJSON;
  }
  return attributes;
}

/**
 * Encodes a content block as JSON with its embedded base64 data replaced by a
 * placeholder (keeping its media type), and its nested images replaced by a
 * placeholder when `hideInputImages` is set.
 */
function getRedactedBlockJSON(block: object, traceConfig: TraceConfig): string | undefined {
  try {
    return JSON.stringify(block, (_key, value: unknown) => {
      if (value == null || typeof value !== "object" || !("type" in value)) {
        return value;
      }
      if (value.type === "image" && traceConfig.hideInputImages) {
        return { type: "image", source: REDACTED_VALUE };
      }
      if (value.type === "base64" && "data" in value) {
        return { ...value, data: REDACTED_VALUE };
      }
      return value;
    });
  } catch (error) {
    diag.debug(`Failed to encode a ${MODULE_NAME} content block`, error);
    return undefined;
  }
}

/**
 * Get usage attributes from Anthropic response.
 *
 * Anthropic reports `input_tokens` exclusive of cached tokens, so the cache
 * read and write counts are added back into the prompt count. The OpenInference
 * spec treats `prompt_details.*` as sub-counts of `llm.token_count.prompt`, so
 * the prompt count has to include them.
 * https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching#tracking-cache-performance
 */
function getAnthropicUsageAttributes(usage: MessageUsageCounts): Attributes {
  const attributes: Attributes = {};
  const cacheWriteTokens = usage.cache_creation_input_tokens ?? 0;
  const cacheReadTokens = usage.cache_read_input_tokens ?? 0;
  const promptTokens =
    usage.input_tokens != null
      ? usage.input_tokens + cacheWriteTokens + cacheReadTokens
      : undefined;

  if (promptTokens != null) {
    attributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT] = promptTokens;
  }
  if (usage.output_tokens != null) {
    attributes[SemanticConventions.LLM_TOKEN_COUNT_COMPLETION] = usage.output_tokens;
  }
  if (promptTokens != null && usage.output_tokens != null) {
    attributes[SemanticConventions.LLM_TOKEN_COUNT_TOTAL] = promptTokens + usage.output_tokens;
  }
  // Anthropic reports these as 0 when caching did not run, so zeros are left
  // out rather than tagging every span with them.
  if (cacheWriteTokens > 0) {
    attributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE] = cacheWriteTokens;
  }
  if (cacheReadTokens > 0) {
    attributes[SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ] = cacheReadTokens;
  }
  return attributes;
}

/**
 * Records the output tokens spent on extended thinking, which Anthropic
 * reports as a breakdown of (and so included in) `output_tokens`. Like the
 * cache counts, a 0, reported when thinking did not run, is left out.
 */
function getAnthropicReasoningTokenAttributes(usage: object): Attributes {
  const details: unknown =
    "output_tokens_details" in usage ? usage.output_tokens_details : undefined;
  if (
    details != null &&
    typeof details === "object" &&
    "thinking_tokens" in details &&
    typeof details.thinking_tokens === "number" &&
    details.thinking_tokens > 0
  ) {
    return {
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING]: details.thinking_tokens,
    };
  }
  return {};
}

/**
 * Merges two usage reports field by field, keeping the later value whenever it
 * is present. Stream usage counts are cumulative, so a later event that omits a
 * field keeps the earlier value, and a later 0 replaces an earlier count.
 */
function mergeAnthropicUsage(
  earlier: MessageUsageCounts,
  later: MessageUsageCounts,
): MessageUsageCounts {
  return {
    input_tokens: later.input_tokens ?? earlier.input_tokens,
    output_tokens: later.output_tokens ?? earlier.output_tokens,
    cache_creation_input_tokens:
      later.cache_creation_input_tokens ?? earlier.cache_creation_input_tokens,
    cache_read_input_tokens: later.cache_read_input_tokens ?? earlier.cache_read_input_tokens,
  };
}

/**
 * Mutable state accumulated while consuming an Anthropic message stream.
 *
 * The message is rebuilt from the events as the SDK's own `MessageStream`
 * does, so a stream is recorded with the same attributes and the same JSON
 * output as the message a non-streaming request returns.
 *
 * Usage is reported per attempt: message_start describes the first attempt,
 * which on a server-side fallback stream is the one that declined. Each source
 * is captured on its own so the precedence between them is stated once, where
 * they are merged in {@link getAnthropicStreamAttributes}.
 */
interface AnthropicStreamState {
  /** The message of `message_start`, without its content */
  message?: Omit<Message, "content">;
  /** The content blocks, by their stream `index` */
  content: ContentBlock[];
  /**
   * The raw JSON chunks streamed so far for the input of each tool call not
   * yet stopped, by block index. They are joined and parsed once, when the
   * block stops or the stream ends, as parsing on every delta is quadratic.
   */
  partialInputs: Map<number, string[]>;
  /** The fields `message_delta` events set on the message */
  messageDelta: Record<string, unknown>;
  /** Every usage field reported by `message_delta` events, latest first */
  deltaUsageReport: Record<string, unknown>;
  startUsage: MessageUsageCounts;
  deltaUsage: MessageUsageCounts;
  servingUsage?: MessageUsageCounts;
  responseModel?: string;
  finishReason?: string;
}

/**
 * Applies a `message_delta` event, capturing usage, finish reason and any
 * server-side fallback hop.
 */
function applyAnthropicMessageDelta({
  chunk,
  state,
}: {
  chunk: Extract<RawMessageStreamEvent, { type: "message_delta" }>;
  state: AnthropicStreamState;
}) {
  const usage = chunk.usage ?? {};
  state.deltaUsage = mergeAnthropicUsage(state.deltaUsage, usage);
  state.deltaUsageReport = { ...state.deltaUsageReport, ...withoutNullValues(usage) };
  state.messageDelta = { ...state.messageDelta, ...withoutNullValues(chunk.delta ?? {}) };
  if ("context_management" in chunk && chunk.context_management != null) {
    state.messageDelta.context_management = chunk.context_management;
  }
  if ("input_transformations" in chunk && chunk.input_transformations != null) {
    state.messageDelta.input_transformations = chunk.input_transformations;
  }
  if (chunk.delta?.stop_reason != null) {
    state.finishReason = chunk.delta.stop_reason;
  }
  if (!("iterations" in usage) || usage.iterations == null) {
    return;
  }
  for (const iteration of usage.iterations) {
    if (iteration.type === "fallback_message") {
      state.responseModel = iteration.model;
      state.servingUsage = iteration;
    }
  }
}

/**
 * Drops the fields of a delta that are null, which a stream sends for the
 * fields an event leaves unchanged.
 */
function withoutNullValues(record: object): Record<string, unknown> {
  return Object.fromEntries(Object.entries(record).filter(([, value]) => value != null));
}

/**
 * Applies a `content_block_start` event, adding a copy of the block, so the
 * events the caller receives are never modified.
 */
function applyAnthropicContentBlockStart({
  chunk,
  state,
}: {
  chunk: Extract<RawMessageStreamEvent, { type: "content_block_start" }>;
  state: AnthropicStreamState;
}) {
  const contentBlock = chunk.content_block;
  state.content[chunk.index] = { ...contentBlock };
  if (contentBlock.type === "fallback") {
    state.responseModel = contentBlock.to?.model ?? state.responseModel;
  }
}

/**
 * Applies a `content_block_delta` event to the block it belongs to,
 * accumulating streamed text, reasoning, citations, compaction summaries and
 * tool call arguments.
 */
function applyAnthropicContentBlockDelta({
  chunk,
  state,
}: {
  chunk: Extract<RawMessageStreamEvent, { type: "content_block_delta" }>;
  state: AnthropicStreamState;
}) {
  const block = state.content[chunk.index];
  const delta = chunk.delta;
  if (block == null) {
    return;
  }
  if (delta.type === "text_delta" && block.type === "text") {
    block.text += delta.text;
  } else if (delta.type === "citations_delta" && block.type === "text") {
    Object.assign(block, { citations: [...(block.citations ?? []), delta.citation] });
  } else if (delta.type === "thinking_delta" && block.type === "thinking") {
    block.thinking += delta.thinking;
  } else if (delta.type === "signature_delta" && block.type === "thinking") {
    // As the SDK's message stream, only a thinking block takes a signature.
    block.signature = delta.signature;
  } else if (delta.type === "compaction_delta" && block.type === "compaction") {
    applyAnthropicCompactionDelta(block, delta);
  } else if (delta.type === "input_json_delta" && isToolUseContentBlock(block)) {
    const chunks = state.partialInputs.get(chunk.index);
    if (chunks == null) {
      state.partialInputs.set(chunk.index, [delta.partial_json]);
    } else {
      chunks.push(delta.partial_json);
    }
  }
}

/**
 * Sets the input of each tool call whose JSON is still being accumulated,
 * or just the one of `index`. Input that does not parse, as when the caller
 * left the stream early, is kept as the raw JSON received.
 */
function settleAnthropicToolInputs(state: AnthropicStreamState, index?: number) {
  for (const [blockIndex, chunks] of state.partialInputs) {
    if (index != null && blockIndex !== index) {
      continue;
    }
    const block = state.content[blockIndex];
    if (block != null) {
      // No input JSON is an empty input, as in the SDK's own accumulation.
      const json = chunks.join("");
      Object.assign(block, { input: json === "" ? {} : parseToolInput(json) });
    }
    state.partialInputs.delete(blockIndex);
  }
}

function applyAnthropicCompactionDelta(
  block: Extract<ContentBlock, { type: "compaction" }>,
  delta: Anthropic.Beta.Messages.BetaCompactionContentBlockDelta,
) {
  // As the SDK's message stream: the delta carries the block's final value
  // (null content is a failed compaction), so it replaces rather than appends,
  // and encrypted_content is copied only when the server sent it.
  block.content = delta.content;
  if ("encrypted_content" in delta) {
    block.encrypted_content = delta.encrypted_content;
  }
}

function parseToolInput(partialInput: string): unknown {
  try {
    return JSON.parse(partialInput);
  } catch {
    return partialInput;
  }
}

/**
 * Rebuilds the message a stream delivered, as far as it was read.
 */
function getAnthropicStreamMessage(state: AnthropicStreamState): Record<string, unknown> {
  // On a server-side fallback stream the serving hop's token counts replace
  // message_start's, which belong to the attempt that declined. Only the
  // counts are taken from the iteration, not its `type` and `model`, and the
  // other usage fields (service tier, cache creation...) are kept.
  const servingCounts =
    state.servingUsage != null
      ? withoutNullValues({
          input_tokens: state.servingUsage.input_tokens,
          output_tokens: state.servingUsage.output_tokens,
          cache_creation_input_tokens: state.servingUsage.cache_creation_input_tokens,
          cache_read_input_tokens: state.servingUsage.cache_read_input_tokens,
        })
      : {};
  const startUsage = { ...state.message?.usage, ...servingCounts };
  return {
    ...state.message,
    ...(state.responseModel != null && { model: state.responseModel }),
    content: state.content.filter((block) => block != null),
    ...state.messageDelta,
    usage: { ...startUsage, ...state.deltaUsageReport },
  };
}

/**
 * Builds the span attributes for a consumed Anthropic message stream.
 */
function getAnthropicStreamAttributes(
  state: AnthropicStreamState,
  metadataSources: MetadataSources,
  traceConfig: TraceConfig,
): Attributes {
  settleAnthropicToolInputs(state);
  const content = state.content.filter((block) => block != null);
  const message = getAnthropicStreamMessage(state);
  const attributes: Attributes = {
    ...getAnthropicOutputMessagesAttributes(
      { role: state.message?.role ?? "assistant", content },
      traceConfig,
    ),
    ...getAnthropicMetadataAttributes({
      metadata: getAnthropicResponseMetadata(
        { ...message, content },
        traceConfig,
        metadataSources.requestToolCalls,
      ),
      contextMetadata: metadataSources.context,
    }),
  };
  if (message.usage != null && typeof message.usage === "object") {
    Object.assign(attributes, getAnthropicReasoningTokenAttributes(message.usage));
  }

  Object.assign(attributes, getOutputAttributes(toJSONOutput(message)));

  if (state.responseModel != null) {
    // Override the model from the value sent by the server
    attributes[SemanticConventions.LLM_MODEL_NAME] = state.responseModel;
    attributes[SemanticConventions.LLM_RESPONSE_MODEL_NAME] = state.responseModel;
  }

  if (state.finishReason != null) {
    attributes[SemanticConventions.LLM_FINISH_REASON] = state.finishReason;
  }

  // On a server-side fallback stream the serving hop's usage replaces
  // message_start's, which belongs to the attempt that declined. The final
  // message_delta then wins field by field, so prompt, completion and cache
  // counts all describe the same model. Prompt and total are derived only
  // after merging so they stay consistent with the cache counts.
  const usage = mergeAnthropicUsage(state.servingUsage ?? state.startUsage, state.deltaUsage);
  Object.assign(attributes, getAnthropicUsageAttributes(usage));

  return attributes;
}

/**
 * Creates the empty state a stream's events are accumulated into.
 */
function createAnthropicStreamState(): AnthropicStreamState {
  return {
    content: [],
    partialInputs: new Map(),
    messageDelta: {},
    deltaUsageReport: {},
    startUsage: {},
    deltaUsage: {},
  };
}

/**
 * Applies one stream event to the accumulated state.
 */
function applyAnthropicStreamEvent({
  chunk,
  state,
}: {
  chunk: RawMessageStreamEvent;
  state: AnthropicStreamState;
}) {
  if (chunk.type === "message_start") {
    const { content, ...message } = chunk.message;
    state.message = message;
    // A message can start with content and a stop reason already in it: the
    // stream resuming a programmatic tool call sends its tool_use there, with
    // no block or message_delta events. The SDK's MessageStream keeps them, so
    // they seed the message here too.
    if (Array.isArray(content)) {
      content.forEach((block, index) => {
        if (block != null && typeof block === "object") {
          state.content[index] = { ...block };
        }
      });
    }
    if (chunk.message.stop_reason != null) {
      state.finishReason = chunk.message.stop_reason;
    }
    state.responseModel = chunk.message.model;
    state.startUsage = chunk.message.usage ?? {};
  } else if (chunk.type === "message_delta") {
    applyAnthropicMessageDelta({ chunk, state });
  } else if (chunk.type === "content_block_start") {
    applyAnthropicContentBlockStart({ chunk, state });
  } else if (chunk.type === "content_block_delta") {
    applyAnthropicContentBlockDelta({ chunk, state });
  } else if (chunk.type === "content_block_stop") {
    settleAnthropicToolInputs(state, chunk.index);
  }
}

/**
 * Serializes a value as a JSON input or output, or nothing when it cannot be.
 */
function toJSONOutput(value: unknown): SpanOutput | undefined {
  const json = safelyJSONStringify(value);
  return json == null ? undefined : { value: json, mimeType: MimeType.JSON };
}

/**
 * type-guard for a tool the tool runner runs on the client: a tool definition
 * with the `run` and `parse` the runner calls. Toolsets, which have a `run`
 * but no `parse`, are left alone.
 */
function isRunnableTool(tool: ToolRunnerParams["tools"][number]): tool is RunnableTool {
  return (
    tool != null &&
    typeof tool === "object" &&
    "run" in tool &&
    typeof tool.run === "function" &&
    "parse" in tool &&
    typeof tool.parse === "function"
  );
}

/**
 * Traces the runnable tools of one tool runner, while keeping the caller's own
 * tool objects everywhere the caller can see them.
 *
 * The runner calls `tool.run()` from module-private code, on the tools of its
 * private params, so the only place to trace a run from is the tool object
 * itself. Each runnable tool is therefore handed to the runner as a wrapper that
 * traces `run`, and the runner's public surface maps between the two:
 * `params` and the `setMessagesParams()` mutator show the caller's tools, and
 * the tools passed to `setMessagesParams()` and `addTools()` are traced too.
 */
class RunnableToolTracer {
  private readonly traced = new WeakMap<object, RunnableTool>();
  private readonly originals = new WeakMap<object, RunnableTool>();

  constructor(private readonly oiTracer: OITracer) {}

  /** The traced wrapper of a runnable tool, the same one each time */
  trace<Tool extends ToolRunnerParams["tools"][number]>(tool: Tool): Tool | RunnableTool {
    if (!isRunnableTool(tool) || this.originals.has(tool)) {
      return tool;
    }
    let wrapper = this.traced.get(tool);
    if (wrapper == null) {
      wrapper = traceRunnableTool({ tool, oiTracer: this.oiTracer });
      this.traced.set(tool, wrapper);
      this.originals.set(wrapper, tool);
    }
    return wrapper;
  }

  /** The caller's tool behind a traced wrapper */
  original<Tool extends ToolRunnerParams["tools"][number]>(tool: Tool): Tool | RunnableTool {
    return (tool != null && typeof tool === "object" && this.originals.get(tool)) || tool;
  }

  traceParams(params: ToolRunnerParams): ToolRunnerParams {
    try {
      if (!Array.isArray(params?.tools)) {
        return params;
      }
      return { ...params, tools: params.tools.map((tool) => this.trace(tool)) };
    } catch (error) {
      diag.warn(`Failed to trace the ${MODULE_NAME} tool runner's tools`, error);
      return params;
    }
  }

  originalParams(params: ToolRunnerParams): ToolRunnerParams {
    if (!Array.isArray(params?.tools)) {
      return params;
    }
    return { ...params, tools: params.tools.map((tool) => this.original(tool)) };
  }
}

/**
 * Wraps a runnable tool in an object whose `run` is a TOOL span, a child of the
 * span active when the runner calls it. Every other property is read from the
 * tool itself, with its methods bound to it, so a class tool keeps working with
 * private (`#`) fields, and a frozen tool can be wrapped too.
 */
function traceRunnableTool({
  tool,
  oiTracer,
}: {
  tool: RunnableTool;
  oiTracer: OITracer;
}): RunnableTool {
  const run = tool.run.bind(tool);
  const tracedRun: RunnableTool["run"] = (args, runContext) => {
    const span = oiTracer.startSpan(tool.name, {
      kind: SpanKind.INTERNAL,
      attributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
        ...safelyGetAttributes(() => getRunnableToolAttributes({ tool, args })),
      },
    });
    let result: ReturnType<RunnableTool["run"]>;
    try {
      result = context.with(trace.setSpan(context.active(), span), () => run(args, runContext));
    } catch (error) {
      recordSpanError(span, error);
      span.end();
      throw error;
    }
    return Promise.resolve(result).then(
      (output) => {
        span.setAttributes(
          safelyGetAttributes(() =>
            getOutputAttributes(typeof output === "string" ? output : toJSONOutput(output)),
          ),
        );
        span.setStatus({ code: SpanStatusCode.OK });
        span.end();
        return output;
      },
      (error: unknown) => {
        recordSpanError(span, error);
        span.end();
        throw error;
      },
    );
  };
  // A plain object rather than a Proxy: a Proxy must return a frozen tool's
  // own `run` and methods unchanged, so it cannot trace a frozen tool.
  const wrapper: RunnableTool = Object.create(Object.getPrototypeOf(tool));
  const boundMethods = new Map<unknown, unknown>();
  for (const [property, descriptor] of getToolProperties(tool)) {
    Object.defineProperty(wrapper, property, {
      configurable: true,
      enumerable: descriptor.enumerable ?? false,
      get: () => {
        const value: unknown = Reflect.get(tool, property, tool);
        if (typeof value !== "function") {
          return value;
        }
        let bound = boundMethods.get(value);
        if (bound == null) {
          bound = value.bind(tool);
          boundMethods.set(value, bound);
        }
        return bound;
      },
    });
  }
  Object.defineProperty(wrapper, "run", {
    configurable: true,
    enumerable: Object.getOwnPropertyDescriptor(tool, "run")?.enumerable ?? false,
    writable: true,
    value: tracedRun,
  });
  return wrapper;
}

/**
 * The properties of a tool, its own and those of its classes, each with the
 * descriptor seen first, as `tool.property` resolves them.
 */
function getToolProperties(tool: object): Map<PropertyKey, PropertyDescriptor> {
  const properties = new Map<PropertyKey, PropertyDescriptor>();
  let current: object | null = tool;
  while (current != null && current !== Object.prototype) {
    for (const property of Reflect.ownKeys(current)) {
      const descriptor = Object.getOwnPropertyDescriptor(current, property);
      if (property !== "constructor" && descriptor != null && !properties.has(property)) {
        properties.set(property, descriptor);
      }
    }
    current = Object.getPrototypeOf(current);
  }
  return properties;
}

/**
 * The attributes of a tool run: the tool, its parameters schema and the
 * arguments it was called with.
 */
function getRunnableToolAttributes({
  tool,
  args,
}: {
  tool: RunnableTool;
  args: unknown;
}): Attributes {
  const description =
    "description" in tool && typeof tool.description === "string" && tool.description
      ? tool.description
      : undefined;
  const inputSchema: unknown = "input_schema" in tool ? tool.input_schema : undefined;
  // A tool without a schema of its own (e.g. a typed client tool) has no
  // parameters to record, which the core helper always records.
  const toolAttributes: Attributes = isStringRecord(inputSchema)
    ? getToolAttributes({ name: tool.name, description, parameters: inputSchema })
    : {
        [SemanticConventions.TOOL_NAME]: tool.name,
        ...(description != null && { [SemanticConventions.TOOL_DESCRIPTION]: description }),
      };
  return { ...toolAttributes, ...getInputAttributes(toJSONOutput(args)) };
}

function isStringRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === "object" && !Array.isArray(value);
}

/**
 * Maps the runner's public view of its params back to the caller's tools, and
 * traces the tools given to it later, see {@link RunnableToolTracer}.
 */
function instrumentToolRunnerTools({
  runner,
  tools,
}: {
  runner: ToolRunner;
  tools: RunnableToolTracer;
}) {
  const prototype: unknown = Object.getPrototypeOf(runner);
  if (prototype == null || typeof prototype !== "object") {
    return;
  }
  Object.defineProperty(runner, "params", {
    configurable: true,
    get: () => {
      const params: ToolRunnerParams = Reflect.get(prototype, "params", runner);
      return tools.originalParams(params);
    },
  });

  // setMessagesParams() and addTools() are wrapped only where the SDK has
  // them: SDKs before 0.133 have no addTools().
  if (typeof runner.setMessagesParams === "function") {
    instrumentSetMessagesParams({ runner, tools });
  }
  if (typeof runner.addTools === "function") {
    const addTools = runner.addTools.bind(runner);
    Object.defineProperty(runner, "addTools", {
      configurable: true,
      writable: true,
      value: (...added: Parameters<ToolRunner["addTools"]>) =>
        addTools(...added.map((tool) => tools.trace(tool))),
    });
  }
}

/**
 * Traces the tools of the params given to `setMessagesParams()`, and hands its
 * mutator the caller's tools.
 */
function instrumentSetMessagesParams({
  runner,
  tools,
}: {
  runner: ToolRunner;
  tools: RunnableToolTracer;
}) {
  const setMessagesParams = runner.setMessagesParams.bind(runner);
  Object.defineProperty(runner, "setMessagesParams", {
    configurable: true,
    writable: true,
    value: (
      paramsOrMutator: ToolRunnerParams | ((prevParams: ToolRunnerParams) => ToolRunnerParams),
    ) => {
      if (typeof paramsOrMutator === "function") {
        setMessagesParams((prevParams) =>
          tools.traceParams(paramsOrMutator(tools.originalParams(prevParams))),
        );
      } else {
        setMessagesParams(tools.traceParams(paramsOrMutator));
      }
    },
  });
}

/**
 * Runs each run of a tool runner under a CHAIN span of its own, so the LLM
 * span of every request and the TOOL span of every tool it runs are children
 * of it, and ends the span when the run ends:
 *
 * - run to the end (`for await`, `runUntilDone()` or `await runner`): status
 *   OK, with the final message as the output;
 * - left early (`break`): with the status unset;
 * - failed: status ERROR, with the error recorded.
 *
 * Every way of running the runner iterates it, so wrapping its async iterator
 * covers them all, and a run retried after a failure gets a new span.
 */
function instrumentToolRunner({
  runner,
  startRunSpan,
  traceConfig,
}: {
  runner: ToolRunner;
  startRunSpan: () => Span;
  traceConfig: TraceConfig;
}) {
  const iterate = runner[Symbol.asyncIterator].bind(runner);
  type Item = Awaited<ReturnType<ReturnType<typeof iterate>["next"]>>;
  Object.defineProperty(runner, Symbol.asyncIterator, {
    configurable: true,
    writable: true,
    value: () => {
      const span = startRunSpan();
      const runContext = trace.setSpan(getExecContext(span), span);
      let spanEnded = false;
      const endSpan = () => {
        if (!spanEnded) {
          spanEnded = true;
          span.end();
        }
      };
      const onError = (error: unknown) => {
        if (!spanEnded) {
          recordSpanError(span, error);
          endSpan();
        }
      };
      const onDone = async () => {
        if (spanEnded) {
          return;
        }
        const message = await runner.done().catch(() => undefined);
        if (message != null) {
          span.setAttributes(
            safelyGetAttributes(() => ({
              ...getAnthropicOutputMessagesAttributes(message, traceConfig),
              ...getOutputAttributes(toJSONOutput(message)),
            })),
          );
        }
        span.setStatus({ code: SpanStatusCode.OK });
        endSpan();
      };

      const iterator = context.with(runContext, iterate);
      const tracedIterator = {
        async next(): Promise<Item> {
          let result: Item;
          try {
            result = await context.with(runContext, () => iterator.next());
          } catch (error) {
            onError(error);
            throw error;
          }
          if (result.done) {
            await onDone();
          }
          return result;
        },
        async return(value?: unknown): Promise<Item> {
          try {
            const returned = await context.with(runContext, () => iterator.return?.(value));
            const result: Item = returned ?? { done: true, value: undefined };
            endSpan();
            return result;
          } catch (error) {
            onError(error);
            throw error;
          }
        },
        [Symbol.asyncIterator]() {
          return tracedIterator;
        },
      };
      return tracedIterator;
    },
  });
}
