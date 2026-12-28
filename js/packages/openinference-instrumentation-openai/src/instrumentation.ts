import type { Attributes, Span, Tracer, TracerProvider } from "@opentelemetry/api";
import { context, diag, SpanKind, SpanStatusCode, trace } from "@opentelemetry/api";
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
import { ATTR_SERVER_ADDRESS, ATTR_SERVER_PORT } from "@opentelemetry/semantic-conventions";
import type openai from "openai";
import { APIPromise } from "openai";
import type { Completion, CreateEmbeddingResponse, EmbeddingCreateParams } from "openai/resources";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionCreateParamsBase,
  ChatCompletionMessage,
  ChatCompletionMessageParam,
} from "openai/resources/chat/completions";
import type { CompletionCreateParamsBase } from "openai/resources/completions";
import type { Decision } from "openai/resources/decisions";
import type {
  ImageCreateVariationParams,
  ImageEditCompletedEvent,
  ImageEditParamsBase,
  ImageEditStreamEvent,
  ImageGenCompletedEvent,
  ImageGenerateParamsBase,
  ImageGenStreamEvent,
  ImagesResponse,
} from "openai/resources/images";
import type {
  Response as ResponseType,
  ResponseCreateParamsBase,
  ResponseStreamEvent,
} from "openai/resources/responses/responses";
import type { Stream } from "openai/streaming";

import type { TraceConfigOptions } from "@arizeai/openinference-core";
import {
  getInputAttributes,
  getOutputAttributes,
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

import {
  getDecisionsRequestAttributes,
  getDecisionsResponseAttributes,
} from "./decisionsAttributes";
import {
  getCompletedImageEventAttributes,
  getImagesResponseAttributes,
  getInputImageAttributes,
  stringifyCompletedImageEvent,
  stringifyImagesResponse,
} from "./imageAttributes";
import {
  consumeResponseStreamEvents,
  getResponsesInputMessagesAttributes,
  getResponsesOutputImageAttributes,
  getResponsesOutputMessagesAttributes,
  getResponsesUsageAttributes,
  stringifyResponse,
  stringifyResponseCreateParams,
} from "./responsesAttributes";
import { assertUnreachable, getNumberProperty, isString } from "./typeUtils";
import { VERSION } from "./version";

const MODULE_NAME = "openai";

const INSTRUMENTATION_NAME = "@arizeai/openinference-instrumentation-openai";

/**
 * Maps hostname suffixes to their corresponding LLM provider value.
 */
export const HOST_SUFFIX_TO_PROVIDER: Record<string, LLMProvider> = {
  "api.openai.com": LLMProvider.OPENAI,
  "openai.azure.com": LLMProvider.AZURE,
  "services.ai.azure.com": LLMProvider.AZURE,
  "cognitiveservices.azure.com": LLMProvider.AZURE,
  "api.anthropic.com": LLMProvider.ANTHROPIC,
  "api.cohere.com": LLMProvider.COHERE,
  "api.cohere.ai": LLMProvider.COHERE,
  "api.mistral.ai": LLMProvider.MISTRALAI,
  "generativelanguage.googleapis.com": LLMProvider.GOOGLE,
  "aiplatform.googleapis.com": LLMProvider.GOOGLE,
  "amazonaws.com": LLMProvider.AWS,
  "api.x.ai": LLMProvider.XAI,
  "api.deepseek.com": LLMProvider.DEEPSEEK,
  "api.groq.com": LLMProvider.GROQ,
  "api.fireworks.ai": LLMProvider.FIREWORKS,
  "api.moonshot.cn": LLMProvider.MOONSHOT,
  "api.cerebras.ai": LLMProvider.CEREBRAS,
  "api.perplexity.ai": LLMProvider.PERPLEXITY,
  "api.together.ai": LLMProvider.TOGETHER,
  "api.together.xyz": LLMProvider.TOGETHER,
  "ollama.com": LLMProvider.OLLAMA,
  "api.meta.ai": LLMProvider.META,
  "api.z.ai": LLMProvider.ZAI,
  "api.minimax.io": LLMProvider.MINIMAX,
  "api.minimaxi.com": LLMProvider.MINIMAX,
  "api.minimax.chat": LLMProvider.MINIMAX,
  "oci.oraclecloud.com": LLMProvider.ORACLE,
  "ml.cloud.ibm.com": LLMProvider.IBM,
  "api.doubleword.ai": LLMProvider.DOUBLEWORD,
};

/**
 * Return the LLM provider name for the given API hostname.
 */
export function getProviderFromHost(host: string): LLMProvider | undefined {
  const normalised = host.toLowerCase().trim();
  for (const [suffix, provider] of Object.entries(HOST_SUFFIX_TO_PROVIDER)) {
    // Anchor at a label boundary so e.g. "smollama.com" does not match the
    // "ollama.com" suffix.
    if (normalised === suffix || normalised.endsWith("." + suffix)) {
      return provider;
    }
  }
  return undefined;
}

/**
 * Flag to check if the openai module has been patched
 * Note: This is a fallback in case the module is made immutable (e.x. Deno, webpack, etc.)
 */
let _isOpenInferencePatched = false;

/**
 * The OpenAI classes that have already been patched, tracked by identity.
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

const DEFAULT_PORTS: Partial<Record<string, number>> = { "http:": 80, "https:": 443 };

/**
 * Gets the baseURL of the OpenAI client instance
 * @param clientInstance The OpenAI client instance
 */
function getBaseURL(clientInstance: unknown): unknown {
  // The clientInstance might be a sub-object (like Completions) that has a _client property
  // pointing to the actual OpenAI/AzureOpenAI client
  if (clientInstance == null || typeof clientInstance !== "object") {
    return undefined;
  }
  // First try to get baseURL from the instance itself
  const baseURL = Reflect.get(clientInstance, "baseURL");
  if (baseURL) {
    return baseURL;
  }
  // If not found (or empty), try the _client property (this is where Azure OpenAI stores it)
  const nestedClient = Reflect.get(clientInstance, "_client");
  if (nestedClient != null && typeof nestedClient === "object") {
    return Reflect.get(nestedClient, "baseURL");
  }
  return undefined;
}

/**
 * Gets the appropriate LLM provider based on the OpenAI client instance
 * Follows the same logic as the Python implementation by checking the baseURL host
 * @param clientInstance The OpenAI client instance
 * @returns LLM provider based on the API hostname
 */
function getLLMProvider(clientInstance: unknown): LLMProvider | undefined {
  try {
    let host: string | undefined;
    const baseURL = getBaseURL(clientInstance);

    if (typeof baseURL === "string") {
      // Extract host from URL string
      try {
        const url = new URL(baseURL);
        host = url.hostname;
      } catch {
        // If URL parsing fails, fallback to string matching
        host = baseURL;
      }
    } else if (baseURL && typeof baseURL === "object" && "host" in baseURL) {
      // Direct host property
      host = typeof baseURL.host === "string" ? baseURL.host : undefined;
    }

    if (host && typeof host === "string") {
      return getProviderFromHost(host);
    }
  } catch (error) {
    diag.debug("Failed to determine LLM provider from instance", error);
  }
  return undefined;
}

/**
 * Gets the host and port of the endpoint the OpenAI client instance sends requests to.
 * They are recorded whether or not a provider can be inferred from the host, so a span
 * shows when a call went through a gateway or a self-hosted proxy. Only the host and
 * port are recorded: the path and query can carry tenant identifiers.
 * @param clientInstance The OpenAI client instance
 * @returns server.address and server.port attributes
 */
function getServerAttributes(clientInstance: unknown): Attributes {
  try {
    const baseURL = getBaseURL(clientInstance);
    if (typeof baseURL !== "string") {
      return {};
    }
    const url = new URL(baseURL);
    // URL keeps the brackets around an IPv6 host; server.address is the bare address.
    const hostname = url.hostname.replace(/^\[(.*)\]$/, "$1");
    if (!hostname) {
      return {};
    }
    const port = url.port ? Number(url.port) : DEFAULT_PORTS[url.protocol];
    return port == null
      ? { [ATTR_SERVER_ADDRESS]: hostname }
      : { [ATTR_SERVER_ADDRESS]: hostname, [ATTR_SERVER_PORT]: port };
  } catch (error) {
    diag.debug("Failed to determine the server address from instance", error);
  }
  return {};
}

/**
 * An auto instrumentation class for OpenAI that creates {@link https://github.com/Arize-ai/openinference/blob/main/spec/attributes/semantic-conventions.md|OpenInference} Compliant spans for the OpenAI API
 * @param instrumentationConfig The config for the instrumentation @see {@link InstrumentationConfig}
 * @param traceConfig The OpenInference trace configuration. Can be used to mask or redact sensitive information on spans. @see {@link TraceConfigOptions}
 */
export class OpenAIInstrumentation extends InstrumentationBase<typeof openai> {
  /**
   * Whether the instrumentation is on. {@link OpenAIInstrumentation.enable} sets it to
   * `true` and {@link OpenAIInstrumentation.disable} sets it to `false`.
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
  private readonly patchedModuleExports = new Map<
    typeof openai.OpenAI,
    typeof openai & { openInferencePatched?: boolean }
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
    this.oiTracer = new OITracer({
      tracer: this.tracerProvider?.getTracer(INSTRUMENTATION_NAME, VERSION) ?? this.tracer,
      traceConfig,
    });
  }

  protected init(): InstrumentationModuleDefinition<typeof openai> {
    const module = new InstrumentationNodeModuleDefinition<typeof openai>(
      "openai",
      // 5.x is best effort
      ["^7.0.0", "^6.0.0", "^5.0.0"],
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
   * {@link OpenAIInstrumentation.manuallyInstrument}.
   */
  enable(): void {
    super.enable?.();
    this.openInferenceEnabled = true;
  }

  /**
   * Manually instruments the OpenAI module. This is needed when the module is not loaded via require (commonjs)
   * @param {openai} module
   */
  manuallyInstrument(module: typeof openai) {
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
   * {@link OpenAIInstrumentation.disable}. In browser bundles, `InstrumentationBase` has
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
   * Patches the OpenAI module
   */
  private patch(
    module: typeof openai & { openInferencePatched?: boolean },
    moduleVersion?: string,
  ) {
    diag.debug(`Applying patch for ${MODULE_NAME}@${moduleVersion}`);
    // WeakSet.has() returns false for non-objects, so an unexpected module
    // shape falls through here and fails loudly below instead.
    if (module?.openInferencePatched || _patchedModules.has(module.OpenAI)) {
      return module;
    }
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const instrumentation: OpenAIInstrumentation = this;

    // Patch create chat completions
    type ChatCompletionCreateType = typeof module.OpenAI.Chat.Completions.prototype.create;

    this._wrap(
      module.OpenAI.Chat.Completions.prototype,
      "create",
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (original: ChatCompletionCreateType): any => {
        return function patchedCreate(
          this: unknown,
          ...args: Parameters<ChatCompletionCreateType>
        ) {
          const body = args[0];
          const { messages: _messages, ...invocationParameters } = body;
          const span = instrumentation.oiTracer.startSpan(`OpenAI Chat Completions`, {
            kind: SpanKind.INTERNAL,
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
              [SemanticConventions.LLM_MODEL_NAME]: body.model,
              [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model,
              [SemanticConventions.INPUT_VALUE]: JSON.stringify(body),
              [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
              [SemanticConventions.LLM_INVOCATION_PARAMETERS]: JSON.stringify(invocationParameters),
              [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
              [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
              ...getServerAttributes(this),
              ...getLLMInputMessagesAttributes(body),
              ...getLLMToolsJSONSchema(body),
            },
          });
          const execContext = getExecContext(span);
          const recordError = (error: unknown) => endSpanWithError(span, error);
          const execPromise = safeExecuteInTheMiddle(
            () => {
              return context.with(trace.setSpan(execContext, span), () => {
                return original.apply(this, args);
              });
            },
            (error) => {
              // Push the error to the span
              if (error) {
                recordError(error);
              }
            },
          );

          const wrappedPromiseThen = (
            result:
              | Stream<openai.Chat.Completions.ChatCompletionChunk>
              | openai.Chat.Completions.ChatCompletion,
          ) => {
            // The span is already ended when the caller read the raw response first.
            if (!span.isRecording()) return result;
            if (isChatCompletionResponse(result)) {
              // Record the results
              span.setAttributes({
                [SemanticConventions.OUTPUT_VALUE]: JSON.stringify(result),
                [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
                // Override the model from the value sent by the server
                [SemanticConventions.LLM_MODEL_NAME]: result.model,
                [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: result.model,
                ...getChatCompletionLLMOutputMessagesAttributes(result),
                ...getChatCompletionFinishReasonAttributes(result),
                ...getUsageAttributes(result),
              });
              span.setStatus({ code: SpanStatusCode.OK });
              span.end();
            } else {
              // This is a streaming response
              // handle the chunks and add them to the span
              // First split the stream via tee
              const [leftStream, rightStream] = result.tee();
              void consumeChatCompletionStreamChunks(rightStream, span);
              result = leftStream;
            }

            return result;
          };
          observeRejection(execPromise, recordError);
          const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
          endSpanWithoutResult({ promise: wrappedPromise, span, recordError });
          return context.bind(execContext, wrappedPromise);
        };
      },
    );

    // Patch create completions
    type CompletionsCreateType = typeof module.OpenAI.Completions.prototype.create;

    this._wrap(
      module.OpenAI.Completions.prototype,
      "create",
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (original: CompletionsCreateType): any => {
        return function patchedCreate(this: unknown, ...args: Parameters<CompletionsCreateType>) {
          const body = args[0];
          const { prompt: _prompt, ...invocationParameters } = body;
          const span = instrumentation.oiTracer.startSpan(`OpenAI Completions`, {
            kind: SpanKind.INTERNAL,
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
              [SemanticConventions.LLM_MODEL_NAME]: body.model,
              [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model,
              [SemanticConventions.LLM_INVOCATION_PARAMETERS]: JSON.stringify(invocationParameters),
              [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
              [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
              ...getServerAttributes(this),
              ...getCompletionInputValueAndMimeType(body),
            },
          });
          const execContext = getExecContext(span);
          const recordError = (error: unknown) => endSpanWithError(span, error);
          const execPromise = safeExecuteInTheMiddle(
            () => {
              return context.with(trace.setSpan(execContext, span), () => {
                return original.apply(this, args);
              });
            },
            (error) => {
              // Push the error to the span
              if (error) {
                recordError(error);
              }
            },
          );
          const wrappedPromiseThen = (result: Completion | Stream<Completion>) => {
            // The span is already ended when the caller read the raw response first.
            if (!span.isRecording()) return result;
            if (isCompletionResponse(result)) {
              // Record the results
              span.setAttributes({
                [SemanticConventions.OUTPUT_VALUE]: JSON.stringify(result),
                [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
                // Override the model from the value sent by the server
                [SemanticConventions.LLM_MODEL_NAME]: result.model,
                [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: result.model,
                ...getCompletionOutputValueAndMimeType(result),
                ...getUsageAttributes(result),
              });
              span.setStatus({ code: SpanStatusCode.OK });
              span.end();
            }
            return result;
          };
          observeRejection(execPromise, recordError);
          const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
          endSpanWithoutResult({ promise: wrappedPromise, span, recordError });
          return context.bind(execContext, wrappedPromise);
        };
      },
    );

    // Patch embeddings
    type EmbeddingsCreateType = typeof module.OpenAI.Embeddings.prototype.create;
    this._wrap(
      module.OpenAI.Embeddings.prototype,
      "create",
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (original: EmbeddingsCreateType): any => {
        return function patchedEmbeddingCreate(
          this: unknown,
          ...args: Parameters<EmbeddingsCreateType>
        ) {
          const body = args[0];
          const { input } = body;
          const isStringInput = typeof input === "string";
          const span = instrumentation.oiTracer.startSpan(`OpenAI Embeddings`, {
            kind: SpanKind.INTERNAL,
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
              [SemanticConventions.EMBEDDING_MODEL_NAME]: body.model,
              [SemanticConventions.INPUT_VALUE]: isStringInput ? input : JSON.stringify(input),
              [SemanticConventions.INPUT_MIME_TYPE]: isStringInput ? MimeType.TEXT : MimeType.JSON,
              [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
              [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
              ...getServerAttributes(this),
              ...getEmbeddingTextAttributes(body),
            },
          });
          const execContext = getExecContext(span);
          const recordError = (error: unknown) => endSpanWithError(span, error);
          const execPromise = safeExecuteInTheMiddle(
            () => {
              return context.with(trace.setSpan(execContext, span), () => {
                return original.apply(this, args);
              });
            },
            (error) => {
              // Push the error to the span
              if (error) {
                recordError(error);
              }
            },
          );
          const wrappedPromiseThen = (result: CreateEmbeddingResponse) => {
            // The span is already ended when the caller read the raw response first.
            if (!span.isRecording()) return result;
            if (result) {
              // Record the results
              span.setAttributes({
                // Do not record the output data as it can be large
                ...getEmbeddingEmbeddingsAttributes(result),
                ...getEmbeddingUsageAttributes(result),
              });
            }
            span.setStatus({ code: SpanStatusCode.OK });
            span.end();
            return result;
          };
          observeRejection(execPromise, recordError);
          const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
          endSpanWithoutResult({ promise: wrappedPromise, span, recordError });
          return context.bind(execContext, wrappedPromise);
        };
      },
    );

    // Patch responses (if the patched module contains the Responses interface)
    if (module.OpenAI.Responses) {
      type ResponsesCreateType = typeof module.OpenAI.Responses.prototype.create;

      this._wrap(
        module.OpenAI.Responses.prototype,
        "create",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (original: ResponsesCreateType): any => {
          return function patchedCreate(this: unknown, ...args: Parameters<ResponsesCreateType>) {
            const body = args[0];
            const { input: _messages, ...invocationParameters } = body;
            const span = instrumentation.oiTracer.startSpan(`OpenAI Responses`, {
              kind: SpanKind.INTERNAL,
              attributes: {
                [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
                [SemanticConventions.LLM_MODEL_NAME]: body.model,
                [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model,
                [SemanticConventions.INPUT_VALUE]: stringifyResponseCreateParams(body),
                [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
                [SemanticConventions.LLM_INVOCATION_PARAMETERS]:
                  JSON.stringify(invocationParameters),
                [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
                [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
                ...getServerAttributes(this),
                ...getResponsesInputMessagesAttributes(body),
                ...getLLMToolsJSONSchema(body),
              },
            });
            const execContext = getExecContext(span);
            const recordError = (error: unknown) => endSpanWithError(span, error);
            const execPromise = safeExecuteInTheMiddle(
              () => {
                return context.with(trace.setSpan(execContext, span), () => {
                  return original.apply(this, args);
                });
              },
              (error) => {
                // Push the error to the span
                if (error) {
                  recordError(error);
                }
              },
            );
            const wrappedPromiseThen = (result: Stream<ResponseStreamEvent> | ResponseType) => {
              // The span is already ended when the caller read the raw response first.
              if (!span.isRecording()) return result;
              const recordSpan = (result?: ResponseType) => {
                if (!result) {
                  span.setStatus({ code: SpanStatusCode.ERROR });
                  span.end();
                  return;
                }
                span.setAttributes({
                  [SemanticConventions.OUTPUT_VALUE]: stringifyResponse(result),
                  [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
                  // Override the model from the value sent by the server
                  [SemanticConventions.LLM_MODEL_NAME]: result.model,
                  [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: result.model,
                  ...getResponsesOutputMessagesAttributes(result),
                  ...getResponsesOutputImageAttributes({ response: result, body }),
                  ...getResponsesUsageAttributes(result),
                });
                span.setStatus(
                  result.status === "failed"
                    ? { code: SpanStatusCode.ERROR, message: result.error?.message }
                    : { code: SpanStatusCode.OK },
                );
                span.end();
              };
              if (isResponseCreateResponse(result)) {
                // Record the results, as we have the final result
                recordSpan(result);
              } else {
                // This is a streaming response
                // First split the stream via tee
                const [leftStream, rightStream] = result.tee();
                // take the right stream, consuming it and then recording the final chunk
                // into the span. If reading it fails, the caller gets the same error from
                // the left stream and the span ends with status ERROR.
                void consumeResponseStreamEvents(rightStream).then((response) => {
                  // An aborted request ends the stream without an error or a final
                  // response, so leave the status unset
                  if (!response && rightStream.controller.signal.aborted) {
                    span.end();
                    return;
                  }
                  recordSpan(response);
                }, recordError);
                // give the left stream back to the caller
                result = leftStream;
              }

              return result;
            };
            observeRejection(execPromise, recordError);
            const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
            endSpanWithoutResult({ promise: wrappedPromise, span, recordError });
            return context.bind(execContext, wrappedPromise);
          };
        },
      );
    }

    // Patch decisions (if the patched module contains the Decisions interface, openai >= 7.30)
    if (module.OpenAI.Decisions) {
      type DecisionsCreateType = typeof module.OpenAI.Decisions.prototype.create;

      this._wrap(
        module.OpenAI.Decisions.prototype,
        "create",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (original: DecisionsCreateType): any => {
          return function patchedCreate(this: unknown, ...args: Parameters<DecisionsCreateType>) {
            const body = args[0];
            // A decision model scores caller-supplied answers rather than generating
            // text, so this is a DECISION span with no llm.* attributes.
            const span = instrumentation.oiTracer.startSpan(`OpenAI Decisions`, {
              kind: SpanKind.INTERNAL,
              attributes: {
                [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.DECISION,
                ...getDecisionsRequestAttributes(body),
                ...getServerAttributes(this),
              },
            });
            const execContext = getExecContext(span);
            const recordError = (error: unknown) => endSpanWithError(span, error);
            const execPromise = safeExecuteInTheMiddle(
              () => {
                return context.with(trace.setSpan(execContext, span), () => {
                  return original.apply(this, args);
                });
              },
              (error) => {
                // Push the error to the span
                if (error) {
                  recordError(error);
                }
              },
            );
            const wrappedPromiseThen = (result: Decision) => {
              // The span is already ended when the caller read the raw response first.
              if (!span.isRecording()) return result;
              span.setAttributes(
                getDecisionsResponseAttributes({ response: result, requestModelName: body.model }),
              );
              span.setStatus({ code: SpanStatusCode.OK });
              span.end();
              return result;
            };
            observeRejection(execPromise, recordError);
            const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
            endSpanWithoutResult({ promise: wrappedPromise, span, recordError });
            return context.bind(execContext, wrappedPromise);
          };
        },
      );
    }

    // Patch the Images API when it is available in the installed SDK.
    if (module.OpenAI.Images) {
      /**
       * @param params.clientInstance - The Images resource the call was made on
       * @param params.body - The request params
       * @param params.requestBody - The params to record, without uploads
       */
      const startImagesSpan = ({
        clientInstance,
        body,
        requestBody,
      }: {
        clientInstance: unknown;
        body: ImageGenerateParamsBase | ImageEditParamsBase | ImageCreateVariationParams;
        requestBody: Record<string, unknown>;
      }) => {
        // The prompt is user input: keep it out of the invocation parameters so
        // hideInputs masking of input.value is not bypassed.
        const { prompt: _prompt, ...invocationParameters } = requestBody;
        return instrumentation.oiTracer.startSpan(`OpenAI Images`, {
          kind: SpanKind.INTERNAL,
          attributes: {
            [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
            [SemanticConventions.LLM_MODEL_NAME]: body.model ?? undefined,
            [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model ?? undefined,
            ...getInputAttributes({ value: JSON.stringify(requestBody), mimeType: MimeType.JSON }),
            [SemanticConventions.LLM_INVOCATION_PARAMETERS]: JSON.stringify(invocationParameters),
            [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
            [SemanticConventions.LLM_PROVIDER]: getLLMProvider(clientInstance),
            ...getServerAttributes(clientInstance),
          },
        });
      };
      /**
       * Skips the read for spans that won't be recorded, including suppressed tracing. Uploads
       * are read in the background: the result and the span's end never wait on them, so any
       * read still running when the request finishes is left off the span.
       *
       * @param params.span - The Images span
       * @param params.uploads - The request's uploads
       * @param params.preserveIndices - Reserve a slot for unreadable uploads, so a mask
       *   keeps its position after an unreadable source image
       * @returns A getter for whichever upload attributes have been read so far
       */
      const captureUploadAttributes = ({
        span,
        uploads,
        preserveIndices = false,
      }: {
        span: Span;
        uploads: ReadonlyArray<unknown>;
        preserveIndices?: boolean;
      }): (() => Attributes) => {
        let uploadAttributes: Attributes = {};
        if (span.isRecording()) {
          void getInputImageAttributes({
            uploads,
            traceConfigOptions: instrumentation.traceConfig,
            preserveIndices,
          })
            .then((attributes) => {
              uploadAttributes = attributes;
            })
            .catch((error: unknown) => {
              diag.debug("Failed to capture OpenAI image uploads", error);
            });
        }
        return () => uploadAttributes;
      };

      type ImagesGenerateType = typeof module.OpenAI.Images.prototype.generate;
      this._wrap(
        module.OpenAI.Images.prototype,
        "generate",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (original: ImagesGenerateType): any => {
          return function patchedGenerate(this: unknown, ...args: Parameters<ImagesGenerateType>) {
            const body = args[0];
            const requestBody = { ...body };
            const getUploadAttributes = (): Attributes => ({});
            const span = startImagesSpan({ clientInstance: this, body, requestBody });
            const execContext = getExecContext(span);
            const recordError = (error: unknown) => {
              span.setAttributes(getUploadAttributes());
              endSpanWithError(span, error);
            };
            const execPromise = safeExecuteInTheMiddle(
              () =>
                context.with(trace.setSpan(execContext, span), () => original.apply(this, args)),
              (error) => {
                if (error) {
                  recordError(error);
                }
              },
            );
            observeRejection(execPromise, recordError);
            const wrappedPromise = invokeMaybeAPIPromise(execPromise, (result) =>
              recordImagesResult({
                result,
                span,
                getUploadAttributes,
                requestFormat: body.output_format,
              }),
            );
            endSpanWithoutResult({
              promise: wrappedPromise,
              span,
              getFinalAttributes: getUploadAttributes,
              recordError,
            });
            return context.bind(execContext, wrappedPromise);
          };
        },
      );

      type ImagesEditType = typeof module.OpenAI.Images.prototype.edit;
      this._wrap(
        module.OpenAI.Images.prototype,
        "edit",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (original: ImagesEditType): any => {
          return function patchedEdit(this: unknown, ...args: Parameters<ImagesEditType>) {
            const body = args[0];
            const { image, mask, ...requestBody } = body;
            const span = startImagesSpan({ clientInstance: this, body, requestBody });
            const getUploadAttributes = captureUploadAttributes({
              span,
              uploads: mask === undefined ? [image] : [image, mask],
              preserveIndices: true,
            });
            const execContext = getExecContext(span);
            const recordError = (error: unknown) => {
              span.setAttributes(getUploadAttributes());
              endSpanWithError(span, error);
            };
            const execPromise = safeExecuteInTheMiddle(
              () =>
                context.with(trace.setSpan(execContext, span), () => original.apply(this, args)),
              (error) => {
                if (error) {
                  recordError(error);
                }
              },
            );
            observeRejection(execPromise, recordError);
            const wrappedPromise = invokeMaybeAPIPromise(execPromise, (result) =>
              recordImagesResult({
                result,
                span,
                getUploadAttributes,
                requestFormat: body.output_format,
              }),
            );
            endSpanWithoutResult({
              promise: wrappedPromise,
              span,
              getFinalAttributes: getUploadAttributes,
              recordError,
            });
            return context.bind(execContext, wrappedPromise);
          };
        },
      );

      type ImagesCreateVariationType = typeof module.OpenAI.Images.prototype.createVariation;
      this._wrap(
        module.OpenAI.Images.prototype,
        "createVariation",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (original: ImagesCreateVariationType): any => {
          return function patchedCreateVariation(
            this: unknown,
            ...args: Parameters<ImagesCreateVariationType>
          ) {
            const body = args[0];
            const { image, ...requestBody } = body;
            const span = startImagesSpan({ clientInstance: this, body, requestBody });
            const getUploadAttributes = captureUploadAttributes({ span, uploads: [image] });
            const execContext = getExecContext(span);
            const recordError = (error: unknown) => {
              span.setAttributes(getUploadAttributes());
              endSpanWithError(span, error);
            };
            const execPromise = safeExecuteInTheMiddle(
              () =>
                context.with(trace.setSpan(execContext, span), () => original.apply(this, args)),
              (error) => {
                if (error) {
                  recordError(error);
                }
              },
            );
            observeRejection(execPromise, recordError);
            const wrappedPromise = invokeMaybeAPIPromise(execPromise, (result) =>
              recordImagesResult({
                result,
                span,
                getUploadAttributes,
                requestFormat: "png",
              }),
            );
            endSpanWithoutResult({
              promise: wrappedPromise,
              span,
              getFinalAttributes: getUploadAttributes,
              recordError,
            });
            return context.bind(execContext, wrappedPromise);
          };
        },
      );
    }

    _isOpenInferencePatched = true;
    _patchedModules.add(module.OpenAI);
    this.patchedModuleExports.set(module.OpenAI, module);
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      module.openInferencePatched = true;
    } catch (e) {
      diag.debug(`Failed to set ${MODULE_NAME} patched flag on the module`, e);
    }

    return module;
  }
  /**
   * Un-patches the OpenAI module's chat completions API
   */
  private unpatch(
    moduleExports: typeof openai & { openInferencePatched?: boolean },
    moduleVersion?: string,
  ) {
    diag.debug(`Removing patch for ${MODULE_NAME}@${moduleVersion}`);
    this._unwrap(moduleExports.OpenAI.Chat.Completions.prototype, "create");
    this._unwrap(moduleExports.OpenAI.Completions.prototype, "create");
    this._unwrap(moduleExports.OpenAI.Embeddings.prototype, "create");
    if (moduleExports.OpenAI.Responses) {
      this._unwrap(moduleExports.OpenAI.Responses.prototype, "create");
    }
    if (moduleExports.OpenAI.Decisions) {
      this._unwrap(moduleExports.OpenAI.Decisions.prototype, "create");
    }
    if (moduleExports.OpenAI.Images) {
      this._unwrap(moduleExports.OpenAI.Images.prototype, "generate");
      this._unwrap(moduleExports.OpenAI.Images.prototype, "edit");
      this._unwrap(moduleExports.OpenAI.Images.prototype, "createVariation");
    }

    // Keyed the same way patch() keys it, so a re-patch is possible after.
    _patchedModules.delete(moduleExports.OpenAI);
    this.patchedModuleExports.delete(moduleExports.OpenAI);
    _isOpenInferencePatched = _patchedModules.size > 0;
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      moduleExports.openInferencePatched = false;
    } catch (e) {
      diag.warn(`Failed to unset ${MODULE_NAME} patched flag on the module`, e);
    }
  }
}

type ImagesStreamEvent = ImageEditStreamEvent | ImageGenStreamEvent;
type ImagesResult = ImagesResponse | Stream<ImagesStreamEvent>;

function isImagesStream(result: unknown): result is Stream<ImagesStreamEvent> {
  return (
    typeof result === "object" &&
    result !== null &&
    "tee" in result &&
    typeof result.tee === "function" &&
    Symbol.asyncIterator in result &&
    typeof result[Symbol.asyncIterator] === "function"
  );
}

function isCompletedImageEvent(
  event: ImagesStreamEvent,
): event is ImageEditCompletedEvent | ImageGenCompletedEvent {
  return event.type === "image_edit.completed" || event.type === "image_generation.completed";
}

/**
 * @param params.stream - The instrumentor's copy of the stream
 * @param params.span - The Images span, ended once the stream is
 * @param params.getUploadAttributes - Gets the upload attributes read so far
 */
async function consumeImagesStreamEvents({
  stream,
  span,
  getUploadAttributes,
}: {
  stream: Stream<ImagesStreamEvent>;
  span: Span;
  getUploadAttributes: () => Attributes;
}) {
  // A request for several images streams one completed event for each of them.
  const completedEvents: Array<ImageEditCompletedEvent | ImageGenCompletedEvent> = [];
  try {
    for await (const event of stream) {
      if (isCompletedImageEvent(event)) completedEvents.push(event);
    }
    const lastCompletedEvent = completedEvents[completedEvents.length - 1];
    if (lastCompletedEvent !== undefined) {
      span.setAttributes({
        ...getOutputAttributes({
          value: stringifyCompletedImageEvent(lastCompletedEvent),
          mimeType: MimeType.JSON,
        }),
        ...getCompletedImageEventAttributes(completedEvents),
      });
      span.setStatus({ code: SpanStatusCode.OK });
    } else if (!stream.controller.signal.aborted) {
      // An aborted request ends the stream without a completed image, but without an error either
      span.setStatus({ code: SpanStatusCode.ERROR });
    }
  } catch (error) {
    span.recordException(error instanceof Error ? error : String(error));
    span.setStatus({
      code: SpanStatusCode.ERROR,
      message: error instanceof Error ? error.message : String(error),
    });
  } finally {
    span.setAttributes(getUploadAttributes());
    span.end();
  }
}

/**
 * @param params.result - The parsed response or stream
 * @param params.span - The Images span
 * @param params.getUploadAttributes - Gets the upload attributes read so far
 * @param params.requestFormat - The output format the request asked for
 * @returns The result to give the caller
 */
function recordImagesResult<T extends ImagesResult>({
  result,
  span,
  getUploadAttributes,
  requestFormat,
}: {
  result: T;
  span: Span;
  getUploadAttributes: () => Attributes;
  requestFormat?: unknown;
}): T {
  // The span is already ended when the caller read the raw response before the parsed one.
  if (!span.isRecording()) return result;
  if (isImagesStream(result)) {
    const [leftStream, rightStream] = result.tee();
    void consumeImagesStreamEvents({ stream: rightStream, span, getUploadAttributes });
    // The tee preserves the stream's event type, which instanceof cannot express for generic T.
    // oxlint-disable-next-line typescript/no-unsafe-type-assertion
    return leftStream as T;
  }
  span.setAttributes(getUploadAttributes());
  try {
    span.setAttributes({
      ...getOutputAttributes({ value: stringifyImagesResponse(result), mimeType: MimeType.JSON }),
      ...getImagesResponseAttributes({ response: result, requestFormat }),
    });
  } catch (error) {
    diag.debug("Failed to record OpenAI images response", error);
  }
  span.setStatus({ code: SpanStatusCode.OK });
  span.end();
  return result;
}

/**
 * Ends a span when its APIPromise finishes without a result to record, which happens when the
 * caller only asks for the raw response, or when the response body fails to parse.
 *
 * This watches the promise's own methods because parsing the body from here would consume it
 * before the caller reads it.
 *
 * @param params.promise - The promise returned to the caller
 * @param params.span - The span to end
 * @param params.getFinalAttributes - Gets attributes to set just before the span ends
 * @param params.recordError - Records an error on the span and ends it
 */
function endSpanWithoutResult({
  promise,
  span,
  getFinalAttributes,
  recordError,
}: {
  promise: unknown;
  span: Span;
  getFinalAttributes?: () => Attributes;
  recordError: (error: unknown) => void;
}): void {
  if (!isAPIPromise<unknown>(promise)) return;
  // parse is private in the SDK's types, but then() and withResponse() both go through it.
  const parse: unknown = Reflect.get(promise, "parse");
  if (typeof parse !== "function") return;
  const asResponse = promise.asResponse.bind(promise);
  const thenUnwrap = promise._thenUnwrap.bind(promise);
  // The SDK's parse() helpers derive a new promise from this one, so watch that one too.
  promise._thenUnwrap = (transform) => {
    const derivedPromise = thenUnwrap(transform);
    endSpanWithoutResult({ promise: derivedPromise, span, getFinalAttributes, recordError });
    return derivedPromise;
  };
  let isParsing = false;
  Reflect.set(promise, "parse", () => {
    isParsing = true;
    const parsedResult: unknown = Reflect.apply(parse, promise, []);
    void Promise.resolve(parsedResult).then(undefined, (error: unknown) => {
      if (span.isRecording()) recordError(error);
    });
    return parsedResult;
  });
  promise.asResponse = () => {
    const response = asResponse();
    void response.then(
      () => {
        // The caller may await the same promise after reading the raw response. Parsing records
        // the result and ends the span, so give it a chance to start first.
        setTimeout(() => {
          if (isParsing || !span.isRecording()) return;
          if (getFinalAttributes) span.setAttributes(getFinalAttributes());
          span.setStatus({ code: SpanStatusCode.OK });
          span.end();
        }, 0);
      },
      // A failed request is already recorded through observeRejection.
      () => undefined,
    );
    return response;
  };
}

function isResponseCreateResponse(
  response: Stream<ResponseStreamEvent> | ResponseType,
): response is ResponseType {
  return "object" in response && response.object === "response";
}

/**
 * type-guard that checks if the response is a chat completion response
 */
function isChatCompletionResponse(
  response: Stream<ChatCompletionChunk> | ChatCompletion,
): response is ChatCompletion {
  return "choices" in response;
}

/**
 * type-guard that checks if the response is a completion response
 */
function isCompletionResponse(response: Stream<Completion> | Completion): response is Completion {
  return "choices" in response;
}

/**
 * type-guard that checks if completion prompt attribute is an array of strings
 */
function isPromptStringArray(
  prompt: CompletionCreateParamsBase["prompt"],
): prompt is Array<string> {
  return Array.isArray(prompt) && prompt.every((item) => typeof item === "string");
}

/**
 * Converts the body of a chat completions request to LLM input messages
 */
function getLLMInputMessagesAttributes(body: ChatCompletionCreateParamsBase): Attributes {
  return body.messages.reduce<Attributes>((acc, message, index) => {
    const messageAttributes = getChatCompletionInputMessageAttributes(message);
    const indexPrefix = `${SemanticConventions.LLM_INPUT_MESSAGES}.${index}.`;
    // Flatten the attributes on the index prefix
    for (const [key, value] of Object.entries(messageAttributes)) {
      acc[`${indexPrefix}${key}`] = value;
    }
    return acc;
  }, {});
}

/**
 * Converts each tool definition into a json schema
 */
function getLLMToolsJSONSchema(
  body: ChatCompletionCreateParamsBase | ResponseCreateParamsBase,
): Attributes {
  if (!body.tools) {
    // If tools is undefined, return an empty object
    return {};
  }
  return body.tools.reduce((acc: Attributes, tool, index) => {
    const toolJsonSchema = safelyJSONStringify(tool);
    const key = `${SemanticConventions.LLM_TOOLS}.${index}.${SemanticConventions.TOOL_JSON_SCHEMA}`;
    if (toolJsonSchema) {
      acc[key] = toolJsonSchema;
    }
    return acc;
  }, {});
}

function getChatCompletionInputMessageAttributes(message: ChatCompletionMessageParam): Attributes {
  const role = message.role;
  const attributes: Attributes = {
    [SemanticConventions.MESSAGE_ROLE]: role,
  };
  // Add the content only if it is a string
  if (typeof message.content === "string") {
    attributes[SemanticConventions.MESSAGE_CONTENT] = message.content;
  } else if (Array.isArray(message.content)) {
    message.content.forEach((part, index) => {
      const contentsIndexPrefix = `${SemanticConventions.MESSAGE_CONTENTS}.${index}.`;
      if (part.type === "text") {
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "text";
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TEXT}`] = part.text;
      } else if (part.type === "image_url") {
        attributes[`${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_TYPE}`] = "image";
        attributes[
          `${contentsIndexPrefix}${SemanticConventions.MESSAGE_CONTENT_IMAGE}.${SemanticConventions.IMAGE_URL}`
        ] = part.image_url.url;
      }
    });
  }
  switch (role) {
    case "user":
      // There's nothing to add for the user
      break;
    case "assistant":
      if (message.tool_calls) {
        message.tool_calls.forEach((toolCall, index) => {
          const toolCallIndexPrefix = `${SemanticConventions.MESSAGE_TOOL_CALLS}.${index}.`;

          // Add the tool call id if it exists
          if (toolCall.id) {
            attributes[`${toolCallIndexPrefix}${SemanticConventions.TOOL_CALL_ID}`] = toolCall.id;
          }
          // Make sure the tool call has a function
          if (toolCall.type === "function") {
            attributes[`${toolCallIndexPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`] =
              toolCall.function.name;
            attributes[
              `${toolCallIndexPrefix}${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`
            ] = toolCall.function.arguments;
          } else {
            // TODO: add exhaustive checks
            diag.warn(`Unsupported tool type: ${toolCall.type}`);
          }
        });
      }
      break;
    case "function":
      attributes[SemanticConventions.MESSAGE_FUNCTION_CALL_NAME] = message.name;
      break;
    case "tool":
      if (message.tool_call_id) {
        attributes[`${SemanticConventions.MESSAGE_TOOL_CALL_ID}`] = message.tool_call_id;
      }
      break;
    case "system":
      // There's nothing to add for the system. Content is captured above
      break;
    case "developer":
      // There's nothing to add for the developer. Content is captured above
      break;
    default:
      assertUnreachable(role);
      break;
  }
  return attributes;
}

/**
 * Converts the body of a completions request to input attributes
 */
function getCompletionInputValueAndMimeType(body: CompletionCreateParamsBase): Attributes {
  if (typeof body.prompt === "string") {
    return {
      [SemanticConventions.INPUT_VALUE]: body.prompt,
      [SemanticConventions.INPUT_MIME_TYPE]: MimeType.TEXT,
    };
  } else if (isPromptStringArray(body.prompt)) {
    const prompt = body.prompt[0]; // Only single prompts are currently supported
    if (prompt === undefined) {
      return {};
    }
    return {
      [SemanticConventions.INPUT_VALUE]: prompt,
      [SemanticConventions.INPUT_MIME_TYPE]: MimeType.TEXT,
    };
  }
  // Other cases in which the prompt is a token or array of tokens are currently unsupported
  return {};
}

/**
 * Get usage attributes
 */
function getUsageAttributes(
  completion: ChatCompletion | Completion | ChatCompletionChunk,
): Attributes {
  if (completion.usage) {
    const usageAttributes: Attributes = {
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: completion.usage.completion_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: completion.usage.prompt_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: completion.usage.total_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]:
        completion.usage.prompt_tokens_details?.cached_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]: getNumberProperty(
        completion.usage.prompt_tokens_details,
        "cache_write_tokens",
      ),
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO]:
        completion.usage.prompt_tokens_details?.audio_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_AUDIO]:
        completion.usage.completion_tokens_details?.audio_tokens,
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING]:
        completion.usage.completion_tokens_details?.reasoning_tokens,
    };
    return usageAttributes;
  }
  return {};
}

/**
 * Converts the chat completion result to LLM output attributes
 */
function getChatCompletionLLMOutputMessagesAttributes(chatCompletion: ChatCompletion): Attributes {
  // Right now support just the first choice
  const choice = chatCompletion.choices[0];
  if (!choice) {
    return {};
  }
  return [choice.message].reduce<Attributes>((acc, message, index) => {
    const indexPrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.${index}.`;
    const messageAttributes = getChatCompletionOutputMessageAttributes(message);
    // Flatten the attributes on the index prefix
    for (const [key, value] of Object.entries(messageAttributes)) {
      acc[`${indexPrefix}${key}`] = value;
    }
    return acc;
  }, {});
}

/**
 * Extracts the llm.finish_reason attribute from a chat completion response.
 */
function getChatCompletionFinishReasonAttributes(chatCompletion: ChatCompletion): Attributes {
  const choice = chatCompletion.choices[0];
  if (!choice?.finish_reason) {
    return {};
  }
  return {
    [SemanticConventions.LLM_FINISH_REASON]: choice.finish_reason,
  };
}

function getChatCompletionOutputMessageAttributes(message: ChatCompletionMessage): Attributes {
  const role = message.role;
  const attributes: Attributes = {
    [SemanticConventions.MESSAGE_ROLE]: role,
  };
  if (message.content) {
    attributes[SemanticConventions.MESSAGE_CONTENT] = message.content;
  }
  if (message.tool_calls) {
    message.tool_calls.forEach((toolCall, index) => {
      const toolCallIndexPrefix = `${SemanticConventions.MESSAGE_TOOL_CALLS}.${index}.`;
      // Add the tool call id if it exists
      if (toolCall.id) {
        attributes[`${toolCallIndexPrefix}${SemanticConventions.TOOL_CALL_ID}`] = toolCall.id;
      }
      if (toolCall.type === "function") {
        attributes[toolCallIndexPrefix + SemanticConventions.TOOL_CALL_FUNCTION_NAME] =
          toolCall.function.name;
        attributes[toolCallIndexPrefix + SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON] =
          toolCall.function.arguments;
      } else {
        // TODO: switch to exhaustive checks
        diag.warn(`Unsupported tool type: ${toolCall.type}`);
      }
    });
  }
  if (message.function_call) {
    attributes[SemanticConventions.MESSAGE_FUNCTION_CALL_NAME] = message.function_call.name;
    attributes[SemanticConventions.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON] =
      message.function_call.arguments;
  }
  return attributes;
}

/**
 * Converts the completion result to output attributes
 */
function getCompletionOutputValueAndMimeType(completion: Completion): Attributes {
  // Right now support just the first choice
  const choice = completion.choices[0];
  if (!choice) {
    return {};
  }
  return {
    [SemanticConventions.OUTPUT_VALUE]: String(choice.text),
    [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.TEXT,
  };
}

/**
 * Converts the embedding result payload to embedding attributes
 */
function getEmbeddingTextAttributes(request: EmbeddingCreateParams): Attributes {
  if (typeof request.input === "string") {
    return {
      [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.0.${SemanticConventions.EMBEDDING_TEXT}`]:
        request.input,
    };
  } else if (
    Array.isArray(request.input) &&
    request.input.length > 0 &&
    typeof request.input[0] === "string"
  ) {
    return request.input.reduce<Attributes>((acc, input, index) => {
      const indexPrefix = `${SemanticConventions.EMBEDDING_EMBEDDINGS}.${index}.`;
      acc[`${indexPrefix}${SemanticConventions.EMBEDDING_TEXT}`] = input;
      return acc;
    }, {});
  }
  // Ignore other cases where input is a number or an array of numbers
  return {};
}

/**
 * Converts the embedding result payload to embedding attributes
 */
function getEmbeddingEmbeddingsAttributes(response: CreateEmbeddingResponse): Attributes {
  return response.data.reduce<Attributes>((acc, embedding, index) => {
    const indexPrefix = `${SemanticConventions.EMBEDDING_EMBEDDINGS}.${index}.`;
    acc[`${indexPrefix}${SemanticConventions.EMBEDDING_VECTOR}`] = embedding.embedding;
    return acc;
  }, {});
}

/**
 * Get the token usage of an embedding response
 */
function getEmbeddingUsageAttributes(response: CreateEmbeddingResponse): Attributes {
  if (!response.usage) {
    return {};
  }
  return {
    [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: response.usage.prompt_tokens,
    [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: response.usage.total_tokens,
  };
}

/**
 * Consumes the stream chunks and adds them to the span.
 * The span ends with status OK when the stream is read to the end, with status ERROR when
 * reading it fails, and with the status unset when the request is aborted. In every case it
 * keeps what was streamed so far.
 */
async function consumeChatCompletionStreamChunks(stream: Stream<ChatCompletionChunk>, span: Span) {
  let streamResponse = "";
  // Tool and function call attributes can also arrive in the stream
  // NB: the tools and function calls arrive in partial diffs
  // So the final tool and function calls need to be aggregated
  // across chunks
  const toolAndFunctionCallAttributes: Attributes = {};
  const getToolCallIndex = createStreamToolCallIndexResolver();
  let finishReason: string | undefined;
  // The model that served the stream, which every chunk repeats
  let responseModel: string | undefined;
  let streamFailed = false;
  let streamError: unknown;
  try {
    for await (const chunk of stream) {
      if (chunk.model) {
        responseModel = chunk.model;
      }
      // With `stream_options.include_usage`, the final chunk carries the request's
      // usage and an empty `choices` array, so read it before the guard below.
      if (chunk.usage) {
        span.setAttributes(getUsageAttributes(chunk));
      }
      if (chunk.choices.length <= 0) {
        continue;
      }
      const choice = chunk.choices[0];
      if (choice.delta.content) {
        streamResponse += choice.delta.content;
      }
      if (choice.finish_reason) {
        finishReason = choice.finish_reason;
      }
      // Accumulate the tool and function call attributes
      const toolAndFunctionCallAttributesDiff = getToolAndFunctionCallAttributesFromStreamChunk(
        chunk,
        getToolCallIndex,
      );
      for (const [key, value] of Object.entries(toolAndFunctionCallAttributesDiff)) {
        if (isString(toolAndFunctionCallAttributes[key]) && isString(value)) {
          toolAndFunctionCallAttributes[key] += value;
        } else if (isString(value)) {
          toolAndFunctionCallAttributes[key] = value;
        }
      }
    }
  } catch (error) {
    // The caller reads the other branch of the tee and gets the same error
    streamFailed = true;
    streamError = error;
  }
  const messageIndexPrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.`;

  // Append the attributes to the span as a message
  const attributes: Attributes = {
    [SemanticConventions.OUTPUT_VALUE]: streamResponse,
    [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.TEXT,
    [`${messageIndexPrefix}${SemanticConventions.MESSAGE_CONTENT}`]: streamResponse,
    [`${messageIndexPrefix}${SemanticConventions.MESSAGE_ROLE}`]: "assistant",
  };
  if (finishReason) {
    attributes[SemanticConventions.LLM_FINISH_REASON] = finishReason;
  }
  if (responseModel) {
    // Override the model from the value sent by the server
    attributes[SemanticConventions.LLM_MODEL_NAME] = responseModel;
    attributes[SemanticConventions.LLM_RESPONSE_MODEL_NAME] = responseModel;
  }
  // Add the tool and function call attributes
  for (const [key, value] of Object.entries(toolAndFunctionCallAttributes)) {
    attributes[`${messageIndexPrefix}${key}`] = value;
  }
  span.setAttributes(attributes);
  if (streamFailed) {
    endSpanWithError(span, streamError);
    return;
  }
  // An aborted request ends the stream without an error, but did not run to completion
  if (!stream.controller.signal.aborted) {
    span.setStatus({ code: SpanStatusCode.OK });
  }
  span.end();
}

/**
 * Returns a function that gives the position of a streamed tool call delta within the message.
 * OpenAI sends an index with every delta. Some OpenAI-compatible providers (such as Gemini)
 * leave it out, so a delta with a new id, or a function name without an id, starts the next
 * tool call and any other delta continues the latest one.
 */
function createStreamToolCallIndexResolver() {
  let latestIndex = -1;
  let latestId: string | undefined;
  let nextIndex = 0;
  return (toolCall: ChatCompletionChunk.Choice.Delta.ToolCall): number => {
    // The SDK types the index as required, but some providers omit it
    if (typeof toolCall.index === "number") {
      latestIndex = toolCall.index;
      nextIndex = Math.max(nextIndex, toolCall.index + 1);
      return toolCall.index;
    }
    const startsNewToolCall =
      latestIndex < 0 || (toolCall.id ? toolCall.id !== latestId : toolCall.function?.name != null);
    if (startsNewToolCall) {
      latestIndex = nextIndex++;
      latestId = toolCall.id;
    }
    return latestIndex;
  };
}

/**
 * Extracts the semantic attributes from the stream chunk for tool_calls and function_calls
 */
function getToolAndFunctionCallAttributesFromStreamChunk(
  chunk: ChatCompletionChunk,
  getToolCallIndex: (toolCall: ChatCompletionChunk.Choice.Delta.ToolCall) => number,
): Attributes {
  if (chunk.choices.length <= 0) {
    return {};
  }
  const choice = chunk.choices[0];
  const attributes: Attributes = {};
  if (choice.delta.tool_calls) {
    choice.delta.tool_calls.forEach((toolCall) => {
      const index = getToolCallIndex(toolCall);
      const toolCallIndexPrefix = `${SemanticConventions.MESSAGE_TOOL_CALLS}.${index}.`;
      // Add the tool call id if it exists
      if (toolCall.id) {
        attributes[`${toolCallIndexPrefix}${SemanticConventions.TOOL_CALL_ID}`] = toolCall.id;
      }
      // Double check that the tool call has a function
      // NB: OpenAI only supports tool calls with functions right now but this may change
      if (toolCall.function) {
        attributes[toolCallIndexPrefix + SemanticConventions.TOOL_CALL_FUNCTION_NAME] =
          toolCall.function.name;
        attributes[toolCallIndexPrefix + SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON] =
          toolCall.function.arguments;
      }
    });
  }
  if (choice.delta.function_call) {
    attributes[SemanticConventions.MESSAGE_FUNCTION_CALL_NAME] = choice.delta.function_call.name;
    attributes[SemanticConventions.MESSAGE_FUNCTION_CALL_ARGUMENTS_JSON] =
      choice.delta.function_call.arguments;
  }
  return attributes;
}

/**
 * Type-guard that checks if the promise is an APIPromise.
 *
 * APIPromise is a class from openai that wraps promises with special behavior.
 *
 * @param promise - The promise to check
 * @returns True if the promise is an APIPromise, false otherwise
 */
function isAPIPromise<T>(promise: unknown): promise is APIPromise<T> {
  return promise instanceof APIPromise;
}

/**
 * Calls `onRejected` if the SDK call rejects, so the span can be ended with an
 * error status.
 *
 * {@link invokeMaybeAPIPromise} only sees fulfilled values, so without this a
 * failed request would leave its span open. For an APIPromise the rejection is
 * observed through `asResponse()`, which settles with the underlying HTTP
 * promise and never parses the body: parsing it here as well would consume the
 * body before the caller reads it. So only a failed request is observed, not a
 * response body that fails to parse.
 *
 * @param promise - The value returned by the original SDK method
 * @param onRejected - Called with the rejection reason
 */
function observeRejection(promise: unknown, onRejected: (error: unknown) => void): void {
  if (isAPIPromise<unknown>(promise)) {
    void promise.asResponse().then(undefined, onRejected);
  } else if (promise instanceof Promise) {
    void promise.then(undefined, onRejected);
  }
}

/**
 * Records the error on the span, sets its status to ERROR, and ends it.
 *
 * Used both when the SDK method throws synchronously and, through
 * {@link observeRejection}, when its promise rejects (#3845).
 *
 * @param span - The span to end
 * @param error - The thrown or rejected value, which need not be an Error
 */
function endSpanWithError(span: Span, error: unknown): void {
  span.recordException(error instanceof Error ? error : String(error));
  span.setStatus({
    code: SpanStatusCode.ERROR,
    message: error instanceof Error ? error.message : String(error),
  });
  span.end();
}

/**
 * Invokes the thennable of a promise or an APIPromise.
 *
 * This is necessary to safely invoke promises returned by openai sdk methods.
 *
 * Without this wrapper, instrumentation will "consume" returned APIPromise instances,
 * Making them unusable by other openai sdk methods, such as when completions.parse internally
 * calls completions.create, expecting an APIPromise which we would otherwise consume by calling `then` on it.
 *
 * @param promise - The promise to invoke the thennable of
 * @param then - The thennable to invoke
 * @returns The promise with the thennable invoked
 */
function invokeMaybeAPIPromise<T>(promise: APIPromise<T>, then: (value: T) => T): APIPromise<T>;
function invokeMaybeAPIPromise<T>(promise: Promise<T>, then: (value: T) => T): Promise<T>;
function invokeMaybeAPIPromise<T>(promise: T, then: (value: T) => T): T;
function invokeMaybeAPIPromise(promise: unknown, then: (value: unknown) => unknown): unknown {
  if (isAPIPromise<unknown>(promise)) {
    return promise._thenUnwrap(then);
  } else if (promise instanceof Promise) {
    return promise.then(then);
  } else {
    // eslint-disable-next-line no-console
    console.warn("Promise is not an APIPromise or a regular promise, cannot instrument.");
    return promise;
  }
}
