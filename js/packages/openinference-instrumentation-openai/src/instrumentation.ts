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
  isArray,
  isBoolean,
  isDefined,
  isPresent,
  isRecord,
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
          const span = instrumentation.oiTracer.startSpan(`OpenAI Chat Completions`, {
            kind: SpanKind.INTERNAL,
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
              [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
              [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
              ...getServerAttributes(this),
              ...safelyGetAttributes(() => {
                const { messages: _messages, ...invocationParameters } = body;
                const inputValue = safelyJSONStringify(body);
                const invocationParametersJSON = safelyJSONStringify(invocationParameters);
                return {
                  [SemanticConventions.LLM_MODEL_NAME]: body.model,
                  [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model,
                  ...(inputValue != null
                    ? {
                        [SemanticConventions.INPUT_VALUE]: inputValue,
                        [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
                      }
                    : {}),
                  ...(invocationParametersJSON != null
                    ? {
                        [SemanticConventions.LLM_INVOCATION_PARAMETERS]: invocationParametersJSON,
                      }
                    : {}),
                  ...safelyGetAttributes(() => getLLMInputMessagesAttributes(body)),
                  ...safelyGetAttributes(() => getLLMToolsJSONSchema(body)),
                };
              }),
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
            if (isChatCompletionResponse(result)) {
              // Record the results without letting malformed fields reject the caller's call.
              span.setAttributes(
                safelyGetAttributes(() => {
                  const outputValue = safelyJSONStringify(result);
                  return {
                    ...(outputValue != null
                      ? {
                          [SemanticConventions.OUTPUT_VALUE]: outputValue,
                          [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
                        }
                      : {}),
                    // Override the model from the value sent by the server
                    [SemanticConventions.LLM_MODEL_NAME]: result.model,
                    [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: result.model,
                    ...safelyGetAttributes(() =>
                      getChatCompletionLLMOutputMessagesAttributes(result),
                    ),
                    ...safelyGetAttributes(() => getChatCompletionFinishReasonAttributes(result)),
                    ...safelyGetAttributes(() => getUsageAttributes(result)),
                  };
                }),
              );
              span.setStatus({ code: SpanStatusCode.OK });
              span.end();
            } else if (isStream<ChatCompletionChunk>(result)) {
              // Observe the stream as the caller reads it rather than splitting via tee().
              instrumentChatCompletionStream({ stream: result, span, recordError });
            } else {
              const outputValue = safelyJSONStringify(result);
              if (outputValue != null) {
                span.setAttributes({
                  [SemanticConventions.OUTPUT_VALUE]: outputValue,
                  [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
                });
              }
              span.setStatus({ code: SpanStatusCode.OK });
              span.end();
            }

            return result;
          };
          observeRejection(execPromise, recordError);
          const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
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
          const span = instrumentation.oiTracer.startSpan(`OpenAI Completions`, {
            kind: SpanKind.INTERNAL,
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
              [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
              [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
              ...getServerAttributes(this),
              ...safelyGetAttributes(() => {
                const { prompt: _prompt, ...invocationParameters } = body;
                const invocationParametersJSON = safelyJSONStringify(invocationParameters);
                return {
                  [SemanticConventions.LLM_MODEL_NAME]: body.model,
                  [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model,
                  ...(invocationParametersJSON != null
                    ? {
                        [SemanticConventions.LLM_INVOCATION_PARAMETERS]: invocationParametersJSON,
                      }
                    : {}),
                  ...safelyGetAttributes(() => getCompletionInputValueAndMimeType(body)),
                };
              }),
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
            if (isCompletionResponse(result)) {
              // Record the results
              span.setAttributes(
                safelyGetAttributes(() => {
                  const outputValue = safelyJSONStringify(result);
                  return {
                    ...(outputValue != null
                      ? {
                          [SemanticConventions.OUTPUT_VALUE]: outputValue,
                          [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
                        }
                      : {}),
                    // Override the model from the value sent by the server
                    [SemanticConventions.LLM_MODEL_NAME]: result.model,
                    [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: result.model,
                    ...safelyGetAttributes(() => getCompletionOutputValueAndMimeType(result)),
                    ...safelyGetAttributes(() => getUsageAttributes(result)),
                  };
                }),
              );
              span.setStatus({ code: SpanStatusCode.OK });
              span.end();
            }
            return result;
          };
          observeRejection(execPromise, recordError);
          const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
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
          const span = instrumentation.oiTracer.startSpan(`OpenAI Embeddings`, {
            kind: SpanKind.INTERNAL,
            attributes: {
              [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
              [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
              [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
              ...getServerAttributes(this),
              ...safelyGetAttributes(() => {
                const { input } = body;
                const isStringInput = isString(input);
                const inputValue = isStringInput ? input : safelyJSONStringify(input);
                return {
                  [SemanticConventions.EMBEDDING_MODEL_NAME]: body.model,
                  ...(inputValue != null
                    ? {
                        [SemanticConventions.INPUT_VALUE]: inputValue,
                        [SemanticConventions.INPUT_MIME_TYPE]: isStringInput
                          ? MimeType.TEXT
                          : MimeType.JSON,
                      }
                    : {}),
                  ...safelyGetAttributes(() => getEmbeddingTextAttributes(body)),
                };
              }),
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
            if (result) {
              // Record the results
              span.setAttributes(
                safelyGetAttributes(() => ({
                  // Do not record the output data as it can be large
                  ...safelyGetAttributes(() => getEmbeddingEmbeddingsAttributes(result)),
                  ...safelyGetAttributes(() => getEmbeddingUsageAttributes(result)),
                })),
              );
            }
            span.setStatus({ code: SpanStatusCode.OK });
            span.end();
            return result;
          };
          observeRejection(execPromise, recordError);
          const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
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
            const span = instrumentation.oiTracer.startSpan(`OpenAI Responses`, {
              kind: SpanKind.INTERNAL,
              attributes: {
                [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
                [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
                [SemanticConventions.LLM_PROVIDER]: getLLMProvider(this),
                ...getServerAttributes(this),
                ...safelyGetAttributes(() => {
                  const { input: _messages, ...invocationParameters } = body;
                  const invocationParametersJSON = safelyJSONStringify(invocationParameters);
                  return {
                    [SemanticConventions.LLM_MODEL_NAME]: body.model,
                    [SemanticConventions.LLM_REQUEST_MODEL_NAME]: body.model,
                    ...safelyGetAttributes(() => ({
                      [SemanticConventions.INPUT_VALUE]: stringifyResponseCreateParams(body),
                      [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
                    })),
                    ...(invocationParametersJSON != null
                      ? {
                          [SemanticConventions.LLM_INVOCATION_PARAMETERS]: invocationParametersJSON,
                        }
                      : {}),
                    ...safelyGetAttributes(() => getResponsesInputMessagesAttributes(body)),
                    ...safelyGetAttributes(() => getLLMToolsJSONSchema(body)),
                  };
                }),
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
              const recordSpan = (response?: ResponseType) => {
                if (!isRecord(response)) {
                  span.setStatus({ code: SpanStatusCode.ERROR });
                  span.end();
                  return;
                }
                span.setAttributes(
                  safelyGetAttributes(() => ({
                    ...safelyGetAttributes(() => ({
                      [SemanticConventions.OUTPUT_VALUE]: stringifyResponse(response),
                      [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
                    })),
                    // Override the model from the value sent by the server
                    [SemanticConventions.LLM_MODEL_NAME]: response.model,
                    [SemanticConventions.LLM_RESPONSE_MODEL_NAME]: response.model,
                    ...safelyGetAttributes(() => getResponsesOutputMessagesAttributes(response)),
                    ...safelyGetAttributes(() =>
                      getResponsesOutputImageAttributes({ response, body }),
                    ),
                    ...safelyGetAttributes(() => getResponsesUsageAttributes(response)),
                  })),
                );
                span.setStatus(
                  response.status === "failed"
                    ? {
                        code: SpanStatusCode.ERROR,
                        message:
                          isRecord(response.error) && isString(response.error.message)
                            ? response.error.message
                            : undefined,
                      }
                    : { code: SpanStatusCode.OK },
                );
                span.end();
              };
              if (isResponseCreateResponse(result)) {
                // Record the results, as we have the final result
                recordSpan(result);
              } else if (isStream<ResponseStreamEvent>(result)) {
                // Observe the stream as the caller reads it rather than splitting via tee().
                instrumentResponsesStream({ stream: result, span, recordSpan, recordError });
              } else {
                recordSpan(undefined);
              }

              return result;
            };
            observeRejection(execPromise, recordError);
            const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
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
                ...safelyGetAttributes(() => getDecisionsRequestAttributes(body)),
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
              span.setAttributes(
                safelyGetAttributes(() =>
                  getDecisionsResponseAttributes({
                    response: result,
                    requestModelName:
                      isRecord(body) && isString(body.model) ? body.model : undefined,
                  }),
                ),
              );
              span.setStatus({ code: SpanStatusCode.OK });
              span.end();
              return result;
            };
            observeRejection(execPromise, recordError);
            const wrappedPromise = invokeMaybeAPIPromise(execPromise, wrappedPromiseThen);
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
        return instrumentation.oiTracer.startSpan(`OpenAI Images`, {
          kind: SpanKind.INTERNAL,
          attributes: {
            [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
            [SemanticConventions.LLM_SYSTEM]: LLMSystem.OPENAI,
            [SemanticConventions.LLM_PROVIDER]: getLLMProvider(clientInstance),
            ...getServerAttributes(clientInstance),
            ...safelyGetAttributes(() => {
              // The prompt is user input: keep it out of the invocation parameters so
              // hideInputs masking of input.value is not bypassed.
              const { prompt: _prompt, ...invocationParameters } = requestBody;
              const inputValue = safelyJSONStringify(requestBody);
              const invocationParametersJSON = safelyJSONStringify(invocationParameters);
              return {
                [SemanticConventions.LLM_MODEL_NAME]: isRecord(body)
                  ? (body.model ?? undefined)
                  : undefined,
                [SemanticConventions.LLM_REQUEST_MODEL_NAME]: isRecord(body)
                  ? (body.model ?? undefined)
                  : undefined,
                ...(inputValue != null
                  ? getInputAttributes({ value: inputValue, mimeType: MimeType.JSON })
                  : {}),
                ...(invocationParametersJSON != null
                  ? { [SemanticConventions.LLM_INVOCATION_PARAMETERS]: invocationParametersJSON }
                  : {}),
              };
            }),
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
            const requestBody = isRecord(body) ? { ...body } : {};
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
                requestFormat: isRecord(body) ? body.output_format : undefined,
              }),
            );
            endImagesSpanWithoutResult({
              promise: wrappedPromise,
              span,
              getUploadAttributes,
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
            const { image, mask, ...requestBody } = isRecord(body)
              ? body
              : { image: undefined, mask: undefined };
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
                requestFormat: isRecord(body) ? body.output_format : undefined,
              }),
            );
            endImagesSpanWithoutResult({
              promise: wrappedPromise,
              span,
              getUploadAttributes,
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
            const { image, ...requestBody } = isRecord(body) ? body : { image: undefined };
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
            endImagesSpanWithoutResult({
              promise: wrappedPromise,
              span,
              getUploadAttributes,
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

/**
 * Runs an attribute extractor so that a malformed request or response can never
 * make the instrumentation throw into the caller's code. A failure costs only
 * the attributes that extractor would have produced, and is reported through `diag`.
 *
 * @param getAttributes - Extracts a group of span attributes
 * @returns The extracted attributes, or an empty object if extraction throws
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
 * Finalization registry that settles spans for streams, iterators, or `tee()`
 * branches dropped without being drained, closed, or aborted.
 */
const abandonedStreamRegistry =
  typeof FinalizationRegistry === "function"
    ? new FinalizationRegistry<() => void>((onAbandon) => {
        onAbandon();
      })
    : undefined;

/**
 * Callbacks invoked as a caller drives an OpenAI SDK stream iterator.
 */
interface StreamObserver<Item> {
  /** Called for each yielded item before it is returned to the caller. */
  onEvent: (item: Item) => void;
  /** Called once when the underlying iterator finishes normally (`done: true`). */
  onDone: (params: { isAborted: boolean }) => void;
  /** Called once when the caller exits iteration early, aborts, or drops the stream. */
  onReturn: () => void;
  /** Called once when the underlying iterator throws or rejects. */
  onError: (error: unknown) => void;
}

/**
 * Coordinates settle-once span finalization, abort listening, and GC-based
 * abandonment tracking for a single observed SDK stream.
 */
interface StreamSettlement {
  /** Ends the span at most once and removes abort and finalization hooks. */
  settle: (callback: () => void) => void;
  /** Marks an underlying iterator `next()` or `return()` call as active. */
  onCallStart: () => void;
  /** Marks an underlying iterator `next()` or `return()` call as finished. */
  onCallEnd: () => void;
  /** Returns whether the stream's `AbortSignal` has been aborted. */
  isAborted: () => boolean;
  /** Registers a live consumer handle (stream, iterator, or tee branch) for GC tracking. */
  registerHandle: (target: object) => object;
  /** Marks a consumer handle finished or abandoned; settles the span when none remain. */
  releaseHandle: (token: object) => void;
  /** Removes a superseded handle (e.g., stream handed off to its iterator or tee branches) without settling. */
  dropHandle: (token: object) => void;
}

/**
 * Creates settlement and abandonment-tracking state for an observed stream in
 * an isolated lexical scope that never captures the stream, iterator, or tee
 * branch objects, ensuring `FinalizationRegistry` callbacks cannot retain
 * registered targets and prevent garbage collection.
 *
 * @param params.signal - Optional `AbortSignal` from the stream's `AbortController`
 * @param params.observer - Callbacks that record stream events and end the span
 * @returns Settlement and handle-tracking helpers for the stream
 */
function createStreamSettlement<Item>({
  signal,
  observer,
}: {
  signal: AbortSignal | undefined;
  observer: StreamObserver<Item>;
}): StreamSettlement {
  let isSettled = false;
  let inFlightCalls = 0;
  const activeHandles = new Set<object>();

  const settle = (callback: () => void) => {
    if (isSettled) {
      return;
    }
    isSettled = true;
    signal?.removeEventListener("abort", onAbort);
    for (const token of activeHandles) {
      abandonedStreamRegistry?.unregister(token);
    }
    activeHandles.clear();
    try {
      callback();
    } catch (error) {
      diag.warn(`Failed to finalize ${MODULE_NAME} stream span`, error);
    }
  };

  function onAbort() {
    // OpenAI's SSE iterator aborts controller.signal synchronously in finally
    // before rejecting on mid-stream errors, so defer settlement while an
    // iterator call is active.
    if (inFlightCalls === 0) {
      settle(() => observer.onReturn());
    }
  }

  if (signal?.aborted) {
    settle(() => observer.onReturn());
  } else {
    signal?.addEventListener("abort", onAbort, { once: true });
  }

  const releaseHandle = (token: object) => {
    if (!activeHandles.delete(token)) {
      return;
    }
    abandonedStreamRegistry?.unregister(token);
    if (inFlightCalls === 0 && activeHandles.size === 0) {
      settle(() => observer.onReturn());
    }
  };

  const registerHandle = (target: object): object => {
    if (isSettled) {
      return {};
    }
    const token = {};
    activeHandles.add(token);
    abandonedStreamRegistry?.register(target, () => releaseHandle(token), token);
    return token;
  };

  const dropHandle = (token: object) => {
    if (!activeHandles.delete(token)) {
      return;
    }
    abandonedStreamRegistry?.unregister(token);
  };

  const onCallStart = () => {
    inFlightCalls += 1;
  };

  const onCallEnd = () => {
    inFlightCalls -= 1;
    if (inFlightCalls === 0 && (signal?.aborted || activeHandles.size === 0)) {
      settle(() => observer.onReturn());
    }
  };

  const isAborted = () => Boolean(signal?.aborted);

  return {
    settle,
    onCallStart,
    onCallEnd,
    isAborted,
    registerHandle,
    releaseHandle,
    dropHandle,
  };
}

/**
 * Type guard for an async iterator returned by the OpenAI SDK stream factory.
 *
 * @param value - Value returned by the stream's iterator factory
 * @returns Whether the value exposes a `next` method
 */
function isAsyncIterator<Item>(value: unknown): value is AsyncIterator<Item> {
  return (
    isPresent(value) &&
    typeof value === "object" &&
    "next" in value &&
    typeof value.next === "function"
  );
}

/**
 * Narrows the value returned by the SDK stream's iterator factory.
 *
 * @param value - Value returned by the stream's iterator factory
 * @returns The narrowed async iterator
 */
function getAsyncIterator<Item>(value: unknown): AsyncIterator<Item> {
  if (isAsyncIterator<Item>(value)) {
    return value;
  }
  throw new TypeError(`${MODULE_NAME} stream iterator factory did not return an iterator`);
}

/**
 * Type guard checking whether a result is an async-iterable SDK stream.
 *
 * @param value - Result returned by a wrapped OpenAI SDK method
 * @returns Whether the value exposes `Symbol.asyncIterator`
 */
function isStream<Item>(value: unknown): value is Stream<Item> {
  return (
    isPresent(value) &&
    typeof value === "object" &&
    Symbol.asyncIterator in value &&
    typeof value[Symbol.asyncIterator] === "function"
  );
}

/**
 * Wraps a stream iterator so each item, normal completion, early return, and
 * failure are reported to the observer without changing the iterator's
 * behavior or buffering ahead of the caller.
 *
 * Calls are forwarded to the SDK iterator unchanged so `return()` still aborts
 * the HTTP request when the caller stops reading early. Settlement and call
 * tracking are shared with `observeStream` so `abort` events do not pre-empt
 * an in-flight `next()` that is about to surface a mid-stream error.
 *
 * @param params.iterator - The underlying SDK stream iterator
 * @param params.observer - Callbacks that update and end the span
 * @param params.settlement - Shared settlement and abort state for the stream
 * @returns An async iterator forwarding calls to the underlying iterator
 */
function wrapStreamIterator<Item>({
  iterator,
  observer,
  settlement,
}: {
  iterator: AsyncIterator<Item>;
  observer: StreamObserver<Item>;
  settlement: StreamSettlement;
}): AsyncIterator<Item> {
  return {
    async next() {
      settlement.onCallStart();
      try {
        let result: IteratorResult<Item>;
        try {
          result = await iterator.next();
        } catch (error) {
          settlement.settle(() => observer.onError(error));
          throw error;
        }
        if (result.done) {
          settlement.settle(() => observer.onDone({ isAborted: settlement.isAborted() }));
        } else {
          try {
            observer.onEvent(result.value);
          } catch (error) {
            diag.warn(`Failed to record a ${MODULE_NAME} stream event`, error);
          }
        }
        return result;
      } finally {
        settlement.onCallEnd();
      }
    },
    async return(value?: unknown) {
      settlement.onCallStart();
      try {
        const result: IteratorResult<Item> = iterator.return
          ? await iterator.return(value)
          : { done: true, value };
        settlement.settle(() => observer.onReturn());
        return result;
      } catch (error) {
        settlement.settle(() => observer.onError(error));
        throw error;
      } finally {
        settlement.onCallEnd();
      }
    },
  };
}

/**
 * Wraps a `tee()` branch iterator so normal completion, early return, failure,
 * or garbage collection releases the branch's active handle in `settlement`.
 *
 * @param params.iterator - The branch's underlying async iterator
 * @param params.settlement - Shared settlement state for the root stream
 * @returns An async iterator forwarding calls unchanged while tracking branch lifetime
 */
function wrapTeeBranchIterator<Item>({
  iterator,
  settlement,
}: {
  iterator: AsyncIterator<Item>;
  settlement: StreamSettlement;
}): AsyncIterator<Item> {
  const wrappedIterator: AsyncIterator<Item> = {
    async next() {
      try {
        const result = await iterator.next();
        if (result.done) {
          settlement.releaseHandle(iteratorToken);
        }
        return result;
      } catch (error) {
        settlement.releaseHandle(iteratorToken);
        throw error;
      }
    },
    async return(value?: unknown) {
      try {
        return iterator.return ? await iterator.return(value) : { done: true, value };
      } finally {
        settlement.releaseHandle(iteratorToken);
      }
    },
  };
  const iteratorToken = settlement.registerHandle(wrappedIterator);
  return wrappedIterator;
}

/**
 * Tracks a `Stream` branch returned by `tee()` so closing, further splitting,
 * or garbage-collecting the branch updates the root stream's active handle set
 * without prematurely ending the span while sibling branches are still alive.
 *
 * @param params.branch - A branch stream returned by `Stream.prototype.tee()`
 * @param params.settlement - Shared settlement state for the root stream
 */
function trackTeeBranch<Item>({
  branch,
  settlement,
}: {
  branch: Stream<Item>;
  settlement: StreamSettlement;
}): void {
  let branchToken: object | undefined = settlement.registerHandle(branch);
  let isSplitting = false;
  let isWrappingIterator = false;

  const wrapBranchIterator = (iterator: AsyncIterator<Item>): AsyncIterator<Item> => {
    if (isSplitting) {
      return iterator;
    }
    const wrappedIterator = wrapTeeBranchIterator({ iterator, settlement });
    if (isDefined(branchToken)) {
      settlement.dropHandle(branchToken);
      branchToken = undefined;
    }
    return wrappedIterator;
  };

  const iteratorFactory: unknown = Reflect.get(branch, "iterator");
  if (typeof iteratorFactory === "function") {
    Reflect.set(branch, "iterator", () => {
      const iterator = getAsyncIterator<Item>(Reflect.apply(iteratorFactory, branch, []));
      if (isWrappingIterator) {
        return iterator;
      }
      return wrapBranchIterator(iterator);
    });
  }

  const asyncIterator = branch[Symbol.asyncIterator].bind(branch);
  Object.defineProperty(branch, Symbol.asyncIterator, {
    configurable: true,
    writable: true,
    value: () => {
      isWrappingIterator = true;
      let iterator: AsyncIterator<Item>;
      try {
        iterator = asyncIterator();
      } finally {
        isWrappingIterator = false;
      }
      return wrapBranchIterator(iterator);
    },
  });

  const teeFactory: unknown = Reflect.get(branch, "tee");
  if (typeof teeFactory === "function") {
    Reflect.set(branch, "tee", () => {
      isSplitting = true;
      let childBranches: unknown;
      try {
        childBranches = Reflect.apply(teeFactory, branch, []);
      } finally {
        isSplitting = false;
      }
      if (
        isArray(childBranches) &&
        childBranches.length > 0 &&
        childBranches.every((child) => isStream<Item>(child))
      ) {
        for (const childBranch of childBranches) {
          trackTeeBranch({ branch: childBranch, settlement });
        }
        if (isDefined(branchToken)) {
          settlement.dropHandle(branchToken);
          branchToken = undefined;
        }
      }
      return childBranches;
    });
  }
}

/**
 * Attaches an observer to an OpenAI SDK `Stream` so events are recorded as the
 * caller reads them instead of splitting the stream with `tee()`.
 *
 * Both `iterator` and `Symbol.asyncIterator` are wrapped because `tee()` and
 * `toReadableStream()` consume `iterator()`, whereas `openai` 7.x Chat
 * Completions wraps `iterator()` in an own async generator whose `return()`
 * closes without invoking `iterator()` if called before the first `next()`.
 * Observing `controller.signal` ensures streams aborted before iteration also
 * settle their span.
 *
 * Active consumer handles (the stream itself, its first iterator, and any
 * branches produced by `tee()`) are registered with `FinalizationRegistry` so
 * streams or `tee()` branches dropped without being drained, closed, or aborted
 * still end their span once garbage-collected. Because JS GC timing is
 * non-deterministic (and `FinalizationRegistry` callbacks may not run before
 * process exit), callers should still close or abort abandoned streams for
 * deterministic span completion.
 *
 * Only the first iterator is observed: the response can be read once, so a
 * later one only gets the SDK's "consumed stream" error, which belongs to that
 * caller and must not end the span while the first is still reading.
 *
 * @param params.stream - The SDK stream returned to the caller
 * @param params.observer - Callbacks that record stream events and end the span
 */
function observeStream<Item>({
  stream,
  observer,
}: {
  stream: Stream<Item>;
  observer: StreamObserver<Item>;
}): void {
  const controllerSignal = stream.controller?.signal;
  const signal =
    controllerSignal &&
    isBoolean(controllerSignal.aborted) &&
    typeof controllerSignal.addEventListener === "function" &&
    typeof controllerSignal.removeEventListener === "function"
      ? controllerSignal
      : undefined;

  const settlement = createStreamSettlement({ signal, observer });
  if (settlement.isAborted()) {
    return;
  }

  let streamToken: object | undefined = settlement.registerHandle(stream);
  let isObserving = false;
  let isSplitting = false;

  const observeFirst = (iterator: AsyncIterator<Item>): AsyncIterator<Item> => {
    if (isObserving) {
      return iterator;
    }
    isObserving = true;
    const wrappedIterator = wrapStreamIterator({ iterator, observer, settlement });
    if (!isSplitting) {
      settlement.registerHandle(wrappedIterator);
      if (isDefined(streamToken)) {
        settlement.dropHandle(streamToken);
        streamToken = undefined;
      }
    }
    return wrappedIterator;
  };

  const iteratorFactory: unknown = Reflect.get(stream, "iterator");
  if (typeof iteratorFactory === "function") {
    Reflect.set(stream, "iterator", () =>
      observeFirst(getAsyncIterator<Item>(Reflect.apply(iteratorFactory, stream, []))),
    );
  }
  const asyncIterator = stream[Symbol.asyncIterator].bind(stream);
  Object.defineProperty(stream, Symbol.asyncIterator, {
    configurable: true,
    writable: true,
    value: () => observeFirst(asyncIterator()),
  });

  const teeFactory: unknown = Reflect.get(stream, "tee");
  if (typeof teeFactory === "function") {
    Reflect.set(stream, "tee", () => {
      const wasObserving = isObserving;
      isSplitting = !wasObserving;
      let branches: unknown;
      try {
        branches = Reflect.apply(teeFactory, stream, []);
      } finally {
        isSplitting = false;
      }
      if (
        !wasObserving &&
        isArray(branches) &&
        branches.length > 0 &&
        branches.every((branch) => isStream<Item>(branch))
      ) {
        for (const branch of branches) {
          trackTeeBranch({ branch, settlement });
        }
        if (isDefined(streamToken)) {
          settlement.dropHandle(streamToken);
          streamToken = undefined;
        }
      }
      return branches;
    });
  }
}

type ImagesStreamEvent = ImageEditStreamEvent | ImageGenStreamEvent;
type ImagesResult = ImagesResponse | Stream<ImagesStreamEvent>;

function isImagesStream(result: unknown): result is Stream<ImagesStreamEvent> {
  return isStream<ImagesStreamEvent>(result) && "tee" in result && typeof result.tee === "function";
}

function isCompletedImageEvent(
  event: ImagesStreamEvent,
): event is ImageEditCompletedEvent | ImageGenCompletedEvent {
  return event.type === "image_edit.completed" || event.type === "image_generation.completed";
}

/**
 * Observes a streamed Images response as the caller iterates it and ends the span
 * once iteration finishes, returns early, or fails.
 *
 * @param params.stream - The Images SDK stream returned to the caller
 * @param params.span - The Images span, ended when the stream finishes
 * @param params.getUploadAttributes - Gets the upload attributes read so far
 */
function instrumentImagesStream({
  stream,
  span,
  getUploadAttributes,
}: {
  stream: Stream<ImagesStreamEvent>;
  span: Span;
  getUploadAttributes: () => Attributes;
}): void {
  // A request for several images streams one completed event for each of them.
  const completedEvents: Array<ImageEditCompletedEvent | ImageGenCompletedEvent> = [];

  const recordCompletedImageAttributes = () => {
    const lastCompletedEvent = completedEvents[completedEvents.length - 1];
    if (lastCompletedEvent === undefined) {
      return false;
    }
    span.setAttributes(
      safelyGetAttributes(() => ({
        ...getOutputAttributes({
          value: stringifyCompletedImageEvent(lastCompletedEvent),
          mimeType: MimeType.JSON,
        }),
        ...getCompletedImageEventAttributes(completedEvents),
      })),
    );
    return true;
  };

  observeStream({
    stream,
    observer: {
      onEvent: (event) => {
        if (isPresent(event) && typeof event === "object" && isCompletedImageEvent(event)) {
          completedEvents.push(event);
        }
      },
      onDone: ({ isAborted }) => {
        const hasCompletedImages = recordCompletedImageAttributes();
        if (hasCompletedImages) {
          span.setStatus({ code: SpanStatusCode.OK });
        } else if (!isAborted) {
          // An aborted request ends the stream without a completed image, but without an error either
          span.setStatus({ code: SpanStatusCode.ERROR });
        }
        span.setAttributes(getUploadAttributes());
        span.end();
      },
      onReturn: () => {
        recordCompletedImageAttributes();
        span.setAttributes(getUploadAttributes());
        span.end();
      },
      onError: (error) => {
        recordCompletedImageAttributes();
        span.setAttributes(getUploadAttributes());
        endSpanWithError(span, error);
      },
    },
  });
}

/**
 * Observes a streamed Responses reply as the caller iterates it and records the
 * final response event onto the span once the stream completes, returns early, or fails.
 *
 * @param params.stream - The Responses SDK stream returned to the caller
 * @param params.span - The Responses span, ended when the stream finishes
 * @param params.recordSpan - Records a completed/incomplete/failed response and ends the span
 * @param params.recordError - Records a stream failure and ends the span
 */
function instrumentResponsesStream({
  stream,
  span,
  recordSpan,
  recordError,
}: {
  stream: Stream<ResponseStreamEvent>;
  span: Span;
  recordSpan: (response?: ResponseType) => void;
  recordError: (error: unknown) => void;
}): void {
  let finalResponse: ResponseType | undefined;
  observeStream({
    stream,
    observer: {
      onEvent: (event) => {
        if (!isPresent(event) || typeof event !== "object") {
          return;
        }
        switch (event.type) {
          // A stream can end on any of these; the incomplete and failed ones still carry the
          // partial output and the usage.
          case "response.completed":
          case "response.incomplete":
          case "response.failed": {
            finalResponse = event.response;
            break;
          }
        }
      },
      onDone: ({ isAborted }) => {
        // An aborted request ends the stream without an error or a final
        // response, so leave the status unset.
        if (!finalResponse && isAborted) {
          span.end();
          return;
        }
        recordSpan(finalResponse);
      },
      onReturn: () => {
        if (finalResponse) {
          recordSpan(finalResponse);
          return;
        }
        span.end();
      },
      onError: recordError,
    },
  });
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
    instrumentImagesStream({ stream: result, span, getUploadAttributes });
    return result;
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
 * Ends an Images span when its APIPromise finishes without a result to record, which happens when
 * the caller only asks for the raw response, or when the response body fails to parse.
 *
 * This watches the promise's own methods because parsing the body from here would consume it
 * before the caller reads it.
 *
 * @param params.promise - The promise returned to the caller
 * @param params.span - The span to end
 * @param params.getUploadAttributes - Gets the input attributes read so far
 * @param params.recordError - Records an error on the span and ends it
 */
function endImagesSpanWithoutResult({
  promise,
  span,
  getUploadAttributes,
  recordError,
}: {
  promise: unknown;
  span: Span;
  getUploadAttributes: () => Attributes;
  recordError: (error: unknown) => void;
}): void {
  if (!isAPIPromise<unknown>(promise)) return;
  // parse is private in the SDK's types, but then() and withResponse() both go through it.
  const parse: unknown = Reflect.get(promise, "parse");
  if (typeof parse !== "function") return;
  const asResponse = promise.asResponse.bind(promise);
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
        // withResponse() also parses, which records the result and ends the span.
        if (isParsing || !span.isRecording()) return;
        span.setAttributes(getUploadAttributes());
        span.setStatus({ code: SpanStatusCode.OK });
        span.end();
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
  return isRecord(response) && "object" in response && response.object === "response";
}

/**
 * type-guard that checks if the response is a chat completion response
 */
function isChatCompletionResponse(
  response: Stream<ChatCompletionChunk> | ChatCompletion,
): response is ChatCompletion {
  return isRecord(response) && "choices" in response;
}

/**
 * type-guard that checks if the response is a completion response
 */
function isCompletionResponse(response: Stream<Completion> | Completion): response is Completion {
  return isRecord(response) && "choices" in response;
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
 * Observes a Chat Completions stream as the caller iterates it and adds the
 * aggregated output to the span.
 *
 * The span ends with status OK when the stream is read to the end, with status
 * ERROR when reading it fails, and with the status unset when the request is
 * aborted or the caller exits the loop early. In every case it keeps what was
 * streamed so far.
 *
 * @param params.stream - The Chat Completions SDK stream returned to the caller
 * @param params.span - The Chat Completions span, ended when the stream finishes
 * @param params.recordError - Records a stream error on the span and ends it
 */
function instrumentChatCompletionStream({
  stream,
  span,
  recordError,
}: {
  stream: Stream<ChatCompletionChunk>;
  span: Span;
  recordError: (error: unknown) => void;
}): void {
  let streamResponse = "";
  // Tool and function call attributes arrive in partial diffs across chunks
  // and are aggregated into a single assistant output message on the span.
  const toolAndFunctionCallAttributes: Attributes = {};
  const getToolCallIndex = createStreamToolCallIndexResolver();
  let finishReason: string | undefined;
  // The model that served the stream, which every chunk repeats.
  let responseModel: string | undefined;

  const recordStreamAttributes = () => {
    const messageIndexPrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.`;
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
    for (const [key, value] of Object.entries(toolAndFunctionCallAttributes)) {
      attributes[`${messageIndexPrefix}${key}`] = value;
    }
    span.setAttributes(attributes);
  };

  observeStream({
    stream,
    observer: {
      onEvent: (chunk) => {
        if (!isPresent(chunk) || typeof chunk !== "object") {
          return;
        }
        if (isString(chunk.model) && chunk.model) {
          responseModel = chunk.model;
        }
        // With `stream_options.include_usage`, the final chunk carries the request's
        // usage and an empty `choices` array, so read it before the guard below.
        if (chunk.usage) {
          span.setAttributes(safelyGetAttributes(() => getUsageAttributes(chunk)));
        }
        if (!Array.isArray(chunk.choices) || chunk.choices.length <= 0) {
          return;
        }
        const choice = chunk.choices[0];
        if (!isPresent(choice) || typeof choice !== "object") {
          return;
        }
        if (choice.delta && isString(choice.delta.content) && choice.delta.content) {
          streamResponse += choice.delta.content;
        }
        if (isString(choice.finish_reason) && choice.finish_reason) {
          finishReason = choice.finish_reason;
        }
        const toolAndFunctionCallAttributesDiff = safelyGetAttributes(() =>
          getToolAndFunctionCallAttributesFromStreamChunk(chunk, getToolCallIndex),
        );
        for (const [key, value] of Object.entries(toolAndFunctionCallAttributesDiff)) {
          if (isString(toolAndFunctionCallAttributes[key]) && isString(value)) {
            toolAndFunctionCallAttributes[key] += value;
          } else if (isString(value)) {
            toolAndFunctionCallAttributes[key] = value;
          }
        }
      },
      onDone: ({ isAborted }) => {
        recordStreamAttributes();
        // An aborted request ends the stream without an error, but did not run to completion.
        if (!isAborted) {
          span.setStatus({ code: SpanStatusCode.OK });
        }
        span.end();
      },
      onReturn: () => {
        recordStreamAttributes();
        span.end();
      },
      onError: (error) => {
        recordStreamAttributes();
        recordError(error);
      },
    },
  });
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
