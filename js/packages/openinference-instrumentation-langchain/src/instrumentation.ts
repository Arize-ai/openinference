import type * as CallbackManagerModuleV02 from "@langchain/core/callbacks/manager";
import type { Tracer, TracerProvider } from "@opentelemetry/api";
import { diag } from "@opentelemetry/api";
import type {
  InstrumentationConfig,
  InstrumentationModuleDefinition,
} from "@opentelemetry/instrumentation";
import {
  InstrumentationBase,
  InstrumentationNodeModuleDefinition,
  isWrapped,
} from "@opentelemetry/instrumentation";

import type { TraceConfigOptions } from "@arizeai/openinference-core";
import { OITracer } from "@arizeai/openinference-core";

import { addTracerToHandlers } from "./instrumentationUtils";
import { VERSION } from "./version";

const MODULE_NAME = "@langchain/core/callbacks";

const INSTRUMENTATION_NAME = "@arizeai/openinference-instrumentation-langchain";

/**
 * Flag to check if the openai module has been patched
 * Note: This is a fallback in case the module is made immutable (e.x. Deno, webpack, etc.)
 */
let _isOpenInferencePatched = false;

/**
 * function to check if instrumentation is enabled / disabled
 */
export function isPatched() {
  return _isOpenInferencePatched;
}

type CallbackManagerModule = typeof CallbackManagerModuleV02;

/**
 * An auto instrumentation class for LangChain that creates {@link https://github.com/Arize-ai/openinference/blob/main/spec/attributes/semantic-conventions.md|OpenInference} Compliant spans for LangChain
 * @param instrumentationConfig The config for the instrumentation @see {@link InstrumentationConfig}
 * @param traceConfig The OpenInference trace configuration. Can be used to mask or redact sensitive information on spans. @see {@link TraceConfigOptions}
 */
export class LangChainInstrumentation extends InstrumentationBase<CallbackManagerModule> {
  /**
   * Whether the instrumentation is on. {@link LangChainInstrumentation.enable} sets it to
   * `true` and {@link LangChainInstrumentation.disable} sets it to `false`.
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

  manuallyInstrument(module: CallbackManagerModule) {
    diag.debug(`Manually instrumenting ${MODULE_NAME}`);
    this.patch(module);
  }

  protected init(): InstrumentationModuleDefinition<CallbackManagerModule> {
    const module = new InstrumentationNodeModuleDefinition<CallbackManagerModule>(
      "@langchain/core/dist/callbacks/manager.cjs",
      ["^1.0.0", "^0.3.0", "^0.2.0"], // Only the latest is tested in this module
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
   * {@link LangChainInstrumentation.manuallyInstrument}.
   */
  enable(): void {
    super.enable?.();
    this.openInferenceEnabled = true;
  }

  /**
   * Turns the instrumentation off.
   *
   * In Node.js this runs `InstrumentationBase.disable()`, which unpatches SDK
   * modules that were patched when loaded with `require`. In browser bundles,
   * `InstrumentationBase` has no `disable()`; there this only records that
   * the instrumentation is off.
   */
  disable(): void {
    super.disable?.();
    this.openInferenceEnabled = false;
  }

  /**
   * Reports whether the instrumentation is on. It is on after construction,
   * unless `instrumentationConfig.enabled` is `false`, and until
   * {@link LangChainInstrumentation.disable}. In browser bundles, `InstrumentationBase` has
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

  private patch(
    module: CallbackManagerModule & {
      openInferencePatched?: boolean;
    },
    moduleVersion?: string,
  ) {
    diag.debug(
      `Applying patch for ${MODULE_NAME}${moduleVersion != null ? `@${moduleVersion}` : ""}`,
    );
    if (module?.openInferencePatched || _isOpenInferencePatched) {
      // If already patched, unpatch first to allow re-patching with new instrumentation
      this.unpatch(module, moduleVersion);
    }
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const instrumentation = this;

    /**
     * _configureSync is only available in v0.2.0 and above
     * It was added as a replacement to the configure method which is marked as soon to be deprecated
     * In v0.2.0 and above, the configure method is a wrapper around _configureSync
     * However, configure is not always called, where as _configureSync is always called
     * so we want to patch only configure sync if it's available
     * and only configure if _configureSync is not available so we don't get duplicate traces
     */
    if ("_configureSync" in module.CallbackManager) {
      this._wrap(module.CallbackManager, "_configureSync", (original) => {
        return function (
          this: typeof CallbackManagerModuleV02,
          ...args: Parameters<(typeof CallbackManagerModuleV02.CallbackManager)["_configureSync"]>
        ) {
          const inheritableHandlers = args[0];
          const newInheritableHandlers = addTracerToHandlers(
            instrumentation.oiTracer,
            inheritableHandlers,
          );
          args[0] = newInheritableHandlers;

          return original.apply(this, args);
        };
      });
    }
    _isOpenInferencePatched = true;
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      module.openInferencePatched = true;
    } catch (e) {
      diag.debug(`Failed to set ${MODULE_NAME} patched flag on the module`, e);
    }

    return module;
  }

  private unpatch(
    module?: CallbackManagerModule & {
      openInferencePatched?: boolean;
    },
    moduleVersion?: string,
  ) {
    if (module == null) {
      return undefined;
    }
    diag.debug(
      `Removing patch for ${MODULE_NAME}${moduleVersion != null ? `@${moduleVersion}` : ""}`,
    );
    // oxlint-disable-next-line typescript/unbound-method -- isWrapped inspects without invoking.
    if (isWrapped(module.CallbackManager.configure)) {
      this._unwrap(module.CallbackManager, "configure");
    }
    /**
     * _configureSync is only available in v0.2.0 and above
     * Thus we only want to unwrap it if it's available and has been wrapped
     */
    if (
      "_configureSync" in module.CallbackManager &&
      // oxlint-disable-next-line typescript/unbound-method -- isWrapped inspects without invoking.
      isWrapped(module.CallbackManager._configureSync)
    ) {
      this._unwrap(module.CallbackManager, "_configureSync");
    }
    _isOpenInferencePatched = false;
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      module.openInferencePatched = false;
    } catch (e) {
      diag.warn(`Failed to unset ${MODULE_NAME} patched flag on the module`, e);
    }
    return module;
  }
}
