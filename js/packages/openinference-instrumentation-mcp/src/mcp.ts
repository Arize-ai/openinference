import type * as ClientSSEModule from "@modelcontextprotocol/sdk/client/sse.js";
import type * as ClientStdioModule from "@modelcontextprotocol/sdk/client/stdio.js";
import type * as ClientStreamableHTTPModule from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import type * as ServerSSEModule from "@modelcontextprotocol/sdk/server/sse.js";
import type * as ServerStdioModule from "@modelcontextprotocol/sdk/server/stdio.js";
import type * as ServerStreamableHTTPModule from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import type { Transport } from "@modelcontextprotocol/sdk/shared/transport.js";
import type { JSONRPCMessage, JSONRPCRequest } from "@modelcontextprotocol/sdk/types.js";
import { context, diag, propagation } from "@opentelemetry/api";
import type { Context, TextMapGetter } from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";
import type { InstrumentationConfig } from "@opentelemetry/instrumentation";
import {
  InstrumentationBase,
  InstrumentationNodeModuleDefinition,
} from "@opentelemetry/instrumentation";

import { isDefined, isRecord, isString } from "@arizeai/openinference-core";

import { VERSION } from "./version";

/**
 * Maximum string length accepted for values read from incoming MCP `params._meta`.
 * Matches W3C Baggage's `BAGGAGE_MAX_TOTAL_LENGTH` (8192) and comfortably exceeds
 * W3C Trace Context's `tracestate` limit (512).
 */
const MAX_META_PROPAGATION_VALUE_LENGTH = 8192;

/**
 * Restricted {@link TextMapGetter} for untrusted MCP `params._meta` payloads.
 * Returns only own string properties within {@link MAX_META_PROPAGATION_VALUE_LENGTH}
 * so non-string values (such as deeply nested arrays) and oversized strings cannot
 * reach OpenTelemetry propagators.
 */
const META_TEXT_MAP_GETTER: TextMapGetter<unknown> = {
  /**
   * Reads an own string property within {@link MAX_META_PROPAGATION_VALUE_LENGTH}.
   * @param carrier - Incoming `params._meta` value.
   * @param key - Propagation header name requested by the propagator.
   * @returns The string value when safe to extract, or `undefined` otherwise.
   */
  get(carrier: unknown, key: string): string | undefined {
    if (!isRecord(carrier) || !Object.prototype.hasOwnProperty.call(carrier, key)) {
      return undefined;
    }
    const value = carrier[key];
    if (!isString(value) || value.length > MAX_META_PROPAGATION_VALUE_LENGTH) {
      return undefined;
    }
    return value;
  },
  /**
   * Lists own keys whose values are strings within {@link MAX_META_PROPAGATION_VALUE_LENGTH}.
   * @param carrier - Incoming `params._meta` value.
   * @returns Safe string-valued property names on `carrier`.
   */
  keys(carrier: unknown): string[] {
    if (!isRecord(carrier)) {
      return [];
    }
    return Object.keys(carrier).filter((key) => {
      const value = carrier[key];
      return isString(value) && value.length <= MAX_META_PROPAGATION_VALUE_LENGTH;
    });
  },
};

const CLIENT_SSE_MODULE_NAME = "@modelcontextprotocol/sdk/client/sse";
const SERVER_SSE_MODULE_NAME = "@modelcontextprotocol/sdk/server/sse";
const CLIENT_STDIO_MODULE_NAME = "@modelcontextprotocol/sdk/client/stdio";
const SERVER_STDIO_MODULE_NAME = "@modelcontextprotocol/sdk/server/stdio";
const CLIENT_STREAMABLE_HTTP_MODULE_NAME = "@modelcontextprotocol/sdk/client/streamableHttp";
const SERVER_STREAMABLE_HTTP_MODULE_NAME = "@modelcontextprotocol/sdk/server/streamableHttp";

/**
 * Flags to check if a module has already been patched.
 * Note: This is a fallback in case the module is made immutable (e.x. Deno, webpack, etc.)
 */
const patchedModules = {
  [CLIENT_SSE_MODULE_NAME]: false,
  [SERVER_SSE_MODULE_NAME]: false,
  [CLIENT_STDIO_MODULE_NAME]: false,
  [SERVER_STDIO_MODULE_NAME]: false,
  [CLIENT_STREAMABLE_HTTP_MODULE_NAME]: false,
  [SERVER_STREAMABLE_HTTP_MODULE_NAME]: false,
};

/**
 * function to check if instrumentation is enabled / disabled for the module
 */
export function isPatched(moduleName: keyof typeof patchedModules) {
  return patchedModules[moduleName];
}

/**
 * Instrumentation for the MCP SDK which propagates context between client and server to allow
 * traces to be connected across tool calls.
 * @param instrumentationConfig The config for the instrumentation @see {@link InstrumentationConfig}
 */
export class MCPInstrumentation extends InstrumentationBase<InstrumentationConfig> {
  /**
   * Whether the instrumentation is on. {@link MCPInstrumentation.enable} sets it to
   * `true` and {@link MCPInstrumentation.disable} sets it to `false`.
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
  constructor({
    instrumentationConfig,
  }: {
    /**
     * The config for the instrumentation
     * @see {@link InstrumentationConfig}
     */
    instrumentationConfig?: InstrumentationConfig;
  } = {}) {
    super("@arizeai/openinference-instrumentation-mcp", VERSION, instrumentationConfig);
  }

  /**
   * Manually instruments the MCP client and/or server modules. Currently, auto-instrumentation does not work
   * with the MCP SDK and this method must be used to enable instrumentation.
   * @param {Object} modules - The modules to manually instrument.
   * @param {typeof ClientSSEModule} modules.clientSSEModule - The MCP client SSE module, e.g. require('@modelcontextprotocol/sdk/client/sse.js')
   * @param {typeof ServerSSEModule} modules.serverSSEModule - The MCP server SSE module, e.g. require('@modelcontextprotocol/sdk/server/sse.js')
   * @param {typeof ClientStdioModule} modules.clientStdioModule - The MCP client stdio module, e.g. require('@modelcontextprotocol/sdk/server/stdio.js')
   * @param {typeof ServerStdioModule} modules.serverStdioModule - The MCP server stdio module, e.g. require('@modelcontextprotocol/sdk/client/stdio.js')
   * @param {typeof ClientStreamableHTTPModule} modules.clientStreamableHTTPModule - The MCP client streamable HTTP module, e.g. require('@modelcontextprotocol/sdk/client/streamableHttp.js')
   * @param {typeof ServerStreamableHTTPModule} modules.serverStreamableHTTPModule - The MCP server streamable HTTP module, e.g. require('@modelcontextprotocol/sdk/server/streamableHttp.js')
   */
  public manuallyInstrument({
    clientSSEModule,
    serverSSEModule,
    clientStdioModule,
    serverStdioModule,
    clientStreamableHTTPModule,
    serverStreamableHTTPModule,
  }: {
    clientSSEModule?: typeof ClientSSEModule;
    serverSSEModule?: typeof ServerSSEModule;
    clientStdioModule?: typeof ClientStdioModule;
    serverStdioModule?: typeof ServerStdioModule;
    clientStreamableHTTPModule?: typeof ClientStreamableHTTPModule;
    serverStreamableHTTPModule?: typeof ServerStreamableHTTPModule;
  }) {
    if (clientSSEModule) {
      diag.debug(`Manually instrumenting ${CLIENT_SSE_MODULE_NAME}`);
      this._patchClientSSEModule(clientSSEModule);
    }
    if (serverSSEModule) {
      diag.debug(`Manually instrumenting ${SERVER_SSE_MODULE_NAME}`);
      this._patchServerSSEModule(serverSSEModule);
    }
    if (clientStdioModule) {
      diag.debug(`Manually instrumenting ${CLIENT_STDIO_MODULE_NAME}`);
      this._patchClientStdioModule(clientStdioModule);
    }
    if (serverStdioModule) {
      diag.debug(`Manually instrumenting ${SERVER_STDIO_MODULE_NAME}`);
      this._patchServerStdioModule(serverStdioModule);
    }
    if (clientStreamableHTTPModule) {
      diag.debug(`Manually instrumenting ${CLIENT_STREAMABLE_HTTP_MODULE_NAME}`);
      this._patchClientStreamableHTTPModule(clientStreamableHTTPModule);
    }
    if (serverStreamableHTTPModule) {
      diag.debug(`Manually instrumenting ${SERVER_STREAMABLE_HTTP_MODULE_NAME}`);
      this._patchServerStreamableHTTPModule(serverStreamableHTTPModule);
    }
  }

  protected override init() {
    return [
      new InstrumentationNodeModuleDefinition(
        "@modelcontextprotocol/sdk/client/sse.js",
        [">=1.0.0"],
        this._patchClientSSEModule.bind(this),
        this._unpatchClientSSEModule.bind(this),
      ),
      new InstrumentationNodeModuleDefinition(
        "@modelcontextprotocol/sdk/server/sse.js",
        [">=1.0.0"],
        this._patchServerSSEModule.bind(this),
        this._unpatchServerSSEModule.bind(this),
      ),
      new InstrumentationNodeModuleDefinition(
        "@modelcontextprotocol/sdk/client/stdio.js",
        [">=1.0.0"],
        this._patchClientStdioModule.bind(this),
        this._unpatchClientStdioModule.bind(this),
      ),
      new InstrumentationNodeModuleDefinition(
        "@modelcontextprotocol/sdk/server/stdio.js",
        [">=1.0.0"],
        this._patchServerStdioModule.bind(this),
        this._unpatchServerStdioModule.bind(this),
      ),
      new InstrumentationNodeModuleDefinition(
        "@modelcontextprotocol/sdk/client/streamableHttp.js",
        [">=1.10.0"],
        this._patchClientStreamableHTTPModule.bind(this),
        this._unpatchClientStreamableHTTPModule.bind(this),
      ),
      new InstrumentationNodeModuleDefinition(
        "@modelcontextprotocol/sdk/server/streamableHttp.js",
        [">=1.10.0"],
        this._patchServerStreamableHTTPModule.bind(this),
        this._unpatchServerStreamableHTTPModule.bind(this),
      ),
    ];
  }

  /**
   * Turns the instrumentation on.
   *
   * In Node.js this runs `InstrumentationBase.enable()`, which patches the SDK
   * when it is loaded with `require`. In browser bundles, such as web apps and
   * Electron renderer processes, `InstrumentationBase` has no `enable()` and
   * calls this method from its constructor; there this only records that the
   * instrumentation is on. In a browser bundle, patch the SDK with
   * {@link MCPInstrumentation.manuallyInstrument}.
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
   * {@link MCPInstrumentation.disable}. In browser bundles, `InstrumentationBase` has
   * no `isEnabled()`, so the instrumentor tracks the state itself, the same
   * way on every platform.
   *
   * @returns `true` between `enable()` and `disable()`.
   */
  isEnabled(): boolean {
    return this.openInferenceEnabled === true;
  }

  private _patchClientSSEModule(module: typeof ClientSSEModule, moduleVersion?: string) {
    return this._patchTransport(
      module,
      CLIENT_SSE_MODULE_NAME,
      moduleVersion,
      module.SSEClientTransport,
    );
  }

  private _unpatchClientSSEModule(module: typeof ClientSSEModule) {
    return this._unpatchTransport(module, CLIENT_SSE_MODULE_NAME, module.SSEClientTransport);
  }

  private _patchServerSSEModule(module: typeof ServerSSEModule, moduleVersion?: string) {
    return this._patchTransport(
      module,
      SERVER_SSE_MODULE_NAME,
      moduleVersion,
      module.SSEServerTransport,
    );
  }

  private _unpatchServerSSEModule(module: typeof ServerSSEModule) {
    return this._unpatchTransport(module, SERVER_SSE_MODULE_NAME, module.SSEServerTransport);
  }

  private _patchClientStdioModule(module: typeof ClientStdioModule, moduleVersion?: string) {
    return this._patchTransport(
      module,
      CLIENT_STDIO_MODULE_NAME,
      moduleVersion,
      module.StdioClientTransport,
    );
  }

  private _unpatchClientStdioModule(module: typeof ClientStdioModule) {
    return this._unpatchTransport(module, CLIENT_STDIO_MODULE_NAME, module.StdioClientTransport);
  }

  private _patchServerStdioModule(module: typeof ServerStdioModule, moduleVersion?: string) {
    return this._patchTransport(
      module,
      SERVER_STDIO_MODULE_NAME,
      moduleVersion,
      module.StdioServerTransport,
    );
  }

  private _unpatchServerStdioModule(module: typeof ServerStdioModule) {
    return this._unpatchTransport(module, SERVER_STDIO_MODULE_NAME, module.StdioServerTransport);
  }

  private _patchClientStreamableHTTPModule(
    module: typeof ClientStreamableHTTPModule,
    moduleVersion?: string,
  ) {
    return this._patchTransport(
      module,
      CLIENT_STREAMABLE_HTTP_MODULE_NAME,
      moduleVersion,
      module.StreamableHTTPClientTransport,
    );
  }

  private _unpatchClientStreamableHTTPModule(module: typeof ClientStreamableHTTPModule) {
    return this._unpatchTransport(
      module,
      CLIENT_STREAMABLE_HTTP_MODULE_NAME,
      module.StreamableHTTPClientTransport,
    );
  }

  private _patchServerStreamableHTTPModule(
    module: typeof ServerStreamableHTTPModule,
    moduleVersion?: string,
  ) {
    return this._patchTransport(
      module,
      SERVER_STREAMABLE_HTTP_MODULE_NAME,
      moduleVersion,
      module.StreamableHTTPServerTransport,
    );
  }

  private _unpatchServerStreamableHTTPModule(module: typeof ServerStreamableHTTPModule) {
    return this._unpatchTransport(
      module,
      SERVER_STREAMABLE_HTTP_MODULE_NAME,
      module.StreamableHTTPServerTransport,
    );
  }

  private _patchTransport<M, U extends Transport>(
    module: M & { openInferencePatched?: boolean },
    moduleName: keyof typeof patchedModules,
    moduleVersion: string | undefined,
    transportClass: { prototype: U },
  ) {
    diag.debug(`Applying patch for ${moduleName}@${moduleVersion}`);
    if (module?.openInferencePatched || patchedModules[moduleName]) {
      return module;
    }

    this._wrap(transportClass.prototype, "send", this._getTransportSendPatch());

    this._wrap(transportClass.prototype, "start", this._getTransportStartPatch());

    patchedModules[moduleName] = true;
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      module.openInferencePatched = true;
    } catch (e) {
      diag.debug(`Failed to set ${moduleName} patched flag on the module`, e);
    }

    return module;
  }

  private _unpatchTransport<M, U extends Transport>(
    module: M & { openInferencePatched?: boolean },
    moduleName: keyof typeof patchedModules,
    transportClass: { prototype: U },
  ) {
    this._unwrap(transportClass.prototype, "send");
    this._unwrap(transportClass.prototype, "start");

    patchedModules[moduleName] = false;
    try {
      // This can fail if the module is made immutable via the runtime or bundler
      module.openInferencePatched = false;
    } catch (e) {
      diag.warn(`Failed to unset ${moduleName} patched flag on the module`, e);
    }

    return module;
  }

  private _getTransportSendPatch() {
    return (original: Transport["send"]) => {
      return function send(this: Transport, ...args: Parameters<Transport["send"]>) {
        const [message, ...restArgs] = args;
        if (!MCPInstrumentation._isJSONRPCRequest(message)) {
          return original.apply(this, args);
        }
        const activeContext = context.active();
        if (isTracingSuppressed(activeContext)) {
          return original.apply(this, args);
        }
        const existingParams = message.params;
        if (isDefined(existingParams) && !isRecord(existingParams)) {
          return original.apply(this, args);
        }
        const existingMeta = existingParams?._meta;
        if (isDefined(existingMeta) && !isRecord(existingMeta)) {
          return original.apply(this, args);
        }
        const injectedMeta: Record<string, string> = {};
        try {
          propagation.inject(activeContext, injectedMeta);
        } catch (error) {
          diag.debug("Failed to inject trace context into MCP request _meta", error);
          return original.apply(this, args);
        }
        if (Object.keys(injectedMeta).length === 0) {
          return original.apply(this, args);
        }
        // Clone message, params, and _meta so caller-owned or reused objects are never mutated.
        const clonedMeta = { ...existingMeta };
        Object.assign(clonedMeta, injectedMeta);
        const clonedMessage: JSONRPCRequest = {
          ...message,
          params: {
            ...existingParams,
            _meta: clonedMeta,
          },
        };
        return original.apply(this, [clonedMessage, ...restArgs]);
      };
    };
  }

  private _getTransportStartPatch() {
    return (original: Transport["start"]) => {
      return function start(this: Transport, ...args: Parameters<Transport["start"]>) {
        const onmessage = this.onmessage;
        if (!onmessage) {
          return original.apply(this, args);
        }

        this.onmessage = (...messageArgs) => {
          const message = messageArgs[0];
          if (!MCPInstrumentation._isJSONRPCRequest(message)) {
            return onmessage.apply(this, messageArgs);
          }

          const extractedContext = MCPInstrumentation._extractRequestContext(message);
          return context.with(extractedContext, () => {
            return onmessage.apply(this, messageArgs);
          });
        };

        return original.apply(this, args);
      };
    };
  }

  /**
   * Extracts trace context and baggage from an incoming JSON-RPC request's `params._meta`
   * using {@link META_TEXT_MAP_GETTER}, while preserving any baggage entries already set
   * on the receiver's active context (such as server-authenticated identity keys).
   * @param message - Incoming JSON-RPC request message.
   * @returns The context to run `onmessage` under.
   */
  private static _extractRequestContext(message: JSONRPCRequest): Context {
    const activeContext = context.active();
    const meta = isRecord(message.params) ? message.params._meta : undefined;
    if (!isRecord(meta)) {
      return activeContext;
    }

    let extractedContext: Context;
    try {
      extractedContext = propagation.extract(activeContext, meta, META_TEXT_MAP_GETTER);
    } catch (error) {
      diag.debug("Failed to extract trace context from MCP request _meta", error);
      return activeContext;
    }

    const activeBaggage = propagation.getBaggage(activeContext);
    if (!activeBaggage) {
      return extractedContext;
    }
    const extractedBaggage = propagation.getBaggage(extractedContext);
    if (extractedBaggage === activeBaggage) {
      return extractedContext;
    }

    // Re-apply receiver baggage entries so peer _meta.baggage cannot overwrite or erase them,
    // while still allowing non-colliding peer keys to propagate on shared connections.
    let mergedBaggage = extractedBaggage ?? propagation.createBaggage();
    for (const [key, entry] of activeBaggage.getAllEntries()) {
      mergedBaggage = mergedBaggage.setEntry(key, entry);
    }
    return propagation.setBaggage(extractedContext, mergedBaggage);
  }

  // A request has a method and request id. We check both primarily to differentiate from
  // a notification which only has method. If in the future we find we should propagate context
  // on notifications too, we can loosen the check.
  private static _isJSONRPCRequest(message: JSONRPCMessage): message is JSONRPCRequest {
    return (
      typeof message === "object" &&
      !!message &&
      "method" in message &&
      typeof message.method === "string" &&
      "id" in message
    );
  }
}
