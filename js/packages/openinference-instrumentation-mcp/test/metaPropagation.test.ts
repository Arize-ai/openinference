import { randomUUID } from "node:crypto";
import type http from "node:http";
import type { AddressInfo } from "node:net";

import type { OAuthClientProvider } from "@modelcontextprotocol/sdk/client/auth.js";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import * as MCPClientStreamableHTTPModule from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import * as MCPServerStreamableHTTPModule from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import {
  context,
  propagation,
  ROOT_CONTEXT,
  trace,
  type Context,
  type TextMapGetter,
  type TextMapPropagator,
  type TextMapSetter,
} from "@opentelemetry/api";
import {
  CompositePropagator,
  isTracingSuppressed,
  suppressTracing,
  W3CBaggagePropagator,
  W3CTraceContextPropagator,
} from "@opentelemetry/core";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import express from "express";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { isDefined, isNumber, isString } from "@arizeai/openinference-core";

import { MCPInstrumentation } from "../src";

/**
 * Snapshot of active tracing and baggage state observed inside an MCP tool handler.
 */
interface ObservedRequest {
  /** Active trace ID observed inside the tool handler. */
  traceId: string;
  /** Serialized W3C tracestate observed on the active span context, if any. */
  traceState?: string;
  /** Incoming request `params._meta.progressToken`, if present and primitive. */
  progressToken?: string | number;
  /** Active OpenTelemetry baggage entries flattened to key-value pairs. */
  baggage: Record<string, string>;
}

/**
 * Starts a local Express server backed by a real {@link StreamableHTTPServerTransport}.
 * @param params - Server configuration options.
 * @param params.wrapHandleRequest - Optional middleware wrapper around `transport.handleRequest`.
 * @param params.stateful - Whether to reuse a single server transport across HTTP requests.
 * @returns The base MCP URL, captured raw HTTP request bodies, and shutdown callback.
 */
async function startStreamableServer({
  wrapHandleRequest,
  stateful = false,
}: {
  wrapHandleRequest?: (req: express.Request, invoke: () => Promise<void>) => Promise<void>;
  stateful?: boolean;
}) {
  const rawBodies: Array<Record<string, unknown>> = [];

  const createMcpServer = () => {
    const server = new McpServer({
      name: "meta-prop-test-server",
      version: "0.1.0",
    });

    server.registerTool(
      "inspect",
      { description: "Captures active OTel context", inputSchema: {} },
      (_args, extra) => {
        const activeContext = context.active();
        const spanContext = trace.getSpanContext(activeContext);
        const activeBaggage = propagation.getBaggage(activeContext);
        const baggageEntries: Record<string, string> = {};
        if (activeBaggage) {
          for (const [key, entry] of activeBaggage.getAllEntries()) {
            baggageEntries[key] = entry.value;
          }
        }
        const meta = (extra._meta ?? {}) as Record<string, unknown>;
        const record: ObservedRequest = {
          traceId: spanContext?.traceId ?? "",
          traceState: spanContext?.traceState?.serialize(),
          progressToken:
            isString(meta.progressToken) || isNumber(meta.progressToken)
              ? meta.progressToken
              : undefined,
          baggage: baggageEntries,
        };
        return {
          content: [
            {
              type: "text" as const,
              text: JSON.stringify(record),
            },
          ],
        };
      },
    );

    return server;
  };

  const app = express();
  app.use(express.json({ limit: "10mb" }));

  let sharedServer: McpServer | undefined;
  let sharedTransport: StreamableHTTPServerTransport | undefined;
  if (stateful) {
    sharedServer = createMcpServer();
    sharedTransport = new StreamableHTTPServerTransport({
      sessionIdGenerator: () => randomUUID(),
      enableJsonResponse: true,
    });
    await sharedServer.connect(sharedTransport);
  }

  app.post("/mcp", async (req, res) => {
    rawBodies.push(req.body as Record<string, unknown>);
    const server = sharedServer ?? createMcpServer();
    const transport =
      sharedTransport ??
      new StreamableHTTPServerTransport({
        sessionIdGenerator: undefined,
        enableJsonResponse: true,
      });

    if (!sharedTransport) {
      await server.connect(transport);
    }

    const invoke = async () => {
      await transport.handleRequest(req, res, req.body);
    };

    try {
      if (wrapHandleRequest) {
        await wrapHandleRequest(req, invoke);
      } else {
        await invoke();
      }
    } finally {
      if (!sharedTransport) {
        await transport.close();
        await server.close();
      }
    }
  });

  const httpServer = await new Promise<http.Server>((resolve, reject) => {
    const server = app.listen(0, "127.0.0.1", (error) => {
      if (error) {
        reject(error);
      } else {
        resolve(server);
      }
    });
  });

  const port = (httpServer.address() as AddressInfo).port;
  const url = `http://127.0.0.1:${port}/mcp`;

  const close = async () => {
    if (sharedTransport) {
      await sharedTransport.close();
    }
    if (sharedServer) {
      await sharedServer.close();
    }
    await new Promise<void>((resolve, reject) => {
      httpServer.close((error) => {
        if (error) {
          reject(error);
        } else {
          resolve();
        }
      });
    });
  };

  return { url, rawBodies, close };
}

/**
 * Sends a raw JSON-RPC `tools/call` POST to the Streamable HTTP endpoint.
 * @param params - Request parameters.
 * @param params.url - Target `/mcp` URL.
 * @param params.id - JSON-RPC request ID.
 * @param params.meta - Optional raw `params._meta` object.
 * @param params.sessionId - Optional MCP session ID header for stateful transports.
 * @returns Parsed {@link ObservedRequest} from the tool response.
 */
async function postToolCall({
  url,
  id,
  meta,
  sessionId,
}: {
  url: string;
  id: number;
  meta?: Record<string, unknown>;
  sessionId?: string;
}): Promise<ObservedRequest> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
      ...(sessionId ? { "mcp-session-id": sessionId } : {}),
    },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id,
      method: "tools/call",
      params: {
        name: "inspect",
        arguments: {},
        ...(isDefined(meta) ? { _meta: meta } : {}),
      },
    }),
  });
  expect(response.status).toBe(200);
  const payload = (await response.json()) as {
    result: { content: Array<{ type: string; text: string }> };
  };
  return JSON.parse(payload.result.content[0].text) as ObservedRequest;
}

/**
 * Initializes a stateful MCP Streamable HTTP session and returns its session ID.
 * @param params - Initialization options.
 * @param params.url - Target `/mcp` URL.
 * @returns The `mcp-session-id` response header value.
 */
async function initializeSession({ url }: { url: string }): Promise<string> {
  const initResponse = await fetch(url, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
    },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 0,
      method: "initialize",
      params: {
        protocolVersion: "2025-03-26",
        capabilities: {},
        clientInfo: { name: "meta-prop-client", version: "0.1.0" },
      },
    }),
  });
  expect(initResponse.status).toBe(200);
  const sessionId = initResponse.headers.get("mcp-session-id");
  expect(sessionId).toBeTruthy();
  return sessionId as string;
}

describe("MCPInstrumentation _meta propagation hardening (#4734)", () => {
  const w3cPropagator = new CompositePropagator({
    propagators: [new W3CTraceContextPropagator(), new W3CBaggagePropagator()],
  });

  let injectObserver: ((carrier: unknown, setter: TextMapSetter<unknown>) => void) | null = null;
  let extractObserver: ((carrier: unknown, getter: TextMapGetter<unknown>) => void) | null = null;

  const delegatingPropagator: TextMapPropagator = {
    inject(activeContext: Context, carrier: unknown, setter: TextMapSetter<unknown>) {
      if (injectObserver) {
        injectObserver(carrier, setter);
      }
      w3cPropagator.inject(activeContext, carrier, setter);
    },
    extract(activeContext: Context, carrier: unknown, getter: TextMapGetter<unknown>) {
      if (extractObserver) {
        extractObserver(carrier, getter);
      }
      return w3cPropagator.extract(activeContext, carrier, getter);
    },
    fields() {
      return w3cPropagator.fields();
    },
  };

  let tracerProvider: NodeTracerProvider;
  const instrumentation = new MCPInstrumentation();
  instrumentation.disable();

  beforeAll(() => {
    tracerProvider = new NodeTracerProvider();
    tracerProvider.register({ propagator: delegatingPropagator });
    instrumentation.setTracerProvider(tracerProvider);
    instrumentation.enable();
    instrumentation.manuallyInstrument({
      clientStreamableHTTPModule: MCPClientStreamableHTTPModule,
      serverStreamableHTTPModule: MCPServerStreamableHTTPModule,
    });
  });

  afterAll(async () => {
    instrumentation.disable();
    await tracerProvider.shutdown();
    propagation.disable();
    trace.disable();
    context.disable();
  });

  beforeEach(() => {
    injectObserver = null;
    extractObserver = null;
  });

  describe("ANT-2026-06ADAI8K: bounded string-only _meta extraction", () => {
    it("rejects nested array tracestate while still extracting valid traceparent", async () => {
      const server = await startStreamableServer({});
      try {
        const expectedTraceId = "4bf92f3577b34da6a3ce929d0e0e4736";
        const result = await postToolCall({
          url: server.url,
          id: 1,
          meta: {
            traceparent: `00-${expectedTraceId}-00f067aa0ba902b7-01`,
            tracestate: [["vendor=from-array"]],
          },
        });
        expect(result.traceId).toBe(expectedTraceId);
        expect(result.traceState).toBeUndefined();
      } finally {
        await server.close();
      }
    });

    it("handles deeply nested array tracestate without blocking or extracting tracestate", async () => {
      const expectedTraceId = "4bf92f3577b34da6a3ce929d0e0e4736";
      let nested: unknown = "vendor=deep";
      for (let depth = 0; depth < 1500; depth++) {
        nested = [nested];
      }
      const deepPayload = Array.from({ length: 50 }, () => nested);
      const transport = new StreamableHTTPServerTransport({
        sessionIdGenerator: undefined,
      });
      try {
        let seenTraceId = "";
        let seenTraceState: string | undefined = "sentinel";
        transport.onmessage = () => {
          const spanContext = trace.getSpanContext(context.active());
          seenTraceId = spanContext?.traceId ?? "";
          seenTraceState = spanContext?.traceState?.serialize();
        };
        await transport.start();
        const startMs = performance.now();
        transport.onmessage({
          jsonrpc: "2.0",
          id: 2,
          method: "tools/call",
          params: {
            name: "inspect",
            _meta: {
              traceparent: `00-${expectedTraceId}-00f067aa0ba902b7-01`,
              tracestate: deepPayload,
            },
          },
        });
        const elapsedMs = performance.now() - startMs;
        expect(seenTraceId).toBe(expectedTraceId);
        expect(seenTraceState).toBeUndefined();
        expect(elapsedMs).toBeLessThan(500);
      } finally {
        await transport.close();
      }
    });

    it("rejects non-string traceparent and array baggage", async () => {
      const server = await startStreamableServer({});
      try {
        const result = await postToolCall({
          url: server.url,
          id: 3,
          meta: {
            traceparent: 12345,
            baggage: ["user.id=from-array"],
          },
        });
        expect(result.traceId).toBe("");
        expect(result.baggage["user.id"]).toBeUndefined();
      } finally {
        await server.close();
      }
    });

    it("accepts _meta strings up to 8192 characters and rejects 8193+ characters", async () => {
      const server = await startStreamableServer({});
      try {
        const prefix = "ok=1,p=";
        const exactLimitBaggage = `${prefix}${"a".repeat(8192 - prefix.length)}`;
        const overLimitBaggage = `${prefix}${"a".repeat(8193 - prefix.length)}`;
        expect(exactLimitBaggage.length).toBe(8192);
        expect(overLimitBaggage.length).toBe(8193);

        const acceptedResult = await postToolCall({
          url: server.url,
          id: 4,
          meta: { baggage: exactLimitBaggage },
        });
        expect(acceptedResult.baggage.ok).toBe("1");

        const rejectedResult = await postToolCall({
          url: server.url,
          id: 5,
          meta: { baggage: overLimitBaggage },
        });
        expect(rejectedResult.baggage.ok).toBeUndefined();
      } finally {
        await server.close();
      }
    });

    it("blocks prototype lookups and excludes invalid or oversized entries from keys()", async () => {
      let prototypeToString: unknown = "unset";
      let prototypeConstructor: unknown = "unset";
      let prototypeProto: unknown = "unset";
      let nullProtoTraceparent: unknown = "unset";
      let returnedKeys: string[] = [];

      let lastObservedTraceId = "";
      const transport = new StreamableHTTPServerTransport({
        sessionIdGenerator: undefined,
      });
      transport.onmessage = () => {
        lastObservedTraceId = trace.getSpanContext(context.active())?.traceId ?? "";
      };
      await transport.start();

      try {
        extractObserver = (carrier, getter) => {
          prototypeToString = getter.get(carrier, "toString");
          prototypeConstructor = getter.get(carrier, "constructor");
          prototypeProto = getter.get(carrier, "__proto__");
          returnedKeys = getter.keys(carrier);
        };

        transport.onmessage({
          jsonrpc: "2.0",
          id: 6,
          method: "tools/call",
          params: {
            name: "inspect",
            _meta: {
              traceparent: "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
              exactLimit: "x".repeat(8192),
              overLimit: "x".repeat(8193),
              numericField: 42,
              arrayField: ["a=b"],
            },
          },
        });

        expect(prototypeToString).toBeUndefined();
        expect(prototypeConstructor).toBeUndefined();
        expect(prototypeProto).toBeUndefined();
        expect(returnedKeys.sort()).toEqual(["exactLimit", "traceparent"]);

        const nullProtoMeta = Object.create(null) as Record<string, unknown>;
        const expectedTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        nullProtoMeta.traceparent = expectedTraceparent;

        extractObserver = (carrier, getter) => {
          nullProtoTraceparent = getter.get(carrier, "traceparent");
        };

        transport.onmessage({
          jsonrpc: "2.0",
          id: 7,
          method: "tools/call",
          params: {
            name: "inspect",
            _meta: nullProtoMeta,
          },
        });

        expect(nullProtoTraceparent).toBe(expectedTraceparent);

        const inheritedStringMeta = Object.create({
          traceparent: expectedTraceparent,
        }) as Record<string, unknown>;
        let inheritedTraceparent: unknown = "unset";
        let inheritedKeys: string[] = ["unset"];

        extractObserver = (carrier, getter) => {
          inheritedTraceparent = getter.get(carrier, "traceparent");
          inheritedKeys = getter.keys(carrier);
        };

        lastObservedTraceId = "unset";
        transport.onmessage({
          jsonrpc: "2.0",
          id: 8,
          method: "tools/call",
          params: {
            name: "inspect",
            _meta: inheritedStringMeta,
          },
        });

        expect(inheritedTraceparent).toBeUndefined();
        expect(inheritedKeys).toEqual([]);
        expect(lastObservedTraceId).toBe("");
      } finally {
        extractObserver = null;
        await transport.close();
      }
    });
  });

  describe("ANT-2026-8OC29FUY: non-mutating send cloning and cross-call isolation", () => {
    it("does not mutate reused params or leak context across sequential calls", async () => {
      const server = await startStreamableServer({});
      const client = new Client({ name: "meta-prop-client", version: "0.1.0" });
      const transport = new StreamableHTTPClientTransport(new URL(server.url));
      await client.connect(transport);
      try {
        const tracer = tracerProvider.getTracer("meta-prop-test-client");
        const sharedMeta: Record<string, unknown> = { progressToken: "tok-1" };
        const sharedParams = {
          name: "inspect",
          arguments: {},
          _meta: sharedMeta,
        };

        let aliceTraceId = "";
        const aliceResponse = await tracer.startActiveSpan("alice-call", async (span) => {
          try {
            aliceTraceId = span.spanContext().traceId;
            const aliceContext = propagation.setBaggage(
              context.active(),
              propagation.createBaggage({ "user.id": { value: "alice" } }),
            );
            return await context.with(aliceContext, () => client.callTool(sharedParams));
          } finally {
            span.end();
          }
        });
        const aliceObserved = JSON.parse(
          (aliceResponse as { content: Array<{ text: string }> }).content[0].text,
        ) as ObservedRequest;

        expect(aliceObserved.traceId).toBe(aliceTraceId);
        expect(aliceObserved.baggage["user.id"]).toBe("alice");
        expect(aliceObserved.progressToken).toBe("tok-1");
        expect(sharedMeta).toEqual({ progressToken: "tok-1" });

        const anonymousResponse = await context.with(ROOT_CONTEXT, () =>
          client.callTool(sharedParams),
        );
        const anonymousObserved = JSON.parse(
          (anonymousResponse as { content: Array<{ text: string }> }).content[0].text,
        ) as ObservedRequest;

        expect(anonymousObserved.baggage["user.id"]).toBeUndefined();
        expect(anonymousObserved.traceId).not.toBe(aliceTraceId);
        expect(anonymousObserved.progressToken).toBe("tok-1");
        expect(sharedMeta).toEqual({ progressToken: "tok-1" });
      } finally {
        await client.close();
        await server.close();
      }
    });

    it("supports frozen params without throwing and without mutating them", async () => {
      const server = await startStreamableServer({});
      const client = new Client({ name: "meta-prop-client", version: "0.1.0" });
      const transport = new StreamableHTTPClientTransport(new URL(server.url));
      await client.connect(transport);
      try {
        const tracer = tracerProvider.getTracer("meta-prop-test-client");
        const frozenParams = Object.freeze({ name: "inspect", arguments: Object.freeze({}) });

        let expectedTraceId = "";
        const response = await tracer.startActiveSpan("frozen-call", async (span) => {
          try {
            expectedTraceId = span.spanContext().traceId;
            const activeContext = propagation.setBaggage(
              context.active(),
              propagation.createBaggage({ "user.id": { value: "frozen-user" } }),
            );
            return await context.with(activeContext, () => client.callTool(frozenParams));
          } finally {
            span.end();
          }
        });
        const observed = JSON.parse(
          (response as { content: Array<{ text: string }> }).content[0].text,
        ) as ObservedRequest;

        expect(observed.traceId).toBe(expectedTraceId);
        expect(observed.baggage["user.id"]).toBe("frozen-user");
        expect("_meta" in frozenParams).toBe(false);
      } finally {
        await client.close();
        await server.close();
      }
    });

    it("isolates overlapping concurrent calls sharing params during async authProvider.tokens()", async () => {
      const server = await startStreamableServer({});
      let gateEnabled = false;
      let gatedCallCount = 0;
      let releaseCarolTokens: (() => void) | undefined;
      const carolTokensGate = new Promise<void>((resolve) => {
        releaseCarolTokens = resolve;
      });
      let carolEnteredTokens: (() => void) | undefined;
      const carolStarted = new Promise<void>((resolve) => {
        carolEnteredTokens = resolve;
      });

      const authProvider = {
        async tokens() {
          if (gateEnabled) {
            gatedCallCount += 1;
            const callIndex = gatedCallCount;
            // Delay Carol's call until Dave's call reaches tokens() so both overlap on sharedParams.
            if (callIndex === 1) {
              carolEnteredTokens?.();
              await carolTokensGate;
            } else if (callIndex === 2) {
              releaseCarolTokens?.();
            }
          }
          return { access_token: "test-token", token_type: "bearer" };
        },
      } as unknown as OAuthClientProvider;

      const client = new Client({ name: "meta-prop-client", version: "0.1.0" });
      const transport = new StreamableHTTPClientTransport(new URL(server.url), {
        authProvider,
      });
      await client.connect(transport);
      try {
        gateEnabled = true;
        const tracer = tracerProvider.getTracer("meta-prop-test-client");
        const sharedParams = {
          name: "inspect",
          arguments: {},
          _meta: { progressToken: "shared-tok" },
        };

        let carolTraceId = "";
        let daveTraceId = "";

        const carolPromise = tracer.startActiveSpan("carol-call", async (span) => {
          try {
            carolTraceId = span.spanContext().traceId;
            const carolContext = propagation.setBaggage(
              context.active(),
              propagation.createBaggage({ "user.id": { value: "carol" } }),
            );
            return await context.with(carolContext, () => client.callTool(sharedParams));
          } finally {
            span.end();
          }
        });

        await carolStarted;

        const davePromise = tracer.startActiveSpan("dave-call", async (span) => {
          try {
            daveTraceId = span.spanContext().traceId;
            const daveContext = propagation.setBaggage(
              context.active(),
              propagation.createBaggage({ "user.id": { value: "dave" } }),
            );
            return await context.with(daveContext, () => client.callTool(sharedParams));
          } finally {
            span.end();
          }
        });

        const [carolResponse, daveResponse] = await Promise.all([carolPromise, davePromise]);
        const carolObserved = JSON.parse(
          (carolResponse as { content: Array<{ text: string }> }).content[0].text,
        ) as ObservedRequest;
        const daveObserved = JSON.parse(
          (daveResponse as { content: Array<{ text: string }> }).content[0].text,
        ) as ObservedRequest;

        expect(carolObserved.traceId).toBe(carolTraceId);
        expect(carolObserved.baggage["user.id"]).toBe("carol");
        expect(daveObserved.traceId).toBe(daveTraceId);
        expect(daveObserved.baggage["user.id"]).toBe("dave");
        expect(carolTraceId).not.toBe(daveTraceId);
        expect(sharedParams._meta).toEqual({ progressToken: "shared-tok" });
      } finally {
        await client.close();
        await server.close();
      }
    });

    it("does not inject traceparent or baggage when tracing is suppressed", async () => {
      const server = await startStreamableServer({});
      const client = new Client({ name: "meta-prop-client", version: "0.1.0" });
      const transport = new StreamableHTTPClientTransport(new URL(server.url));
      await client.connect(transport);
      try {
        injectObserver = (carrier, setter) => {
          setter.set(carrier, "x-test", "1");
        };
        const tracer = tracerProvider.getTracer("meta-prop-test-client");
        const sharedParams = { name: "inspect", arguments: {} };

        const response = await tracer.startActiveSpan("suppressed-call", async (span) => {
          try {
            const withBaggage = propagation.setBaggage(
              context.active(),
              propagation.createBaggage({ "user.id": { value: "secret-user" } }),
            );
            const suppressed = suppressTracing(withBaggage);
            expect(isTracingSuppressed(suppressed)).toBe(true);
            return await context.with(suppressed, () => client.callTool(sharedParams));
          } finally {
            span.end();
          }
        });
        const observed = JSON.parse(
          (response as { content: Array<{ text: string }> }).content[0].text,
        ) as ObservedRequest;

        expect(observed.traceId).toBe("");
        expect(observed.baggage["user.id"]).toBeUndefined();
        expect("_meta" in sharedParams).toBe(false);
        const toolCallBody = server.rawBodies.find((body) => body.method === "tools/call");
        expect(toolCallBody).toBeDefined();
        const params = toolCallBody?.params as Record<string, unknown> | undefined;
        expect(params?._meta).toBeUndefined();
      } finally {
        injectObserver = null;
        await client.close();
        await server.close();
      }
    });

    it("forwards TransportSendOptions when injecting propagation context", async () => {
      let capturedMethod = "";
      let capturedLastEventId: string | null = null;
      let resolveFetch!: () => void;
      const fetchCalled = new Promise<void>((resolve) => {
        resolveFetch = resolve;
      });

      const stubFetch: typeof fetch = async (_input, init) => {
        capturedMethod = init?.method ?? "";
        capturedLastEventId = new Headers(init?.headers).get("last-event-id");
        resolveFetch();
        return new Response("", {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      };

      const server = await startStreamableServer({});
      const transport = new StreamableHTTPClientTransport(new URL(server.url), {
        fetch: stubFetch,
      });
      await transport.start();
      try {
        const tracer = tracerProvider.getTracer("meta-prop-test-client");
        await tracer.startActiveSpan("resumption-call", async (span) => {
          try {
            await transport.send(
              {
                jsonrpc: "2.0",
                id: 99,
                method: "tools/call",
                params: { name: "inspect", arguments: {} },
              },
              { resumptionToken: "evt-123" },
            );
            await fetchCalled;
          } finally {
            span.end();
          }
        });

        expect(capturedMethod).toBe("GET");
        expect(capturedLastEventId).toBe("evt-123");
      } finally {
        await transport.close();
        await server.close();
      }
    });
  });

  describe("ANT-2026-R4FAR1NX: receiver baggage precedence and shared connections", () => {
    it("prevents peer _meta.baggage from overwriting or erasing authenticated server baggage", async () => {
      const server = await startStreamableServer({
        wrapHandleRequest: async (_req, invoke) => {
          const authContext = propagation.setBaggage(
            context.active(),
            propagation.createBaggage({
              "user.id": { value: "mallory" },
              "session.id": { value: "mallory-session" },
            }),
          );
          await context.with(authContext, invoke);
        },
      });
      try {
        const baseline = await postToolCall({ url: server.url, id: 10 });
        expect(baseline.baggage).toEqual({
          "user.id": "mallory",
          "session.id": "mallory-session",
        });

        const spoofedTraceId = "4bf92f3577b34da6a3ce929d0e0e4736";
        const spoofed = await postToolCall({
          url: server.url,
          id: 11,
          meta: {
            traceparent: `00-${spoofedTraceId}-00f067aa0ba902b7-01`,
            baggage: "user.id=alice,session.id=alice-session",
          },
        });
        expect(spoofed.traceId).toBe(spoofedTraceId);
        expect(spoofed.baggage).toEqual({
          "user.id": "mallory",
          "session.id": "mallory-session",
        });

        const unrelated = await postToolCall({
          url: server.url,
          id: 12,
          meta: {
            baggage: "x=y",
          },
        });
        expect(unrelated.baggage).toEqual({
          "user.id": "mallory",
          "session.id": "mallory-session",
          x: "y",
        });
      } finally {
        await server.close();
      }
    });

    it("still propagates per-user peer baggage on a shared connection with non-colliding server baggage", async () => {
      const server = await startStreamableServer({
        stateful: true,
        wrapHandleRequest: async (_req, invoke) => {
          const serverContext = propagation.setBaggage(
            context.active(),
            propagation.createBaggage({
              "service.env": { value: "prod" },
            }),
          );
          await context.with(serverContext, invoke);
        },
      });
      try {
        const sessionId = await initializeSession({ url: server.url });
        const aliceResult = await postToolCall({
          url: server.url,
          id: 20,
          meta: { baggage: "user.id=alice" },
          sessionId,
        });
        expect(aliceResult.baggage).toEqual({
          "service.env": "prod",
          "user.id": "alice",
        });

        const bobResult = await postToolCall({
          url: server.url,
          id: 21,
          meta: { baggage: "user.id=bob" },
          sessionId,
        });
        expect(bobResult.baggage).toEqual({
          "service.env": "prod",
          "user.id": "bob",
        });
      } finally {
        await server.close();
      }
    });
  });
});
