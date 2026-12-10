# OpenInference TanStack AI

[![npm version](https://badge.fury.io/js/@arizeai%2Fopeninference-tanstack-ai.svg)](https://badge.fury.io/js/@arizeai%2Fopeninference-tanstack-ai)

This package provides an OpenInference middleware for [TanStack AI](https://tanstack.com/ai/latest/docs/getting-started/overview). It emits OpenTelemetry spans shaped according to the OpenInference specification so TanStack AI runs can be visualized in systems like [Arize AX](https://arize.com/products/ax?utm_source=docs&utm_medium=web&utm_content=openinference) and [Phoenix](https://phoenix.arize.com/).

## Installation

```shell
npm install --save @arizeai/openinference-tanstack-ai @tanstack/ai
```

This package requires `@tanstack/ai` 1.5.0 or later.

You will also need an OpenTelemetry setup in your application. For example:

```shell
npm install --save @arizeai/phoenix-otel
```

or:

```shell
npm install --save @opentelemetry/api @opentelemetry/sdk-trace-node @opentelemetry/exporter-trace-otlp-proto
```

Install the provider adapter you plan to use with TanStack AI as well, for example:

```shell
npm install --save @tanstack/ai-openai
```

## Usage

`@arizeai/openinference-tanstack-ai` exports `openInferenceMiddleware`, which plugs directly into TanStack AI's `middleware` option.

```ts
import { chat } from "@tanstack/ai";
import { openaiText } from "@tanstack/ai-openai";

import { openInferenceMiddleware } from "@arizeai/openinference-tanstack-ai";

const stream = chat({
  adapter: openaiText("gpt-4o-mini"),
  threadId: conversationId,
  messages: [{ role: "user", content: "What is OpenInference?" }],
  middleware: [openInferenceMiddleware()],
});
```

The middleware works for both streaming and non-streaming TanStack AI calls.

```ts
const result = await chat({
  adapter: openaiText("gpt-4o-mini"),
  threadId: conversationId,
  stream: false,
  systemPrompts: ["You are a concise technical explainer."],
  messages: [{ role: "user", content: "Explain OpenInference in one sentence." }],
  middleware: [openInferenceMiddleware()],
});
```

## Tracer Setup

This package uses your application's existing OpenTelemetry tracer provider and exporters. It does not export spans by itself.

> [!NOTE]
> Your instrumentation code should run before the middleware is applied. This ensures that the tracer provider is properly configured before the middleware starts emitting spans.

The recommended quick start is to pair it with `@arizeai/phoenix-otel`.

```ts
import { register } from "@arizeai/phoenix-otel";

register({
  projectName: "my-tanstack-ai-app",
  endpoint: process.env["PHOENIX_COLLECTOR_ENDPOINT"] ?? "http://localhost:6006/v1/traces",
  apiKey: process.env["PHOENIX_API_KEY"],
});
```

If you already have a standard OpenTelemetry setup, that works as well. For example, with a local Phoenix collector, a minimal manual setup looks like this:

```ts
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { Resource } from "@opentelemetry/resources";
import { SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { SEMRESATTRS_PROJECT_NAME } from "@arizeai/openinference-semantic-conventions";

const tracerProvider = new NodeTracerProvider({
  resource: new Resource({
    [SEMRESATTRS_PROJECT_NAME]: "my-tanstack-ai-app",
  }),
  spanProcessors: [
    new SimpleSpanProcessor(
      new OTLPTraceExporter({
        url: process.env["PHOENIX_COLLECTOR_ENDPOINT"] ?? "http://localhost:6006/v1/traces",
        headers:
          process.env["PHOENIX_API_KEY"] == null
            ? undefined
            : {
                Authorization: `Bearer ${process.env["PHOENIX_API_KEY"]}`,
              },
      }),
    ),
  ],
});

tracerProvider.register();
```

## Custom Tracer

By default, the middleware uses the global tracer for this package. If your application already has a request-scoped or custom tracer, pass it explicitly.

```ts
import { trace } from "@opentelemetry/api";

const tracer = trace.getTracer("tanstack-ai-request");

const middleware = openInferenceMiddleware({ tracer });
```

This is useful when you want the middleware to participate in a specific tracer setup without relying on the global default.

## What Gets Traced

The middleware emits the following span structure for a TanStack AI run:

- One `AGENT` span for the overall `chat()` invocation
- One `LLM` span for each model call
- One `TOOL` span for each server tool call

For a tool loop, the trace will typically look like:

- `AGENT`
  - `LLM 1`
  - `TOOL`
  - `LLM 2`

The `AGENT` span captures the top-level request and final response. Its `session.id` is the TanStack `threadId`, unless you set a session id on the OpenInference context (for example with `setSession` from `@arizeai/openinference-core`).

The `LLM` spans capture the provider and model, the input messages (including earlier tool calls and tool results), the tool definitions, the model settings from `modelOptions`, the output text and tool calls, token counts (including cached prompt tokens) and the finish reason (`llm.finish_reason`).

The `TOOL` spans capture tool names, arguments, outputs, and errors. Client tools, which the browser runs, get no `TOOL` span.

A run that pauses at an interrupt, such as a tool call that waits for approval, ends its spans when it pauses. The resumed run gets its own `AGENT` span, and with the same `threadId` it is in the same session.

### Nesting

Each `TOOL` span is the active span while its tool runs. Spans created inside a tool, such as a database query or an HTTP call, nest under the `TOOL` span.

A child agent that calls `chat()` inside a tool nests under that tool's span when it also has the middleware:

```ts
const researchTool = toolDefinition({
  name: "research",
  description: "Ask the research agent",
  inputSchema: z.object({ topic: z.string() }),
}).server(async ({ topic }) => {
  const { text } = await chat({
    adapter: openaiText("gpt-4o-mini"),
    threadId: conversationId,
    messages: [{ role: "user", content: topic }],
    stream: false,
    middleware: [openInferenceMiddleware()],
  });
  return text;
});
```

### Provider SDK spans

Some provider SDKs emit OpenTelemetry spans of their own. TanStack AI calls the provider outside of any span this middleware owns, so those spans appear as separate traces. For example, `@tanstack/ai-anthropic` uses the Anthropic SDK, which traces each request when a global tracer provider is registered. Set `ANTHROPIC_OPEN_TELEMETRY=false` to turn that off and keep one trace per run.

### Errors

The middleware never fails a run. If recording a span throws, the error is reported through the OpenTelemetry diagnostic logger (`diag`) and the run continues.

## Examples

This package includes example files in `examples/`:

- `examples/chat-with-tools.ts` - OpenAI example with one tool call
- `examples/anthropic-multi-tool.ts` - Anthropic example with multiple tool calls
- `examples/non-streaming-chat.ts` - Anthropic non-streaming example with a system prompt

See `examples/README.md` for setup and run commands.

## Notes

- This package is ESM-only because TanStack AI is ESM-only.
- The middleware works in both server and client environments, but client/server trace stitching depends on your application's context propagation setup.
