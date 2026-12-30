# OpenInference Instrumentation for OpenAI Node.js SDK

[![npm version](https://badge.fury.io/js/@arizeai%2Fopeninference-instrumentation-openai.svg)](https://badge.fury.io/js/@arizeai%2Fopeninference-instrumentation-openai)

This module provides automatic instrumentation for the [OpenAI Node.js SDK](https://github.com/openai/openai-node) which may be used in conjunction with [@opentelemetry/sdk-trace-node](https://github.com/open-telemetry/opentelemetry-js/tree/main/packages/opentelemetry-sdk-trace-node).

Image generation, editing, and variation calls record reusable image uploads under `input.images.*` and generated image URLs or data URLs under `output.images.*`. Responses API image-generation tool results are recorded under the same output namespace.

Input image capture is best effort. Uploads are read in the background so requests are never delayed, and an upload that hasn't been read by the time the request finishes, such as on a fast failure, is left off the span.

## Installation

```shell
npm install --save @arizeai/openinference-instrumentation-openai
```

## Usage

To load the OpenAI instrumentation, specify it in the registerInstrumentations call along with any additional instrumentation you wish to enable.

```typescript
const { NodeTracerProvider } = require("@opentelemetry/sdk-trace-node");
const { OpenAIInstrumentation } = require("@arizeai/openinference-instrumentation-openai");
const { registerInstrumentations } = require("@opentelemetry/instrumentation");

const provider = new NodeTracerProvider();
provider.register();

registerInstrumentations({
  instrumentations: [new OpenAIInstrumentation()],
});
```

## Web and Electron apps

The instrumentation also runs in browser bundles: web apps, and the renderer process of an Electron app or a similar desktop framework. Bundlers such as Vite and webpack give this code the browser build of `@opentelemetry/instrumentation`, and load the SDK as an ES module that cannot be patched on `require`. Use a `WebTracerProvider` and pass the imported SDK module to `manuallyInstrument`:

```typescript
import { OpenAIInstrumentation } from "@arizeai/openinference-instrumentation-openai";
import { registerInstrumentations } from "@opentelemetry/instrumentation";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { WebTracerProvider } from "@opentelemetry/sdk-trace-web";
import OpenAI from "openai";

const provider = new WebTracerProvider({
  spanProcessors: [
    new BatchSpanProcessor(
      // The collector must accept cross-origin requests from your app's origin.
      // For Phoenix, list the origin in PHOENIX_ALLOWED_ORIGINS.
      new OTLPTraceExporter({ url: "http://localhost:6006/v1/traces" }),
    ),
  ],
});
provider.register();

const instrumentation = new OpenAIInstrumentation();
instrumentation.manuallyInstrument(OpenAI);
registerInstrumentations({ instrumentations: [instrumentation], tracerProvider: provider });
```

Code in an Electron main process runs in Node.js; use the setup in [Usage](#usage) there.

Browser code is visible to the people who use the app, so you may want to keep provider API keys on a server. The [PII Shield Chat example](https://github.com/Arize-ai/openinference/tree/main/js/examples/pii-shield-chat) shows one way to do this.

## Supported APIs

| OpenAI API                                                    | Span kind   | Span name                 |
| ------------------------------------------------------------- | ----------- | ------------------------- |
| Chat Completions (`chat.completions.create`, incl. streaming) | `LLM`       | `OpenAI Chat Completions` |
| Completions (`completions.create`, incl. streaming)           | `LLM`       | `OpenAI Completions`      |
| Embeddings (`embeddings.create`)                              | `EMBEDDING` | `OpenAI Embeddings`       |
| Responses (`responses.create`, incl. streaming)               | `LLM`       | `OpenAI Responses`        |
| Decisions (`decisions.create`, requires `openai` >= 7.30.0)   | `DECISION`  | `OpenAI Decisions`        |

### Streaming lifecycle

Streaming responses (`chat.completions.create`, `responses.create`, and `images.*` with `stream: true`) are observed lazily as the caller reads them rather than eagerly consuming a background `tee()` copy, preserving backpressure and early-exit cancellation. Spans end immediately when the stream finishes, errors, returns early (`break`, `iterator.return()`, `toReadableStream().cancel()`), or is aborted via `stream.controller.abort()`. Streams or `tee()` branches dropped without being drained, closed, or aborted are finalized via `FinalizationRegistry` when garbage-collected; because JavaScript GC timing is non-deterministic (and may not run before process exit), close or abort abandoned streams explicitly when deterministic span export is required.

### Decisions API

Calls to the [Decisions API](https://developers.openai.com/api/docs/guides/decisions) are recorded as
[`DECISION` spans](https://github.com/Arize-ai/openinference/blob/main/spec/spans/decision.md) rather than
`LLM` spans: the model scores caller-supplied answers instead of generating text. The span carries
`decision.system` / `decision.provider` (`openai`), `decision.request.model_name`,
`decision.response.model_name`, `decision.model_name`, `decision.token_count.input` /
`decision.token_count.output`, and the raw request and response as JSON on `input.value` /
`output.value`. No `llm.*` attributes are set on decision spans.

## Examples

To run an example, run the following commands:

```shell
cd js/packages/openinference-instrumentation-openai
pnpm install
pnpm -r build
npx -y tsx examples/chat.ts # or responses.ts, embed.ts, etc
```

For more information on OpenTelemetry Node.js SDK, see the [OpenTelemetry Node.js SDK documentation](https://opentelemetry.io/docs/instrumentation/js/getting-started/nodejs/).

## Using a Custom Tracer Provider

You can specify a custom tracer provider when creating the OpenAI instrumentation. This is useful when you want to use a non-global tracer provider or have more control over the tracing configuration.

```typescript
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { Resource } from "@opentelemetry/resources";
import { SEMRESATTRS_PROJECT_NAME } from "@arizeai/openinference-semantic-conventions";
import { OpenAIInstrumentation } from "@arizeai/openinference-instrumentation-openai";
import { registerInstrumentations } from "@opentelemetry/instrumentation";

// Create a custom tracer provider
const customTracerProvider = new NodeTracerProvider({
  resource: new Resource({
    [SEMRESATTRS_PROJECT_NAME]: "my-openai-project",
  }),
});

// Pass the custom tracer provider to the instrumentation
const openaiInstrumentation = new OpenAIInstrumentation({
  tracerProvider: customTracerProvider,
});

// Register the instrumentation with the custom tracer provider
registerInstrumentations({
  instrumentations: [openaiInstrumentation],
  tracerProvider: customTracerProvider,
});
```

Alternatively, you can set the tracer provider after creating the instrumentation:

```typescript
const openaiInstrumentation = new OpenAIInstrumentation();
openaiInstrumentation.setTracerProvider(customTracerProvider);
```

## Compatibility

`@arizeai/openinference-instrumentation-openai` is compatible with the following versions of the `openai` package:

| OpenAI Version | OpenInference Instrumentation Version |
| -------------- | ------------------------------------- |
| ^7.0.0         | ^4.4.0                                |
| ^6.0.0         | ^4.0.0                                |
| ^5.0.0         | ^3.0.0                                |
| ^4.0.0         | ^2.0.0                                |

## Prompt cache token counts

OpenAI cache reads (`cached_tokens`) and writes (`cache_write_tokens`) are recorded as
`llm.token_count.prompt_details.cache_read` and `cache_write`. See the
[semantic conventions](https://github.com/Arize-ai/openinference/blob/main/spec/spans/llm.md#token-counts) for how these sub-counts relate to the prompt total, and the
[cache token example](https://github.com/Arize-ai/openinference/blob/main/python/instrumentation/openinference-instrumentation-openai/examples/cache_tokens.md) for a Phoenix round trip.
