# OpenInference Instrumentation for TypeSafe AI SDK

[![npm version](https://badge.fury.io/js/@arizeai%2Fopeninference-instrumentation-typesafe.svg)](https://badge.fury.io/js/@arizeai%2Fopeninference-instrumentation-typesafe)

This module provides automatic instrumentation for the [TypeSafe AI Node.js SDK](https://www.npmjs.com/package/@typesafe-ai/sdk) (`@typesafe-ai/sdk`), which may be used in conjunction with [@opentelemetry/sdk-trace-node](https://github.com/open-telemetry/opentelemetry-js/tree/main/packages/opentelemetry-sdk-trace-node).

Each `TypeSafeClient.systemOne` call produces one OpenInference `DECISION` span with JSON `input.value` / `output.value`, the model (`decision.system`, `decision.provider`, `decision.model_name`, `decision.request.model_name`, `decision.response.model_name`), and token usage (`decision.token_count.input`, `decision.token_count.output`). The model and its usage are recorded under `decision.*` rather than `llm.*`, following the [decision span conventions](https://github.com/Arize-ai/openinference/blob/main/spec/spans/decision.md), so decision model usage is not counted as LLM usage. System One is a decision model: it scores or selects among the candidate options in the request (Noul, Choice, Score questions) rather than generating free-form text, which is what the `DECISION` span kind describes. `client.models.list()` is not instrumented. Traces follow the [OpenInference semantic conventions](https://github.com/Arize-ai/openinference/blob/main/spec/attributes/semantic-conventions.md) and can be sent to any OpenTelemetry-compatible backend such as [Arize Phoenix](https://github.com/Arize-ai/phoenix) or [Arize AX](https://arize.com/products/ax?utm_source=docs&utm_medium=web&utm_content=openinference).

Requires Node.js 20+, or a browser bundle such as a web or Electron app (see [Web and Electron apps](#web-and-electron-apps)).

## Installation

```shell
npm install --save @arizeai/openinference-instrumentation-typesafe @typesafe-ai/sdk
```

## Usage

Register the instrumentation **before** loading the SDK in CommonJS:

```typescript
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { registerInstrumentations } from "@opentelemetry/instrumentation";
import { TypeSafeInstrumentation } from "@arizeai/openinference-instrumentation-typesafe";

const provider = new NodeTracerProvider();
provider.register();

registerInstrumentations({
  instrumentations: [new TypeSafeInstrumentation()],
});
```

For ESM, bundlers, or when the SDK is imported first, call `manuallyInstrument`:

```typescript
import * as TypeSafe from "@typesafe-ai/sdk";
import { TypeSafeInstrumentation } from "@arizeai/openinference-instrumentation-typesafe";

const instrumentation = new TypeSafeInstrumentation();
instrumentation.manuallyInstrument(TypeSafe);

const client = new TypeSafe.TypeSafeClient();
const { data, requestId } = await client
  .systemOne({
    state: { document: "I was charged twice. Please fix this ASAP." },
    questions: {
      category: TypeSafe.choice("What is this ticket about?", {
        billing: null,
        technical: null,
        other: null,
      }),
    },
  })
  .withResponse();

console.log(data.answers.category, requestId);
```

The wrapped return value remains an SDK `APIPromise` (`await`, `withResponse()`, `map()`, etc.).

## Web and Electron apps

The instrumentation also runs in browser bundles: web apps, and the renderer process of an Electron app or a similar desktop framework. Bundlers such as Vite and webpack give this code the browser build of `@opentelemetry/instrumentation`, and load the SDK as an ES module that cannot be patched on `require`. Use a `WebTracerProvider` and pass the imported SDK module to `manuallyInstrument`:

```typescript
import { TypeSafeInstrumentation } from "@arizeai/openinference-instrumentation-typesafe";
import { registerInstrumentations } from "@opentelemetry/instrumentation";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { WebTracerProvider } from "@opentelemetry/sdk-trace-web";
import * as TypeSafe from "@typesafe-ai/sdk";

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

const instrumentation = new TypeSafeInstrumentation();
instrumentation.manuallyInstrument(TypeSafe);
registerInstrumentations({ instrumentations: [instrumentation], tracerProvider: provider });
```

Code in an Electron main process runs in Node.js; use the setup in [Usage](#usage) there.

Browser code is visible to the people who use the app, so you may want to keep provider API keys on a server. The [PII Shield Chat example](https://github.com/Arize-ai/openinference/tree/main/js/examples/pii-shield-chat) shows one way to do this.

## Configuration

The `TypeSafeInstrumentation` constructor accepts:

- `instrumentationConfig` — standard OpenTelemetry instrumentation configuration
- `traceConfig` — OpenInference masking/redaction options (`hideInputs`, `hideOutputs`, …)
- `tracerProvider` — optional custom tracer provider (defaults to the global provider)

```typescript
const instrumentation = new TypeSafeInstrumentation({
  tracerProvider,
  instrumentationConfig: { enabled: true },
  traceConfig: {
    hideInputs: true,
    hideOutputs: true,
  },
});
```

## Examples

Runnable examples live in the repository: [openinference-instrumentation-typesafe/examples](https://github.com/Arize-ai/openinference/tree/main/js/packages/openinference-instrumentation-typesafe/examples).

For more information on OpenTelemetry Node.js SDK, see the [OpenTelemetry Node.js SDK documentation](https://opentelemetry.io/docs/instrumentation/js/getting-started/nodejs/).

## Using a Custom Tracer Provider

You can specify a custom tracer provider when creating the instrumentation. This is useful when you want to use a non-global tracer provider or have more control over the tracing configuration.

```typescript
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { resourceFromAttributes } from "@opentelemetry/resources";
import { registerInstrumentations } from "@opentelemetry/instrumentation";
import { SEMRESATTRS_PROJECT_NAME } from "@arizeai/openinference-semantic-conventions";
import { TypeSafeInstrumentation } from "@arizeai/openinference-instrumentation-typesafe";

const customTracerProvider = new NodeTracerProvider({
  resource: resourceFromAttributes({
    [SEMRESATTRS_PROJECT_NAME]: "my-typesafe-project",
  }),
});

const instrumentation = new TypeSafeInstrumentation({
  tracerProvider: customTracerProvider,
});

registerInstrumentations({
  instrumentations: [instrumentation],
  tracerProvider: customTracerProvider,
});
```

Alternatively, set the tracer provider after creating the instrumentation:

```typescript
const instrumentation = new TypeSafeInstrumentation();
instrumentation.setTracerProvider(customTracerProvider);
```

## Compatibility

`@arizeai/openinference-instrumentation-typesafe` is compatible with the following versions of the `@typesafe-ai/sdk` package:

| TypeSafe SDK Version | OpenInference Instrumentation Version |
| -------------------- | ------------------------------------- |
| >=0.6.0              | ^0.1.0                                |

## License

Apache-2.0
