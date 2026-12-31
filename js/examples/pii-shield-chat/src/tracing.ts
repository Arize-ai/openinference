import { OpenAIInstrumentation } from "@arizeai/openinference-instrumentation-openai";
import { TypeSafeInstrumentation } from "@arizeai/openinference-instrumentation-typesafe";
import { SEMRESATTRS_PROJECT_NAME } from "@arizeai/openinference-semantic-conventions";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { registerInstrumentations } from "@opentelemetry/instrumentation";
import { resourceFromAttributes } from "@opentelemetry/resources";
import { BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { WebTracerProvider } from "@opentelemetry/sdk-trace-web";
import * as TypeSafe from "@typesafe-ai/sdk";
import OpenAI from "openai";

/** The Phoenix project that receives this app's traces. */
export const PROJECT_NAME = "pii-shield-chat";

/**
 * Registers a web tracer provider that exports to Phoenix through the dev
 * server's `/v1/traces` proxy, then instruments the OpenAI and TypeSafe SDKs.
 *
 * Bundlers load the SDKs as ES modules, so the instrumentors cannot patch them
 * on `require`; `manuallyInstrument` patches the imported modules instead.
 *
 * @returns The registered tracer provider.
 */
export function setupTracing(): WebTracerProvider {
  const provider = new WebTracerProvider({
    resource: resourceFromAttributes({ [SEMRESATTRS_PROJECT_NAME]: PROJECT_NAME }),
    spanProcessors: [
      new BatchSpanProcessor(
        new OTLPTraceExporter({ url: new URL("/v1/traces", window.location.origin).href }),
        { scheduledDelayMillis: 500 },
      ),
    ],
  });
  provider.register();

  const openaiInstrumentation = new OpenAIInstrumentation();
  openaiInstrumentation.manuallyInstrument(OpenAI);
  const typesafeInstrumentation = new TypeSafeInstrumentation();
  typesafeInstrumentation.manuallyInstrument(TypeSafe);
  registerInstrumentations({
    instrumentations: [openaiInstrumentation, typesafeInstrumentation],
    tracerProvider: provider,
  });

  window.addEventListener("pagehide", () => void provider.forceFlush());
  return provider;
}
