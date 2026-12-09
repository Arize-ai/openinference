import type { Instrumentation } from "@opentelemetry/instrumentation";
import { isWrapped, registerInstrumentations } from "@opentelemetry/instrumentation";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { WebTracerProvider } from "@opentelemetry/sdk-trace-web";

/**
 * An instrumentor that can run in a browser bundle, and a loader that imports it.
 *
 * Each instrumentor is imported on its own, inside its test, so that a package
 * that fails to load in the browser fails only its own test.
 */
interface WebInstrumentor {
  /** The npm package that exports the instrumentor, without the `@arizeai/openinference-instrumentation-` prefix. */
  name: string;
  /**
   * Imports the package and constructs its instrumentor with default options.
   * `isEnabled()` is not on the `Instrumentation` interface of
   * `@opentelemetry/instrumentation` 0.46, but every listed instrumentor has it.
   */
  create: () => Promise<Instrumentation & { isEnabled(): boolean }>;
}

/**
 * The instrumentors whose SDKs run in a browser bundle, such as a web app or an
 * Electron renderer process.
 *
 * Not listed, because their SDKs need Node.js:
 * - `@arizeai/openinference-instrumentation-beeai` (BeeAI Framework is a Node.js agent framework)
 * - `@arizeai/openinference-instrumentation-claude-agent-sdk` (the SDK starts the Claude Code CLI as a child process)
 *
 * Not listed, because the instrumentor itself needs Node.js:
 * - `@arizeai/openinference-instrumentation-bedrock` (it copies streaming responses with the Node.js `stream` module)
 *
 * Not listed, because they do not extend `InstrumentationBase`:
 * `@arizeai/openinference-vercel` and `@arizeai/openinference-tanstack-ai`.
 */
const WEB_INSTRUMENTORS: WebInstrumentor[] = [
  {
    name: "anthropic",
    create: async () =>
      new (await import("@arizeai/openinference-instrumentation-anthropic")).AnthropicInstrumentation(),
  },
  {
    name: "bedrock-agent-runtime",
    create: async () =>
      new (
        await import("@arizeai/openinference-instrumentation-bedrock-agent-runtime")
      ).BedrockAgentInstrumentation(),
  },
  {
    name: "langchain",
    create: async () =>
      new (await import("@arizeai/openinference-instrumentation-langchain")).LangChainInstrumentation(),
  },
  {
    name: "langchain-v0",
    create: async () =>
      new (
        await import("@arizeai/openinference-instrumentation-langchain-v0")
      ).LangChainInstrumentation(),
  },
  {
    name: "mcp",
    create: async () =>
      new (await import("@arizeai/openinference-instrumentation-mcp")).MCPInstrumentation(),
  },
  {
    name: "openai",
    create: async () =>
      new (await import("@arizeai/openinference-instrumentation-openai")).OpenAIInstrumentation(),
  },
  {
    name: "openai-agents",
    create: async () =>
      new (
        await import("@arizeai/openinference-instrumentation-openai-agents")
      ).OpenAIAgentsInstrumentation(),
  },
  {
    name: "typesafe",
    create: async () =>
      new (await import("@arizeai/openinference-instrumentation-typesafe")).TypeSafeInstrumentation(),
  },
];

describe("OpenInference instrumentors in a browser bundle", () => {
  const provider = new WebTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(new InMemorySpanExporter())],
  });
  provider.register();

  it("runs with the browser build of @opentelemetry/instrumentation", () => {
    expect(typeof window).toBe("object");
    expect(typeof process === "undefined" || !process.versions?.node).toBe(true);
  });

  it.each(WEB_INSTRUMENTORS)(
    "$name can be constructed, enabled and disabled, and reports its state",
    async ({ create }) => {
      const instrumentation = await create();
      const unregister = registerInstrumentations({
        instrumentations: [instrumentation],
        tracerProvider: provider,
      });
      expect(instrumentation.isEnabled()).toBe(true);

      instrumentation.disable();
      expect(instrumentation.isEnabled()).toBe(false);

      instrumentation.enable();
      expect(instrumentation.isEnabled()).toBe(true);
      unregister();
    },
  );
});

describe("manuallyInstrument in a browser bundle", () => {
  it("openai patches and unpatches the OpenAI SDK", async () => {
    const { OpenAIInstrumentation } = await import("@arizeai/openinference-instrumentation-openai");
    const { default: OpenAI } = await import("openai");
    const instrumentation = new OpenAIInstrumentation();

    instrumentation.manuallyInstrument(OpenAI);
    expect(isWrapped(OpenAI.Responses.prototype.create)).toBe(true);
    expect(isWrapped(OpenAI.Chat.Completions.prototype.create)).toBe(true);

    instrumentation.disable();
    expect(isWrapped(OpenAI.Responses.prototype.create)).toBe(false);
  });

  it("typesafe patches and unpatches the TypeSafe SDK", async () => {
    const { TypeSafeInstrumentation } = await import(
      "@arizeai/openinference-instrumentation-typesafe"
    );
    const TypeSafe = await import("@typesafe-ai/sdk");
    const instrumentation = new TypeSafeInstrumentation();

    instrumentation.manuallyInstrument(TypeSafe);
    expect(isWrapped(TypeSafe.TypeSafeClient.prototype.systemOne)).toBe(true);

    instrumentation.disable();
    expect(isWrapped(TypeSafe.TypeSafeClient.prototype.systemOne)).toBe(false);
  });
});
