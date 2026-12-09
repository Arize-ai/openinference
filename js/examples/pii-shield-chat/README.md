# PII Shield Chat

A single-page web app that chats with the OpenAI model `gpt-6-luna` and uses TypeSafe's Jev decision model to hide personal information as the reply streams in. Both SDKs run in the browser and are traced with the OpenInference OpenAI and TypeSafe instrumentors. Traces go to Phoenix.

![The chat after one turn. Jev has hidden four sentences that name or contact the customer; one sentence about the order is shown.](screenshots/app-hidden-text.png)

The same turn in Phoenix. The `AGENT` span holds both OpenAI calls, the tool call and one TypeSafe `DECISION` span per sentence:

![The Phoenix trace tree for the turn above.](screenshots/phoenix-trace.png)

## How it works

- On load, the app asks the model for a handoff note about customer 4821. The model calls the `lookup_customer` tool, which returns a fictional record full of personal details (`src/customers.ts`).
- As the reply streams in, the app splits it into sentences (`src/sentences.ts`). Each finished sentence goes to Jev with two questions: does it reveal personal information, and what kind (`src/shield.ts`).
- Text stays blurred until Jev has checked it. Sentences that Jev flags stay hidden, labelled with the kind and probability; click one to reveal it.
- Each chat turn is one trace: an `AGENT` span with the OpenAI `LLM` spans, the `TOOL` span and one TypeSafe `DECISION` span per sentence under it. All spans in a page load share a session id.

## Tracing in a web app

[`src/tracing.ts`](./src/tracing.ts) is all the OpenInference setup the app needs. It registers a `WebTracerProvider` and passes each imported SDK to its instrumentor's `manuallyInstrument`. Bundlers load SDKs as ES modules, so the instrumentors cannot patch them on `require` the way they do in Node.js.

```typescript
const provider = new WebTracerProvider({
  resource: resourceFromAttributes({ [SEMRESATTRS_PROJECT_NAME]: "pii-shield-chat" }),
  spanProcessors: [new BatchSpanProcessor(new OTLPTraceExporter({ url: "/v1/traces" }))],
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
```

The browser's default context manager does not keep the active span across `await`. To nest the SDK spans under a parent span, the app starts each SDK call inside `context.with(turnContext, ...)` (see `src/main.ts`).

The same setup works in the renderer process of an Electron app, or any other app whose UI code is bundled for the browser.

## API keys

Do not ship provider API keys to the browser, in this app or in your own. The browser never sees an API key here. The Vite dev server proxies `/openai`, `/typesafe` and `/v1/traces` and adds the keys on the server side (`vite.config.ts`). The SDK clients use placeholder keys, which is why they can set `dangerouslyAllowBrowser`.

## Run

Start Phoenix on `http://localhost:6006` (or set `PHOENIX_COLLECTOR_ENDPOINT`, and `PHOENIX_API_KEY` if it needs one). Then, from `js/`:

```bash
pnpm install --frozen-lockfile -r
pnpm run -r prebuild && pnpm run -r build   # the app imports each package's built dist/
cd examples/pii-shield-chat
OPENAI_API_KEY=... TYPESAFE_API_KEY=... pnpm dev
```

The keys can also go in a `.env` file in this folder. Open the URL that Vite prints, then open the `pii-shield-chat` project in Phoenix.

Try asking about customer 7730 too.
