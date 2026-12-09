# PII Shield Chat

A single-page web app that chats with OpenAI `gpt-6-luna` and uses TypeSafe's Jev decision model to hide personal information as the reply streams in. Both SDKs run in the browser and are traced with the OpenInference OpenAI and TypeSafe instrumentors. Traces go to Phoenix.

![The chat after one turn. Jev has hidden four sentences that name or contact the customer; one sentence about the order is shown.](screenshots/app-hidden-text.png)

The same turn in Phoenix. The `AGENT` span holds both OpenAI calls, the tool call and one TypeSafe `DECISION` span per sentence:

![The Phoenix trace tree for the turn above.](screenshots/phoenix-trace.png)

How it works:

- On load, the app asks luna for a handoff note about customer 4821. luna calls the `lookup_customer` tool, which returns a fictional record full of personal details (`src/customers.ts`).
- As luna's reply streams in, the app splits it into sentences (`src/sentences.ts`). Each finished sentence goes to Jev with two questions: does it reveal personal information, and what kind (`src/shield.ts`).
- Text stays blurred until Jev has checked it. Sentences that Jev flags stay hidden, labelled with the kind and probability; click one to reveal it.
- Each chat turn is one trace: an `AGENT` span with the OpenAI `LLM` spans, the `TOOL` span and one TypeSafe `DECISION` span per sentence under it. All spans in a page load share a session id.

The browser never sees an API key. The Vite dev server proxies `/openai`, `/typesafe` and `/v1/traces` and adds the keys on the server side (`vite.config.ts`). The SDK clients use placeholder keys, which is why they can set `dangerouslyAllowBrowser`.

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
