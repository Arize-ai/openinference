---
title: JavaScript instrumentation for web and Electron apps
description: The JavaScript instrumentors now run in browser bundles, so you can trace LLM calls from web apps and Electron renderers.
pubDate: 2026-12-09
authors: [mikeldking, cephalization]
tags: [javascript, instrumentation]
releases:
  - "@arizeai/openinference-core@2.9.3"
  - "@arizeai/openinference-instrumentation-openai@4.7.3"
  - "@arizeai/openinference-instrumentation-anthropic@1.0.9"
  - "@arizeai/openinference-instrumentation-langchain@4.2.6"
  - "@arizeai/openinference-instrumentation-typesafe@0.4.11"
  - "@arizeai/openinference-instrumentation-mcp@0.2.44"
  - "@arizeai/openinference-instrumentation-openai-agents@0.4.4"
  - "@arizeai/openinference-instrumentation-bedrock-agent-runtime@1.2.12"
  - "@arizeai/openinference-instrumentation-langchain-v0@0.1.12"
---

The JavaScript instrumentors now work in web apps and Electron renderers,
not just Node.js. More and more agents run on the client, in the browser or
in a desktop app, and now you can trace those too.

Supported instrumentors:

- [OpenAI](../../js/packages/openinference-instrumentation-openai/README.md)
- [OpenAI Agents](../../js/packages/openinference-instrumentation-openai-agents/README.md)
- [Anthropic](../../js/packages/openinference-instrumentation-anthropic/README.md)
- [LangChain](../../js/packages/openinference-instrumentation-langchain/README.md) (and [LangChain v0](../../js/packages/openinference-instrumentation-langchain-v0/README.md))
- [MCP](../../js/packages/openinference-instrumentation-mcp/README.md)
- [Bedrock Agent Runtime](../../js/packages/openinference-instrumentation-bedrock-agent-runtime/README.md)
- [TypeSafe](../../js/packages/openinference-instrumentation-typesafe/README.md)

Use a `WebTracerProvider` and pass the SDK to `manuallyInstrument`:

```typescript
const instrumentation = new OpenAIInstrumentation();
instrumentation.manuallyInstrument(OpenAI);
registerInstrumentations({ instrumentations: [instrumentation], tracerProvider: provider });
```

See the [PII Shield Chat example](../../js/examples/pii-shield-chat/README.md)
for a working app, and the
[OpenAI README](../../js/packages/openinference-instrumentation-openai/README.md#web-and-electron-apps)
for the full setup.
