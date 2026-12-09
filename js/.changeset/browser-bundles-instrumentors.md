---
"@arizeai/openinference-instrumentation-anthropic": patch
"@arizeai/openinference-instrumentation-bedrock-agent-runtime": patch
"@arizeai/openinference-instrumentation-langchain": patch
"@arizeai/openinference-instrumentation-langchain-v0": patch
"@arizeai/openinference-instrumentation-mcp": patch
"@arizeai/openinference-instrumentation-openai": patch
"@arizeai/openinference-instrumentation-openai-agents": patch
"@arizeai/openinference-instrumentation-typesafe": patch
---

The instrumentor works in browser bundles, such as web apps and Electron renderer processes. Bundlers give these the browser build of `@opentelemetry/instrumentation`, which has no `enable()`, `disable()` or `isEnabled()`. The instrumentor now defines all three, so it no longer throws `enable is not a function` when it is constructed, and `isEnabled()` reports the same state in Node.js and in a browser bundle. Patch the SDK with `manuallyInstrument`.
