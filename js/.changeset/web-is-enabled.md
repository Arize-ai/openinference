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

`isEnabled()` works in web browsers and reports the state set by `enable()` and `disable()`. Before, it threw under the browser build of `@opentelemetry/instrumentation`.
