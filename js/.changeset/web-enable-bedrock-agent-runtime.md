---
"@arizeai/openinference-instrumentation-bedrock-agent-runtime": patch
---

The instrumentor can be constructed and enabled in web browsers. Before, the constructor threw `enable is not a function` under the browser build of `@opentelemetry/instrumentation`.
