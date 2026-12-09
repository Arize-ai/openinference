---
"@arizeai/openinference-instrumentation-bedrock": patch
---

Streaming responses are split for tracing without Node.js `stream`, so the package loads in web browsers. The stream returned to the caller is now a plain async iterable that yields the same chunks.
