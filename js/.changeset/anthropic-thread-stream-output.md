---
"@arizeai/openinference-instrumentation-anthropic": patch
---

Record the output messages, token counts and status of each streamed turn of an `@anthropic-ai/sdk` 1.x message thread, which streaming `beta.messages.toolRunner()` runs use. These spans used to end when the response headers arrived, with the request attributes only.
