---
"@arizeai/openinference-instrumentation-anthropic": patch
---

End the LLM span of each streamed turn of an `@anthropic-ai/sdk` 1.x message thread, which streaming `beta.messages.toolRunner()` runs use. These spans end once the response headers arrive and carry the request attributes only: their status is left unset, and the output messages and token counts of the streamed reply are not recorded yet.
