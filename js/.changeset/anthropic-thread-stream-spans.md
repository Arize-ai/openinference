---
"@arizeai/openinference-instrumentation-anthropic": patch
---

End the LLM span of each streamed turn of an `@anthropic-ai/sdk` 1.x message thread, which streaming `beta.messages.toolRunner()` runs use
