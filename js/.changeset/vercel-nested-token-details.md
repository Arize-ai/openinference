---
"@arizeai/openinference-vercel": patch
---

Record the reasoning and cache write token counts that AI SDK v7 emits as `ai.usage.outputTokenDetails.reasoningTokens` and `ai.usage.inputTokenDetails.cacheWriteTokens`. Previously reasoning tokens were missing with `new OpenTelemetry({ usage: true })`, and cache writes with `LegacyOpenTelemetry`.
