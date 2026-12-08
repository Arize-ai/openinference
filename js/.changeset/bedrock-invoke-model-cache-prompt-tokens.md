---
"@arizeai/openinference-instrumentation-bedrock": patch
---

Include cache read and cache write tokens in `llm.token_count.prompt` for InvokeModel and InvokeModelWithResponseStream with Anthropic and Amazon Nova models. Their input token counts leave out the cached prompt, so the prompt count was too low whenever prompt caching was on.
