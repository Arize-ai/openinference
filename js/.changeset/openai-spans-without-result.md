---
"@arizeai/openinference-instrumentation-openai": patch
---

End the span when `create()` finishes without a parsed result. Calls to `create(...).asResponse()`, and responses whose body is not valid JSON, were missing from traces for chat completions, completions, embeddings, responses and decisions. The `parse()` helpers are covered too.
