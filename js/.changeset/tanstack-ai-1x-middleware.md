---
"@arizeai/openinference-tanstack-ai": major
---

Support TanStack AI 1.x. The package now requires `@tanstack/ai` 1.5.0 or later; 0.x is no longer supported.

- LLM spans record the tool name of the model's tool calls again (the 1.x stream chunks renamed the field the middleware read). They also record the input tool calls, tool results, tool definitions and the model settings from `modelOptions`. Token counts include cached prompt tokens.
- LLM spans record the requested model as `llm.request.model_name` and the model that answered as `llm.response.model_name`.
- The AGENT span sets `session.id` from the TanStack `threadId`, unless a session id is already set on the OpenInference context. A subagent's AGENT span records its name as `agent.name`.
- TOOL spans are active while the tool runs, so spans created inside a tool, including a child agent's `chat()` run, nest under the TOOL span. This includes tool calls that TanStack resumes from the conversation, such as an approved tool call.
- A run that pauses at an interrupt, such as a tool call that waits for approval, ends its spans. The resumed run gets its own AGENT span.
- A model call that another middleware retries with `ctx.retry()` keeps the provider's error on its LLM span.
- Errors inside the middleware are reported with `diag.warn` and never fail the run.

Other span changes:

- The AGENT span's `input.value` is `{ systemPrompts, messages }`. It no longer includes `options`, `modelOptions`, `toolNames`, `source` and `streaming`. `source` and `streaming` are the `tanstack.ai.source` and `tanstack.ai.streaming` attributes, and the model settings are on the LLM spans.
- TOOL spans record the call id as `tool_call.id` instead of `tanstack.ai.tool.call.id`.
- Client tools, the ones with no `execute`, no longer get a TOOL span. The browser runs them, outside the agent loop.
- LLM spans are `CLIENT` spans.
- The AGENT span no longer has a `tanstack.ai.iteration` event for each model call. The LLM spans are numbered instead.
