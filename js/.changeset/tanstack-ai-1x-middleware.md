---
"@arizeai/openinference-tanstack-ai": major
---

Support TanStack AI 1.x. The package now requires `@tanstack/ai` 1.5.0 or later; 0.x is no longer supported.

- LLM spans record the tool name of the model's tool calls again (the 1.x stream chunks renamed the field the middleware read). They also record the input tool calls, tool results, tool definitions and the model settings from `modelOptions`. Token counts include cached prompt tokens.
- The AGENT span sets `session.id` from the TanStack `threadId`, unless a session id is already set on the OpenInference context.
- TOOL spans are active while the tool runs, so spans created inside a tool, including a child agent's `chat()` run, nest under the TOOL span.
- A child agent's stream chunks are no longer recorded as the parent's model output.
- Errors inside the middleware are reported with `diag.warn` and never fail the run.

Other span changes: TOOL spans record the call id as `tool_call.id` instead of `tanstack.ai.tool.call.id`, LLM spans are `CLIENT` spans, and the AGENT span no longer has a `tanstack.ai.iteration` event per model call (the LLM spans are numbered instead).
