---
"@arizeai/openinference-core": patch
---

Derive `gen_ai.tool.call.arguments` from the call's arguments: `tool_call.function.arguments` on the tool span, then a JSON object in `input.value`, and only then `tool.parameters`, which most writers fill with the tool's schema. Matches the Python fix in #4493.

A TOOL span whose `input.value` is a JSON object that is not the call's arguments exports that object as the arguments. The handoff spans of `@arizeai/openinference-instrumentation-openai-agents` write `{"from_agent": ...}` there, so with `enableGenAISemconv` they now export it as `gen_ai.tool.call.arguments`, next to the `{"to_agent": ...}` they already export as `gen_ai.tool.call.result`.
