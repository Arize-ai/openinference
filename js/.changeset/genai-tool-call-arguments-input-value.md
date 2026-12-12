---
"@arizeai/openinference-core": patch
---

Derive `gen_ai.tool.call.arguments` from the call's arguments: `tool_call.function.arguments` on the tool span, then a JSON object in `input.value`, and only then `tool.parameters`, which most writers fill with the tool's schema. Matches the Python fix in #4493.
