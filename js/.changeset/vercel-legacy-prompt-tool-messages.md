---
"@arizeai/openinference-vercel": patch
---

Map tool calls and tool results in `ai.prompt.messages` (the span shape of `LegacyOpenTelemetry`) the same way as `gen_ai.input.messages`. A tool call after a text part was recorded at `tool_calls.1` instead of `tool_calls.0`, and a tool result's content was the whole `{"type":"text","value":...}` output wrapper instead of its value. Tool results inside an assistant message, from provider-executed tools, are no longer recorded as tool calls.
