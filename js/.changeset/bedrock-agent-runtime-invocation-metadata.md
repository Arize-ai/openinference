---
"@arizeai/openinference-instrumentation-bedrock-agent-runtime": patch
---

Record an action group's function parameters as `tool.parameters` on its TOOL span, as the Python instrumentor does. Previously `tool.parameters` held the invocation details (`invocation_type`, `action_group_name`, `execution_type`, `invocation_id`, `verb`, `api_path`); these now go in `metadata`. The metadata that the action group, code interpreter, knowledge base and agent collaborator extractors return is now merged with the trace metadata (such as `clientRequestId`) instead of being replaced by it, so `invocation_type` and the related fields are no longer dropped from these spans.
