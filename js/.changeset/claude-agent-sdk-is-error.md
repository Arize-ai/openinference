---
"@arizeai/openinference-instrumentation-claude-agent-sdk": patch
---

Set the ERROR status on the AGENT span when the SDK reports a failed run as a result with subtype `success` and `is_error: true`, as it does when an API error ends the run. Previously these spans had the OK status.
