---
"@arizeai/openinference-instrumentation-bedrock-agent-runtime": patch
---

Callback-style `send()` calls no longer throw a `TypeError`. They reach the AWS SDK unchanged and are not traced.
