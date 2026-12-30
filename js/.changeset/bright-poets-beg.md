---
"@arizeai/openinference-vercel": patch
---

Honor `traceConfig` and environment masking settings on context, converted attributes, and raw AI SDK sources. Isolate errors by local root, omit filtered error messages, and release completed spans so late failures still reach the root.
