---
"@arizeai/openinference-tanstack-ai": patch
---

LLM and TOOL spans, and the code of server tools, use the context of the request that started `chat()`, not of the request that reads the stream.
