---
"@arizeai/openinference-tanstack-ai": patch
---

LLM and TOOL spans, and the code of server tools, use the context active when the run starts (the first read of the stream), not the context of whoever reads the next chunk.
