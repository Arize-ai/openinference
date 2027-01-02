---
"@arizeai/openinference-instrumentation-langchain": patch
---

fix(langchain): prefer message own `content` and `additional_kwargs` fields over `lc_kwargs` in `parseMessage` so in-place message redactions are not leaked into `llm.input_messages` or `llm.output_messages`.
