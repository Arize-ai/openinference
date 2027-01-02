---
"@arizeai/openinference-instrumentation-langchain": patch
"@arizeai/openinference-instrumentation-langchain-v0": patch
---

fix(langchain): bound JSON serialization in `safelyJSONStringify` (node, depth, and character limits, plus compact placeholders for `Buffer`/`ArrayBuffer`/typed arrays and a pre-`toJSON` budget check) so exponential shared-reference graphs (e.g. YAML alias bombs) and large binary buffers cannot crash or stall Node.js.
