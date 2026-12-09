---
"@arizeai/openinference-core": patch
---

Trace config works in browser bundles, such as web apps and Electron renderer processes. Where there is no `process.env`, it no longer throws `process is not defined`; each option uses its default value.
