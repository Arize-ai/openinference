---
"@arizeai/openinference-core": patch
---

Trace config no longer throws `process is not defined` in web browsers. Where there is no `process.env`, each option falls back to its default.
