---
"@arizeai/openinference-core": patch
---

Activate the masking `OISpan` in `OITracer.startActiveSpan` so `trace.getActiveSpan()` inside `startActiveSpan`, `withSpan`, `observe`, and `trace*` wrappers honors `TraceConfig` masking and GenAI semantic convention derivation.
