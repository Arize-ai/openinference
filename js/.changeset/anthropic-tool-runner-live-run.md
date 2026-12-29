---
"@arizeai/openinference-instrumentation-anthropic": patch
---

A traced `toolRunner()` calls the tool's current `run`, so replacing `run` during a run takes effect, as it does without the instrumentation.
