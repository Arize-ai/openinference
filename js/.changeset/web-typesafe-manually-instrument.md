---
"@arizeai/openinference-instrumentation-typesafe": patch
---

`manuallyInstrument` works in web browsers. Before, it threw `this.isEnabled is not a function` under the browser build of `@opentelemetry/instrumentation`.
