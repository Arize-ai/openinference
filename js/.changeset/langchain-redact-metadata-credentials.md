---
"@arizeai/openinference-instrumentation-langchain": patch
"@arizeai/openinference-instrumentation-langchain-v0": patch
---

fix(langchain): redact credential-named keys (e.g. `apiKey`, `accessToken`, `authorization`, `password`, `clientSecret`, `token`) from run metadata before exporting the `metadata` span attribute in `formatMetadata`.
