---
"@arizeai/openinference-instrumentation-openai": patch
---

Contain span attribute extraction errors so malformed requests or Responses/Chat Completions payloads cannot crash Node or reject caller calls; observe Chat Completions, Responses, and Images streams as the caller iterates them instead of calling `tee()` so early `break`/`toReadableStream().cancel()` aborts the upstream request without unbounded buffering; and omit inline `data:` URL image payloads from Images API `output.value` just like `b64_json`.
