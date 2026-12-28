---
"@arizeai/openinference-instrumentation-mcp": patch
---

Harden MCP `_meta` context propagation by rejecting non-string or oversized (>8192 character) `_meta` values during extraction, cloning request `params` and `_meta` before injecting propagation headers, and preserving existing receiver baggage entries when merging incoming peer baggage.
