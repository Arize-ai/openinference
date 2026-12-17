# GenAI Semantic Conventions Export

**Experimental.** `OPENINFERENCE_ENABLE_GENAI_SEMCONV` (bool, default `false`; Python `TraceConfig(enable_genai_semconv=True)`, JavaScript `traceConfig: { enableGenAISemconv: true }`)
makes an instrumentation also emit OTel [GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/) `gen_ai.*`
attributes, derived at span end from the span's OpenInference attributes.

- Existing `gen_ai.*` attributes MUST NOT be overwritten.
- Derivation runs after [data masking](./data-masking.md), so hidden content stays hidden.
- The mapping is defined by the Python reference,
  [`_genai_conversion.py`](https://github.com/Arize-ai/openinference/blob/main/python/openinference-instrumentation/src/openinference/instrumentation/_genai_conversion.py).

## gen_ai-only mode

**Experimental, Python only.** `OPENINFERENCE_GENAI_SEMCONV_ONLY` (bool, default `false`; Python `TraceConfig(genai_semconv_only=True)`)
turns `OPENINFERENCE_ENABLE_GENAI_SEMCONV` on. This overrides an explicit `enable_genai_semconv=False`, an exception to the
usual [precedence](./trace-config.md#precedence). After the `gen_ai.*` attributes are derived at span end, the span's
OpenInference attributes are removed, so the exported span carries `gen_ai.*` plus any attribute outside the OpenInference namespaces.

- Removed: every key whose first segment is a namespace used by the OpenInference span attribute constants
  (`SpanAttributes` and `RerankerAttributes`): `agent`, `annotations`, `decision`, `embedding`, `evaluations`, `graph`,
  `input`, `llm`, `metadata`, `openinference`, `output`, `prompt`, `reranker`, `retrieval`, `tag`, `tool` and `trace`.
  OTel general semconv also defines `session.*` and `user.*`, so in those namespaces only the OpenInference keys are
  removed: `session.id`, `session.annotations`, `session.evaluations` and `user.id`, with their sub-keys.
- It is lossy. An attribute with no GenAI mapping is dropped, e.g. `user.id`, `metadata`, `tag.tags`,
  `llm.prompt_template.*` and the reranker attributes. `session.id` survives as `gen_ai.conversation.id`.
- The OpenInference attributes are still set while the span is open, so a span over `OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT`
  still evicts its oldest attributes before the derivation reads them.
- It applies to spans created through `OITracer`. Span-processor-based integrations are not affected.

## Status

| Language | Flag | Weaver conformance |
| --- | --- | --- |
| Python | ✅ | ✅ Anthropic, OpenAI, Google GenAI |
| JavaScript | ✅ spans created through `OITracer` (`@arizeai/openinference-core`) | 🗓️ [#3114](https://github.com/Arize-ai/openinference/issues/3114) |
| Java | 🗓️ [#2983](https://github.com/Arize-ai/openinference/issues/2983) | 🗓️ [#3114](https://github.com/Arize-ai/openinference/issues/3114) |
| Go | 🗓️ [#2983](https://github.com/Arize-ai/openinference/issues/2983) | 🗓️ [#3114](https://github.com/Arize-ai/openinference/issues/3114) |

🗓️ = planned; the flag is ignored.

## Conformance

```bash
uv run python/openinference-instrumentation/scripts/conformance/run.py
```

Runs each provider against a mock server with the flag on and checks the spans with [Weaver](https://github.com/open-telemetry/weaver) `registry live-check`
against the GenAI semconv registry. Non-registry OpenInference attributes are expected; only `gen_ai.*` is judged.
See the [harness README](https://github.com/Arize-ai/openinference/blob/main/python/openinference-instrumentation/scripts/conformance/README.md).
New language implementations SHOULD add an equivalent harness.
