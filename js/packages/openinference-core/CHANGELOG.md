# @arizeai/openinference-core

## 2.9.3

### Patch Changes

- 2cf90a3: Trace config works in browser bundles, such as web apps and Electron renderer processes. Where there is no `process.env`, it no longer throws `process is not defined`; each option uses its default value.

## 2.9.2

### Patch Changes

- Updated dependencies [2d10c59]
  - @arizeai/openinference-semantic-conventions@2.18.1

## 2.9.1

### Patch Changes

- Updated dependencies [15a4c5e]
  - @arizeai/openinference-semantic-conventions@2.18.0

## 2.9.0

### Minor Changes

- 5f72487: feat(core): add experimental `enableGenAISemconv` trace config option and `OPENINFERENCE_ENABLE_GENAI_SEMCONV` environment variable. When enabled, spans created through `OITracer` also emit OpenTelemetry GenAI semantic convention (`gen_ai.*`) attributes, derived at span end from the span's masked OpenInference attributes. The conversion is also exported as `getGenAIAttributes`.

## 2.8.4

### Patch Changes

- 3154e2b: Stop building and publishing the unused `dist/esnext` output and the non-standard `esnext` package field. Entry points resolved through `exports`, `main` and `module` are unchanged.
- Updated dependencies [3154e2b]
  - @arizeai/openinference-semantic-conventions@2.17.1

## 2.8.3

### Patch Changes

- Updated dependencies [7f295ae]
  - @arizeai/openinference-semantic-conventions@2.17.0

## 2.8.2

### Patch Changes

- Updated dependencies [10bb8cc]
  - @arizeai/openinference-semantic-conventions@2.16.0

## 2.8.1

### Patch Changes

- 298ff79: Read the `OPENINFERENCE_*` environment variables when no `traceConfig` is passed. `generateTraceConfig()` returned the hard-coded defaults for an undefined config, so `OPENINFERENCE_HIDE_INPUTS=true` and the other masking variables had no effect on any instrumentation constructed without a `traceConfig`.
- Updated dependencies [dc63d01]
  - @arizeai/openinference-semantic-conventions@2.15.0

## 2.8.0

### Minor Changes

- 0d26a59: Add decision span helpers: the `traceDecision` wrapper, which creates spans with the `DECISION` OpenInference span kind, and `getDecisionAttributes`, which builds the `decision.*` model identification (`system`, `provider`, model names) and token count attributes with the same semantics as `getLLMAttributes`.

## 2.7.3

### Patch Changes

- Updated dependencies [53b7a0e]
  - @arizeai/openinference-semantic-conventions@2.14.0

## 2.7.2

### Patch Changes

- Updated dependencies [a1f276c]
- Updated dependencies [a719562]
  - @arizeai/openinference-semantic-conventions@2.13.0

## 2.7.1

### Patch Changes

- Updated dependencies [5a075b9]
  - @arizeai/openinference-semantic-conventions@2.12.0

## 2.7.0

### Minor Changes

- 0ff0af2: Apply the existing image privacy controls to the span-level `input.images` / `output.images` attributes: `hideInputs` and `hideInputImages` remove input images, `hideOutputs` removes output images, and `base64ImageMaxLength` redacts oversized base64 payloads recorded under `<input|output>.images.[i].image.url`.

### Patch Changes

- Updated dependencies [0ff0af2]
  - @arizeai/openinference-semantic-conventions@2.11.0

## 2.6.3

### Patch Changes

- Updated dependencies [6d9f813]
  - @arizeai/openinference-semantic-conventions@2.10.0

## 2.6.2

### Patch Changes

- Updated dependencies [fd01216]
  - @arizeai/openinference-semantic-conventions@2.9.0

## 2.6.1

### Patch Changes

- 4d72f42: Mirror `llm.model_name` from `responseModelName ?? requestModelName` in `getLLMAttributes` when `modelName` is not passed explicitly, as the spec requires; document composing the options with `withSpan` and the `@observe` decorator via `processInput` and `processOutput`

## 2.6.0

### Minor Changes

- 99f6e71: Add optional `requestModelName` and `responseModelName` options to `getLLMAttributes`, emitting the `llm.request.model_name` and `llm.response.model_name` semantic conventions; usable with `withSpan` and the `@observe` decorator via `attributes` and `processOutput`

## 2.5.4

### Patch Changes

- 0071b37: Split over-complex functions into focused helpers and make implicit returns explicit (enforce `eslint/complexity`). Also hardens bedrock-agent-runtime tool-call extraction against a `function: null` payload that previously threw. No other behavior changes.

## 2.5.3

### Patch Changes

- Updated dependencies [1fe497f]
  - @arizeai/openinference-semantic-conventions@2.8.0

## 2.5.2

### Patch Changes

- 74ae809: Replace unsafe type assertions with runtime type guards across packages (enforce `typescript/no-unsafe-type-assertion`)

## 2.5.1

### Patch Changes

- Updated dependencies [237ce2b]
  - @arizeai/openinference-semantic-conventions@2.7.0

## 2.5.0

### Minor Changes

- 0168198: Add typed helpers for span-, trace-, and session-scoped annotations and evaluations.

## 2.4.1

### Patch Changes

- Updated dependencies [145e3c6]
  - @arizeai/openinference-semantic-conventions@2.6.0

## 2.4.0

### Minor Changes

- d0f5a88: feat(openinference-genai): Improve compatability with gen_ai conventions

## 2.3.0

### Minor Changes

- 1fe7927: Add convenience span wrappers for every OpenInference span kind. In addition to the existing `traceChain`, `traceAgent`, and `traceTool`, the core package now exports `traceLLM`, `traceRetriever`, `traceReranker`, `traceEmbedding`, `traceGuardrail`, `traceEvaluator`, and `tracePrompt`.

## 2.2.0

### Minor Changes

- 26733d8: Add reasoning content support to `getLLMAttributes`. The `Message.contents` array now accepts a `{ type: "reasoning", text?, signature?, data?, encryptedContent? }` entry, and `ToolCall` accepts an optional `reasoningSignature`. These emit:

  - `llm.{input,output}_messages.*.message.contents.*.message_content.type = "reasoning"`
  - `llm.{input,output}_messages.*.message.contents.*.message_content.text`
  - `llm.{input,output}_messages.*.message.contents.*.message_content.signature`
  - `llm.{input,output}_messages.*.message.contents.*.message_content.data`
  - `llm.{input,output}_messages.*.message.contents.*.message_content.encrypted_content`
  - `llm.{input,output}_messages.*.message.tool_calls.*.tool_call.reasoning_signature`

  No `message_content.id` is emitted for reasoning entries. Reasoning `text` is human-readable and is redacted by `hideInputText` / `hideOutputText` like other `message_content.text`. The opaque echo-token fields (`signature`, `data`, `encrypted_content`, `tool_call.reasoning_signature`) are removed by `hideInputMessages` / `hideOutputMessages` but are intentionally preserved through `hideInputText` / `hideOutputText`.

### Patch Changes

- Updated dependencies [0f0242c]
  - @arizeai/openinference-semantic-conventions@2.5.0

## 2.1.1

### Patch Changes

- Updated dependencies [81b8bdb]
  - @arizeai/openinference-semantic-conventions@2.4.0

## 2.1.0

### Minor Changes

- cfb128c: Add `hideLLMTools` trace config option (and `OPENINFERENCE_HIDE_LLM_TOOLS` env var) to mask the tool definitions advertised to the LLM (`llm.tools.*`). These attributes are also hidden when `hideInputs` is enabled.

## 2.0.8

### Patch Changes

- Updated dependencies [e09ce3f]
  - @arizeai/openinference-semantic-conventions@2.3.0

## 2.0.7

### Patch Changes

- 4eebba3: Fix `withSpan` to properly handle synchronous errors, preserve `this` binding on the wrapped function, defer default tracer resolution until invocation time, and clarify the agent-facing docs/examples

## 2.0.6

### Patch Changes

- 3944459: Bundle hand-written docs in the npm package and export TraceConfig type and generateTraceConfig
- Updated dependencies [7eb1c88]
  - @arizeai/openinference-semantic-conventions@2.2.0

## 2.0.5

### Patch Changes

- c79c564: force publish
- c79c564: signed publishing
- Updated dependencies [c79c564]
- Updated dependencies [c79c564]
  - @arizeai/openinference-semantic-conventions@2.1.7

## 2.0.4

### Patch Changes

- a4eead1: force publish
- a4eead1: signed publishing
- Updated dependencies [a4eead1]
- Updated dependencies [a4eead1]
  - @arizeai/openinference-semantic-conventions@2.1.6

## 2.0.3

### Patch Changes

- 74f278c: force publish
- 74f278c: signed publishing
- Updated dependencies [74f278c]
- Updated dependencies [74f278c]
  - @arizeai/openinference-semantic-conventions@2.1.5

## 2.0.2

### Patch Changes

- fe61379: force publish
- fe61379: signed publishing
- Updated dependencies [fe61379]
- Updated dependencies [fe61379]
  - @arizeai/openinference-semantic-conventions@2.1.4

## 2.0.1

### Patch Changes

- 006a685: signed publishing
- Updated dependencies [006a685]
  - @arizeai/openinference-semantic-conventions@2.1.3

## 2.0.0

### Major Changes

- d3d7017: # feat: Add tracing capabilities with decorators and function wrappers

  - **Function Wrapping**: `withSpan()`, `traceAgent()`, `traceTool()` ....
  - **Decorators**: `@observe()` for class methods

  **Function Wrapping:**

  ```typescript
  const tracedLLM = traceAgent(callOpenAI, {
    attributes: { "llm.model": "gpt-4" },
  });
  ```

  **Decorators:**

  ```typescript
  class Agent {
    @observe({ kind: "AGENT" })
    async makeDecision(context) {
      /* ... */
    }
  }
  ```

  **Custom Processing:**

  ```typescript
  const traced = traceChain(fn, {
    attributes: { "service.name": "my-service" },
    processInput: (...args) => ({ "input.count": args.length }),
  });
  ```

## 1.0.8

### Patch Changes

- 5161c9f: add documentation for context attributes

## 1.0.7

### Patch Changes

- Updated dependencies [c50ffb0]
  - @arizeai/openinference-semantic-conventions@2.1.2

## 1.0.6

### Patch Changes

- 9d3bdb4: Openinference core modified to force unknown type for JSON.parse. Initial release of bedrock agents runtime

## 1.0.5

### Patch Changes

- Updated dependencies [59be946]
  - @arizeai/openinference-semantic-conventions@2.1.1

## 1.0.4

### Patch Changes

- Updated dependencies [34a4159]
  - @arizeai/openinference-semantic-conventions@2.1.0

## 1.0.3

### Patch Changes

- Updated dependencies [c2ee804]
- Updated dependencies [5f904bf]
- Updated dependencies [5f90a80]
  - @arizeai/openinference-semantic-conventions@2.0.0

## 1.0.2

### Patch Changes

- Updated dependencies [ae5cd15]
  - @arizeai/openinference-semantic-conventions@1.1.0

## 1.0.1

### Patch Changes

- Updated dependencies [c4e2252]
  - @arizeai/openinference-semantic-conventions@1.0.1

## 1.0.0

### Major Changes

- 16a3815: ESM support

  Packages are now shipped as "Dual Package" meaning that ESM and CJS module resolution
  should be supported for each package.

  Support is described as "experimental" because opentelemetry describes support for autoinstrumenting
  ESM projects as "ongoing". See https://github.com/open-telemetry/opentelemetry-js/blob/61d5a0e291db26c2af638274947081b29db3f0ca/doc/esm-support.md

### Patch Changes

- Updated dependencies [16a3815]
  - @arizeai/openinference-semantic-conventions@1.0.0

## 0.3.3

### Patch Changes

- Updated dependencies [1188c6d]
  - @arizeai/openinference-semantic-conventions@0.14.0

## 0.3.2

### Patch Changes

- Updated dependencies [710d1d3]
  - @arizeai/openinference-semantic-conventions@0.13.0

## 0.3.1

### Patch Changes

- Updated dependencies [a0e6f30]
  - @arizeai/openinference-semantic-conventions@0.12.0

## 0.3.0

### Minor Changes

- 712b9da: add OITracer and trace config to allow for masking of sensitive information on spans

### Patch Changes

- Updated dependencies [f965410]
- Updated dependencies [d200d85]
  - @arizeai/openinference-semantic-conventions@0.11.0

## 0.2.0

### Minor Changes

- 3b8702a: remove generic log from withSafety and add onError callback

## 0.1.1

### Patch Changes

- Updated dependencies [ba142d5]
  - @arizeai/openinference-semantic-conventions@0.10.0

## 0.1.0

### Minor Changes

- 92f7fb1: Adds support for context attributes which can be propagated to all spans within the context scope

### Patch Changes

- 3d00a02: removes isAttributeValue to pull from open telemetry, exports utilities
- Updated dependencies [28a4ea2]
- Updated dependencies [96af3d6]
  - @arizeai/openinference-semantic-conventions@0.9.0
