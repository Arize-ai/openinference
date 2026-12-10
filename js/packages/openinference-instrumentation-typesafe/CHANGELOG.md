# @arizeai/openinference-instrumentation-typesafe

## 0.4.11

### Patch Changes

- 2cf90a3: The instrumentor works in browser bundles, such as web apps and Electron renderer processes. Bundlers give these the browser build of `@opentelemetry/instrumentation`, which has no `enable()`, `disable()` or `isEnabled()`. The instrumentor now defines all three, so it no longer throws `enable is not a function` when it is constructed, and `isEnabled()` reports the same state in Node.js and in a browser bundle. Patch the SDK with `manuallyInstrument`.
- 2cf90a3: `manuallyInstrument` works in browser bundles. It no longer throws `this.isEnabled is not a function`.
- Updated dependencies [2cf90a3]
  - @arizeai/openinference-core@2.9.3

## 0.4.10

### Patch Changes

- Updated dependencies [2d10c59]
  - @arizeai/openinference-semantic-conventions@2.18.1
  - @arizeai/openinference-core@2.9.2

## 0.4.9

### Patch Changes

- Updated dependencies [15a4c5e]
  - @arizeai/openinference-semantic-conventions@2.18.0
  - @arizeai/openinference-core@2.9.1

## 0.4.8

### Patch Changes

- Updated dependencies [5f72487]
  - @arizeai/openinference-core@2.9.0

## 0.4.7

### Patch Changes

- Updated dependencies [3154e2b]
  - @arizeai/openinference-core@2.8.4
  - @arizeai/openinference-semantic-conventions@2.17.1

## 0.4.6

### Patch Changes

- Updated dependencies [7f295ae]
  - @arizeai/openinference-semantic-conventions@2.17.0
  - @arizeai/openinference-core@2.8.3

## 0.4.5

### Patch Changes

- Updated dependencies [10bb8cc]
  - @arizeai/openinference-semantic-conventions@2.16.0
  - @arizeai/openinference-core@2.8.2

## 0.4.4

### Patch Changes

- Updated dependencies [dc63d01]
- Updated dependencies [298ff79]
  - @arizeai/openinference-semantic-conventions@2.15.0
  - @arizeai/openinference-core@2.8.1

## 0.4.3

### Patch Changes

- af232b6: Republish through trusted publishing. Version 0.4.2 was rejected by npm with E404 because the package's trusted publisher configuration did not match the publish workflow.

## 0.4.2

### Patch Changes

- 9fa6d52: Republish through trusted publishing now that direct `npm publish` is allowed for the package's trusted publisher.

## 0.4.1

### Patch Changes

- 36334b6: Republish through trusted publishing. Versions 0.2.0 through 0.4.0 were never published to npm because the package's trusted publisher only allowed staged publishes.

## 0.4.0

### Minor Changes

- 802fcb5: Record System One calls with the `decision.*` semantic conventions instead of `llm.*`: the model is identified by `decision.system`, `decision.provider`, `decision.model_name`, `decision.request.model_name`, and `decision.response.model_name`, and token usage is recorded as `decision.token_count.input` and `decision.token_count.output` (no total). The `llm.system`, `llm.provider`, `llm.*model_name`, and `llm.token_count.*` attributes are no longer emitted.

## 0.3.1

### Patch Changes

- Updated dependencies [0d26a59]
  - @arizeai/openinference-core@2.8.0

## 0.3.0

### Minor Changes

- 565edea: Record `TypeSafeClient.systemOne` calls as `DECISION` spans instead of `LLM` spans. System One scores or selects among the candidate options supplied in the request rather than generating free-form text, which is what the new `DECISION` span kind describes. The `llm.*` attributes (provider, system, model names, invocation parameters, token counts) are unchanged.

### Patch Changes

- Updated dependencies [53b7a0e]
  - @arizeai/openinference-semantic-conventions@2.14.0
  - @arizeai/openinference-core@2.7.3

## 0.2.1

### Patch Changes

- Updated dependencies [a1f276c]
- Updated dependencies [a719562]
  - @arizeai/openinference-semantic-conventions@2.13.0
  - @arizeai/openinference-core@2.7.2

## 0.2.0

### Minor Changes

- 5a075b9: Add TypeSafe AI SDK instrumentation with one LLM span per systemOne call, structured JSON input/output payloads, question confidence metadata, token usage, context propagation, and configurable masking. Preserve the SDK's APIPromise interface and support both ESM and CommonJS. Add TypeSafe provider and system values to the semantic conventions and recognize the TypeSafe API hostname in provider inference.

### Patch Changes

- 32ce597: Test release to verify the publish pipeline for the TypeSafe instrumentation package.
- Updated dependencies [5a075b9]
  - @arizeai/openinference-semantic-conventions@2.12.0
  - @arizeai/openinference-core@2.7.1
