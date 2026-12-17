# @arizeai/openinference-tanstack-ai

## 1.0.0

### Major Changes

- 4afd096: Support TanStack AI 1.x. The package now requires `@tanstack/ai` 1.5.0 or later; 0.x is no longer supported.
  
  - LLM spans record the tool name of the model's tool calls again (the 1.x stream chunks renamed the field the middleware read). They also record the input tool calls, tool results, tool definitions and the model settings from `modelOptions`. Token counts include cached prompt tokens.
  - LLM spans record the requested model as `llm.request.model_name` and the model that answered as `llm.response.model_name`.
  - A structured-output model call (`chat()` with an `outputSchema`) gets an LLM span.
  - The AGENT span sets `session.id` from the TanStack `threadId`, unless a session id is already set on the OpenInference context. A subagent's AGENT span records its name as `agent.name`.
  - TOOL spans are active while the tool runs, so spans created inside a tool, including a child agent's `chat()` run, nest under the TOOL span. This includes tool calls that TanStack resumes from the conversation, such as an approved tool call.
  - A run that pauses at an interrupt, such as a tool call that waits for approval, ends its spans. The resumed run gets its own AGENT span.
  - Errors inside the middleware are reported with `diag.warn` and never fail the run.
  
  Other span changes:
  
  - The AGENT span's `input.value` is `{ systemPrompts, messages }`. It no longer includes `options`, `modelOptions`, `toolNames`, `source` and `streaming`. `source` and `streaming` are the `tanstack.ai.source` and `tanstack.ai.streaming` attributes, and the model settings are on the LLM spans.
  - TOOL spans record the call id as `tool_call.id` instead of `tanstack.ai.tool.call.id`.
  - Client tools, the ones with no `execute`, no longer get a TOOL span. The browser runs them, outside the agent loop.
  - LLM spans are `CLIENT` spans.
  - The AGENT span no longer has a `tanstack.ai.iteration` event for each model call. The LLM spans are numbered instead.

### Patch Changes

- Updated dependencies [2cf90a3]
  - @arizeai/openinference-core@2.9.3

## 0.3.9

### Patch Changes

- Updated dependencies [2d10c59]
  - @arizeai/openinference-semantic-conventions@2.18.1
  - @arizeai/openinference-core@2.9.2

## 0.3.8

### Patch Changes

- Updated dependencies [15a4c5e]
  - @arizeai/openinference-semantic-conventions@2.18.0
  - @arizeai/openinference-core@2.9.1

## 0.3.7

### Patch Changes

- Updated dependencies [5f72487]
  - @arizeai/openinference-core@2.9.0

## 0.3.6

### Patch Changes

- Updated dependencies [3154e2b]
  - @arizeai/openinference-core@2.8.4
  - @arizeai/openinference-semantic-conventions@2.17.1

## 0.3.5

### Patch Changes

- Updated dependencies [7f295ae]
  - @arizeai/openinference-semantic-conventions@2.17.0
  - @arizeai/openinference-core@2.8.3

## 0.3.4

### Patch Changes

- Updated dependencies [10bb8cc]
  - @arizeai/openinference-semantic-conventions@2.16.0
  - @arizeai/openinference-core@2.8.2

## 0.3.3

### Patch Changes

- Updated dependencies [dc63d01]
- Updated dependencies [298ff79]
  - @arizeai/openinference-semantic-conventions@2.15.0
  - @arizeai/openinference-core@2.8.1

## 0.3.2

### Patch Changes

- Updated dependencies [0d26a59]
  - @arizeai/openinference-core@2.8.0

## 0.3.1

### Patch Changes

- Updated dependencies [53b7a0e]
  - @arizeai/openinference-semantic-conventions@2.14.0
  - @arizeai/openinference-core@2.7.3

## 0.3.0

### Minor Changes

- 8d2601c: Add the OpenInference `llm.finish_reason` attribute to TanStack AI LLM spans and remove the custom `tanstack.ai.finish_reason` attribute.

### Patch Changes

- Updated dependencies [a1f276c]
- Updated dependencies [a719562]
  - @arizeai/openinference-semantic-conventions@2.13.0
  - @arizeai/openinference-core@2.7.2

## 0.2.13

### Patch Changes

- Updated dependencies [5a075b9]
  - @arizeai/openinference-semantic-conventions@2.12.0
  - @arizeai/openinference-core@2.7.1

## 0.2.12

### Patch Changes

- Updated dependencies [0ff0af2]
- Updated dependencies [0ff0af2]
  - @arizeai/openinference-semantic-conventions@2.11.0
  - @arizeai/openinference-core@2.7.0

## 0.2.11

### Patch Changes

- Updated dependencies [6d9f813]
  - @arizeai/openinference-semantic-conventions@2.10.0
  - @arizeai/openinference-core@2.6.3

## 0.2.10

### Patch Changes

- Updated dependencies [fd01216]
  - @arizeai/openinference-semantic-conventions@2.9.0
  - @arizeai/openinference-core@2.6.2

## 0.2.9

### Patch Changes

- Updated dependencies [4d72f42]
  - @arizeai/openinference-core@2.6.1

## 0.2.8

### Patch Changes

- Updated dependencies [99f6e71]
  - @arizeai/openinference-core@2.6.0

## 0.2.7

### Patch Changes

- Updated dependencies [0071b37]
  - @arizeai/openinference-core@2.5.4

## 0.2.6

### Patch Changes

- 3e25f67: Bump @opentelemetry/core to ^2.8.0 to address the W3C Baggage denial-of-service security advisory.

## 0.2.5

### Patch Changes

- Updated dependencies [1fe497f]
  - @arizeai/openinference-semantic-conventions@2.8.0
  - @arizeai/openinference-core@2.5.3

## 0.2.4

### Patch Changes

- 74ae809: Replace unsafe type assertions with runtime type guards across packages (enforce `typescript/no-unsafe-type-assertion`)
- Updated dependencies [74ae809]
  - @arizeai/openinference-core@2.5.2

## 0.2.3

### Patch Changes

- Updated dependencies [237ce2b]
  - @arizeai/openinference-semantic-conventions@2.7.0
  - @arizeai/openinference-core@2.5.1

## 0.2.2

### Patch Changes

- Updated dependencies [0168198]
  - @arizeai/openinference-core@2.5.0

## 0.2.1

### Patch Changes

- Updated dependencies [145e3c6]
  - @arizeai/openinference-semantic-conventions@2.6.0
  - @arizeai/openinference-core@2.4.1

## 0.2.0

### Minor Changes

- d0f5a88: feat(openinference-genai): Improve compatability with gen_ai conventions

### Patch Changes

- Updated dependencies [d0f5a88]
  - @arizeai/openinference-core@2.4.0

## 0.1.4

### Patch Changes

- Updated dependencies [1fe7927]
  - @arizeai/openinference-core@2.3.0

## 0.1.3

### Patch Changes

- Updated dependencies [0f0242c]
- Updated dependencies [26733d8]
  - @arizeai/openinference-semantic-conventions@2.5.0
  - @arizeai/openinference-core@2.2.0

## 0.1.2

### Patch Changes

- Updated dependencies [81b8bdb]
  - @arizeai/openinference-semantic-conventions@2.4.0
  - @arizeai/openinference-core@2.1.1

## 0.1.1

### Patch Changes

- Updated dependencies [cfb128c]
  - @arizeai/openinference-core@2.1.0

## 0.1.0

### Minor Changes

- 5f945c1: feat: Initial implementation of openinference-tanstack-ai
