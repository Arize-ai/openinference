# @arizeai/openinference-instrumentation-bedrock

## 0.5.15

### Patch Changes

- Updated dependencies [2cf90a3]
  - @arizeai/openinference-core@2.9.3

## 0.5.14

### Patch Changes

- bc6cdf8: Include cache read and cache write tokens in `llm.token_count.prompt` for InvokeModel and InvokeModelWithResponseStream with Anthropic and Amazon Nova models. Their input token counts leave out the cached prompt, so the prompt count was too low whenever prompt caching was on.

## 0.5.13

### Patch Changes

- e1e6aab: Include cache read and cache write tokens in `llm.token_count.prompt` for Converse and ConverseStream, so that prompt plus completion matches `llm.token_count.total` when prompt caching is on. Also record `llm.token_count.prompt_details.cache_read` and `llm.token_count.prompt_details.cache_write`.
- 9d5c367: Record each `toolResult` block of a Converse input message as its own tool message, with its `tool_call_id` and its text and JSON output as `message.content`. Previously the message kept only the last `toolUseId` and none of the tool output, so parallel tool results could not be linked or read.
- 4b0a3ad: Record the system prompt of Amazon Nova InvokeModel requests as a leading system message
- 66ad642: fix(bedrock): handle jp., au., ca. and in. inference profile IDs in extractModelName
- Updated dependencies [2d10c59]
  - @arizeai/openinference-semantic-conventions@2.18.1
  - @arizeai/openinference-core@2.9.2

## 0.5.12

### Patch Changes

- Updated dependencies [15a4c5e]
  - @arizeai/openinference-semantic-conventions@2.18.0
  - @arizeai/openinference-core@2.9.1

## 0.5.11

### Patch Changes

- Updated dependencies [5f72487]
  - @arizeai/openinference-core@2.9.0

## 0.5.10

### Patch Changes

- 3154e2b: Stop building and publishing the unused `dist/esnext` output and the non-standard `esnext` package field. Entry points resolved through `exports`, `main` and `module` are unchanged.
- Updated dependencies [3154e2b]
  - @arizeai/openinference-core@2.8.4
  - @arizeai/openinference-semantic-conventions@2.17.1

## 0.5.9

### Patch Changes

- 2c36160: fix(bedrock): handle cross-region inference model IDs in extractModelName
  
  Cross-region model IDs (e.g., `us.anthropic.claude-haiku-4-5-20251001-v1:0`) have a region prefix before the vendor, resulting in 3 dot-separated segments instead of 2. The previous code used `parts[1]` which returned the vendor name (`"anthropic"`) instead of the actual model name. Changed to `parts[parts.length - 1]` to always pick the last segment (the model name) regardless of prefix count.

## 0.5.8

### Patch Changes

- Updated dependencies [7f295ae]
  - @arizeai/openinference-semantic-conventions@2.17.0
  - @arizeai/openinference-core@2.8.3

## 0.5.7

### Patch Changes

- Updated dependencies [10bb8cc]
  - @arizeai/openinference-semantic-conventions@2.16.0
  - @arizeai/openinference-core@2.8.2

## 0.5.6

### Patch Changes

- 5c89717: Record the top-level `system` prompt of Anthropic `InvokeModel` requests as the first input message (a string or an array of text blocks), so the conversation's messages start at index 1 when a system prompt is set.

## 0.5.5

### Patch Changes

- Updated dependencies [dc63d01]
- Updated dependencies [298ff79]
  - @arizeai/openinference-semantic-conventions@2.15.0
  - @arizeai/openinference-core@2.8.1

## 0.5.4

### Patch Changes

- Updated dependencies [0d26a59]
  - @arizeai/openinference-core@2.8.0

## 0.5.3

### Patch Changes

- 52ea8ba: Record OpenAI models on Bedrock (gpt-oss, GPT-5.x, GPT-6) with `llm.system` "openai" instead of "amazon", and parse their Chat Completions body on InvokeModel and InvokeModelWithResponseStream so the spans get token counts and output messages.
- Updated dependencies [53b7a0e]
  - @arizeai/openinference-semantic-conventions@2.14.0
  - @arizeai/openinference-core@2.7.3

## 0.5.2

### Patch Changes

- Updated dependencies [a1f276c]
- Updated dependencies [a719562]
  - @arizeai/openinference-semantic-conventions@2.13.0
  - @arizeai/openinference-core@2.7.2

## 0.5.1

### Patch Changes

- Updated dependencies [5a075b9]
  - @arizeai/openinference-semantic-conventions@2.12.0
  - @arizeai/openinference-core@2.7.1

## 0.5.0

### Minor Changes

- 5a1db03: Record provider-native stop reasons as `llm.finish_reason` for Converse, InvokeModel, and streaming responses. Preserve the existing Converse `llm.stop_reason` attribute and omit the finish reason when unavailable.

## 0.4.31

### Patch Changes

- Updated dependencies [0ff0af2]
- Updated dependencies [0ff0af2]
  - @arizeai/openinference-semantic-conventions@2.11.0
  - @arizeai/openinference-core@2.7.0

## 0.4.30

### Patch Changes

- 34b19a6: Add reasoning and redacted-content block support for Bedrock Converse and Agent Runtime traces.

## 0.4.29

### Patch Changes

- Updated dependencies [6d9f813]
  - @arizeai/openinference-semantic-conventions@2.10.0
  - @arizeai/openinference-core@2.6.3

## 0.4.28

### Patch Changes

- Updated dependencies [fd01216]
  - @arizeai/openinference-semantic-conventions@2.9.0
  - @arizeai/openinference-core@2.6.2

## 0.4.27

### Patch Changes

- Updated dependencies [4d72f42]
  - @arizeai/openinference-core@2.6.1

## 0.4.26

### Patch Changes

- Updated dependencies [99f6e71]
  - @arizeai/openinference-core@2.6.0

## 0.4.25

### Patch Changes

- 0071b37: Split over-complex functions into focused helpers and make implicit returns explicit (enforce `eslint/complexity`). Also hardens bedrock-agent-runtime tool-call extraction against a `function: null` payload that previously threw. No other behavior changes.
- Updated dependencies [0071b37]
  - @arizeai/openinference-core@2.5.4

## 0.4.24

### Patch Changes

- Updated dependencies [1fe497f]
  - @arizeai/openinference-semantic-conventions@2.8.0
  - @arizeai/openinference-core@2.5.3

## 0.4.23

### Patch Changes

- 74ae809: Replace unsafe type assertions with runtime type guards across packages (enforce `typescript/no-unsafe-type-assertion`)
- Updated dependencies [74ae809]
  - @arizeai/openinference-core@2.5.2

## 0.4.22

### Patch Changes

- Updated dependencies [237ce2b]
  - @arizeai/openinference-semantic-conventions@2.7.0
  - @arizeai/openinference-core@2.5.1

## 0.4.21

### Patch Changes

- 3f55abd: Fix the Bedrock instrumentation ESM build by removing runtime imports and exports for AWS SDK types.

## 0.4.20

### Patch Changes

- Updated dependencies [0168198]
  - @arizeai/openinference-core@2.5.0

## 0.4.19

### Patch Changes

- Updated dependencies [145e3c6]
  - @arizeai/openinference-semantic-conventions@2.6.0
  - @arizeai/openinference-core@2.4.1

## 0.4.18

### Patch Changes

- bafd80e: Update Bedrock instrumentation to use @opentelemetry/core ^2.8.0, which includes the W3C Baggage denial-of-service fix.

## 0.4.17

### Patch Changes

- 3f8daa5: Record Bedrock Nova `invoke_model` tool definitions verbatim on `tool.json_schema`, keeping the Converse tagged-union envelope (`toolSpec`/`systemTool`/`cachePoint`) instead of unwrapping to the inner `toolSpec` body and dropping non-`toolSpec` members. This matches the Converse extractor and the OpenAI/Anthropic instrumentors (which all record the whole provider-native tool element), preserves `systemTool`/`cachePoint` entries, and keeps the recorded schema replayable against the Converse API.

## 0.4.16

### Patch Changes

- Updated dependencies [d0f5a88]
  - @arizeai/openinference-core@2.4.0

## 0.4.15

### Patch Changes

- Updated dependencies [1fe7927]
  - @arizeai/openinference-core@2.3.0

## 0.4.14

### Patch Changes

- Updated dependencies [0f0242c]
- Updated dependencies [26733d8]
  - @arizeai/openinference-semantic-conventions@2.5.0
  - @arizeai/openinference-core@2.2.0

## 0.4.13

### Patch Changes

- Updated dependencies [81b8bdb]
  - @arizeai/openinference-semantic-conventions@2.4.0
  - @arizeai/openinference-core@2.1.1

## 0.4.12

### Patch Changes

- Updated dependencies [cfb128c]
  - @arizeai/openinference-core@2.1.0

## 0.4.11

### Patch Changes

- Updated dependencies [e09ce3f]
  - @arizeai/openinference-semantic-conventions@2.3.0
  - @arizeai/openinference-core@2.0.8

## 0.4.10

### Patch Changes

- Updated dependencies [4eebba3]
  - @arizeai/openinference-core@2.0.7

## 0.4.9

### Patch Changes

- Updated dependencies [7eb1c88]
- Updated dependencies [3944459]
  - @arizeai/openinference-semantic-conventions@2.2.0
  - @arizeai/openinference-core@2.0.6

## 0.4.8

### Patch Changes

- c79c564: force publish
- c79c564: signed publishing
- Updated dependencies [c79c564]
- Updated dependencies [c79c564]
  - @arizeai/openinference-core@2.0.5
  - @arizeai/openinference-semantic-conventions@2.1.7

## 0.4.7

### Patch Changes

- a4eead1: force publish
- a4eead1: signed publishing
- Updated dependencies [a4eead1]
- Updated dependencies [a4eead1]
  - @arizeai/openinference-core@2.0.4
  - @arizeai/openinference-semantic-conventions@2.1.6

## 0.4.6

### Patch Changes

- 74f278c: force publish
- 74f278c: signed publishing
- Updated dependencies [74f278c]
- Updated dependencies [74f278c]
  - @arizeai/openinference-core@2.0.3
  - @arizeai/openinference-semantic-conventions@2.1.5

## 0.4.5

### Patch Changes

- fe61379: force publish
- fe61379: signed publishing
- Updated dependencies [fe61379]
- Updated dependencies [fe61379]
  - @arizeai/openinference-core@2.0.2
  - @arizeai/openinference-semantic-conventions@2.1.4

## 0.4.4

### Patch Changes

- 006a685: signed publishing
- Updated dependencies [006a685]
  - @arizeai/openinference-core@2.0.1
  - @arizeai/openinference-semantic-conventions@2.1.3

## 0.4.3

### Patch Changes

- Updated dependencies [d3d7017]
  - @arizeai/openinference-core@2.0.0

## 0.4.2

### Patch Changes

- Updated dependencies [5161c9f]
  - @arizeai/openinference-core@1.0.8

## 0.4.1

### Patch Changes

- Updated dependencies [c50ffb0]
  - @arizeai/openinference-semantic-conventions@2.1.2
  - @arizeai/openinference-core@1.0.7

## 0.4.0

### Minor Changes

- 1fd8521: Add support for converse-stream

## 0.3.2

### Patch Changes

- Updated dependencies [9d3bdb4]
  - @arizeai/openinference-core@1.0.6

## 0.3.1

### Patch Changes

- 8115438: fix build and add manually instrument method

## 0.3.0

### Minor Changes

- a4426be: Add a readme and ability to add a custom tracing provider to the instrumentation

## 0.2.0

### Minor Changes

- 59be946: Initial Bedrock Invoke and Converse JS Instrumentation

### Patch Changes

- Updated dependencies [59be946]
  - @arizeai/openinference-semantic-conventions@2.1.1
  - @arizeai/openinference-core@1.0.5
