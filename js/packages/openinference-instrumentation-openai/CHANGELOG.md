# @arizeai/openinference-instrumentation-openai

## 4.7.3

### Patch Changes

- 2cf90a3: The instrumentor works in browser bundles, such as web apps and Electron renderer processes. Bundlers give these the browser build of `@opentelemetry/instrumentation`, which has no `enable()`, `disable()` or `isEnabled()`. The instrumentor now defines all three, so it no longer throws `enable is not a function` when it is constructed, and `isEnabled()` reports the same state in Node.js and in a browser bundle. Patch the SDK with `manuallyInstrument`.
- Updated dependencies [2cf90a3]
  - @arizeai/openinference-core@2.9.3

## 4.7.2

### Patch Changes

- 3eec1b8: fix(openai): keep the mask at its request index in `images.edit` spans when the source image cannot be read, so the mask is no longer recorded as the source image.
- 7e2ba62: fix(openai): leave the status of an Images span unset when its stream is aborted, as Responses spans already do. A stream that ends without a completed image and was not aborted still ends with status ERROR.
- 5a4b992: fix: leave the base64 `result` of `image_generation_call` items out of `input.value` on Responses spans, when a later turn replays an earlier turn's output as input. The request sent to OpenAI is unchanged. The image was already recorded on the `output.images.*` of the span that generated it.
- 5a4b992: fix: leave the base64 `result` of `image_generation_call` items out of `output.value` on Responses spans and OpenAI Agents response spans. The image stays on `output.images.*`, where `base64ImageMaxLength` applies, as the Images API path already does for `b64_json`. This changes `output.value` for Responses users of the `image_generation` tool: the `result` field is dropped rather than replaced with a placeholder.
- Updated dependencies [2d10c59]
  - @arizeai/openinference-semantic-conventions@2.18.1
  - @arizeai/openinference-core@2.9.2

## 4.7.1

### Patch Changes

- Updated dependencies [15a4c5e]
  - @arizeai/openinference-semantic-conventions@2.18.0
  - @arizeai/openinference-core@2.9.1

## 4.7.0

### Minor Changes

- 80c7da0: feat(openai): record `llm.request.model_name` and `llm.response.model_name` on chat completion, completion, Responses and image spans. `llm.model_name` is unchanged: it still holds the requested model until a response arrives and the served model afterwards. Streamed chat completions now also update `llm.model_name` to the served model, as non-streamed ones already did.

### Patch Changes

- Updated dependencies [5f72487]
  - @arizeai/openinference-core@2.9.0

## 4.6.0

### Minor Changes

- e35372b: Capture span-level image attributes for OpenAI image workflows. The OpenAI instrumentation records input and output images for Images API calls and output images from Responses image generation. The OpenAI Agents instrumentation records output images on response spans.

## 4.5.1

### Patch Changes

- 3154e2b: Stop building and publishing the unused `dist/esnext` output and the non-standard `esnext` package field. Entry points resolved through `exports`, `main` and `module` are unchanged.
- Updated dependencies [3154e2b]
  - @arizeai/openinference-core@2.8.4
  - @arizeai/openinference-semantic-conventions@2.17.1

## 4.5.0

### Minor Changes

- eb5f2e6: Record the endpoint each request is sent to as `server.address` and `server.port`, taken from the client's base URL. Hosts with no known provider, such as gateways and self-hosted proxies, are recorded too, so a span shows where an OpenAI-compatible call went even when `llm.provider` can't be inferred. Only the host and port are recorded, not the path or query.

## 4.4.6

### Patch Changes

- 7f295ae: Detect Doubleword from the request host, so an OpenAI client pointed at its OpenAI-compatible endpoint (`https://api.doubleword.ai/v1`) records `llm.provider = doubleword` instead of falling back to `openai`. Adds `api.doubleword.ai` → `doubleword` to `HOST_SUFFIX_TO_PROVIDER`.
- Updated dependencies [7f295ae]
  - @arizeai/openinference-semantic-conventions@2.17.0
  - @arizeai/openinference-core@2.8.3

## 4.4.5

### Patch Changes

- 715e299: Fix streamed chat completion and Responses API spans:
  
  - Record each parallel tool call of a streamed chat completion as its own tool call. Stream deltas were keyed by their position in the chunk instead of their `index`, so calls streamed in separate chunks were merged into one with concatenated ids, names and arguments. Providers that leave out the `index`, such as Gemini's OpenAI-compatible endpoint, start a new tool call on each new tool call id.
  - Set the status of streamed chat completion spans: OK when the stream is read to the end, ERROR with the error recorded when reading it fails, and unset when the request is aborted. The span keeps what was streamed before it ended.
  - End the span with status ERROR when a chat completion or Responses API stream fails part way. Previously the span was left unended and the instrumentation raised an unhandled promise rejection, which ended the process even when the caller handled the error. An aborted Responses API stream now leaves the status unset instead of setting ERROR.

## 4.4.4

### Patch Changes

- 10bb8cc: Detect IBM watsonx.ai from the request host, so an OpenAI client pointed at its OpenAI-compatible endpoint (`https://<region>.ml.cloud.ibm.com`) records `llm.provider = ibm` instead of falling back to `openai`. Adds `ml.cloud.ibm.com` → `ibm` to `HOST_SUFFIX_TO_PROVIDER`.
- Updated dependencies [10bb8cc]
  - @arizeai/openinference-semantic-conventions@2.16.0
  - @arizeai/openinference-core@2.8.2

## 4.4.3

### Patch Changes

- 07ce304: Record the output and token counts of OpenAI Responses streams that end with `response.incomplete` or `response.failed`. Previously only `response.completed` was kept, so the span ended with an error status and no output or usage. A failed response still sets an error status; an incomplete one (for example `max_output_tokens`) is recorded like a completed one.

## 4.4.2

### Patch Changes

- 100ce01: Record token usage on `embeddings.create` spans: `llm.token_count.prompt` and `llm.token_count.total` from the response's `usage`, as the Python OpenAI instrumentor does. Previously embedding spans carried no token counts, so embedding usage was missing from traces.
- Updated dependencies [dc63d01]
- Updated dependencies [298ff79]
  - @arizeai/openinference-semantic-conventions@2.15.0
  - @arizeai/openinference-core@2.8.1

## 4.4.1

### Patch Changes

- 744ab39: End the span with an ERROR status and an `exception` event when the request made by `chat.completions.create`, `completions.create`, `embeddings.create` or `responses.create` fails (for example a 404, 429, 5xx, timeout or abort). Previously the span was never ended, so failed calls were missing from traces.

## 4.4.0

### Minor Changes

- 889a937: Trace OpenAI Decisions API calls (`client.decisions.create`, openai >= 7.30.0) as `DECISION` spans with `decision.*` model, system, provider and token count attributes.

## 4.3.2

### Patch Changes

- Updated dependencies [0d26a59]
  - @arizeai/openinference-core@2.8.0

## 4.3.1

### Patch Changes

- Updated dependencies [53b7a0e]
  - @arizeai/openinference-semantic-conventions@2.14.0
  - @arizeai/openinference-core@2.7.3

## 4.3.0

### Minor Changes

- 7feb0c4: Capture `llm.token_count.prompt_details.cache_write` from OpenAI prompt cache usage (`cache_write_tokens`) on both the Chat Completions and Responses APIs. Chat Completions streams now record token usage from the final `stream_options.include_usage` chunk.

### Patch Changes

- a719562: Detect OCI Generative AI from the request host, so an OpenAI client pointed at its OpenAI-compatible endpoint (`https://inference.generativeai.<region>.oci.oraclecloud.com/openai/v1`) records `llm.provider = oracle` instead of falling back to `openai`. Adds `oci.oraclecloud.com` → `oracle` to `HOST_SUFFIX_TO_PROVIDER`; matching stays suffix-based and anchored at a label boundary, so every regional endpoint resolves and unrelated hosts are unaffected.
- Updated dependencies [a1f276c]
- Updated dependencies [a719562]
  - @arizeai/openinference-semantic-conventions@2.13.0
  - @arizeai/openinference-core@2.7.2

## 4.2.7

### Patch Changes

- 5a075b9: Add TypeSafe AI SDK instrumentation with one LLM span per systemOne call, structured JSON input/output payloads, question confidence metadata, token usage, context propagation, and configurable masking. Preserve the SDK's APIPromise interface and support both ESM and CommonJS. Add TypeSafe provider and system values to the semantic conventions and recognize the TypeSafe API hostname in provider inference.
- Updated dependencies [5a075b9]
  - @arizeai/openinference-semantic-conventions@2.12.0
  - @arizeai/openinference-core@2.7.1

## 4.2.6

### Patch Changes

- Updated dependencies [0ff0af2]
- Updated dependencies [0ff0af2]
  - @arizeai/openinference-semantic-conventions@2.11.0
  - @arizeai/openinference-core@2.7.0

## 4.2.5

### Patch Changes

- Updated dependencies [6d9f813]
  - @arizeai/openinference-semantic-conventions@2.10.0
  - @arizeai/openinference-core@2.6.3

## 4.2.4

### Patch Changes

- fd01216: Detect Meta AI, Z.ai, and MiniMax from the request host, so an OpenAI client pointed at one of their OpenAI-compatible endpoints records the real `llm.provider` instead of falling back to `openai`. Adds `api.meta.ai` → `meta`, `api.z.ai` → `zai`, and `api.minimax.io` / `api.minimaxi.com` / `api.minimax.chat` → `minimax` to `HOST_SUFFIX_TO_PROVIDER`. Matching stays suffix-based and anchored at a label boundary, so subdomains of these hosts resolve too and unrelated hosts are unaffected.
- Updated dependencies [fd01216]
  - @arizeai/openinference-semantic-conventions@2.9.0
  - @arizeai/openinference-core@2.6.2

## 4.2.3

### Patch Changes

- Updated dependencies [4d72f42]
  - @arizeai/openinference-core@2.6.1

## 4.2.2

### Patch Changes

- Updated dependencies [99f6e71]
  - @arizeai/openinference-core@2.6.0

## 4.2.1

### Patch Changes

- 5f38a16: Scope the double-patch guard to the module object so both the CJS and ESM builds of a dual-package SDK can be patched in the same process. Previously the module-global `_isOpenInferencePatched` flag made whichever build was patched first silently block `patch()`/`manuallyInstrument()` for the other build (#3557). The guard is now a `WeakSet` keyed on the patched class, which needs no write to the module and therefore also keeps protecting immutable modules (Deno, webpack) — the case the global flag existed for. `isPatched()` behavior is unchanged.
- 0071b37: Split over-complex functions into focused helpers and make implicit returns explicit (enforce `eslint/complexity`). Also hardens bedrock-agent-runtime tool-call extraction against a `function: null` payload that previously threw. No other behavior changes.
- Updated dependencies [0071b37]
  - @arizeai/openinference-core@2.5.4

## 4.2.0

### Minor Changes

- 3c31b68: Support `openai@^7`. The v7 major's only breaking change is requiring Node.js 22; every patched surface is unchanged, so the supported version range is widened with no other modifications.

## 4.1.10

### Patch Changes

- Updated dependencies [1fe497f]
  - @arizeai/openinference-semantic-conventions@2.8.0
  - @arizeai/openinference-core@2.5.3

## 4.1.9

### Patch Changes

- 74ae809: Replace unsafe type assertions with runtime type guards across packages (enforce `typescript/no-unsafe-type-assertion`)
- Updated dependencies [74ae809]
  - @arizeai/openinference-core@2.5.2

## 4.1.8

### Patch Changes

- 237ce2b: Add OLLAMA to the LLMProvider enum, map the ollama.com host to it, and anchor host-suffix matching at label boundaries
- Updated dependencies [237ce2b]
  - @arizeai/openinference-semantic-conventions@2.7.0
  - @arizeai/openinference-core@2.5.1

## 4.1.7

### Patch Changes

- Updated dependencies [0168198]
  - @arizeai/openinference-core@2.5.0

## 4.1.6

### Patch Changes

- Updated dependencies [145e3c6]
  - @arizeai/openinference-semantic-conventions@2.6.0
  - @arizeai/openinference-core@2.4.1

## 4.1.5

### Patch Changes

- Updated dependencies [d0f5a88]
  - @arizeai/openinference-core@2.4.0

## 4.1.4

### Patch Changes

- Updated dependencies [1fe7927]
  - @arizeai/openinference-core@2.3.0

## 4.1.3

### Patch Changes

- Updated dependencies [0f0242c]
- Updated dependencies [26733d8]
  - @arizeai/openinference-semantic-conventions@2.5.0
  - @arizeai/openinference-core@2.2.0

## 4.1.2

### Patch Changes

- Updated dependencies [81b8bdb]
  - @arizeai/openinference-semantic-conventions@2.4.0
  - @arizeai/openinference-core@2.1.1

## 4.1.1

### Patch Changes

- Updated dependencies [cfb128c]
  - @arizeai/openinference-core@2.1.0

## 4.1.0

### Minor Changes

- b95d3f7: Capture `llm.finish_reason` on chat completion spans for both streaming and non-streaming responses.

### Patch Changes

- Updated dependencies [e09ce3f]
  - @arizeai/openinference-semantic-conventions@2.3.0
  - @arizeai/openinference-core@2.0.8

## 4.0.7

### Patch Changes

- Updated dependencies [4eebba3]
  - @arizeai/openinference-core@2.0.7

## 4.0.6

### Patch Changes

- Updated dependencies [7eb1c88]
- Updated dependencies [3944459]
  - @arizeai/openinference-semantic-conventions@2.2.0
  - @arizeai/openinference-core@2.0.6

## 4.0.5

### Patch Changes

- c79c564: force publish
- c79c564: signed publishing
- Updated dependencies [c79c564]
- Updated dependencies [c79c564]
  - @arizeai/openinference-core@2.0.5
  - @arizeai/openinference-semantic-conventions@2.1.7

## 4.0.4

### Patch Changes

- a4eead1: force publish
- a4eead1: signed publishing
- Updated dependencies [a4eead1]
- Updated dependencies [a4eead1]
  - @arizeai/openinference-core@2.0.4
  - @arizeai/openinference-semantic-conventions@2.1.6

## 4.0.3

### Patch Changes

- 74f278c: force publish
- 74f278c: signed publishing
- Updated dependencies [74f278c]
- Updated dependencies [74f278c]
  - @arizeai/openinference-core@2.0.3
  - @arizeai/openinference-semantic-conventions@2.1.5

## 4.0.2

### Patch Changes

- fe61379: force publish
- fe61379: signed publishing
- Updated dependencies [fe61379]
- Updated dependencies [fe61379]
  - @arizeai/openinference-core@2.0.2
  - @arizeai/openinference-semantic-conventions@2.1.4

## 4.0.1

### Patch Changes

- 006a685: signed publishing
- Updated dependencies [006a685]
  - @arizeai/openinference-core@2.0.1
  - @arizeai/openinference-semantic-conventions@2.1.3

## 4.0.0

### Major Changes

- 0cca135: support for openai@6 with discriminated unions for tool types

## 3.2.5

### Patch Changes

- Updated dependencies [d3d7017]
  - @arizeai/openinference-core@2.0.0

## 3.2.4

### Patch Changes

- Updated dependencies [5161c9f]
  - @arizeai/openinference-core@1.0.8

## 3.2.3

### Patch Changes

- Updated dependencies [c50ffb0]
  - @arizeai/openinference-semantic-conventions@2.1.2
  - @arizeai/openinference-core@1.0.7

## 3.2.2

### Patch Changes

- Updated dependencies [9d3bdb4]
  - @arizeai/openinference-core@1.0.6

## 3.2.1

### Patch Changes

- Updated dependencies [59be946]
  - @arizeai/openinference-semantic-conventions@2.1.1
  - @arizeai/openinference-core@1.0.5

## 3.2.0

### Minor Changes

- e211094: add ability to use a non-global trace provider

## 3.1.1

### Patch Changes

- Updated dependencies [34a4159]
  - @arizeai/openinference-semantic-conventions@2.1.0
  - @arizeai/openinference-core@1.0.4

## 3.1.0

### Minor Changes

- c9b96a7: feat: Add support for responses.parse and chat.parse method instrumentation

## 3.0.0

### Major Changes

- 35f7b0e: feat: Add support for openai-node sdk 5.x

  Support for openai@4.x has been dropped. Please upgrade to openai@5.x to continue using this package.

## 2.3.1

### Patch Changes

- Updated dependencies [c2ee804]
- Updated dependencies [5f904bf]
- Updated dependencies [5f90a80]
  - @arizeai/openinference-semantic-conventions@2.0.0
  - @arizeai/openinference-core@1.0.3

## 2.3.0

### Minor Changes

- 5207deb: feat(openai-js): Instrument OpenAI responses sdk

## 2.2.0

### Minor Changes

- e5300f3: support for prompt and completion token count details for langchainjs and openai

## 2.1.0

### Minor Changes

- 5aa6511: fix(openai): Rewrite namespace import to default import in support of ESM projects

### Patch Changes

- Updated dependencies [ae5cd15]
  - @arizeai/openinference-semantic-conventions@1.1.0
  - @arizeai/openinference-core@1.0.2

## 2.0.3

### Patch Changes

- Updated dependencies [c4e2252]
  - @arizeai/openinference-semantic-conventions@1.0.1
  - @arizeai/openinference-core@1.0.1

## 2.0.2

### Patch Changes

- f1c1a3c: place image attributes under the right path

## 2.0.1

### Patch Changes

- b69cca6: Account for developer role in the openai instrumentation

## 2.0.0

### Major Changes

- 16a3815: ESM support

  Packages are now shipped as "Dual Package" meaning that ESM and CJS module resolution
  should be supported for each package.

  Support is described as "experimental" because opentelemetry describes support for autoinstrumenting
  ESM projects as "ongoing". See https://github.com/open-telemetry/opentelemetry-js/blob/61d5a0e291db26c2af638274947081b29db3f0ca/doc/esm-support.md

### Patch Changes

- Updated dependencies [16a3815]
  - @arizeai/openinference-semantic-conventions@1.0.0
  - @arizeai/openinference-core@1.0.0

## 1.1.2

### Patch Changes

- Updated dependencies [1188c6d]
  - @arizeai/openinference-semantic-conventions@0.14.0
  - @arizeai/openinference-core@0.3.3

## 1.1.1

### Patch Changes

- Updated dependencies [710d1d3]
  - @arizeai/openinference-semantic-conventions@0.13.0
  - @arizeai/openinference-core@0.3.2

## 1.1.0

### Minor Changes

- a0e6f30: Support tool_call_id and tool_call.id

### Patch Changes

- 47cd6b5: fix: propgate context to spans created as a result of work done within openai calls
- Updated dependencies [a0e6f30]
  - @arizeai/openinference-semantic-conventions@0.12.0
  - @arizeai/openinference-core@0.3.1

## 1.0.0

### Major Changes

- c03a5b6: add support for trace config to OpenAI and LangChain auto instrumentors to allow for attribute masking on spans

## 0.6.0

### Minor Changes

- f965410: Add system and provider attributes to openai spans

### Patch Changes

- Updated dependencies [f965410]
- Updated dependencies [712b9da]
- Updated dependencies [d200d85]
  - @arizeai/openinference-semantic-conventions@0.11.0
  - @arizeai/openinference-core@0.3.0

## 0.5.0

### Minor Changes

- 32968be: Add tool call schema to openAI instrumentation

### Patch Changes

- Updated dependencies [3b8702a]
  - @arizeai/openinference-core@0.2.0

## 0.4.1

### Patch Changes

- Updated dependencies [ba142d5]
  - @arizeai/openinference-semantic-conventions@0.10.0

## 0.4.0

### Minor Changes

- 5381ec9: capture images in request

### Patch Changes

- Updated dependencies [28a4ea2]
- Updated dependencies [96af3d6]
  - @arizeai/openinference-semantic-conventions@0.9.0

## 0.3.4

### Patch Changes

- Updated dependencies [9affdf6]
  - @arizeai/openinference-semantic-conventions@0.8.0

## 0.3.3

### Patch Changes

- Updated dependencies [9c44b14]
  - @arizeai/openinference-semantic-conventions@0.7.0

## 0.3.2

### Patch Changes

- Updated dependencies [b66bf54]
- Updated dependencies [fe69250]
- Updated dependencies [60ade67]
  - @arizeai/openinference-semantic-conventions@0.6.0

## 0.3.1

### Patch Changes

- Updated dependencies [0d1d065]
  - @arizeai/openinference-semantic-conventions@0.5.0

## 0.3.0

### Minor Changes

- ab5504f: Add support for patch / unpatch of packages that are made immutable (Deno, webpack)

## 0.2.0

### Minor Changes

- 53311f5: Add manual instrumentation for openai node sdk

## 0.1.4

### Patch Changes

- Updated dependencies [921a40c]
  - @arizeai/openinference-semantic-conventions@0.4.0

## 0.1.3

### Patch Changes

- Updated dependencies [9af89e5]
  - @arizeai/openinference-semantic-conventions@0.3.0

## 0.1.2

### Patch Changes

- Updated dependencies [04c303f]
  - @arizeai/openinference-semantic-conventions@0.2.0

## 0.1.1

### Patch Changes

- 68c92d3: Support tool and function calls while streaming

## 0.1.0

### Minor Changes

- 1925aad: add support for legacy completions api
- 82c5d83: Add streaming instrumentation for OpenAI Chat completion

### Patch Changes

- Updated dependencies [1925aad]
  - @arizeai/openinference-semantic-conventions@0.1.0

## 0.0.4

### Patch Changes

- 9b3bc4a: Add OpenAI Embeddings sementic attributes and instrumentation
- Updated dependencies [9b3bc4a]
  - @arizeai/openinference-semantic-conventions@0.0.13

## 0.0.3

### Patch Changes

- Updated dependencies
  - @arizeai/openinference-semantic-conventions@0.0.12

## 0.0.2

### Patch Changes

- Token count support for OpenAI
- OpenAI instrumentation
- Updated dependencies
- Updated dependencies
  - @arizeai/openinference-semantic-conventions@0.0.11

## 0.0.1

### Patch Changes

- Updated dependencies
  - @arizeai/openinference-semantic-conventions@0.0.9

## 0.0.1

### Patch Changes

- Updated dependencies [49c3e71]
  - @arizeai/openinference-semantic-conventions@0.0.8
