# Decision Spans

Decision spans capture calls to a decision model: a model that scores or selects among candidate options supplied in the request rather than generating free-form text. Examples include choosing a route, judging whether a condition holds, or scoring an item against a rubric. Decision models are not language models, so decision spans use a dedicated `decision.*` namespace for model identification instead of `llm.*`.

## Background

A decision model takes unstructured or structured state plus a set of typed questions and returns a typed, probabilistic answer for each question. The set of possible answers is fixed in advance by the caller, so the model cannot produce malformed output, and every answer carries a calibrated probability or confidence score that software can act on directly. Decision models trade free-form generation for speed, cost, and predictability, which makes them a fit for "smart if-statements": routing, classification, guardrails, scoring, extraction, and other branching decisions inside an application.

Representative decision model families:

- **TypeSafe AI System One models (Jev).** TypeSafe describes System One models as "a new class of frontier models built to make fast, structured decisions that software can use directly": unstructured state in, typed probabilistic decisions out, with no string generation. [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) is their first public model and is served through the [`system_one` API](https://docs.typesafe.ai/). A System One request sends a `state` plus a map of typed questions of three kinds (Noul for yes/no conditions, Choice for picking among options, Score for ordered rubrics) and returns one typed answer per question. Callers typically request the floating alias `jev-latest`, and the response reports the resolved version that answered, for example `jev-1.13.0`. The model's pricing and provider coverage are catalogued at [models.dev](https://models.dev/models/typesafe/jev-latest/).
- **OpenAI Decisions API.** Announced at [DevDay 2026](https://openai.com/index/devday-2026-recap/), the Decisions API "enables real-time decision-making by focusing Luna's intelligence on a specific set of user-defined questions with finite pre-defined answers." Developers supply context as text or images and get back answers they can use to classify content, route requests, or choose an agent's next action. It launched in limited preview; the public announcement does not yet document an endpoint path, model identifier, or response schema, so `decision.system` / `decision.provider` for these spans should use the well-known value `openai` and the model attributes whatever identifier the API returns.
- **Gemini Decisions API.** Google launched the [Gemini Decisions API](https://aistudio.google.com/docs/decisions-api) (2026-11-11), served by the `gemini-decision-1` model over a new `POST /v1beta/decisions` endpoint on the Gemini Developer API ([announcement](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/)). A request sends shared `input` (text or multimodal `Content`) plus a map of typed `questions` of three kinds (`noul` for yes/no conditions, `choice` for picking among options, `score` for ordered rubrics) and returns one calibrated answer per question, with no generated text. The question vocabulary mirrors TypeSafe's System One, but the request envelope, endpoint, and `usage` field names differ, so it is a distinct decision system. Both `decision.system` and `decision.provider` are `google`. The response does not echo the model, so instrumentations set `decision.model_name` / `decision.request.model_name` from the request and leave `decision.response.model_name` unset; `usage.total_input_tokens` maps to `decision.token_count.input` and `usage.total_output_tokens` (always 0 today) to `decision.token_count.output`.
- **vLLM structured decisions.** vLLM serves Jev-style decisions over open models. Its [structured reads example](https://docs.vllm.ai/en/latest/examples/features/structured_diffusion/) exposes a Jev-compatible `POST /v1/systemone` endpoint that takes `model`, `state`, and `questions` and returns calibrated probabilities from a single forward pass, and [vllm-project/vllm#59365](https://github.com/vllm-project/vllm/issues/59365) proposes a first-class `/v1/decisions` route with `/v1/systemone` kept as a compatibility layer. Spans for these calls use the self-hosted model's name and whichever `decision.provider` applies to the deployment.
- **vLLM Semantic Router Decision 1.0.** An open-weight family of six "Decision Foundation Models" (Kai, Lex, Eos, Sol, Nox, Lux) that exposes the same shape of interface: "state + questions + criteria → typed probability distributions", with Choice, Noul, and Score answer types. See the [Decision 1.0 announcement](https://vllm-sr.ai/blog/decision-models/).

OpenInference models these calls as `DECISION` spans rather than `LLM` spans because the semantics differ in ways that matter to observability tooling: there are no input or output messages, output tokens are often absent or free, model names and pricing live in a separate catalogue from language models, and the interesting output is a distribution over caller-supplied options rather than generated text. The design discussion is in [Arize-ai/openinference#3808](https://github.com/Arize-ai/openinference/issues/3808) and [Arize-ai/openinference#3894](https://github.com/Arize-ai/openinference/issues/3894).

## Attributes

[Requirement levels](../attributes/conventions.md#requirement-levels) follow the OpenTelemetry definitions.

<!-- weaver ["openinference.span.kind", "decision.system", "decision.model_name", "decision.request.model_name", "decision.response.model_name", "decision.provider", "input.value", "input.mime_type", "output.value", "output.mime_type", "decision.token_count.input", "decision.token_count.output"] as $keys | .registry.spans[] | select(.type == "openinference.decision") | {span: .type, span_attributes: [$keys[] as $k | .attributes[] | select(.key == $k)]} -->
<!-- Generated from semantic-conventions/model. Do not edit by hand: change the model and run `make -C semantic-conventions generate`. -->

| Attribute | Stability | Requirement level | Type | Notes |
| --- | --- | --- | --- | --- |
| `openinference.span.kind` | ![Development](https://img.shields.io/badge/-development-blue) | Required | String | `"DECISION"` |
| `decision.system` | ![Development](https://img.shields.io/badge/-development-blue) | Required | String | The decision API ecosystem the call conforms to, i.e. which request/response shape the client speaks, as identified by the client or server instrumentation: `typesafe` for the TypeSafe System One / Jev API, `openai` for the OpenAI Decisions API. A self-hosted vLLM server answering the Jev-compatible `/v1/systemone` shape is still `typesafe`. Distinct from `decision.provider`, which says who hosts the model. The well-known values alias the matching `llm.system` values. |
| `decision.model_name` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | The name of the decision model being utilized. Mirrors `llm.model_name` for `DECISION` spans. |
| `decision.request.model_name` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | The decision model requested by the caller, as sent in the request. May differ from `decision.response.model_name` when the provider resolves an alias or routes the request. When the requested model can differ from the model that served the response. |
| `decision.response.model_name` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | The decision model that actually produced the response, as reported by the provider. May differ from `decision.request.model_name`. When the requested model can differ from the model that served the response. |
| `decision.provider` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | The hosting provider of the decision model: who runs the hardware that answered, e.g. `typesafe` when calling TypeSafe directly, `openai` for the OpenAI Decisions API, or the cloud or self-hosting provider for a model served elsewhere. Distinct from `decision.system`, which names the API shape. The well-known values alias the matching `llm.provider` values. When the hosting provider differs from the system. |
| `input.value` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | The raw request as a JSON string, including the candidate options. |
| `input.mime_type` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | MIME type of `input.value`, usually `application/json`. When `input.value` is set and is not plain text. |
| `output.value` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | The raw response as a JSON string, including the selection or scores. |
| `output.mime_type` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | String | MIME type of `output.value`, usually `application/json`. When `output.value` is set and is not plain text. |
| `decision.token_count.input` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | Integer | The number of input tokens consumed by a decision model call: the state, questions, and candidate options. Maps to `usage.input_tokens` in TypeSafe System One responses. |
| `decision.token_count.output` | ![Development](https://img.shields.io/badge/-development-blue) | Recommended | Integer | The number of output tokens produced by a decision model call. Decision models emit typed answers rather than text, so this is typically small. Maps to `usage.output_tokens` in TypeSafe System One responses. |

<!-- endweaver -->

The `llm.*` identification and token count attributes are not used on decision spans; see
[Attributes Not Used in Decision Spans](#attributes-not-used-in-decision-spans).

## Model Identification

The `decision.*` identification attributes mirror their `llm.*` counterparts and follow the same rules:

| Decision attribute             | LLM counterpart           |
| ------------------------------ | ------------------------- |
| `decision.system`              | `llm.system`              |
| `decision.provider`            | `llm.provider`            |
| `decision.model_name`          | `llm.model_name`          |
| `decision.request.model_name`  | `llm.request.model_name`  |
| `decision.response.model_name` | `llm.response.model_name` |

- `decision.system` and `decision.provider` MUST use the [well-known decision values](../attributes/semantic-conventions.md#decision-system-and-provider-values) when one applies; otherwise a custom value MAY be used. Those values are aliases of the matching `llm.system` and `llm.provider` values, so the same string names the same vendor whether a span is an `LLM` span or a `DECISION` span. Today the canonical list is `typesafe`, `openai`, and `google`.

### System versus Provider

`decision.system` and `decision.provider` answer two different questions, exactly as `llm.system` and `llm.provider` do for LLM spans:

- `decision.system` identifies the **decision API ecosystem the call conforms to**: the request and response shape the client speaks, and therefore which questions, answer types, and probability semantics a consumer should expect. TypeSafe's System One / Jev API, the OpenAI Decisions API, and vLLM's native `/v1/decisions` API are different systems even though all three return typed decisions, so instrumentation for each sets a different value.
- `decision.provider` identifies **who hosts the model that answered**: the company or deployment running the hardware. It matters for pricing, quotas, and data residency, and it differs from the system whenever a model is served through someone else's API shape.

| Call                                                                   | `decision.system`                      | `decision.provider`                                  |
| ---------------------------------------------------------------------- | -------------------------------------- | ---------------------------------------------------- |
| TypeSafe SDK calling `api.typesafe.ai` `system_one` with Jev           | `typesafe`                             | `typesafe`                                           |
| Jev reached through a gateway that resells TypeSafe's API unchanged    | `typesafe`                             | the gateway's provider value                         |
| OpenAI Decisions API                                                   | `openai`                               | `openai`                                             |
| Gemini Decisions API (`gemini-decision-1`, Gemini Developer API)       | `google`                               | `google`                                             |
| Self-hosted vLLM serving the Jev-compatible `POST /v1/systemone` shape | `typesafe`                             | the deployment's provider value (for example `vllm`) |
| vLLM's native `POST /v1/decisions` API                                 | custom value (no well-known value yet) | the deployment's provider value                      |
| vLLM Semantic Router Decision 1.0 models through the router's own API  | custom value (no well-known value yet) | the deployment's provider value                      |

When a well-known value exists for the ecosystem (`typesafe`, `openai`, `google`), it MUST be used. vLLM's native decision API has no well-known value yet, so a custom value is used for it; one may be added once that API stabilizes.

- `decision.request.model_name` and `decision.response.model_name` are optional. Set them only when the response distinguishes the requested model from the model that served it, for example when the caller requests a floating alias (`jev-latest`) and the provider reports the pinned version that answered (`jev-1.13.0`).
- `decision.model_name` SHOULD equal `decision.response.model_name` when known, falling back to `decision.request.model_name` otherwise, so consumers that only read `decision.model_name` see the most specific model identifier available.

## Token Counts

Decision spans record token usage with `decision.token_count.input` and `decision.token_count.output` when the API reports it. Both are integers.

- `decision.token_count.input` counts the tokens the model consumed: the state, the questions, and any candidate options or rubric levels. For TypeSafe System One responses this is `usage.input_tokens`.
- `decision.token_count.output` counts the tokens that make up the returned answers. Because decision models return typed values with probabilities rather than generated text, this is usually a handful of tokens per question, and some providers do not bill for it at all. For TypeSafe System One responses this is `usage.output_tokens`.
- There is no `prompt` / `completion` split and no `total` attribute: decision models have no chat-style prompt and completion, and a total is derivable as the sum of the two counts when both are present. Only set a count the API actually reports; do not infer one.

Decision spans SHOULD NOT reuse `llm.token_count.*`. Keeping decision usage in its own namespace lets consumers price decision models from their own catalogue (for example [models.dev](https://models.dev/models/typesafe/jev-latest/) for Jev, where output tokens are free) instead of applying LLM pricing to them. The [Transition Note](#transition-note) below applies to instrumentations that still emit `llm.token_count.*` for decision models.

## Attributes Not Used in Decision Spans

Decision spans SHOULD NOT set `llm.system`, `llm.provider`, `llm.model_name`, `llm.request.model_name`, `llm.response.model_name`, or the `llm.token_count.*` attributes. Those attributes identify language models; using them on decision spans conflates decision model usage with LLM usage in downstream analytics such as model-level cost and token reporting.

### Transition Note

This section is not yet normative. Instrumentations written before the `DECISION` span kind and the `decision.*` attributes existed recorded decision model calls with `llm.*` attributes (`llm.provider`, the `llm.*model_name` attributes, `llm.token_count.*`, and in JavaScript `llm.system`). The OpenInference TypeSafe instrumentors for [Python](../../python/instrumentation/openinference-instrumentation-typesafe) and [JavaScript](../../js/packages/openinference-instrumentation-typesafe) have migrated to `decision.*`, but spans from their earlier releases still carry the `llm.*` attributes. Consumers SHOULD accept both representations, and the `SHOULD NOT` above is guidance for new instrumentations rather than a conformance requirement for existing ones.

## Context Attributes

Decision spans inherit the same context attributes as every other OpenInference span (`session.id`, `user.id`, `metadata`, `tag.tags`) when they are set via the instrumentation context API. See [Context Attributes](../attributes/context.md).

## Example

A TypeSafe System One call that asks Jev one Noul (yes/no) question about a piece of state. The call goes directly to TypeSafe, so `decision.system` and `decision.provider` are both `typesafe`. The caller requested the `jev-latest` alias and the provider answered with `jev-1.13.0`, so both model attributes are set and `decision.model_name` carries the resolved version. The response's `usage` block supplies the token counts. Each question carries its text in `instructions`, and each answer is typed by `type`: a Noul answer is the probability of yes under the `noul` key.

```
openinference.span.kind = "DECISION"
decision.system = "typesafe"
decision.provider = "typesafe"
decision.request.model_name = "jev-latest"
decision.response.model_name = "jev-1.13.0"
decision.model_name = "jev-1.13.0"
decision.token_count.input = 412
decision.token_count.output = 2
input.mime_type = "application/json"
input.value = "{\"state\": \"The assistant replied: 'Per the 2024 audit (p. 12), revenue grew 8%.'\", \"model\": \"jev-latest\", \"questions\": {\"cites_source\": {\"type\": \"noul\", \"instructions\": \"Does the response cite a source?\"}}}"
output.mime_type = "application/json"
output.value = "{\"model\": \"jev-1.13.0\", \"answers\": {\"cites_source\": {\"type\": \"noul\", \"noul\": 0.93}}, \"usage\": {\"input_tokens\": 412, \"output_tokens\": 2}}"
```

## References

- TypeSafe AI, [Introducing System One Models & Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) (September 2026): the announcement of the System One model class and the Jev model.
- TypeSafe AI, [documentation](https://docs.typesafe.ai/): the `system_one` API and the Noul, Choice, and Score question types.
- models.dev, [typesafe/jev-latest](https://models.dev/models/typesafe/jev-latest/): model specs, pricing, and the providers that serve Jev.
- OpenAI, [DevDay 2026 Recap](https://openai.com/index/devday-2026-recap/): the Decisions API announcement (limited preview).
- vLLM, [Structured reads on DiffusionGemma](https://docs.vllm.ai/en/latest/examples/features/structured_diffusion/): the example server behind the Jev-compatible `/v1/systemone` endpoint, with the launch recipe at [recipes.vllm.ai](https://recipes.vllm.ai/Google/diffusiongemma-26B-A4B-it#jev-style-structured-decisions-nightly).
- vLLM, [RFC: /v1/decisions](https://github.com/vllm-project/vllm/issues/59365): the proposal for a first-class typed decision endpoint in the vLLM API server, and [vllm-project/vllm#59299](https://github.com/vllm-project/vllm/pull/59299), the `/v1/systemone` structured decisions endpoint.
- vLLM Semantic Router, [Introducing Decision 1.0: Open Decision Foundation Models](https://vllm-sr.ai/blog/decision-models/): an open-weight decision model family with the same Choice, Noul, and Score interface.
- OpenInference, [Arize-ai/openinference#3808](https://github.com/Arize-ai/openinference/issues/3808) (decision model semantics) and [Arize-ai/openinference#3894](https://github.com/Arize-ai/openinference/issues/3894) (decision attributes): the discussions behind these conventions.
- OpenInference TypeSafe instrumentors for [Python](../../python/instrumentation/openinference-instrumentation-typesafe) and [JavaScript](../../js/packages/openinference-instrumentation-typesafe).
