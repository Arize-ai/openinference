# Changelog

## [2.9.5](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.9.4...python-openinference-instrumentation-openai-agents-v2.9.5) (2026-12-23)


### Bug Fixes

* **openai_agents:** type-check against openai 3.74.0 response item unions ([#4851](https://github.com/Arize-ai/openinference/issues/4851)) ([bbb1f6d](https://github.com/Arize-ai/openinference/commit/bbb1f6d117977913c112287f0c0bf91dccd871ae))

## [2.9.4](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.9.3...python-openinference-instrumentation-openai-agents-v2.9.4) (2026-12-17)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.86 ([#4672](https://github.com/Arize-ai/openinference/issues/4672)) ([03e8c4f](https://github.com/Arize-ai/openinference/commit/03e8c4f06a5769da1d0c989a32ba6d1a574aad7a))

## [2.9.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.9.2...python-openinference-instrumentation-openai-agents-v2.9.3) (2026-12-15)


### Bug Fixes

* **openai_agents:** handle new openai 3.68 response item and message types ([#4775](https://github.com/Arize-ai/openinference/issues/4775)) ([cc38772](https://github.com/Arize-ai/openinference/commit/cc38772ce9460c1a006e7e7dd3983e62bfe42df9))

## [2.9.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.9.1...python-openinference-instrumentation-openai-agents-v2.9.2) (2026-12-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.85 ([#4657](https://github.com/Arize-ai/openinference/issues/4657)) ([1ea1231](https://github.com/Arize-ai/openinference/commit/1ea1231bdb29fbbbf7e11c79a92e1d5c2bceec1c))

## [2.9.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.9.0...python-openinference-instrumentation-openai-agents-v2.9.1) (2026-12-10)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.84 ([#4511](https://github.com/Arize-ai/openinference/issues/4511)) ([5537269](https://github.com/Arize-ai/openinference/commit/55372693447113b8db83834df23cfe21ed8cd01d))
* bump openinference-semantic-conventions minimum to &gt;=0.1.48 ([#4512](https://github.com/Arize-ai/openinference/issues/4512)) ([59465ac](https://github.com/Arize-ai/openinference/commit/59465ac9ba9a67bcea97eed490985a8fd8912bad))
* **openai-agents:** keep mypy and attribute-limit handling working with OpenTelemetry 1.46 / 0.67b0 ([#4609](https://github.com/Arize-ai/openinference/issues/4609)) ([91c67e9](https://github.com/Arize-ai/openinference/commit/91c67e9cb300e68c38864a2defe85fbb38e77128))
* **openai-agents:** set the root span to ERROR when the agent run fails ([#4527](https://github.com/Arize-ai/openinference/issues/4527)) ([3d79d5d](https://github.com/Arize-ai/openinference/commit/3d79d5d8f969e9bf44872acd94f3e6632f67e164))

## [2.9.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.7...python-openinference-instrumentation-openai-agents-v2.9.0) (2026-12-03)


### Features

* **instrumentation:** add using_trace_config for context-scoped TraceConfig overrides ([#4440](https://github.com/Arize-ai/openinference/issues/4440)) ([7c92ae3](https://github.com/Arize-ai/openinference/commit/7c92ae3f7066031fcb6fb296f30260d5e8424423))


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.83 ([#4429](https://github.com/Arize-ai/openinference/issues/4429)) ([1d6cf21](https://github.com/Arize-ai/openinference/commit/1d6cf21550b91f8d136db94d4bf81a50fbdc5c16))
* keep response attributes on long openai-agents spans ([#4467](https://github.com/Arize-ai/openinference/issues/4467)) ([b4e0ac1](https://github.com/Arize-ai/openinference/commit/b4e0ac1bf4a9f4ef8af84c860c6a554b0d7cc420))
* **openai-agents:** keep llm.model_name on long generation spans ([#4447](https://github.com/Arize-ai/openinference/issues/4447)) ([6be334d](https://github.com/Arize-ai/openinference/commit/6be334d209bd4bd8db9b3ec0140cb984bcf5ece9))
* **openai-agents:** restart chat completions tool call indices for each message ([#4323](https://github.com/Arize-ai/openinference/issues/4323)) ([3281cf4](https://github.com/Arize-ai/openinference/commit/3281cf46ad5da060ae2b174f1cc3f604531a01b1))

## [2.8.7](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.6...python-openinference-instrumentation-openai-agents-v2.8.7) (2026-11-21)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.82 ([#4413](https://github.com/Arize-ai/openinference/issues/4413)) ([6f8332e](https://github.com/Arize-ai/openinference/commit/6f8332ebba39e401193f599c5e8b87b8a1707ff6))
* **openai-agents:** emit zero token counts on the chat completions path ([#4410](https://github.com/Arize-ai/openinference/issues/4410)) ([92e3fb2](https://github.com/Arize-ai/openinference/commit/92e3fb25af40d7a91a8278550aa57f525e9d9030))

## [2.8.6](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.5...python-openinference-instrumentation-openai-agents-v2.8.6) (2026-11-20)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.81 ([#4379](https://github.com/Arize-ai/openinference/issues/4379)) ([b9bd21e](https://github.com/Arize-ai/openinference/commit/b9bd21e3f07985a4d1d8ef195c2c536998e93bd0))
* **openai-agents:** record tools from generation span data ([#4352](https://github.com/Arize-ai/openinference/issues/4352)) ([e65f34d](https://github.com/Arize-ai/openinference/commit/e65f34d602457d9f77906d451ea763b0578ae6fa))

## [2.8.5](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.4...python-openinference-instrumentation-openai-agents-v2.8.5) (2026-11-19)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.79 ([#4335](https://github.com/Arize-ai/openinference/issues/4335)) ([e03fde3](https://github.com/Arize-ai/openinference/commit/e03fde31a743fedd77fa3e2ab043bfa9b95b7058))
* bump openinference-semantic-conventions minimum to &gt;=0.1.46 ([#4334](https://github.com/Arize-ai/openinference/issues/4334)) ([70ce76a](https://github.com/Arize-ai/openinference/commit/70ce76aefaf3daa99292bf3d456e496ff75742bd))
* **openai-agents:** capture cache and reasoning tokens for chat completions usage ([#3856](https://github.com/Arize-ai/openinference/issues/3856)) ([97ab0b0](https://github.com/Arize-ai/openinference/commit/97ab0b044348c97f517ee40c92e61a73b1d9b7ba))

## [2.8.4](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.3...python-openinference-instrumentation-openai-agents-v2.8.4) (2026-11-16)


### Documentation

* **spec:** organize the spec into sections modeled on OpenTelemetry ([#4325](https://github.com/Arize-ai/openinference/issues/4325)) ([46e8ae6](https://github.com/Arize-ai/openinference/commit/46e8ae60d4ec58eec6e4bd72084865c87ecb2993))

## [2.8.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.2...python-openinference-instrumentation-openai-agents-v2.8.3) (2026-11-12)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.77 ([#4293](https://github.com/Arize-ai/openinference/issues/4293)) ([c251fe0](https://github.com/Arize-ai/openinference/commit/c251fe0f334fe5b8ac37c5c37a1e51daafc3a008))

## [2.8.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.1...python-openinference-instrumentation-openai-agents-v2.8.2) (2026-11-12)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.44 ([#4279](https://github.com/Arize-ai/openinference/issues/4279)) ([99212dc](https://github.com/Arize-ai/openinference/commit/99212dca730bf28822af57f11ad6e04bbf8683e9))

## [2.8.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.8.0...python-openinference-instrumentation-openai-agents-v2.8.1) (2026-11-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.76 ([#4280](https://github.com/Arize-ai/openinference/issues/4280)) ([0d9d7e7](https://github.com/Arize-ai/openinference/commit/0d9d7e73b5f354ed76a6d1cdcedd03de8eeb8f28))

## [2.8.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.7.1...python-openinference-instrumentation-openai-agents-v2.8.0) (2026-11-11)


### Features

* **openai-agents:** map `Trace.group_id` to `session.id` on the root span ([#3901](https://github.com/Arize-ai/openinference/issues/3901)) ([af39cab](https://github.com/Arize-ai/openinference/commit/af39cab4e4baa0482db0cdda9c354fd133bf13e9))


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.75 ([#4203](https://github.com/Arize-ai/openinference/issues/4203)) ([c82a026](https://github.com/Arize-ai/openinference/commit/c82a026681c331351d32eea22b4bfe3cca246c8b))

## [2.7.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.7.0...python-openinference-instrumentation-openai-agents-v2.7.1) (2026-11-04)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.74 ([6534b18](https://github.com/Arize-ai/openinference/commit/6534b18bf6c82129351f891c27da96f006c4befb))

## [2.7.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.6.1...python-openinference-instrumentation-openai-agents-v2.7.0) (2026-10-29)


### Features

* support Python 3.15 ([#4158](https://github.com/Arize-ai/openinference/issues/4158)) ([9e24fc0](https://github.com/Arize-ai/openinference/commit/9e24fc0bab5e0c6e4a6c483f6d49947d2a6810b1))

## [2.6.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.6.0...python-openinference-instrumentation-openai-agents-v2.6.1) (2026-10-29)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.42 ([#4135](https://github.com/Arize-ai/openinference/issues/4135)) ([dc343d0](https://github.com/Arize-ai/openinference/commit/dc343d0ea719229bc110266ebd004e05d12045e4))

## [2.6.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.5.3...python-openinference-instrumentation-openai-agents-v2.6.0) (2026-10-23)


### Features

* **openai-agents:** add tool_span_kinds and unregister the tracing processor on uninstrument ([#4087](https://github.com/Arize-ai/openinference/issues/4087)) ([9683d60](https://github.com/Arize-ai/openinference/commit/9683d60dc2aaeb704607fb9b6c2efe2ba13d2698))

## [2.5.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.5.2...python-openinference-instrumentation-openai-agents-v2.5.3) (2026-10-09)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.71 ([#3975](https://github.com/Arize-ai/openinference/issues/3975)) ([3fbad7d](https://github.com/Arize-ai/openinference/commit/3fbad7d4859ad663b4ded076fbb9e5b60d51f4bf))

## [2.5.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.5.1...python-openinference-instrumentation-openai-agents-v2.5.2) (2026-10-01)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.69 ([#3911](https://github.com/Arize-ai/openinference/issues/3911)) ([ac30a8f](https://github.com/Arize-ai/openinference/commit/ac30a8f3df9da1c0fb00f923a5281ad5cec94674))
* bump openinference-semantic-conventions minimum to &gt;=0.1.41 ([#3907](https://github.com/Arize-ai/openinference/issues/3907)) ([04fe33f](https://github.com/Arize-ai/openinference/commit/04fe33f2b10147ec4481983f725d89a9ca42fc5f))

## [2.5.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.5.0...python-openinference-instrumentation-openai-agents-v2.5.1) (2026-10-01)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.66 ([#3837](https://github.com/Arize-ai/openinference/issues/3837)) ([6ec4270](https://github.com/Arize-ai/openinference/commit/6ec4270e758e3c1309e2c830cf1b4979eae43301))
* bump openinference-semantic-conventions minimum to &gt;=0.1.39 ([#3836](https://github.com/Arize-ai/openinference/issues/3836)) ([90c1e28](https://github.com/Arize-ai/openinference/commit/90c1e28701ff03ab90f0158adf16b670ed323e36))

## [2.5.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.4.1...python-openinference-instrumentation-openai-agents-v2.5.0) (2026-09-24)


### Features

* **openai:** capture cache write and read token usage ([#3382](https://github.com/Arize-ai/openinference/issues/3382)) ([7feb0c4](https://github.com/Arize-ai/openinference/commit/7feb0c4ba2fd77cb76036712e21d06ff15a2be22))

## [2.4.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.4.0...python-openinference-instrumentation-openai-agents-v2.4.1) (2026-09-10)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.37 ([#3711](https://github.com/Arize-ai/openinference/issues/3711)) ([a3b5b6c](https://github.com/Arize-ai/openinference/commit/a3b5b6cfaff65ee3947a3e1c1301d2b1a4ed1338))

## [2.4.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.3.0...python-openinference-instrumentation-openai-agents-v2.4.0) (2026-09-09)


### Features

* **openai_agents:** record file_search and web_search tool calls ([#1726](https://github.com/Arize-ai/openinference/issues/1726)) ([#3684](https://github.com/Arize-ai/openinference/issues/3684)) ([adaf9e7](https://github.com/Arize-ai/openinference/commit/adaf9e7e653748ce97ed093182e4ff6dc07a0443))

## [2.3.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.2.2...python-openinference-instrumentation-openai-agents-v2.3.0) (2026-09-09)


### Features

* **openai_agents:** record computer_call and computer_call_output ([#1726](https://github.com/Arize-ai/openinference/issues/1726)) ([#3685](https://github.com/Arize-ai/openinference/issues/3685)) ([971e3db](https://github.com/Arize-ai/openinference/commit/971e3db8cf5e69bf6691b0e5ea1add5393161ab3))

## [2.2.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.2.1...python-openinference-instrumentation-openai-agents-v2.2.2) (2026-09-09)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.61 ([#3680](https://github.com/Arize-ai/openinference/issues/3680)) ([ba0fc57](https://github.com/Arize-ai/openinference/commit/ba0fc57cc735c8d4d85c125403b781dd6c998ad6))
* **openai_agents:** handle new configuration_update response input item type ([#3699](https://github.com/Arize-ai/openinference/issues/3699)) ([e9ab122](https://github.com/Arize-ai/openinference/commit/e9ab1229a523b4e356ef0baab7e917e7aeaee272))

## [2.2.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.2.0...python-openinference-instrumentation-openai-agents-v2.2.1) (2026-09-04)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.60 ([#3658](https://github.com/Arize-ai/openinference/issues/3658)) ([930f580](https://github.com/Arize-ai/openinference/commit/930f58068a10d8a8b8bf461064ccebbac7f52b19))
* **openai_agents:** record reasoning items replayed as input on continuation turns ([#3677](https://github.com/Arize-ai/openinference/issues/3677)) ([9481d23](https://github.com/Arize-ai/openinference/commit/9481d23537abff6ab280641b5e29dc2ece896ba6))

## [2.2.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.1.2...python-openinference-instrumentation-openai-agents-v2.2.0) (2026-09-03)


### Features

* **openai_agents:** Add Finish Reason Attribute ([#3661](https://github.com/Arize-ai/openinference/issues/3661)) ([68ce534](https://github.com/Arize-ai/openinference/commit/68ce534fa27e443343e64719d538671c2f8f0248))

## [2.1.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.1.1...python-openinference-instrumentation-openai-agents-v2.1.2) (2026-08-31)


### Bug Fixes

* **openai_agents:** guard nullable FunctionCallOutput call_id for latest openai ([#3650](https://github.com/Arize-ai/openinference/issues/3650)) ([dff1102](https://github.com/Arize-ai/openinference/commit/dff11025bcf8428304023ca3983fd5c0a7b63075))

## [2.1.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.1.0...python-openinference-instrumentation-openai-agents-v2.1.1) (2026-08-27)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.59 ([#3615](https://github.com/Arize-ai/openinference/issues/3615)) ([75168e8](https://github.com/Arize-ai/openinference/commit/75168e886ca6f9a605f3898bb566492d48c1d5dc))

## [2.1.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.0.2...python-openinference-instrumentation-openai-agents-v2.1.0) (2026-08-27)


### Features

* **openai-agents:** capture input images in message content attributes ([#3593](https://github.com/Arize-ai/openinference/issues/3593)) ([a82d2be](https://github.com/Arize-ai/openinference/commit/a82d2be28e0159b0df3cc1ee0c324130b9c0effd))

## [2.0.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.0.1...python-openinference-instrumentation-openai-agents-v2.0.2) (2026-08-25)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.33 ([#3606](https://github.com/Arize-ai/openinference/issues/3606)) ([35c7353](https://github.com/Arize-ai/openinference/commit/35c735399cc37ef395138defaa1ccb3029d71e7e))

## [2.0.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v2.0.0...python-openinference-instrumentation-openai-agents-v2.0.1) (2026-08-24)


### Documentation

* point Arize AX links at the product page with UTM parameters ([#3587](https://github.com/Arize-ai/openinference/issues/3587)) ([cae8ec9](https://github.com/Arize-ai/openinference/commit/cae8ec9615af214359d98cb552d841986a9f02e8))

## [2.0.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.6.2...python-openinference-instrumentation-openai-agents-v2.0.0) (2026-08-07)


### ⚠ BREAKING CHANGES

* **openai-agents:** scope llm.system to LLM spans, add agent name, tool schema, and handoff I/O ([#3492](https://github.com/Arize-ai/openinference/issues/3492))

### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.31 ([#3474](https://github.com/Arize-ai/openinference/issues/3474)) ([5398a80](https://github.com/Arize-ai/openinference/commit/5398a80e9038ca53035cf61255992ca9d531b036))
* **openai-agents:** scope llm.system to LLM spans, add agent name, tool schema, and handoff I/O ([#3492](https://github.com/Arize-ai/openinference/issues/3492)) ([8053d84](https://github.com/Arize-ai/openinference/commit/8053d845d90ae1ad4796c7e2c5eaf807e932f5b4))

## [1.6.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.6.1...python-openinference-instrumentation-openai-agents-v1.6.2) (2026-07-30)


### Bug Fixes

* **openai_agents:** Missing Output Content & Dropped Reasoning Items ([#3391](https://github.com/Arize-ai/openinference/issues/3391)) ([5ee0e65](https://github.com/Arize-ai/openinference/commit/5ee0e65c5f1a449b37cb41191329ca5916c46686))


### Documentation

* link Arize AX alongside Phoenix across all READMEs ([#3330](https://github.com/Arize-ai/openinference/issues/3330)) ([0433526](https://github.com/Arize-ai/openinference/commit/0433526b048474195b4f354e5df6bfea2db4804d))

## [1.6.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.6.0...python-openinference-instrumentation-openai-agents-v1.6.1) (2026-06-05)


### Bug Fixes

* **openai-agents:** handle additional_tools type in assert_never chain ([#3206](https://github.com/Arize-ai/openinference/issues/3206)) ([fd2a79c](https://github.com/Arize-ai/openinference/commit/fd2a79c92a975faf95c1ca8622666a42a04f9003))

## [1.6.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.5.1...python-openinference-instrumentation-openai-agents-v1.6.0) (2026-06-03)


### Features

* **openai-agents:** Add realtime audio tracing ([#3173](https://github.com/Arize-ai/openinference/issues/3173)) ([cfb1e86](https://github.com/Arize-ai/openinference/commit/cfb1e866ff6c15a797d45aee002d90367545eff0))

## [1.5.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.5.0...python-openinference-instrumentation-openai-agents-v1.5.1) (2026-05-18)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.51 ([#3110](https://github.com/Arize-ai/openinference/issues/3110)) ([bae43ff](https://github.com/Arize-ai/openinference/commit/bae43ff5676fbc4d3a666a15fb3bc50fb73316da))

## [1.5.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.4.3...python-openinference-instrumentation-openai-agents-v1.5.0) (2026-05-14)


### Features

* Use host-to-provider & model-to-system Resolution Helpers from Common Package ([#2959](https://github.com/Arize-ai/openinference/issues/2959)) ([8475221](https://github.com/Arize-ai/openinference/commit/8475221faf93f21a02f70523963259555a9f8be9))


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.50 ([#3084](https://github.com/Arize-ai/openinference/issues/3084)) ([8a96ad7](https://github.com/Arize-ai/openinference/commit/8a96ad776e723dc1de497b28b25fbdc5e0b12355))

## [1.4.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.4.2...python-openinference-instrumentation-openai-agents-v1.4.3) (2026-05-10)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.48 ([#3042](https://github.com/Arize-ai/openinference/issues/3042)) ([298e3bf](https://github.com/Arize-ai/openinference/commit/298e3bf2b75717bd5c7238a83ac86ba3fe419297))
* bump openinference-instrumentation minimum to &gt;=0.1.49 ([#3063](https://github.com/Arize-ai/openinference/issues/3063)) ([6fbe906](https://github.com/Arize-ai/openinference/commit/6fbe9061d919251420d4c96333c12027f6348fcf))

## [1.4.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.4.1...python-openinference-instrumentation-openai-agents-v1.4.2) (2026-04-29)


### Bug Fixes

* Openai instrumentation returning the incorrect span kind for GuardrailSpanData  ([#2964](https://github.com/Arize-ai/openinference/issues/2964)) ([e1b7eb7](https://github.com/Arize-ai/openinference/commit/e1b7eb72d9b5d5ea9afede827f333ef3e538de91))

## [1.4.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.4.0...python-openinference-instrumentation-openai-agents-v1.4.1) (2026-04-03)


### Bug Fixes

* **openai,openai-agents:** handle new output item types from latest OpenAI SDK ([#2923](https://github.com/Arize-ai/openinference/issues/2923)) ([75667be](https://github.com/Arize-ai/openinference/commit/75667be1128ee402ded7251755f148fb0ce14d5d))

## [1.4.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.3.1...python-openinference-instrumentation-openai-agents-v1.4.0) (2025-12-04)


### Features

* Added support py314 ([#2470](https://github.com/Arize-ai/openinference/issues/2470)) ([1399bcb](https://github.com/Arize-ai/openinference/commit/1399bcba260cc33c07328406c0b6c74466d315ce))


### Bug Fixes

* Openai CI Failures ([#2461](https://github.com/Arize-ai/openinference/issues/2461)) ([e2b4dbc](https://github.com/Arize-ai/openinference/commit/e2b4dbc32ee797ae89f0814a5c1e48107ccf4dd0))
* **openai-agents:** handle None token details from providers ([#2496](https://github.com/Arize-ai/openinference/issues/2496)) ([aa31202](https://github.com/Arize-ai/openinference/commit/aa3120275c228af163bb2d8cba23eca0124610cd))
* **openai-agents:** serialize complex output types to JSON for AttributeValue compatibility ([dc9b1ae](https://github.com/Arize-ai/openinference/commit/dc9b1aee75fd2362bf4501bf6f6d267e379d0819))

## [1.3.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.3.0...python-openinference-instrumentation-openai-agents-v1.3.1) (2025-11-18)


### Bug Fixes

* CI issues for openai agents ([#2367](https://github.com/Arize-ai/openinference/issues/2367)) ([a18078b](https://github.com/Arize-ai/openinference/commit/a18078bb150134b5988c454b9143e1ef93fc4aa6))

## [1.3.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.2.0...python-openinference-instrumentation-openai-agents-v1.3.0) (2025-09-08)


### Features

* **openai:** implement image redaction for input values when hide_input_images=True ([#2146](https://github.com/Arize-ai/openinference/issues/2146)) ([fac0604](https://github.com/Arize-ai/openinference/commit/fac0604caeedf0b0332151dfde69f0b51b554652))

## [1.2.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.1.1...python-openinference-instrumentation-openai-agents-v1.2.0) (2025-08-18)


### Features

* openai + openai agent support custom tool calls ([#2080](https://github.com/Arize-ai/openinference/issues/2080)) ([ee8693c](https://github.com/Arize-ai/openinference/commit/ee8693c3325380440e4af4e0df708851c5598c30))

## [1.1.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.1.0...python-openinference-instrumentation-openai-agents-v1.1.1) (2025-07-30)


### Bug Fixes

* openai-agents CI add eval_type_backport dependency for Python &lt;3.10 compatibility ([#2004](https://github.com/Arize-ai/openinference/issues/2004)) ([f38ed8e](https://github.com/Arize-ai/openinference/commit/f38ed8efe6734297a3e77c0b4d4ddde32bc8ba11))

## [1.1.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v1.0.0...python-openinference-instrumentation-openai-agents-v1.1.0) (2025-07-18)


### Features

* **openai-agents:** capture graph.node.id and graph.node.parent_id semantics  ([#1854](https://github.com/Arize-ai/openinference/issues/1854)) ([0864c13](https://github.com/Arize-ai/openinference/commit/0864c13fdfa9e289468ac0a79a2860a155be46de))


### Bug Fixes

* fix IndexError for empty function output ([#1878](https://github.com/Arize-ai/openinference/issues/1878)) ([e6453e7](https://github.com/Arize-ai/openinference/commit/e6453e72784aac519e05c98b541a551500b814a4))

## [1.0.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.14...python-openinference-instrumentation-openai-agents-v1.0.0) (2025-07-02)


### ⚠ BREAKING CHANGES

* set openinference processor as the exclusive processor by default ([#1792](https://github.com/Arize-ai/openinference/issues/1792))

### Features

* set openinference processor as the exclusive processor by default ([#1792](https://github.com/Arize-ai/openinference/issues/1792)) ([d56abb1](https://github.com/Arize-ai/openinference/commit/d56abb1935aa4a96925214c39cef045381ab9b15))

## [0.1.14](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.13...python-openinference-instrumentation-openai-agents-v0.1.14) (2025-05-30)


### Bug Fixes

* CI Failures For OpenAI & OpenAI Agents Follow Up ([#1733](https://github.com/Arize-ai/openinference/issues/1733)) ([ec1e855](https://github.com/Arize-ai/openinference/commit/ec1e8552b40c8a04ee2b3b92073e41e405b95293))

## [0.1.13](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.12...python-openinference-instrumentation-openai-agents-v0.1.13) (2025-05-30)


### Bug Fixes

* CI Failures For OpenAI & OpenAI Agents ([#1725](https://github.com/Arize-ai/openinference/issues/1725)) ([69576ca](https://github.com/Arize-ai/openinference/commit/69576cac4628f7d3b1b36558ad6cf8e4ae65b2d8))

## [0.1.12](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.11...python-openinference-instrumentation-openai-agents-v0.1.12) (2025-05-14)


### Features

* **openai-agents:** add support for exclusive processor configuration ([#1586](https://github.com/Arize-ai/openinference/issues/1586)) ([47c2ac3](https://github.com/Arize-ai/openinference/commit/47c2ac350a113bf7df45fbcebdfc19504e73723c))

## [0.1.11](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.10...python-openinference-instrumentation-openai-agents-v0.1.11) (2025-05-11)


### Bug Fixes

* ruff formating fix & bump ruff version in dev requirements ([#1600](https://github.com/Arize-ai/openinference/issues/1600)) ([076bb79](https://github.com/Arize-ai/openinference/commit/076bb7966d44fccdb2ab94e6f379ef4ae22c39b1))

## [0.1.10](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.9...python-openinference-instrumentation-openai-agents-v0.1.10) (2025-04-28)


### Bug Fixes

* update lower bound on openinference-semantic-conventions ([#1567](https://github.com/Arize-ai/openinference/issues/1567)) ([c2f428c](https://github.com/Arize-ai/openinference/commit/c2f428c5916c3dd62cf6670358f37111d4f7fd25))

## [0.1.9](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.8...python-openinference-instrumentation-openai-agents-v0.1.9) (2025-04-24)


### Bug Fixes

* **openai_agents:** Set status `on_span_end`. ([#1556](https://github.com/Arize-ai/openinference/issues/1556)) ([2b53efa](https://github.com/Arize-ai/openinference/commit/2b53efa491d81ab5852387f5a4d2e87972262616))

## [0.1.8](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.7...python-openinference-instrumentation-openai-agents-v0.1.8) (2025-04-11)


### Bug Fixes

* increased minimum supported version of openinference-instrumentation to 0.1.27 ([#1507](https://github.com/Arize-ai/openinference/issues/1507)) ([a55edfa](https://github.com/Arize-ai/openinference/commit/a55edfa8900c1f36a73385c7d03f91cffadd85c4))

## [0.1.7](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.6...python-openinference-instrumentation-openai-agents-v0.1.7) (2025-04-02)


### Features

* cached and reasoning tokens from response api ([#1461](https://github.com/Arize-ai/openinference/issues/1461)) ([a9f257c](https://github.com/Arize-ai/openinference/commit/a9f257c1dee46eb18ed32f463bdc50cc7cab60fe))

## [0.1.6](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.5...python-openinference-instrumentation-openai-agents-v0.1.6) (2025-04-02)


### Features

* capture result from MCPListToolsSpanData ([#1458](https://github.com/Arize-ai/openinference/issues/1458)) ([66abe50](https://github.com/Arize-ai/openinference/commit/66abe50f187a45ce11fb64f3399b52a3139fe115))

## [0.1.5](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.4...python-openinference-instrumentation-openai-agents-v0.1.5) (2025-03-28)


### Bug Fixes

* handle error: invalid type dict in attribute 'output.value' value sequence ([#1443](https://github.com/Arize-ai/openinference/issues/1443)) ([34bacfd](https://github.com/Arize-ai/openinference/commit/34bacfd9369dfb098e931cf20982b286fcb7fbea))

## [0.1.4](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.3...python-openinference-instrumentation-openai-agents-v0.1.4) (2025-03-25)


### Bug Fixes

* get attributes from GenerationSpanData (i.e. chat completions api) ([#1426](https://github.com/Arize-ai/openinference/issues/1426)) ([c0f238d](https://github.com/Arize-ai/openinference/commit/c0f238d36f18bdec0062e84ca4e53a66c63508e0))

## [0.1.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.2...python-openinference-instrumentation-openai-agents-v0.1.3) (2025-03-24)


### Bug Fixes

* openai agent with int tool return ([#1419](https://github.com/Arize-ai/openinference/issues/1419)) ([1bb75a9](https://github.com/Arize-ai/openinference/commit/1bb75a94999bbe8615cdc7a5490fb2668833742f))

## [0.1.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.1...python-openinference-instrumentation-openai-agents-v0.1.2) (2025-03-21)


### Bug Fixes

* add span attributes for FunctionSpanData ([#1408](https://github.com/Arize-ai/openinference/issues/1408)) ([48d1a35](https://github.com/Arize-ai/openinference/commit/48d1a3549eb8dda55e941cab867d9581a96fdf33))

## [0.1.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-agents-v0.1.0...python-openinference-instrumentation-openai-agents-v0.1.1) (2025-03-17)


### Bug Fixes

* attach span to otel context on span start ([#1373](https://github.com/Arize-ai/openinference/issues/1373)) ([b44809f](https://github.com/Arize-ai/openinference/commit/b44809f1c460dd3a9bee4a9b068e6c275fecf9b4))
* classify handoff span as tool span ([#1374](https://github.com/Arize-ai/openinference/issues/1374)) ([e75a444](https://github.com/Arize-ai/openinference/commit/e75a444d766d900ec3bc78b9d257453fb0e586d1))

## 0.1.0 (2025-03-14)


### Features

* openai-agents instrumentation ([#1350](https://github.com/Arize-ai/openinference/issues/1350)) ([9afbad3](https://github.com/Arize-ai/openinference/commit/9afbad3100d68601a2f9265fe20985a34f80e04b))
