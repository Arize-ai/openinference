# Changelog

## [1.7.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.7.2...python-openinference-instrumentation-google-genai-v1.7.3) (2026-12-17)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.86 ([#4672](https://github.com/Arize-ai/openinference/issues/4672)) ([03e8c4f](https://github.com/Arize-ai/openinference/commit/03e8c4f06a5769da1d0c989a32ba6d1a574aad7a))

## [1.7.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.7.1...python-openinference-instrumentation-google-genai-v1.7.2) (2026-12-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.85 ([#4657](https://github.com/Arize-ai/openinference/issues/4657)) ([1ea1231](https://github.com/Arize-ai/openinference/commit/1ea1231bdb29fbbbf7e11c79a92e1d5c2bceec1c))

## [1.7.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.7.0...python-openinference-instrumentation-google-genai-v1.7.1) (2026-12-10)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.84 ([#4511](https://github.com/Arize-ai/openinference/issues/4511)) ([5537269](https://github.com/Arize-ai/openinference/commit/55372693447113b8db83834df23cfe21ed8cd01d))
* bump openinference-semantic-conventions minimum to &gt;=0.1.48 ([#4512](https://github.com/Arize-ai/openinference/issues/4512)) ([59465ac](https://github.com/Arize-ai/openinference/commit/59465ac9ba9a67bcea97eed490985a8fd8912bad))
* **google-genai:** record tool call ids on output messages ([#4641](https://github.com/Arize-ai/openinference/issues/4641)) ([2944bb0](https://github.com/Arize-ai/openinference/commit/2944bb0e5b95a7e7f79ec023516c292ab36d374e))
* **google-genai:** require openinference-semantic-conventions&gt;=0.1.48 and use the decision enums ([#4522](https://github.com/Arize-ai/openinference/issues/4522)) ([7a99087](https://github.com/Arize-ai/openinference/commit/7a990877230d9aa8140b4f6d56dfa9cdcc4e0874))
* **google-genai:** stop double-counting cached tokens on interactions spans ([#4640](https://github.com/Arize-ai/openinference/issues/4640)) ([04081d6](https://github.com/Arize-ai/openinference/commit/04081d68d1b4cd203de7443643f248bf9b06249d))
* **google-genai:** trace streams read with next() and anext() ([#4568](https://github.com/Arize-ai/openinference/issues/4568)) ([11ee09b](https://github.com/Arize-ai/openinference/commit/11ee09b496245f252e79622769ace05d32f26e64))

## [1.7.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.7...python-openinference-instrumentation-google-genai-v1.7.0) (2026-12-03)


### Features

* **google-genai:** trace the Gemini Decisions API (decisions.create) as DECISION spans ([#4477](https://github.com/Arize-ai/openinference/issues/4477)) ([dc7cc58](https://github.com/Arize-ai/openinference/commit/dc7cc58df7d149bfb59667f669f1e91d8f2a141c))
* **instrumentation:** add using_trace_config for context-scoped TraceConfig overrides ([#4440](https://github.com/Arize-ai/openinference/issues/4440)) ([7c92ae3](https://github.com/Arize-ai/openinference/commit/7c92ae3f7066031fcb6fb296f30260d5e8424423))


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.83 ([#4429](https://github.com/Arize-ai/openinference/issues/4429)) ([1d6cf21](https://github.com/Arize-ai/openinference/commit/1d6cf21550b91f8d136db94d4bf81a50fbdc5c16))

## [1.6.7](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.6...python-openinference-instrumentation-google-genai-v1.6.7) (2026-11-21)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.82 ([#4413](https://github.com/Arize-ai/openinference/issues/4413)) ([6f8332e](https://github.com/Arize-ai/openinference/commit/6f8332ebba39e401193f599c5e8b87b8a1707ff6))

## [1.6.6](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.5...python-openinference-instrumentation-google-genai-v1.6.6) (2026-11-20)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.81 ([#4379](https://github.com/Arize-ai/openinference/issues/4379)) ([b9bd21e](https://github.com/Arize-ai/openinference/commit/b9bd21e3f07985a4d1d8ef195c2c536998e93bd0))

## [1.6.5](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.4...python-openinference-instrumentation-google-genai-v1.6.5) (2026-11-19)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.79 ([#4335](https://github.com/Arize-ai/openinference/issues/4335)) ([e03fde3](https://github.com/Arize-ai/openinference/commit/e03fde31a743fedd77fa3e2ab043bfa9b95b7058))
* bump openinference-semantic-conventions minimum to &gt;=0.1.46 ([#4334](https://github.com/Arize-ai/openinference/issues/4334)) ([70ce76a](https://github.com/Arize-ai/openinference/commit/70ce76aefaf3daa99292bf3d456e496ff75742bd))

## [1.6.4](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.3...python-openinference-instrumentation-google-genai-v1.6.4) (2026-11-12)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.77 ([#4293](https://github.com/Arize-ai/openinference/issues/4293)) ([c251fe0](https://github.com/Arize-ai/openinference/commit/c251fe0f334fe5b8ac37c5c37a1e51daafc3a008))

## [1.6.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.2...python-openinference-instrumentation-google-genai-v1.6.3) (2026-11-12)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.44 ([#4279](https://github.com/Arize-ai/openinference/issues/4279)) ([99212dc](https://github.com/Arize-ai/openinference/commit/99212dca730bf28822af57f11ad6e04bbf8683e9))

## [1.6.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.1...python-openinference-instrumentation-google-genai-v1.6.2) (2026-11-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.76 ([#4280](https://github.com/Arize-ai/openinference/issues/4280)) ([0d9d7e7](https://github.com/Arize-ai/openinference/commit/0d9d7e73b5f354ed76a6d1cdcedd03de8eeb8f28))

## [1.6.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.6.0...python-openinference-instrumentation-google-genai-v1.6.1) (2026-11-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.75 ([#4203](https://github.com/Arize-ai/openinference/issues/4203)) ([c82a026](https://github.com/Arize-ai/openinference/commit/c82a026681c331351d32eea22b4bfe3cca246c8b))
* **google_genai:** pin tests to v1beta and httpx for google-genai 3.0 ([#4273](https://github.com/Arize-ai/openinference/issues/4273)) ([d8c0d55](https://github.com/Arize-ai/openinference/commit/d8c0d5596cb4bc5f6fbae6838c1ded66d7a144d7))

## [1.6.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.5.1...python-openinference-instrumentation-google-genai-v1.6.0) (2026-11-05)


### Features

* **google-genai:** trace Live API sessions ([#4216](https://github.com/Arize-ai/openinference/issues/4216)) ([208df08](https://github.com/Arize-ai/openinference/commit/208df08690786aebbcb4bc140d238d9c7dc250c5))


### Bug Fixes

* **google_genai:** publish AFC tool calls as output messages ([#3798](https://github.com/Arize-ai/openinference/issues/3798)) ([5878e0b](https://github.com/Arize-ai/openinference/commit/5878e0bd8f21dc6ae7f7e530e324ff8f9ac2c0e3))

## [1.5.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.5.0...python-openinference-instrumentation-google-genai-v1.5.1) (2026-11-04)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.74 ([6534b18](https://github.com/Arize-ai/openinference/commit/6534b18bf6c82129351f891c27da96f006c4befb))
* **google-genai:** instrument with Pillow installed and record camelCase dict parts ([#4230](https://github.com/Arize-ai/openinference/issues/4230)) ([11ed6e2](https://github.com/Arize-ai/openinference/commit/11ed6e27fb66a8f948d4a2cfb72a32dd773410ef))
* **google-genai:** record tuple-valued contents as input messages ([#3995](https://github.com/Arize-ai/openinference/issues/3995)) ([9f7c623](https://github.com/Arize-ai/openinference/commit/9f7c6232c120087d38d857f4e3dc3690d31d8090))

## [1.5.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.15...python-openinference-instrumentation-google-genai-v1.5.0) (2026-10-29)


### Features

* support Python 3.15 ([#4158](https://github.com/Arize-ai/openinference/issues/4158)) ([9e24fc0](https://github.com/Arize-ai/openinference/commit/9e24fc0bab5e0c6e4a6c483f6d49947d2a6810b1))

## [1.4.15](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.14...python-openinference-instrumentation-google-genai-v1.4.15) (2026-10-29)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.42 ([#4135](https://github.com/Arize-ai/openinference/issues/4135)) ([dc343d0](https://github.com/Arize-ai/openinference/commit/dc343d0ea719229bc110266ebd004e05d12045e4))

## [1.4.14](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.13...python-openinference-instrumentation-google-genai-v1.4.14) (2026-10-23)


### Bug Fixes

* **google-genai:** end the interactions span when the caller stops early ([#4086](https://github.com/Arize-ai/openinference/issues/4086)) ([9575faf](https://github.com/Arize-ai/openinference/commit/9575faf86b715f5d529e673fe3065adbef6d90c2))

## [1.4.13](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.12...python-openinference-instrumentation-google-genai-v1.4.13) (2026-10-10)


### Bug Fixes

* **google-genai:** end the stream span when the caller stops iterating early ([#3961](https://github.com/Arize-ai/openinference/issues/3961)) ([50b1338](https://github.com/Arize-ai/openinference/commit/50b133804a868b83590fbd8999fb047dd765c321))

## [1.4.12](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.11...python-openinference-instrumentation-google-genai-v1.4.12) (2026-10-09)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.71 ([#3975](https://github.com/Arize-ai/openinference/issues/3975)) ([3fbad7d](https://github.com/Arize-ai/openinference/commit/3fbad7d4859ad663b4ded076fbb9e5b60d51f4bf))
* **google-genai:** apply base64_image_max_length to output.value ([#3974](https://github.com/Arize-ai/openinference/issues/3974)) ([d69ab8e](https://github.com/Arize-ai/openinference/commit/d69ab8e94a9e78e88f56f69d443b9c2093cbc8b6))

## [1.4.11](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.10...python-openinference-instrumentation-google-genai-v1.4.11) (2026-10-07)


### Bug Fixes

* **google-genai:** record each function_response part as its own tool message ([#3814](https://github.com/Arize-ai/openinference/issues/3814)) ([7ce25b0](https://github.com/Arize-ai/openinference/commit/7ce25b0a137ae55bc9e67606f069c041767f68a4))
* **openai,google-genai:** end the span when a request is cancelled or interrupted ([#3971](https://github.com/Arize-ai/openinference/issues/3971)) ([b6d18d9](https://github.com/Arize-ai/openinference/commit/b6d18d992a5bc323e550a952a233a196c32dcced))

## [1.4.10](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.9...python-openinference-instrumentation-google-genai-v1.4.10) (2026-10-01)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.69 ([#3911](https://github.com/Arize-ai/openinference/issues/3911)) ([ac30a8f](https://github.com/Arize-ai/openinference/commit/ac30a8f3df9da1c0fb00f923a5281ad5cec94674))
* bump openinference-semantic-conventions minimum to &gt;=0.1.41 ([#3907](https://github.com/Arize-ai/openinference/issues/3907)) ([04fe33f](https://github.com/Arize-ai/openinference/commit/04fe33f2b10147ec4481983f725d89a9ca42fc5f))

## [1.4.9](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.8...python-openinference-instrumentation-google-genai-v1.4.9) (2026-10-01)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.66 ([#3837](https://github.com/Arize-ai/openinference/issues/3837)) ([6ec4270](https://github.com/Arize-ai/openinference/commit/6ec4270e758e3c1309e2c830cf1b4979eae43301))
* bump openinference-semantic-conventions minimum to &gt;=0.1.39 ([#3836](https://github.com/Arize-ai/openinference/issues/3836)) ([90c1e28](https://github.com/Arize-ai/openinference/commit/90c1e28701ff03ab90f0158adf16b670ed323e36))

## [1.4.8](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.7...python-openinference-instrumentation-google-genai-v1.4.8) (2026-09-29)


### Bug Fixes

* **google_genai:** declare AttributeValue locally for opentelemetry-api chained-assignment alias ([#3873](https://github.com/Arize-ai/openinference/issues/3873)) ([18230d9](https://github.com/Arize-ai/openinference/commit/18230d9669442164e141cd4eb8885fb9625a2106))

## [1.4.7](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.6...python-openinference-instrumentation-google-genai-v1.4.7) (2026-09-10)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.37 ([#3711](https://github.com/Arize-ai/openinference/issues/3711)) ([a3b5b6c](https://github.com/Arize-ai/openinference/commit/a3b5b6cfaff65ee3947a3e1c1301d2b1a4ed1338))

## [1.4.6](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.5...python-openinference-instrumentation-google-genai-v1.4.6) (2026-09-09)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.61 ([#3680](https://github.com/Arize-ai/openinference/issues/3680)) ([ba0fc57](https://github.com/Arize-ai/openinference/commit/ba0fc57cc735c8d4d85c125403b781dd6c998ad6))

## [1.4.5](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.4...python-openinference-instrumentation-google-genai-v1.4.5) (2026-09-04)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.60 ([#3658](https://github.com/Arize-ai/openinference/issues/3658)) ([930f580](https://github.com/Arize-ai/openinference/commit/930f58068a10d8a8b8bf461064ccebbac7f52b19))

## [1.4.4](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.3...python-openinference-instrumentation-google-genai-v1.4.4) (2026-08-27)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.59 ([#3615](https://github.com/Arize-ai/openinference/issues/3615)) ([75168e8](https://github.com/Arize-ai/openinference/commit/75168e886ca6f9a605f3898bb566492d48c1d5dc))

## [1.4.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.2...python-openinference-instrumentation-google-genai-v1.4.3) (2026-08-25)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.33 ([#3606](https://github.com/Arize-ai/openinference/issues/3606)) ([35c7353](https://github.com/Arize-ai/openinference/commit/35c735399cc37ef395138defaa1ccb3029d71e7e))

## [1.4.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.1...python-openinference-instrumentation-google-genai-v1.4.2) (2026-08-24)


### Documentation

* point Arize AX links at the product page with UTM parameters ([#3587](https://github.com/Arize-ai/openinference/issues/3587)) ([cae8ec9](https://github.com/Arize-ai/openinference/commit/cae8ec9615af214359d98cb552d841986a9f02e8))

## [1.4.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.4.0...python-openinference-instrumentation-google-genai-v1.4.1) (2026-08-18)


### Bug Fixes

* **google_genai:** record tool parameters from parameters_json_schema for google-genai &gt;= 2.x ([#3579](https://github.com/Arize-ai/openinference/issues/3579)) ([e333dbc](https://github.com/Arize-ai/openinference/commit/e333dbc2578b1edd44700b739817e41cf92a29ac))

## [1.4.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.3.0...python-openinference-instrumentation-google-genai-v1.4.0) (2026-08-07)


### Features

* **google_genai:** Add Finish Reason Attribute ([#3461](https://github.com/Arize-ai/openinference/issues/3461)) ([274f483](https://github.com/Arize-ai/openinference/commit/274f4837579da35778bf244c326d297bb6cff2c6))


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.31 ([#3474](https://github.com/Arize-ai/openinference/issues/3474)) ([5398a80](https://github.com/Arize-ai/openinference/commit/5398a80e9038ca53035cf61255992ca9d531b036))

## [1.3.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.2.0...python-openinference-instrumentation-google-genai-v1.3.0) (2026-07-30)


### Features

* **google-genai:** redact images in input.value from TraceConfig ([#3459](https://github.com/Arize-ai/openinference/issues/3459)) ([e8ce013](https://github.com/Arize-ai/openinference/commit/e8ce013ab6e94e11c4a0f31c3e123594ce15d082))


### Documentation

* link Arize AX alongside Phoenix across all READMEs ([#3330](https://github.com/Arize-ai/openinference/issues/3330)) ([0433526](https://github.com/Arize-ai/openinference/commit/0433526b048474195b4f354e5df6bfea2db4804d))

## [1.2.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.1.1...python-openinference-instrumentation-google-genai-v1.2.0) (2026-06-30)


### Features

* add support for reasoning content and signatures in attributes and types ([#3226](https://github.com/Arize-ai/openinference/issues/3226)) ([7ce4027](https://github.com/Arize-ai/openinference/commit/7ce4027d4ac6bb24bb2da0af085433cbfabb28b5))

## [1.1.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.1.0...python-openinference-instrumentation-google-genai-v1.1.1) (2026-06-24)


### Bug Fixes

* **google_genai:** support google-genai 2.9.0 (relocated interactions resources) ([#3269](https://github.com/Arize-ai/openinference/issues/3269)) ([4ca2103](https://github.com/Arize-ai/openinference/commit/4ca210349d2b0c1c0428702061246020243dfcda))

## [1.1.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.0.2...python-openinference-instrumentation-google-genai-v1.1.0) (2026-06-11)


### Features

* **google-genai:** capture Gemini reasoning content and thoughts ([#3194](https://github.com/Arize-ai/openinference/issues/3194)) ([973bfb2](https://github.com/Arize-ai/openinference/commit/973bfb2d8a5c381605f9d06a10ae46c231fc15f6))

## [1.0.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.0.1...python-openinference-instrumentation-google-genai-v1.0.2) (2026-05-18)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.51 ([#3110](https://github.com/Arize-ai/openinference/issues/3110)) ([bae43ff](https://github.com/Arize-ai/openinference/commit/bae43ff5676fbc4d3a666a15fb3bc50fb73316da))

## [1.0.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v1.0.0...python-openinference-instrumentation-google-genai-v1.0.1) (2026-05-14)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.50 ([#3084](https://github.com/Arize-ai/openinference/issues/3084)) ([8a96ad7](https://github.com/Arize-ai/openinference/commit/8a96ad776e723dc1de497b28b25fbdc5e0b12355))

## [1.0.0](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.17...python-openinference-instrumentation-google-genai-v1.0.0) (2026-05-14)


### ⚠ BREAKING CHANGES

* **google-genai:** require google-genai sdk 2 ([#3098](https://github.com/Arize-ai/openinference/issues/3098))

### Features

* **google-genai:** require google-genai sdk 2 ([#3098](https://github.com/Arize-ai/openinference/issues/3098)) ([ce0dbc8](https://github.com/Arize-ai/openinference/commit/ce0dbc88d0e427fd141d8fd91a9d1a236a2515ae))

## [0.1.17](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.16...python-openinference-instrumentation-google-genai-v0.1.17) (2026-05-10)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.48 ([#3042](https://github.com/Arize-ai/openinference/issues/3042)) ([298e3bf](https://github.com/Arize-ai/openinference/commit/298e3bf2b75717bd5c7238a83ac86ba3fe419297))
* bump openinference-instrumentation minimum to &gt;=0.1.49 ([#3063](https://github.com/Arize-ai/openinference/issues/3063)) ([6fbe906](https://github.com/Arize-ai/openinference/commit/6fbe9061d919251420d4c96333c12027f6348fcf))

## [0.1.16](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.15...python-openinference-instrumentation-google-genai-v0.1.16) (2026-04-21)


### Bug Fixes

* **google-genai:** don't double-count cached tokens in prompt ([#3016](https://github.com/Arize-ai/openinference/issues/3016)) ([4a0b3dd](https://github.com/Arize-ai/openinference/commit/4a0b3ddd4f2c8d8fefc8250f0b8c8cae4d1ea4fb))
* Support Wrapt 2.x Across All Instrumentations ([#3007](https://github.com/Arize-ai/openinference/issues/3007)) ([a151b38](https://github.com/Arize-ai/openinference/commit/a151b38d36fddb559ac883e2585d6c12e58724fb))

## [0.1.15](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.14...python-openinference-instrumentation-google-genai-v0.1.15) (2026-04-14)


### Features

* **google-genai:** Handled Image Data & Multiple tool calls in Response ([#2598](https://github.com/Arize-ai/openinference/issues/2598)) ([7f421cf](https://github.com/Arize-ai/openinference/commit/7f421cfca6d1a8a60ef97e3ea4378d7b5bc807e5))

## [0.1.14](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.13...python-openinference-instrumentation-google-genai-v0.1.14) (2026-03-24)


### Features

* **google_genai:** Enable Tracing Support For Embedding Operations ([#2871](https://github.com/Arize-ai/openinference/issues/2871)) ([02b39e5](https://github.com/Arize-ai/openinference/commit/02b39e5639680cf9348b6f5528863918d4b84d99))


### Bug Fixes

* **google_genai:** Normalize System Instruction ([#2852](https://github.com/Arize-ai/openinference/issues/2852)) ([92d120f](https://github.com/Arize-ai/openinference/commit/92d120fc52d3f48970a9c2c3be62033761573fa0))

## [0.1.13](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.12...python-openinference-instrumentation-google-genai-v0.1.13) (2026-03-11)


### Bug Fixes

* **google-genai:** accept dict-shaped content/part payloads ([#2807](https://github.com/Arize-ai/openinference/issues/2807)) ([304a80d](https://github.com/Arize-ai/openinference/commit/304a80d9a74365cd5083a2cd4f99dd2fe25147d1))

## [0.1.12](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.11...python-openinference-instrumentation-google-genai-v0.1.12) (2026-02-26)


### Features

* google genai cache create instrumentation ([#2766](https://github.com/Arize-ai/openinference/issues/2766)) ([989481a](https://github.com/Arize-ai/openinference/commit/989481accfae85ee5c489cde9be12e17dc7dba30))


### Bug Fixes

* Google GenAI usage metadata mapping for cached tokens ([#2779](https://github.com/Arize-ai/openinference/issues/2779)) ([01ed0c1](https://github.com/Arize-ai/openinference/commit/01ed0c10d1e81730a685c623b91eb7cd02c2079e))

## [0.1.11](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.10...python-openinference-instrumentation-google-genai-v0.1.11) (2026-02-26)


### Bug Fixes

* resolve google-genai CI test failures and hanging ([#2794](https://github.com/Arize-ai/openinference/issues/2794)) ([2e36c27](https://github.com/Arize-ai/openinference/commit/2e36c27496555b10bb0e944f720c8a440b5a2042))

## [0.1.10](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.9...python-openinference-instrumentation-google-genai-v0.1.10) (2026-02-05)


### Features

* **google-genai:** interactions api integration ([#2628](https://github.com/Arize-ai/openinference/issues/2628)) ([23a9702](https://github.com/Arize-ai/openinference/commit/23a9702bbd9fcf0bd9a3013bcac59ecf375d2c8f))

## [0.1.9](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.8...python-openinference-instrumentation-google-genai-v0.1.9) (2026-01-08)


### Bug Fixes

* **google-genai:** including tool_use_prompt_token_count into prompt token count ([#2597](https://github.com/Arize-ai/openinference/issues/2597)) ([b067ecb](https://github.com/Arize-ai/openinference/commit/b067ecb133dd7dcf7eccf15d20450817a71953dd))

## [0.1.8](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.7...python-openinference-instrumentation-google-genai-v0.1.8) (2025-10-10)


### Bug Fixes

* Update build flies and CI env to include Python3.14  ([#2294](https://github.com/Arize-ai/openinference/issues/2294)) ([48b7a51](https://github.com/Arize-ai/openinference/commit/48b7a515cde2180f590a5a370a73d5ce1c73501d))

## [0.1.7](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.6...python-openinference-instrumentation-google-genai-v0.1.7) (2025-10-02)


### Bug Fixes

* **google-genai:** fix wrong tool attribute when setting llm input_message attribute ([#2260](https://github.com/Arize-ai/openinference/issues/2260)) ([8ee0569](https://github.com/Arize-ai/openinference/commit/8ee0569ae3e7bbf8c66f8bca2a34727d31cd007d))

## [0.1.6](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.5...python-openinference-instrumentation-google-genai-v0.1.6) (2025-10-02)


### Bug Fixes

* **google-genai:** Set input message attributes for function call and function response parts ([#2252](https://github.com/Arize-ai/openinference/issues/2252)) ([be4b9c1](https://github.com/Arize-ai/openinference/commit/be4b9c150f6a33a1ee394d19f7c8e7c7886fe307))

## [0.1.5](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.4...python-openinference-instrumentation-google-genai-v0.1.5) (2025-07-14)


### Bug Fixes

* fix config_json serialization for GoogleGenAIInstrumentor ([#1855](https://github.com/Arize-ai/openinference/issues/1855)) ([1702a1d](https://github.com/Arize-ai/openinference/commit/1702a1d755d8ebc64fb3fa17e36579a6935d9dbd))

## [0.1.4](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.3...python-openinference-instrumentation-google-genai-v0.1.4) (2025-06-27)


### Bug Fixes

* include reasoning and audio token count for genai and adk instrumentors ([#1812](https://github.com/Arize-ai/openinference/issues/1812)) ([921ff07](https://github.com/Arize-ai/openinference/commit/921ff073e28ac2755b651dcdfac9ab3dbd673e70))

## [0.1.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.2...python-openinference-instrumentation-google-genai-v0.1.3) (2025-06-23)


### Features

* Google Gen AI Tool Code Support ([#1763](https://github.com/Arize-ai/openinference/issues/1763)) ([ec5cc3f](https://github.com/Arize-ai/openinference/commit/ec5cc3f535cfb546f08506d18b93c373b494c7c2))

## [0.1.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.1...python-openinference-instrumentation-google-genai-v0.1.2) (2025-05-30)


### Bug Fixes

* google genai with pydantic ([#1724](https://github.com/Arize-ai/openinference/issues/1724)) ([e2ea09a](https://github.com/Arize-ai/openinference/commit/e2ea09a5395f47a5b60ec7961d22114293ebb4f1))

## [0.1.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-google-genai-v0.1.0...python-openinference-instrumentation-google-genai-v0.1.1) (2025-05-11)


### Documentation

* fix google genai import in README ([#1605](https://github.com/Arize-ai/openinference/issues/1605)) ([60ee275](https://github.com/Arize-ai/openinference/commit/60ee2755fa99a68debbe5e9d84c25b92e99c5e31))

## 0.1.0 (2025-05-05)


### Features

* add Google GenAI instrumentation ([#1500](https://github.com/Arize-ai/openinference/issues/1500)) ([1e669a8](https://github.com/Arize-ai/openinference/commit/1e669a8af18bdfd8a0f92f716b49a7f6c105952a))
