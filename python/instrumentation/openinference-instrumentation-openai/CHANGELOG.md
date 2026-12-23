# Changelog

## [0.1.82](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.81...python-openinference-instrumentation-openai-v0.1.82) (2026-12-23)


### Bug Fixes

* **openai:** handle configuration_update response output item type ([#4849](https://github.com/Arize-ai/openinference/issues/4849)) ([02a5f57](https://github.com/Arize-ai/openinference/commit/02a5f570fe082efb3bda01912150a4e51c69f3e5))

## [0.1.81](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.80...python-openinference-instrumentation-openai-v0.1.81) (2026-12-17)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.86 ([#4672](https://github.com/Arize-ai/openinference/issues/4672)) ([03e8c4f](https://github.com/Arize-ai/openinference/commit/03e8c4f06a5769da1d0c989a32ba6d1a574aad7a))

## [0.1.80](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.79...python-openinference-instrumentation-openai-v0.1.80) (2026-12-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.85 ([#4657](https://github.com/Arize-ai/openinference/issues/4657)) ([1ea1231](https://github.com/Arize-ai/openinference/commit/1ea1231bdb29fbbbf7e11c79a92e1d5c2bceec1c))

## [0.1.79](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.78...python-openinference-instrumentation-openai-v0.1.79) (2026-12-10)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.84 ([#4511](https://github.com/Arize-ai/openinference/issues/4511)) ([5537269](https://github.com/Arize-ai/openinference/commit/55372693447113b8db83834df23cfe21ed8cd01d))
* bump openinference-semantic-conventions minimum to &gt;=0.1.48 ([#4512](https://github.com/Arize-ai/openinference/issues/4512)) ([59465ac](https://github.com/Arize-ai/openinference/commit/59465ac9ba9a67bcea97eed490985a8fd8912bad))
* **openai:** await AsyncAPIResponse.parse() for async .with_streaming_response calls ([#4020](https://github.com/Arize-ai/openinference/issues/4020)) ([3399255](https://github.com/Arize-ai/openinference/commit/3399255408aba066fc4d44f6672f3535a4d308b4))
* **openai:** record output and token counts for Responses streams that end incomplete or failed ([#4102](https://github.com/Arize-ai/openinference/issues/4102)) ([b8a3a63](https://github.com/Arize-ai/openinference/commit/b8a3a63455dcbb33af7a166154ab85d67156b3de))
* **openai:** skip attribute re-extraction when the span is already finished ([#4535](https://github.com/Arize-ai/openinference/issues/4535)) ([55fba4b](https://github.com/Arize-ai/openinference/commit/55fba4b2d2406eb4d808eeb2c03ce25051465d30))

## [0.1.78](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.77...python-openinference-instrumentation-openai-v0.1.78) (2026-12-03)


### Features

* **instrumentation:** add using_trace_config for context-scoped TraceConfig overrides ([#4440](https://github.com/Arize-ai/openinference/issues/4440)) ([7c92ae3](https://github.com/Arize-ai/openinference/commit/7c92ae3f7066031fcb6fb296f30260d5e8424423))


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.83 ([#4429](https://github.com/Arize-ai/openinference/issues/4429)) ([1d6cf21](https://github.com/Arize-ai/openinference/commit/1d6cf21550b91f8d136db94d4bf81a50fbdc5c16))
* leave generated base64 images out of Responses output.value ([#4427](https://github.com/Arize-ai/openinference/issues/4427)) ([5a4b992](https://github.com/Arize-ai/openinference/commit/5a4b992bb5cdb5ff9730c6c4088a06adb1493ef9))
* **openai:** record Responses API MCP and code interpreter calls as tool calls ([#4241](https://github.com/Arize-ai/openinference/issues/4241)) ([31d5187](https://github.com/Arize-ai/openinference/commit/31d5187f9e74cbfad3bc843841e046355796cbc7))
* **openai:** set error status and finish reason for Responses API replies ([#4240](https://github.com/Arize-ai/openinference/issues/4240)) ([b601fbd](https://github.com/Arize-ai/openinference/commit/b601fbd902bfd9491319ae61f5648f3426fb9d42))

## [0.1.77](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.76...python-openinference-instrumentation-openai-v0.1.77) (2026-11-21)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.82 ([#4413](https://github.com/Arize-ai/openinference/issues/4413)) ([6f8332e](https://github.com/Arize-ai/openinference/commit/6f8332ebba39e401193f599c5e8b87b8a1707ff6))

## [0.1.76](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.75...python-openinference-instrumentation-openai-v0.1.76) (2026-11-20)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.81 ([#4379](https://github.com/Arize-ai/openinference/issues/4379)) ([b9bd21e](https://github.com/Arize-ai/openinference/commit/b9bd21e3f07985a4d1d8ef195c2c536998e93bd0))

## [0.1.75](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.74...python-openinference-instrumentation-openai-v0.1.75) (2026-11-19)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.79 ([#4335](https://github.com/Arize-ai/openinference/issues/4335)) ([e03fde3](https://github.com/Arize-ai/openinference/commit/e03fde31a743fedd77fa3e2ab043bfa9b95b7058))
* bump openinference-semantic-conventions minimum to &gt;=0.1.46 ([#4334](https://github.com/Arize-ai/openinference/issues/4334)) ([70ce76a](https://github.com/Arize-ai/openinference/commit/70ce76aefaf3daa99292bf3d456e496ff75742bd))

## [0.1.74](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.73...python-openinference-instrumentation-openai-v0.1.74) (2026-11-16)


### Features

* **openai:** record the base URL host as server.address and server.port ([#4054](https://github.com/Arize-ai/openinference/issues/4054)) ([eb5f2e6](https://github.com/Arize-ai/openinference/commit/eb5f2e60433532dc6d6306835cff07ad9b734289))


### Documentation

* **spec:** organize the spec into sections modeled on OpenTelemetry ([#4325](https://github.com/Arize-ai/openinference/issues/4325)) ([46e8ae6](https://github.com/Arize-ai/openinference/commit/46e8ae60d4ec58eec6e4bd72084865c87ecb2993))

## [0.1.73](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.72...python-openinference-instrumentation-openai-v0.1.73) (2026-11-12)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.77 ([#4293](https://github.com/Arize-ai/openinference/issues/4293)) ([c251fe0](https://github.com/Arize-ai/openinference/commit/c251fe0f334fe5b8ac37c5c37a1e51daafc3a008))

## [0.1.72](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.71...python-openinference-instrumentation-openai-v0.1.72) (2026-11-12)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.44 ([#4279](https://github.com/Arize-ai/openinference/issues/4279)) ([99212dc](https://github.com/Arize-ai/openinference/commit/99212dca730bf28822af57f11ad6e04bbf8683e9))

## [0.1.71](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.70...python-openinference-instrumentation-openai-v0.1.71) (2026-11-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.76 ([#4280](https://github.com/Arize-ai/openinference/issues/4280)) ([0d9d7e7](https://github.com/Arize-ai/openinference/commit/0d9d7e73b5f354ed76a6d1cdcedd03de8eeb8f28))

## [0.1.70](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.69...python-openinference-instrumentation-openai-v0.1.70) (2026-11-11)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.75 ([#4203](https://github.com/Arize-ai/openinference/issues/4203)) ([c82a026](https://github.com/Arize-ai/openinference/commit/c82a026681c331351d32eea22b4bfe3cca246c8b))

## [0.1.69](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.68...python-openinference-instrumentation-openai-v0.1.69) (2026-10-31)


### Bug Fixes

* **openai:** record token counts and model name for image generation ([#4197](https://github.com/Arize-ai/openinference/issues/4197)) ([e4a6e70](https://github.com/Arize-ai/openinference/commit/e4a6e70335222436c7a9c1aee1244b44a90f0a18))

## [0.1.68](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.67...python-openinference-instrumentation-openai-v0.1.68) (2026-10-29)


### Features

* support Python 3.15 ([#4158](https://github.com/Arize-ai/openinference/issues/4158)) ([9e24fc0](https://github.com/Arize-ai/openinference/commit/9e24fc0bab5e0c6e4a6c483f6d49947d2a6810b1))

## [0.1.67](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.66...python-openinference-instrumentation-openai-v0.1.67) (2026-10-29)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.42 ([#4135](https://github.com/Arize-ai/openinference/issues/4135)) ([dc343d0](https://github.com/Arize-ai/openinference/commit/dc343d0ea719229bc110266ebd004e05d12045e4))

## [0.1.66](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.65...python-openinference-instrumentation-openai-v0.1.66) (2026-10-23)


### Bug Fixes

* **openai:** accumulate streamed refusal and reasoning_content ([#3797](https://github.com/Arize-ai/openinference/issues/3797)) ([9adeca5](https://github.com/Arize-ai/openinference/commit/9adeca5a58231207e5a92929d682aafbb00827e1))
* **openai:** end the LLM span when a stream is abandoned or closed early ([#3796](https://github.com/Arize-ai/openinference/issues/3796)) ([f2e444b](https://github.com/Arize-ai/openinference/commit/f2e444b1000c20550e7aa71ede2410ffa3c6f6f8))

## [0.1.65](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.64...python-openinference-instrumentation-openai-v0.1.65) (2026-10-09)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.71 ([#3975](https://github.com/Arize-ai/openinference/issues/3975)) ([3fbad7d](https://github.com/Arize-ai/openinference/commit/3fbad7d4859ad663b4ded076fbb9e5b60d51f4bf))

## [0.1.64](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.63...python-openinference-instrumentation-openai-v0.1.64) (2026-10-07)


### Features

* **openai:** trace the OpenAI Decisions API as DECISION spans ([#3967](https://github.com/Arize-ai/openinference/issues/3967)) ([889a937](https://github.com/Arize-ai/openinference/commit/889a9375442f655f61f02726873aeab24c2cf970))


### Bug Fixes

* **openai,google-genai:** end the span when a request is cancelled or interrupted ([#3971](https://github.com/Arize-ai/openinference/issues/3971)) ([b6d18d9](https://github.com/Arize-ai/openinference/commit/b6d18d992a5bc323e550a952a233a196c32dcced))

## [0.1.63](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.62...python-openinference-instrumentation-openai-v0.1.63) (2026-10-01)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.69 ([#3911](https://github.com/Arize-ai/openinference/issues/3911)) ([ac30a8f](https://github.com/Arize-ai/openinference/commit/ac30a8f3df9da1c0fb00f923a5281ad5cec94674))
* bump openinference-semantic-conventions minimum to &gt;=0.1.41 ([#3907](https://github.com/Arize-ai/openinference/issues/3907)) ([04fe33f](https://github.com/Arize-ai/openinference/commit/04fe33f2b10147ec4481983f725d89a9ca42fc5f))

## [0.1.62](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.61...python-openinference-instrumentation-openai-v0.1.62) (2026-10-01)


### Features

* **openai:** record input and output images for image APIs ([#3737](https://github.com/Arize-ai/openinference/issues/3737)) ([34d2348](https://github.com/Arize-ai/openinference/commit/34d2348c2a9f07964f13cfe8ef9ae3107d5ddb88))


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.66 ([#3837](https://github.com/Arize-ai/openinference/issues/3837)) ([6ec4270](https://github.com/Arize-ai/openinference/commit/6ec4270e758e3c1309e2c830cf1b4979eae43301))
* bump openinference-semantic-conventions minimum to &gt;=0.1.39 ([#3836](https://github.com/Arize-ai/openinference/issues/3836)) ([90c1e28](https://github.com/Arize-ai/openinference/commit/90c1e28701ff03ab90f0158adf16b670ed323e36))

## [0.1.61](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.60...python-openinference-instrumentation-openai-v0.1.61) (2026-09-24)


### Features

* **openai:** capture cache write and read token usage ([#3382](https://github.com/Arize-ai/openinference/issues/3382)) ([7feb0c4](https://github.com/Arize-ai/openinference/commit/7feb0c4ba2fd77cb76036712e21d06ff15a2be22))

## [0.1.60](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.59...python-openinference-instrumentation-openai-v0.1.60) (2026-09-10)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.37 ([#3711](https://github.com/Arize-ai/openinference/issues/3711)) ([a3b5b6c](https://github.com/Arize-ai/openinference/commit/a3b5b6cfaff65ee3947a3e1c1301d2b1a4ed1338))

## [0.1.59](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.58...python-openinference-instrumentation-openai-v0.1.59) (2026-09-09)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.61 ([#3680](https://github.com/Arize-ai/openinference/issues/3680)) ([ba0fc57](https://github.com/Arize-ai/openinference/commit/ba0fc57cc735c8d4d85c125403b781dd6c998ad6))
* **openai:** handle new configuration_update response input item type from openai 3.x ([#3698](https://github.com/Arize-ai/openinference/issues/3698)) ([d56a72b](https://github.com/Arize-ai/openinference/commit/d56a72b1cbcf013a442cc9bb36016c0ca5376570))

## [0.1.58](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.57...python-openinference-instrumentation-openai-v0.1.58) (2026-09-04)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.60 ([#3658](https://github.com/Arize-ai/openinference/issues/3658)) ([930f580](https://github.com/Arize-ai/openinference/commit/930f58068a10d8a8b8bf461064ccebbac7f52b19))

## [0.1.57](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.56...python-openinference-instrumentation-openai-v0.1.57) (2026-08-27)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.59 ([#3615](https://github.com/Arize-ai/openinference/issues/3615)) ([75168e8](https://github.com/Arize-ai/openinference/commit/75168e886ca6f9a605f3898bb566492d48c1d5dc))

## [0.1.56](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.55...python-openinference-instrumentation-openai-v0.1.56) (2026-08-25)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.33 ([#3606](https://github.com/Arize-ai/openinference/issues/3606)) ([35c7353](https://github.com/Arize-ai/openinference/commit/35c735399cc37ef395138defaa1ccb3029d71e7e))

## [0.1.55](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.54...python-openinference-instrumentation-openai-v0.1.55) (2026-08-24)


### Documentation

* point Arize AX links at the product page with UTM parameters ([#3587](https://github.com/Arize-ai/openinference/issues/3587)) ([cae8ec9](https://github.com/Arize-ai/openinference/commit/cae8ec9615af214359d98cb552d841986a9f02e8))

## [0.1.54](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.53...python-openinference-instrumentation-openai-v0.1.54) (2026-08-07)


### Bug Fixes

* bump openinference-semantic-conventions minimum to &gt;=0.1.31 ([#3474](https://github.com/Arize-ai/openinference/issues/3474)) ([5398a80](https://github.com/Arize-ai/openinference/commit/5398a80e9038ca53035cf61255992ca9d531b036))

## [0.1.53](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.52...python-openinference-instrumentation-openai-v0.1.53) (2026-07-30)


### Documentation

* link Arize AX alongside Phoenix across all READMEs ([#3330](https://github.com/Arize-ai/openinference/issues/3330)) ([0433526](https://github.com/Arize-ai/openinference/commit/0433526b048474195b4f354e5df6bfea2db4804d))

## [0.1.52](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.51...python-openinference-instrumentation-openai-v0.1.52) (2026-06-11)


### Features

* **openai:** capture reasonging blocks ([584dff2](https://github.com/Arize-ai/openinference/commit/584dff2c250903bf46e763d215e54557d5b310c8))

## [0.1.51](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.50...python-openinference-instrumentation-openai-v0.1.51) (2026-06-05)


### Bug Fixes

* **openai:** handle additional_tools type in assert_never chain ([#3205](https://github.com/Arize-ai/openinference/issues/3205)) ([361ee07](https://github.com/Arize-ai/openinference/commit/361ee072c384b01a75623e9c073897e70e3339ab))

## [0.1.50](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.49...python-openinference-instrumentation-openai-v0.1.50) (2026-06-02)


### Features

* support OTel GenAI plan operation ([#3165](https://github.com/Arize-ai/openinference/issues/3165)) ([52f368d](https://github.com/Arize-ai/openinference/commit/52f368d6d37ec4aaf6b38c796995d576fe37ca49))

## [0.1.49](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.48...python-openinference-instrumentation-openai-v0.1.49) (2026-05-18)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.51 ([#3110](https://github.com/Arize-ai/openinference/issues/3110)) ([bae43ff](https://github.com/Arize-ai/openinference/commit/bae43ff5676fbc4d3a666a15fb3bc50fb73316da))

## [0.1.48](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.47...python-openinference-instrumentation-openai-v0.1.48) (2026-05-14)


### Features

* Use host-to-provider & model-to-system Resolution Helpers from Common Package ([#2959](https://github.com/Arize-ai/openinference/issues/2959)) ([8475221](https://github.com/Arize-ai/openinference/commit/8475221faf93f21a02f70523963259555a9f8be9))


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.50 ([#3084](https://github.com/Arize-ai/openinference/issues/3084)) ([8a96ad7](https://github.com/Arize-ai/openinference/commit/8a96ad776e723dc1de497b28b25fbdc5e0b12355))

## [0.1.47](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.46...python-openinference-instrumentation-openai-v0.1.47) (2026-05-10)


### Bug Fixes

* bump openinference-instrumentation minimum to &gt;=0.1.48 ([#3042](https://github.com/Arize-ai/openinference/issues/3042)) ([298e3bf](https://github.com/Arize-ai/openinference/commit/298e3bf2b75717bd5c7238a83ac86ba3fe419297))
* bump openinference-instrumentation minimum to &gt;=0.1.49 ([#3063](https://github.com/Arize-ai/openinference/issues/3063)) ([6fbe906](https://github.com/Arize-ai/openinference/commit/6fbe9061d919251420d4c96333c12027f6348fcf))

## [0.1.46](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.45...python-openinference-instrumentation-openai-v0.1.46) (2026-05-06)


### Features

* **openai:** capture llm.finish_reason for the first choice ([#3056](https://github.com/Arize-ai/openinference/issues/3056)) ([8165c0e](https://github.com/Arize-ai/openinference/commit/8165c0e709362483b0396a58993109ee20d26dc9))


### Bug Fixes

* **openai:** guard None token details in response usage ([#3057](https://github.com/Arize-ai/openinference/issues/3057)) ([1478dca](https://github.com/Arize-ai/openinference/commit/1478dca77bd8b7712fedda2fdb3f2ae6ae657c5c))

## [0.1.45](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.44...python-openinference-instrumentation-openai-v0.1.45) (2026-04-21)


### Bug Fixes

* Support Wrapt 2.x Across All Instrumentations ([#3007](https://github.com/Arize-ai/openinference/issues/3007)) ([a151b38](https://github.com/Arize-ai/openinference/commit/a151b38d36fddb559ac883e2585d6c12e58724fb))

## [0.1.44](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.43...python-openinference-instrumentation-openai-v0.1.44) (2026-04-03)


### Bug Fixes

* **openai,openai-agents:** handle new output item types from latest OpenAI SDK ([#2923](https://github.com/Arize-ai/openinference/issues/2923)) ([75667be](https://github.com/Arize-ai/openinference/commit/75667be1128ee402ded7251755f148fb0ce14d5d))

## [0.1.43](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.42...python-openinference-instrumentation-openai-v0.1.43) (2026-03-24)


### Features

* **openai:** Handle New LLM Provider Enum Values ([#2896](https://github.com/Arize-ai/openinference/issues/2896)) ([02349b8](https://github.com/Arize-ai/openinference/commit/02349b8a6931b024181e1d7554df3572b0d5145a))

## [0.1.42](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.41...python-openinference-instrumentation-openai-v0.1.42) (2026-03-11)


### Features

* **openai:** adds support for python 3.14 to openai autoinstrumentor ([#2872](https://github.com/Arize-ai/openinference/issues/2872)) ([75cda76](https://github.com/Arize-ai/openinference/commit/75cda763185e7508062900e545e03ebb67d4bc26))

## [0.1.41](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.40...python-openinference-instrumentation-openai-v0.1.41) (2025-12-04)


### Bug Fixes

* Openai CI Failures ([#2461](https://github.com/Arize-ai/openinference/issues/2461)) ([e2b4dbc](https://github.com/Arize-ai/openinference/commit/e2b4dbc32ee797ae89f0814a5c1e48107ccf4dd0))

## [0.1.40](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.39...python-openinference-instrumentation-openai-v0.1.40) (2025-11-05)


### Features

* **litellm:** align embedding instrumentation with pending spec ([#2238](https://github.com/Arize-ai/openinference/issues/2238)) ([d03047d](https://github.com/Arize-ai/openinference/commit/d03047d880fc5538ba1b2fcbb37812a665905d33))

## [0.1.39](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.38...python-openinference-instrumentation-openai-v0.1.39) (2025-10-10)


### Bug Fixes

* Update build flies and CI env to include Python3.14  ([#2294](https://github.com/Arize-ai/openinference/issues/2294)) ([48b7a51](https://github.com/Arize-ai/openinference/commit/48b7a515cde2180f590a5a370a73d5ce1c73501d))

## [0.1.38](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.37...python-openinference-instrumentation-openai-v0.1.38) (2025-10-08)


### Bug Fixes

* **openai:** handle string format for image_url in chat completions ([#2213](https://github.com/Arize-ai/openinference/issues/2213)) ([4d09a7e](https://github.com/Arize-ai/openinference/commit/4d09a7ec101a849ca74e36820caaff519ebe610e))

## [0.1.37](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.36...python-openinference-instrumentation-openai-v0.1.37) (2025-10-07)


### Bug Fixes

* **openai:** update lower bound on openinference-semantic-conventions ([#2279](https://github.com/Arize-ai/openinference/issues/2279)) ([45cfad1](https://github.com/Arize-ai/openinference/commit/45cfad1d27d247b1a58d08f10db6ed5896863c69))

## [0.1.36](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.35...python-openinference-instrumentation-openai-v0.1.36) (2025-10-07)


### Features

* **openai:** standardize completions to indexed attribute format ([#2242](https://github.com/Arize-ai/openinference/issues/2242)) ([478d17a](https://github.com/Arize-ai/openinference/commit/478d17a5433bd6119a8d501899a5eadbd2accccf))

## [0.1.35](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.34...python-openinference-instrumentation-openai-v0.1.35) (2025-10-02)


### Bug Fixes

* **openai:** add tool_id accumulator for resposne ([#2241](https://github.com/Arize-ai/openinference/issues/2241)) ([cb6e1a6](https://github.com/Arize-ai/openinference/commit/cb6e1a6f68a6262b0eb50d045eef002b086288c4))

## [0.1.34](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.33...python-openinference-instrumentation-openai-v0.1.34) (2025-10-01)


### Bug Fixes

* **openai:** handle complex output types in responses API for openai 2 compat ([#2253](https://github.com/Arize-ai/openinference/issues/2253)) ([a209e6a](https://github.com/Arize-ai/openinference/commit/a209e6a1a33b36a497de5cc44d7059a723a75020))

## [0.1.33](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.32...python-openinference-instrumentation-openai-v0.1.33) (2025-09-22)


### Features

* **openai:** align embedding instrumentation with pending spec ([#2210](https://github.com/Arize-ai/openinference/issues/2210)) ([df5b9d5](https://github.com/Arize-ai/openinference/commit/df5b9d5dc080eddc4c91b6cb413eadb59f6c9982))

## [0.1.32](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.31...python-openinference-instrumentation-openai-v0.1.32) (2025-09-08)


### Features

* **openai:** implement image redaction for input values when hide_input_images=True ([#2146](https://github.com/Arize-ai/openinference/issues/2146)) ([fac0604](https://github.com/Arize-ai/openinference/commit/fac0604caeedf0b0332151dfde69f0b51b554652))

## [0.1.31](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.30...python-openinference-instrumentation-openai-v0.1.31) (2025-08-18)


### Features

* openai + openai agent support custom tool calls ([#2080](https://github.com/Arize-ai/openinference/issues/2080)) ([ee8693c](https://github.com/Arize-ai/openinference/commit/ee8693c3325380440e4af4e0df708851c5598c30))

## [0.1.30](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.29...python-openinference-instrumentation-openai-v0.1.30) (2025-05-30)


### Bug Fixes

* CI Failures For OpenAI & OpenAI Agents Follow Up ([#1733](https://github.com/Arize-ai/openinference/issues/1733)) ([ec1e855](https://github.com/Arize-ai/openinference/commit/ec1e8552b40c8a04ee2b3b92073e41e405b95293))

## [0.1.29](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.28...python-openinference-instrumentation-openai-v0.1.29) (2025-05-30)


### Bug Fixes

* CI Failures For OpenAI & OpenAI Agents ([#1725](https://github.com/Arize-ai/openinference/issues/1725)) ([69576ca](https://github.com/Arize-ai/openinference/commit/69576cac4628f7d3b1b36558ad6cf8e4ae65b2d8))

## [0.1.28](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.27...python-openinference-instrumentation-openai-v0.1.28) (2025-05-11)


### Bug Fixes

* ruff formating fix & bump ruff version in dev requirements ([#1600](https://github.com/Arize-ai/openinference/issues/1600)) ([076bb79](https://github.com/Arize-ai/openinference/commit/076bb7966d44fccdb2ab94e6f379ef4ae22c39b1))

## [0.1.27](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.26...python-openinference-instrumentation-openai-v0.1.27) (2025-04-28)


### Bug Fixes

* update lower bound on openinference-semantic-conventions ([#1567](https://github.com/Arize-ai/openinference/issues/1567)) ([c2f428c](https://github.com/Arize-ai/openinference/commit/c2f428c5916c3dd62cf6670358f37111d4f7fd25))

## [0.1.26](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.25...python-openinference-instrumentation-openai-v0.1.26) (2025-04-24)


### Features

* Openai audio + reasoning token counts ([#1547](https://github.com/Arize-ai/openinference/issues/1547)) ([cbae31b](https://github.com/Arize-ai/openinference/commit/cbae31b2838234a3fe388a1501caadd281ac545e))

## [0.1.25](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.24...python-openinference-instrumentation-openai-v0.1.25) (2025-04-16)


### Features

* instrument OpenAI responses API ([#1521](https://github.com/Arize-ai/openinference/issues/1521)) ([64cde2b](https://github.com/Arize-ai/openinference/commit/64cde2b7230bfae3e7f7fb1141708a86ceea6b1a))

## [0.1.24](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.23...python-openinference-instrumentation-openai-v0.1.24) (2025-04-11)


### Bug Fixes

* increased minimum supported version of openinference-instrumentation to 0.1.27 ([#1507](https://github.com/Arize-ai/openinference/issues/1507)) ([a55edfa](https://github.com/Arize-ai/openinference/commit/a55edfa8900c1f36a73385c7d03f91cffadd85c4))

## [0.1.23](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.22...python-openinference-instrumentation-openai-v0.1.23) (2025-04-04)


### Features

* add cached read semantic conventions to openai sdk ([#1485](https://github.com/Arize-ai/openinference/issues/1485)) ([2db5918](https://github.com/Arize-ai/openinference/commit/2db591850259c1ff1fe606151f7f8be1ec1d63a7))

## [0.1.22](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.21...python-openinference-instrumentation-openai-v0.1.22) (2025-03-14)


### Documentation

* fix license to be openinference ([#1353](https://github.com/Arize-ai/openinference/issues/1353)) ([85d435b](https://github.com/Arize-ai/openinference/commit/85d435be3af3de5424494cfbdd654454688b7377))

## [0.1.21](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.20...python-openinference-instrumentation-openai-v0.1.21) (2025-02-18)


### Features

* define openinference_instrumentor entry points for all libraries ([#1290](https://github.com/Arize-ai/openinference/issues/1290)) ([4b69fdc](https://github.com/Arize-ai/openinference/commit/4b69fdc13210048009e51639b01e7c0c9550c9d1))

## [0.1.20](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.19...python-openinference-instrumentation-openai-v0.1.20) (2025-02-11)


### Features

* add entrypoint for use in opentelemetry-instrument ([#1278](https://github.com/Arize-ai/openinference/issues/1278)) ([2106acf](https://github.com/Arize-ai/openinference/commit/2106acfd6648804abe9b95e41a49df26a500435c))

## [0.1.19](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.18...python-openinference-instrumentation-openai-v0.1.19) (2025-02-04)


### Bug Fixes

* support python 3.13 and drop python 3.8 ([#1263](https://github.com/Arize-ai/openinference/issues/1263)) ([5bfaa90](https://github.com/Arize-ai/openinference/commit/5bfaa90d800a8f725b3ac7444d16972ed7821738))

## [0.1.18](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.17...python-openinference-instrumentation-openai-v0.1.18) (2024-11-22)


### Bug Fixes

* add google as provider for openai instrumentor ([#1131](https://github.com/Arize-ai/openinference/issues/1131)) ([3ef4243](https://github.com/Arize-ai/openinference/commit/3ef424304343ede04910512380ef4c0a01638fb0))

## [0.1.17](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.16...python-openinference-instrumentation-openai-v0.1.17) (2024-10-31)


### Bug Fixes

* remove httpx dependency ([#1093](https://github.com/Arize-ai/openinference/issues/1093)) ([41c6557](https://github.com/Arize-ai/openinference/commit/41c655708e954aa362adc7f62f1b98324fb30ce9))

## [0.1.16](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.15...python-openinference-instrumentation-openai-v0.1.16) (2024-10-30)


### Features

* add tool call id to openai instrumentor ([#1090](https://github.com/Arize-ai/openinference/issues/1090)) ([9bbadd2](https://github.com/Arize-ai/openinference/commit/9bbadd23a371b6adb8378bd6f5cbe1e275241804))

## [0.1.15](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.14...python-openinference-instrumentation-openai-v0.1.15) (2024-10-28)


### Features

* **openai:** add llm provider and system attributes ([#1082](https://github.com/Arize-ai/openinference/issues/1082)) ([232c031](https://github.com/Arize-ai/openinference/commit/232c031deea6b81a007447a37db2b0e5eb8ce613))


### Bug Fixes

* increase version lower bound for openinference-instrumentation ([#1012](https://github.com/Arize-ai/openinference/issues/1012)) ([3236d27](https://github.com/Arize-ai/openinference/commit/3236d2733a46b84d693ddb7092209800cde8cc34))


### Documentation

* **openai:** simplify tool calling example ([#1069](https://github.com/Arize-ai/openinference/issues/1069)) ([67da961](https://github.com/Arize-ai/openinference/commit/67da961147ff6ac6892bd6683e4048cad35906a5))

## [0.1.14](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.13...python-openinference-instrumentation-openai-v0.1.14) (2024-08-16)


### Features

* Added tools attribute ([#904](https://github.com/Arize-ai/openinference/issues/904)) ([f1eb980](https://github.com/Arize-ai/openinference/commit/f1eb980a4a91d832c80252b254bf94a273c79031))

## [0.1.13](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.12...python-openinference-instrumentation-openai-v0.1.13) (2024-08-10)


### Documentation

* TraceConfig and context attributes ([#793](https://github.com/Arize-ai/openinference/issues/793)) ([d3808c4](https://github.com/Arize-ai/openinference/commit/d3808c4bea3f6a4c72d3a7ea09b54e78072be6fd))
* update openai readme ([#751](https://github.com/Arize-ai/openinference/issues/751)) ([10f20c2](https://github.com/Arize-ai/openinference/commit/10f20c2dd68f0ee8c90d8e43c0d71b408230dd66))
* update openai readme ([#754](https://github.com/Arize-ai/openinference/issues/754)) ([4b8b967](https://github.com/Arize-ai/openinference/commit/4b8b96799b255d46d95a201dd7188f545c9d1228))

## [0.1.12](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.11...python-openinference-instrumentation-openai-v0.1.12) (2024-08-02)


### Bug Fixes

* set higher lower-bound for OpenInference dependency ([#739](https://github.com/Arize-ai/openinference/issues/739)) ([08f9bef](https://github.com/Arize-ai/openinference/commit/08f9bef9391856b5d4f4dbb69a2c2867fd47bc51))

## [0.1.11](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.10...python-openinference-instrumentation-openai-v0.1.11) (2024-08-01)


### Bug Fixes

* Rename base tracer and masked span ([#693](https://github.com/Arize-ai/openinference/issues/693)) ([861ea4b](https://github.com/Arize-ai/openinference/commit/861ea4ba45cf02a1d0519a7cd2c5c6ca5d74115b))

## [0.1.10](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.9...python-openinference-instrumentation-openai-v0.1.10) (2024-07-31)


### Features

* Move attribute censorship based on config to common instrumentation ([#679](https://github.com/Arize-ai/openinference/issues/679)) ([04f885a](https://github.com/Arize-ai/openinference/commit/04f885a5934af6fe885e7498332785da110cb500))

## [0.1.9](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.8...python-openinference-instrumentation-openai-v0.1.9) (2024-07-30)


### Features

* Add TraceConfig handling  ([#640](https://github.com/Arize-ai/openinference/issues/640)) ([008f956](https://github.com/Arize-ai/openinference/commit/008f956d867fc3effaa0b75019159a15f4709322))

## [0.1.8](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.7...python-openinference-instrumentation-openai-v0.1.8) (2024-07-17)


### Bug Fixes

* **openai:** missing span when stream response is used as context manager ([#591](https://github.com/Arize-ai/openinference/issues/591)) ([ee1fd0e](https://github.com/Arize-ai/openinference/commit/ee1fd0ecfc4616c481a3b81e3e2eebf5858e5d8a))

## [0.1.7](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.6...python-openinference-instrumentation-openai-v0.1.7) (2024-06-27)


### Features

* Add multimodal content arrays to llm messages ([#542](https://github.com/Arize-ai/openinference/issues/542)) ([916040d](https://github.com/Arize-ai/openinference/commit/916040d50bd867c8d9fe34638b2e8b2dfca4d22c))

## [0.1.6](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.5...python-openinference-instrumentation-openai-v0.1.6) (2024-05-21)


### Bug Fixes

* improve openai support for non-ascii characters ([#480](https://github.com/Arize-ai/openinference/issues/480)) ([5b9dd64](https://github.com/Arize-ai/openinference/commit/5b9dd64e4063e5d7ecf357fdba0faa70acaa1a25))

## [0.1.5](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.4...python-openinference-instrumentation-openai-v0.1.5) (2024-05-09)


### Features

* add tool calling support for sync and async chat completions for mistralai instrumentation ([#313](https://github.com/Arize-ai/openinference/issues/313)) ([9889164](https://github.com/Arize-ai/openinference/commit/9889164b4dd815cdb044d6f40a9506a02adf38c2))
* OpenAI instrumentation to capture context attributes ([#415](https://github.com/Arize-ai/openinference/issues/415)) ([8e0cab9](https://github.com/Arize-ai/openinference/commit/8e0cab90c10a4e74270eacca7e0cc9271543fe2a))


### Bug Fixes

* Bump openinference-instrumentation requirement to avoid yanked release ([#426](https://github.com/Arize-ai/openinference/issues/426)) ([71b28f2](https://github.com/Arize-ai/openinference/commit/71b28f29c1331be89e0e82278b16fee2f17a0a9e))


### Documentation

* **openai:** flesh out README ([#290](https://github.com/Arize-ai/openinference/issues/290)) ([70adfae](https://github.com/Arize-ai/openinference/commit/70adfae642e0e0c1f207d237766ef54bec587236))

## [0.1.4](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.3...python-openinference-instrumentation-openai-v0.1.4) (2024-03-13)


### Features

* add support for python 3.12 ([#271](https://github.com/Arize-ai/openinference/issues/271)) ([0556d72](https://github.com/Arize-ai/openinference/commit/0556d72997ef607545488112cde881e8660bf5db))

## [0.1.3](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.2...python-openinference-instrumentation-openai-v0.1.3) (2024-02-24)


### Features

* add status description for openai instrumentor ([#235](https://github.com/Arize-ai/openinference/issues/235)) ([4ff392e](https://github.com/Arize-ai/openinference/commit/4ff392e2a67883b9cdcf87b54e2de4d99e2007b0))


### Bug Fixes

* missing dependency `typing-extensions` ([#220](https://github.com/Arize-ai/openinference/issues/220)) ([5b8e2e0](https://github.com/Arize-ai/openinference/commit/5b8e2e0bc2b5abe48ffbcf3c9ccc38e2e6d33d76))


### Documentation

* Convert READMEs to Markdown ([#227](https://github.com/Arize-ai/openinference/issues/227)) ([e4bcf4b](https://github.com/Arize-ai/openinference/commit/e4bcf4b86f27cc119a77f551811f9142ec6075ce))

## [0.1.2](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.1...python-openinference-instrumentation-openai-v0.1.2) (2024-02-15)


### Bug Fixes

* avoid openai dependency at import time ([#216](https://github.com/Arize-ai/openinference/issues/216)) ([3bfc23c](https://github.com/Arize-ai/openinference/commit/3bfc23c2c41a06262096ae02df04d96fec471e6c))

## [0.1.1](https://github.com/Arize-ai/openinference/compare/python-openinference-instrumentation-openai-v0.1.0...python-openinference-instrumentation-openai-v0.1.1) (2024-02-08)


### Bug Fixes

* **python:** streaming with_raw_response in openai 1.8.0 ([#181](https://github.com/Arize-ai/openinference/issues/181)) ([6c8fcf0](https://github.com/Arize-ai/openinference/commit/6c8fcf0cf10aaacb3db777e906741ea2ea3496ac))

## 0.1.0 (2024-01-11)


### Features

* **python:** openai instrumentator ([#35](https://github.com/Arize-ai/openinference/issues/35)) ([764f781](https://github.com/Arize-ai/openinference/commit/764f781081b8447412e872445716e115f4ef38aa))
