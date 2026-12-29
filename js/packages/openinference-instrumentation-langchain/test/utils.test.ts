import type { Run } from "@langchain/core/tracers/base";
import { diag } from "@opentelemetry/api";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  LLMProvider,
  LLMSystem,
  MimeType,
  OpenInferenceSpanKind,
  RetrievalAttributePostfixes,
  SemanticAttributePrefixes,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import type { LLMMessage } from "../src/types";
import {
  safelyFlattenAttributes,
  safelyFormatFinishReason,
  safelyFormatFunctionCalls,
  safelyFormatInputMessages,
  safelyFormatIO,
  safelyFormatLLMParams,
  safelyFormatLLMProvider,
  safelyFormatMetadata,
  safelyFormatModelName,
  safelyFormatOutputMessages,
  safelyFormatPromptTemplate,
  safelyFormatRetrievalDocuments,
  safelyFormatTokenCounts,
  safelyFormatToolCalls,
  safelyGetOpenInferenceSpanKindFromRunType,
} from "../src/utils";
import { getLangchainMessage, getLangchainRun } from "./fixtures";

describe("safelyFlattenAttributes", () => {
  const testAttributes = {
    input: {
      value: "test",
      mime_type: "application/json",
    },
    llm: {
      token_count: {
        total: 10,
      },
    },
    test: "test value",
  };

  const expectedFlattenedAttributes = {
    "input.value": "test",
    "input.mime_type": "application/json",
    "llm.token_count.total": 10,
    test: "test value",
  };
  it("should flatten attributes with nested objects", () => {
    const result = safelyFlattenAttributes(testAttributes);
    expect(result).toEqual(expectedFlattenedAttributes);
  });

  it("should flatten attributes with nested arrays", () => {
    const result = safelyFlattenAttributes({
      ...testAttributes,
      list: ["1", "2"],
      listOfObjects: [{ key: "value" }, { key: "value2" }],
    });
    expect(result).toEqual({
      ...expectedFlattenedAttributes,
      "list.0": "1",
      "list.1": "2",
      "listOfObjects.0.key": "value",
      "listOfObjects.1.key": "value2",
    });
  });
  it("should ignore null and undefined values", () => {
    const result = safelyFlattenAttributes({
      ...testAttributes,
      nullValue: null,
      undefinedValue: undefined,
    });
    expect(result).toEqual(expectedFlattenedAttributes);
  });
});

describe("getOpenInferenceSpanKindFromRunType", () => {
  it("should return OpenInferenceSpanKind.AGENT when runType includes 'AGENT'", () => {
    const runType = "agent";
    const result = safelyGetOpenInferenceSpanKindFromRunType(runType);
    expect(result).toBe(OpenInferenceSpanKind.AGENT);
  });

  it("should return the corresponding OpenInferenceSpanKind value when runType is a valid key", () => {
    const runType = "LLM";
    const result = safelyGetOpenInferenceSpanKindFromRunType(runType);
    expect(result).toBe(OpenInferenceSpanKind.LLM);
  });

  it("should be case-insensitive", () => {
    const runType = "reTrIeVeR";
    const result = safelyGetOpenInferenceSpanKindFromRunType(runType);
    expect(result).toBe(OpenInferenceSpanKind.RETRIEVER);
  });

  it("should return 'UNKNOWN' when runType is not recognized", () => {
    const runType = "test";
    const result = safelyGetOpenInferenceSpanKindFromRunType(runType);
    expect(result).toBe(OpenInferenceSpanKind.CHAIN);
  });
});
describe("formatIO", () => {
  const testInput = {
    value: "test input",
    metadata: "test input metadata",
  };
  const testOutput = {
    value: "test input",
    metadata: "test input metadata",
  };

  it("should return an empty object when output is undefined", () => {
    expect(safelyFormatIO({ io: undefined, ioType: "output" })).toEqual({});
  });

  it("should return the formatted the stringified IO when given an object with more than one key", () => {
    const inputResult = safelyFormatIO({ io: testInput, ioType: "input" });
    expect(inputResult).toEqual({
      [SemanticConventions.INPUT_VALUE]: JSON.stringify(testInput),
      [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
    });
    const outputResult = safelyFormatIO({ io: testOutput, ioType: "output" });
    expect(outputResult).toEqual({
      [SemanticConventions.OUTPUT_VALUE]: JSON.stringify(testOutput),
      [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
    });
  });
  it("should return the io value as TEXT type when there is only one value in the io", () => {
    const simpleInput = {
      value: "input",
    };
    const simpleOutput = {
      value: "output",
    };
    const inputResult = safelyFormatIO({ io: simpleInput, ioType: "input" });
    expect(inputResult).toEqual({
      [SemanticConventions.INPUT_VALUE]: "input",
      [SemanticConventions.INPUT_MIME_TYPE]: MimeType.TEXT,
    });

    const outputResult = safelyFormatIO({ io: simpleOutput, ioType: "output" });
    expect(outputResult).toEqual({
      [SemanticConventions.OUTPUT_VALUE]: "output",
      [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.TEXT,
    });
  });
});

describe("formatMessages", () => {
  const testMessages = [
    [
      getLangchainMessage({
        lc_id: ["test ignore", "system"],
        lc_kwargs: { content: "system message" },
      }),
      getLangchainMessage(),
    ],
  ];
  const expectedMessages: LLMMessage[] = [
    {
      "message.content": "system message",
      "message.role": "system",
    },
    {
      "message.content": "hello, this is a test",
      "message.role": "user",
    },
  ];
  describe("formatInputMessages", () => {
    it("should return null if input messages is an empty array", () => {
      const result = safelyFormatInputMessages({
        messages: [],
      });
      expect(result).toBeNull();
    });

    it("should return null if the first set of messages is not an array", () => {
      const result = safelyFormatInputMessages({
        messages: [{}],
      });
      expect(result).toBeNull();
    });

    it("should parse and return the input messages if they are valid", () => {
      const result = safelyFormatInputMessages({
        messages: testMessages,
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: expectedMessages,
      });
    });

    it("should record content blocks as message contents", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_kwargs: {
                content: [
                  { type: "text", text: "what is in this image?" },
                  {
                    type: "image_url",
                    image_url: { url: "data:image/png;base64,abc123" },
                  },
                ],
                additional_kwargs: {},
              },
            }),
            getLangchainMessage({
              lc_kwargs: {
                content: "plain string",
                additional_kwargs: {},
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "user",
            [SemanticConventions.MESSAGE_CONTENTS]: [
              {
                [SemanticConventions.MESSAGE_CONTENT_TYPE]: "text",
                [SemanticConventions.MESSAGE_CONTENT_TEXT]: "what is in this image?",
              },
              {
                [SemanticConventions.MESSAGE_CONTENT_TYPE]: "image",
                [SemanticConventions.MESSAGE_CONTENT_IMAGE]: {
                  [SemanticConventions.IMAGE_URL]: "data:image/png;base64,abc123",
                },
              },
            ],
          },
          {
            [SemanticConventions.MESSAGE_ROLE]: "user",
            [SemanticConventions.MESSAGE_CONTENT]: "plain string",
          },
        ],
      });
    });

    it("should record langchain standard image blocks and skip unknown blocks", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_kwargs: {
                content: [
                  "a bare string block",
                  { type: "image", url: "https://example.com/cat.png" },
                  { type: "image", source_type: "url", url: "https://example.com/dog.png" },
                  { type: "image", mimeType: "image/jpeg", data: "abc123" },
                  { type: "image", source_type: "base64", mime_type: "image/gif", data: "def456" },
                  { type: "image_url", image_url: "https://example.com/plain.png" },
                  { type: "image" },
                  { type: "audio", url: "https://example.com/audio.mp3" },
                  42,
                ],
                additional_kwargs: {},
              },
            }),
          ],
        ],
      });
      const image = (url: string) => ({
        [SemanticConventions.MESSAGE_CONTENT_TYPE]: "image",
        [SemanticConventions.MESSAGE_CONTENT_IMAGE]: {
          [SemanticConventions.IMAGE_URL]: url,
        },
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "user",
            [SemanticConventions.MESSAGE_CONTENTS]: [
              {
                [SemanticConventions.MESSAGE_CONTENT_TYPE]: "text",
                [SemanticConventions.MESSAGE_CONTENT_TEXT]: "a bare string block",
              },
              image("https://example.com/cat.png"),
              image("https://example.com/dog.png"),
              image("data:image/jpeg;base64,abc123"),
              image("data:image/gif;base64,def456"),
              image("https://example.com/plain.png"),
            ],
          },
        ],
      });
    });

    it("should not record message contents when every block is unknown", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_kwargs: {
                content: [{ type: "audio", url: "https://example.com/audio.mp3" }],
                additional_kwargs: {},
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [{ [SemanticConventions.MESSAGE_ROLE]: "user" }],
      });
    });

    it("should ignore non-object messages and return the valid ones", () => {
      const result = safelyFormatInputMessages({
        messages: [[...testMessages[0], "invalid message"]],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: expectedMessages,
      });
    });

    it("should parse add tool call information", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            ...testMessages[0],
            getLangchainMessage({
              lc_kwargs: {
                additional_kwargs: {
                  tool_calls: [
                    {
                      function: {
                        name: "test-tool",
                        arguments: "my_arg: 'test'",
                      },
                    },
                    {
                      function: {
                        name: "test-tool-2",
                        arguments: "my_arg_2: 1",
                      },
                    },
                  ],
                },
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          ...expectedMessages,
          {
            "message.role": "user",
            "message.tool_calls": [
              {
                "tool_call.function.arguments": "my_arg: 'test'",
                "tool_call.function.name": "test-tool",
              },
              {
                "tool_call.function.arguments": "my_arg_2: 1",
                "tool_call.function.name": "test-tool-2",
              },
            ],
          },
        ],
      });
    });

    it("should record tool_call.id from additional_kwargs.tool_calls without duplicating standard tool_calls", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_id: ["langchain_core", "messages", "AIMessage"],
              lc_kwargs: {
                content: "",
                additional_kwargs: {
                  tool_calls: [
                    {
                      id: "call_openai_1",
                      type: "function",
                      function: {
                        name: "get_weather",
                        arguments: '{"city":"NYC"}',
                      },
                    },
                  ],
                },
                tool_calls: [
                  {
                    id: "call_openai_1",
                    name: "get_weather",
                    args: { city: "NYC" },
                    type: "tool_call",
                  },
                ],
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "assistant",
            [SemanticConventions.MESSAGE_CONTENT]: "",
            [SemanticConventions.MESSAGE_TOOL_CALLS]: [
              {
                [SemanticConventions.TOOL_CALL_ID]: "call_openai_1",
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "get_weather",
                [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: '{"city":"NYC"}',
              },
            ],
          },
        ],
      });
    });

    it("should record standard tool_calls when additional_kwargs is absent or lacks tool_calls", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_id: ["langchain_core", "messages", "AIMessage"],
              lc_kwargs: {
                content: "",
                tool_calls: [
                  {
                    id: "toolu_1",
                    name: "get_weather",
                    args: { city: "Rome" },
                    type: "tool_call",
                  },
                  {
                    name: "get_time",
                    args: {},
                    type: "tool_call",
                  },
                ],
              },
            }),
            getLangchainMessage({
              lc_id: ["langchain_core", "messages", "AIMessage"],
              lc_kwargs: {
                content: "",
                additional_kwargs: {
                  tool_calls: [],
                },
                tool_calls: [
                  {
                    id: "tooluse_1",
                    name: "lookup_order",
                    args: '{"orderId":42}',
                    type: "tool_call",
                  },
                ],
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "assistant",
            [SemanticConventions.MESSAGE_CONTENT]: "",
            [SemanticConventions.MESSAGE_TOOL_CALLS]: [
              {
                [SemanticConventions.TOOL_CALL_ID]: "toolu_1",
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "get_weather",
                [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: '{"city":"Rome"}',
              },
              {
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "get_time",
                [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: "{}",
              },
            ],
          },
          {
            [SemanticConventions.MESSAGE_ROLE]: "assistant",
            [SemanticConventions.MESSAGE_CONTENT]: "",
            [SemanticConventions.MESSAGE_TOOL_CALLS]: [
              {
                [SemanticConventions.TOOL_CALL_ID]: "tooluse_1",
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "lookup_order",
                [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: '{"orderId":42}',
              },
            ],
          },
        ],
      });
    });

    it("should omit message.tool_calls when standard tool_calls is empty", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_id: ["langchain_core", "messages", "AIMessage"],
              lc_kwargs: {
                content: "Just text",
                additional_kwargs: {},
                tool_calls: [],
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "assistant",
            [SemanticConventions.MESSAGE_CONTENT]: "Just text",
          },
        ],
      });
    });

    it("should skip malformed entries in additional_kwargs.tool_calls without dropping messages", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_id: ["langchain_core", "messages", "AIMessage"],
              lc_kwargs: {
                content: "",
                additional_kwargs: {
                  tool_calls: [
                    null,
                    { id: "call_missing_fn", type: "function" },
                    {
                      id: "call_valid",
                      type: "function",
                      function: {
                        name: "get_weather",
                        arguments: '{"city":"Paris"}',
                      },
                    },
                  ],
                },
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "assistant",
            [SemanticConventions.MESSAGE_CONTENT]: "",
            [SemanticConventions.MESSAGE_TOOL_CALLS]: [
              {
                [SemanticConventions.TOOL_CALL_ID]: "call_valid",
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "get_weather",
                [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: '{"city":"Paris"}',
              },
            ],
          },
        ],
      });
    });

    it("should record tool_call_id from a ToolMessage as message.tool_call_id", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            getLangchainMessage({
              lc_id: ["langchain_core", "messages", "ToolMessage"],
              lc_kwargs: {
                content: "sunny",
                tool_call_id: "toolu_1",
              },
            }),
            getLangchainMessage({
              lc_id: ["langchain_core", "messages", "ToolMessage"],
              lc_kwargs: {
                content: "cloudy",
                tool_call_id: "",
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "tool",
            [SemanticConventions.MESSAGE_CONTENT]: "sunny",
            [SemanticConventions.MESSAGE_TOOL_CALL_ID]: "toolu_1",
          },
          {
            [SemanticConventions.MESSAGE_ROLE]: "tool",
            [SemanticConventions.MESSAGE_CONTENT]: "cloudy",
          },
        ],
      });
    });

    it("should handle unserializable standard tool_call args without dropping the tool call", () => {
      const diagSpy = vi.spyOn(diag, "warn").mockImplementation(() => {});
      const result = safelyFormatOutputMessages({
        generations: [
          [
            {
              message: getLangchainMessage({
                lc_id: ["langchain_core", "messages", "AIMessage"],
                lc_kwargs: {
                  content: "",
                  additional_kwargs: {},
                  tool_calls: [
                    {
                      id: "toolu_bigint",
                      name: "get_weather",
                      args: { count: BigInt(1) },
                      type: "tool_call",
                    },
                  ],
                },
              }),
            },
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_OUTPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "assistant",
            [SemanticConventions.MESSAGE_CONTENT]: "",
            [SemanticConventions.MESSAGE_TOOL_CALLS]: [
              {
                [SemanticConventions.TOOL_CALL_ID]: "toolu_bigint",
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "get_weather",
              },
            ],
          },
        ],
      });
      expect(diagSpy).toHaveBeenCalled();
      diagSpy.mockRestore();
    });

    it("should fall back to standard tool_calls when additional_kwargs.tool_calls is only partially parseable", () => {
      const result = safelyFormatOutputMessages({
        generations: [
          [
            {
              message: getLangchainMessage({
                lc_id: ["langchain_core", "messages", "AIMessage"],
                lc_kwargs: {
                  content: "",
                  additional_kwargs: {
                    tool_calls: [
                      {
                        id: "call_fn_1",
                        type: "function",
                        function: {
                          name: "get_weather",
                          arguments: '{"city":"Paris"}',
                        },
                      },
                      {
                        id: "call_custom_1",
                        type: "custom",
                        custom: {
                          name: "sql_exec",
                          input: "SELECT 1",
                        },
                      },
                    ],
                  },
                  tool_calls: [
                    {
                      id: "call_fn_1",
                      name: "get_weather",
                      args: { city: "Paris" },
                      type: "tool_call",
                    },
                    {
                      id: "call_custom_1",
                      name: "sql_exec",
                      args: { input: "SELECT 1" },
                      type: "tool_call",
                    },
                  ],
                },
              }),
            },
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_OUTPUT_MESSAGES]: [
          {
            [SemanticConventions.MESSAGE_ROLE]: "assistant",
            [SemanticConventions.MESSAGE_CONTENT]: "",
            [SemanticConventions.MESSAGE_TOOL_CALLS]: [
              {
                [SemanticConventions.TOOL_CALL_ID]: "call_fn_1",
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "get_weather",
                [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: '{"city":"Paris"}',
              },
              {
                [SemanticConventions.TOOL_CALL_ID]: "call_custom_1",
                [SemanticConventions.TOOL_CALL_FUNCTION_NAME]: "sql_exec",
                [SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON]: '{"input":"SELECT 1"}',
              },
            ],
          },
        ],
      });
    });
    it("should parse add function call information", () => {
      const result = safelyFormatInputMessages({
        messages: [
          [
            ...testMessages[0],
            getLangchainMessage({
              lc_kwargs: {
                additional_kwargs: {
                  function_call: {
                    name: "test-function",
                    args: "my_arg: 'test'",
                  },
                },
              },
            }),
          ],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_INPUT_MESSAGES]: [
          ...expectedMessages,
          {
            "message.role": "user",
            "message.function_call_arguments_json": "my_arg: 'test'",
            "message.function_call_name": "test-function",
          },
        ],
      });
    });
  });

  describe("formatOutputMessages", () => {
    const testOutputMessages = [testMessages[0].map((message) => ({ message }))];
    it("should return null if generations is an empty array", () => {
      const result = safelyFormatOutputMessages({
        generations: [],
      });
      expect(result).toBeNull();
    });

    it("should return null if the first set of generations is not an array", () => {
      const result = safelyFormatOutputMessages({
        generations: [{}],
      });
      expect(result).toBeNull();
    });

    it("should parse and return the generations if they are valid", () => {
      const result = safelyFormatOutputMessages({
        generations: testOutputMessages,
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_OUTPUT_MESSAGES]: expectedMessages,
      });
    });

    it("should ignore non-object messages and return the valid ones", () => {
      const result = safelyFormatOutputMessages({
        generations: [
          [...testOutputMessages[0], "invalid message", { notGeneration: getLangchainMessage() }],
        ],
      });
      expect(result).toEqual({
        [SemanticConventions.LLM_OUTPUT_MESSAGES]: expectedMessages,
      });
    });
  });
});

describe("formatRetrievalDocuments", () => {
  const runOutputDocuments = [{ pageContent: "doc1" }, { pageContent: "doc2" }];

  const expectedOpenInferenceRetrievalDocuments = {
    [`${SemanticAttributePrefixes.retrieval}.${RetrievalAttributePostfixes.documents}`]: [
      {
        [SemanticConventions.DOCUMENT_CONTENT]: "doc1",
      },
      {
        [SemanticConventions.DOCUMENT_CONTENT]: "doc2",
      },
    ],
  };
  it("should return null if run_type is not 'retriever'", () => {
    const result = safelyFormatRetrievalDocuments(getLangchainRun());
    expect(result).toBeNull();
  });

  it("should return null if outputs is not an object", () => {
    const result = safelyFormatRetrievalDocuments(getLangchainRun({ run_type: "retriever" }));
    expect(result).toBeNull();
  });

  it("should return null if outputs.documents is not an array", () => {
    const result = safelyFormatRetrievalDocuments(
      getLangchainRun({
        run_type: "retriever",
        outputs: { documents: "not an array" },
      }),
    );
    expect(result).toBeNull();
  });

  it("should return an object with parsed documents if outputs.documents is an array", () => {
    const result = safelyFormatRetrievalDocuments(
      getLangchainRun({
        run_type: "retriever",
        outputs: { documents: runOutputDocuments },
      }),
    );
    expect(result).toEqual(expectedOpenInferenceRetrievalDocuments);
  });
  it("should filter out non object documents", () => {
    const result = safelyFormatRetrievalDocuments(
      getLangchainRun({
        run_type: "retriever",
        outputs: {
          documents: [...runOutputDocuments, "not an object"],
        },
      }),
    );
    expect(result).toEqual(expectedOpenInferenceRetrievalDocuments);
  });

  it("should add document metadata", () => {
    const result = safelyFormatRetrievalDocuments(
      getLangchainRun({
        run_type: "retriever",
        outputs: {
          documents: [{ pageContent: "doc1", metadata: { key: "value" } }],
        },
      }),
    );
    expect(result).toEqual({
      [`${SemanticAttributePrefixes.retrieval}.${RetrievalAttributePostfixes.documents}`]: [
        {
          [SemanticConventions.DOCUMENT_CONTENT]: "doc1",
          [SemanticConventions.DOCUMENT_METADATA]: JSON.stringify({
            key: "value",
          }),
        },
      ],
    });
  });
});
describe("formatLLMParams", () => {
  afterEach(() => {
    vi.clearAllMocks();
    vi.restoreAllMocks();
  });
  it("should return null if runExtra is not an object or runExtra.invocation_params is not an object", () => {
    expect(safelyFormatLLMParams(undefined)).toBeNull();
    expect(safelyFormatLLMParams({ test: "test" })).toBeNull();
    expect(safelyFormatLLMParams([])).toBeNull();
  });

  it("should swallow errors stringifying invocation params", () => {
    const diagMock = vi.spyOn(diag, "warn");
    const runExtra = getLangchainRun({
      extra: { invocation_params: { badKey: BigInt(1), model_name: "gpt-4" } },
    }).extra;
    const result = safelyFormatLLMParams(runExtra);
    expect(result).toStrictEqual({
      [SemanticConventions.LLM_INVOCATION_PARAMETERS]: undefined,
    });
    expect(diagMock).toHaveBeenCalledWith(
      "OpenInference-LangChain: error processing langchain run, falling back to null. Error stringifying JSON. TypeError: Do not know how to serialize a BigInt",
    );
  });

  it("should return the formatted LLMParameterAttributes object", () => {
    const runExtra = {
      invocation_params: {
        model_name: "test",
      },
    };
    const expectedParams = {
      [SemanticConventions.LLM_INVOCATION_PARAMETERS]: JSON.stringify(runExtra.invocation_params),
    };
    const result = safelyFormatLLMParams(runExtra);
    expect(result).toEqual(expectedParams);
  });

  it("should return null if invocation_params is missing", () => {
    const runExtra = {};
    const result = safelyFormatLLMParams(runExtra);
    expect(result).toBeNull();
  });
});

describe("formatModelName", () => {
  const getModelName = (run: Partial<Run>) =>
    safelyFormatModelName(getLangchainRun(run))?.[SemanticConventions.LLM_MODEL_NAME];

  it("should return null if no model name is reported", () => {
    expect(safelyFormatModelName(getLangchainRun({ extra: {} }))).toBeNull();
    expect(safelyFormatModelName(getLangchainRun({ extra: undefined }))).toBeNull();
  });

  it("should use the invocation params' 'model_name', then 'model'", () => {
    expect(getModelName({ extra: { invocation_params: { model_name: "a", model: "b" } } })).toBe(
      "a",
    );
    expect(getModelName({ extra: { invocation_params: { model: "b" } } })).toBe("b");
  });

  it("should prefer the 'ls_model_name' metadata over the invocation params, like Python", () => {
    expect(
      getModelName({
        extra: {
          invocation_params: { model: "deployment" },
          metadata: { ls_model_name: "gpt-4o" },
        },
      }),
    ).toBe("gpt-4o");
  });

  it("should use the 'ls_model_name' metadata without invocation params", () => {
    expect(getModelName({ extra: { metadata: { ls_model_name: "gemini-2.5-flash" } } })).toBe(
      "gemini-2.5-flash",
    );
  });

  it("should prefer the model reported in llmOutput over everything else, like Python", () => {
    expect(
      getModelName({
        outputs: { generations: [], llmOutput: { model: "claude-sonnet-4-5-20250929" } },
        extra: {
          invocation_params: { model: "claude-sonnet-4-5" },
          metadata: { ls_model_name: "claude-sonnet-4-5" },
        },
      }),
    ).toBe("claude-sonnet-4-5-20250929");
  });

  it("should skip blank and non-string model names", () => {
    expect(
      getModelName({
        outputs: { llmOutput: { model_name: " ", model: 1 } },
        extra: { invocation_params: { model: "test" }, metadata: { ls_model_name: "" } },
      }),
    ).toBe("test");
    expect(getModelName({ extra: { metadata: { ls_model_name: " " } } })).toBeUndefined();
  });

  it("should trim model names", () => {
    expect(getModelName({ extra: { metadata: { ls_model_name: " gpt-4o " } } })).toBe("gpt-4o");
  });
});

describe("formatLLMProvider", () => {
  it("should return null without an 'ls_provider'", () => {
    expect(safelyFormatLLMProvider(undefined)).toBeNull();
    expect(safelyFormatLLMProvider({ metadata: {} })).toBeNull();
    expect(safelyFormatLLMProvider({ metadata: { ls_provider: 1 } })).toBeNull();
    expect(safelyFormatLLMProvider({ metadata: { ls_provider: " " } })).toBeNull();
  });

  it.each([
    ["openai", LLMProvider.OPENAI, LLMSystem.OPENAI],
    ["azure", LLMProvider.AZURE, LLMSystem.OPENAI],
    ["anthropic", LLMProvider.ANTHROPIC, LLMSystem.ANTHROPIC],
    ["google_genai", LLMProvider.GOOGLE, LLMSystem.VERTEXAI],
    ["google_vertexai", LLMProvider.GOOGLE, LLMSystem.VERTEXAI],
    ["mistral", LLMProvider.MISTRALAI, LLMSystem.MISTRALAI],
    ["groq", LLMProvider.GROQ, LLMSystem.OPENAI],
    ["amazon_bedrock", LLMProvider.AWS, undefined],
    ["xai", LLMProvider.XAI, undefined],
    ["watsonx", LLMProvider.IBM, undefined],
    ["ibm", LLMProvider.IBM, undefined],
    ["OpenAI", LLMProvider.OPENAI, LLMSystem.OPENAI],
    ["SomeNewProvider", "somenewprovider", undefined],
  ])("should map the 'ls_provider' %s", (lsProvider, provider, system) => {
    expect(safelyFormatLLMProvider({ metadata: { ls_provider: lsProvider } })).toStrictEqual({
      [SemanticConventions.LLM_PROVIDER]: provider,
      ...(system != null && { [SemanticConventions.LLM_SYSTEM]: system }),
    });
  });
});

describe("formatPromptTemplate", () => {
  it("should return null if run type is not 'prompt'", () => {
    const result = safelyFormatPromptTemplate(getLangchainRun());
    expect(result).toBeNull();
  });

  it("should return the run input as prompt template variables for a prompt run", () => {
    const promptRun = getLangchainRun({
      run_type: "prompt",
      inputs: { test: "test value" },
    });
    const result = safelyFormatPromptTemplate(promptRun);
    expect(result).toEqual({
      [SemanticConventions.PROMPT_TEMPLATE_VARIABLES]: JSON.stringify(promptRun.inputs),
    });
  });

  it("should not return the template from the runs serialized field if it the path to the template has the wrong type", () => {
    const promptRun = getLangchainRun({
      run_type: "prompt",
      inputs: { test: "test value" },
      serialized: {
        kwargs: {
          messages: [
            {
              prompt: {
                template: "my template",
              },
            },
          ],
        },
      },
    });
    const result = safelyFormatPromptTemplate(promptRun);
    expect(result).toEqual({
      [SemanticConventions.PROMPT_TEMPLATE_VARIABLES]: JSON.stringify(promptRun.inputs),
      [SemanticConventions.PROMPT_TEMPLATE_TEMPLATE]: "my template",
    });
  });

  it("should not return the template from the runs serialized field if it the path to the template has the wrong type", () => {
    const promptRun = getLangchainRun({
      run_type: "prompt",
      inputs: { test: "test value" },
      serialized: {
        kwargs: {
          messages: [
            {
              prompt: "my template",
            },
          ],
        },
      },
    });
    const result = safelyFormatPromptTemplate(promptRun);
    expect(result).toEqual({
      [SemanticConventions.PROMPT_TEMPLATE_VARIABLES]: JSON.stringify(promptRun.inputs),
    });
  });
});

describe("formatTokenCounts", () => {
  it("should return null if outputs is undefined", () => {
    const result = safelyFormatTokenCounts(undefined);
    expect(result).toBeNull();
  });

  it("should return null if llmOutput or tokenUsage is not an object", () => {
    const outputs = {
      llmOutput: null,
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toBeNull();
  });

  it("should return the token counts if llmOutput and tokenUsage are valid", () => {
    const outputs = {
      llmOutput: {
        tokenUsage: {
          completionTokens: 10,
          promptTokens: 20,
          totalTokens: 30,
        },
      },
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 30,
    });
  });

  it("should return null if llmOutput or tokenUsage are missing", () => {
    const outputs = {
      llmOutput: {},
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toBeNull();
  });

  it("should only add numeric token values", () => {
    const outputs = {
      llmOutput: {
        tokenUsage: {
          completionTokens: 10,
          promptTokens: 20,
          totalTokens: "wrong",
        },
      },
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
    });
  });

  it("should add estimated token counts if actual usage is not present", () => {
    const outputs = {
      llmOutput: {
        estimatedTokenUsage: {
          completionTokens: 10,
          promptTokens: 20,
          totalTokens: 30,
        },
      },
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 30,
    });
  });

  it("should add token counts from generations message usage metadata if present", () => {
    const outputs = {
      generations: [
        [
          {
            message: {
              usage_metadata: {
                input_tokens: 20,
                output_tokens: 10,
                total_tokens: 30,
              },
            },
          },
        ],
      ],
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 30,
    });
  });

  it("should add cache read and cache write counts from input token details", () => {
    const outputs = {
      generations: [
        [
          {
            message: {
              usage_metadata: {
                input_tokens: 20,
                output_tokens: 10,
                total_tokens: 30,
                input_token_details: {
                  cache_read: 3,
                  cache_creation: 5,
                },
              },
            },
          },
        ],
      ],
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 30,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]: 3,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]: 5,
    });
  });

  it("should omit zero cache read and cache write counts from input token details", () => {
    const outputs = {
      generations: [
        [
          {
            message: {
              usage_metadata: {
                input_tokens: 20,
                output_tokens: 10,
                total_tokens: 30,
                input_token_details: {
                  cache_read: 0,
                  cache_creation: 0,
                },
              },
            },
          },
        ],
      ],
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 30,
    });
  });

  it("should omit cache counts when input token details are absent", () => {
    const outputs = {
      generations: [
        [
          {
            message: {
              usage_metadata: {
                input_tokens: 20,
                output_tokens: 10,
                total_tokens: 30,
              },
            },
          },
        ],
      ],
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 30,
    });
  });

  it("should add token counts from llmOutput.usage if present adding together input and output tokens if total tokens is not present", () => {
    const outputs = {
      llmOutput: {
        usage: {
          input_tokens: 20,
          output_tokens: 10,
        },
      },
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 30,
    });
  });

  it("should add token counts from llmOutput.usage if present using total_tokens if present", () => {
    const outputs = {
      llmOutput: {
        usage: {
          input_tokens: 20,
          output_tokens: 10,
          // incorrect total tokens to show that this number is prioritized over addition
          total_tokens: 35,
        },
      },
    };
    const result = safelyFormatTokenCounts(outputs);
    expect(result).toEqual({
      [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
      [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 20,
      [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 35,
    });
  });
});

describe("formatFinishReason", () => {
  it("should return null when the first generation is missing", () => {
    expect(safelyFormatFinishReason(undefined)).toBeNull();
    expect(safelyFormatFinishReason({ generations: [] })).toBeNull();
  });

  it.each([
    ["finish_reason", "stop"],
    ["stop_reason", "end_turn"],
    ["finishReason", "length"],
    ["stopReason", "tool_use"],
  ])("should extract %s from generationInfo", (key, value) => {
    const result = safelyFormatFinishReason({
      generations: [[{ generationInfo: { [key]: value } }]],
    });

    expect(result).toEqual({
      [SemanticConventions.LLM_FINISH_REASON]: value,
    });
  });

  it("should fall back to response_metadata for streamed generations", () => {
    const result = safelyFormatFinishReason({
      generations: [
        [
          {
            message: {
              response_metadata: { finish_reason: "stop" },
            },
          },
        ],
      ],
    });

    expect(result).toEqual({
      [SemanticConventions.LLM_FINISH_REASON]: "stop",
    });
  });

  it("should prefer generationInfo over response_metadata", () => {
    const result = safelyFormatFinishReason({
      generations: [
        [
          {
            generationInfo: { finish_reason: "length" },
            message: {
              response_metadata: { finish_reason: "stop" },
            },
          },
        ],
      ],
    });

    expect(result).toEqual({
      [SemanticConventions.LLM_FINISH_REASON]: "length",
    });
  });

  it("should read response_metadata from serialized message kwargs", () => {
    const result = safelyFormatFinishReason({
      generations: [
        [
          {
            message: {
              lc_kwargs: {
                response_metadata: { stop_reason: "end_turn" },
              },
            },
          },
        ],
      ],
    });

    expect(result).toEqual({
      [SemanticConventions.LLM_FINISH_REASON]: "end_turn",
    });
  });
});

describe("formatFunctionCalls", () => {
  it("should return null if outputs is empty", () => {
    const result = safelyFormatFunctionCalls(undefined);
    expect(result).toBeNull();
  });

  it("should return null if the first output generation is not an object or does not have a message property", () => {
    const runWithInvalidGeneration = getLangchainRun({
      outputs: {
        generations: ["invalid generation"],
      },
    });
    const result = safelyFormatFunctionCalls(runWithInvalidGeneration.outputs);
    expect(result).toBeNull();

    const runWithInvalidMessage = getLangchainRun({
      outputs: {
        generations: [{ test: "invalid message" }],
      },
    });

    const resultWithNoMessage = safelyFormatFunctionCalls(runWithInvalidMessage.outputs);
    expect(resultWithNoMessage).toBeNull();
  });

  it("should return null if additional_kwargs or function_call is not an object", () => {
    const runWithInvalidKwargs = getLangchainRun({
      outputs: {
        generations: [
          {
            message: {
              additional_kwargs: "invalid",
            },
          },
        ],
      },
    });
    const result = safelyFormatFunctionCalls(runWithInvalidKwargs.outputs);
    expect(result).toBeNull();

    const runWithInvalidFunctionCall = getLangchainRun({
      outputs: {
        generations: [
          {
            message: {
              additional_kwargs: {
                function_call: "invalid",
              },
            },
          },
        ],
      },
    });
    const resultWithInvalidFunctionCall = safelyFormatFunctionCalls(
      runWithInvalidFunctionCall.outputs,
    );

    expect(resultWithInvalidFunctionCall).toBeNull();
  });
});

it("should return the formatted function call if it is valid", () => {
  const validRun = getLangchainRun({
    outputs: {
      generations: [
        [
          {
            message: {
              additional_kwargs: {
                function_call: {
                  name: "test-function",
                  args: "my_arg: 'test'",
                },
              },
            },
          },
        ],
      ],
    },
  });
  const result = safelyFormatFunctionCalls(validRun.outputs);
  expect(result).toEqual({
    [SemanticConventions.LLM_FUNCTION_CALL]: JSON.stringify({
      name: "test-function",
      args: "my_arg: 'test'",
    }),
  });
});
describe("formatToolCalls", () => {
  it("should return null if the normalized run type is not 'tool'", () => {
    const run = getLangchainRun();
    const result = safelyFormatToolCalls(run);
    expect(result).toBeNull();
  });

  it("should get tool name from run name if not present in serialized field", () => {
    const run = getLangchainRun({ run_type: "tool", name: "test_tool" });
    const result = safelyFormatToolCalls(run);
    expect(result).toEqual({
      [SemanticConventions.TOOL_NAME]: "test_tool",
    });
  });

  it("should return the tool attributes with the serialized name and description if available", () => {
    const run = getLangchainRun({
      run_type: "tool",
      name: "Test Run",
      serialized: {
        name: "my_tools_name",
        description: "my tools description",
      },
    });
    const result = safelyFormatToolCalls(run);
    expect(result).toEqual({
      [SemanticConventions.TOOL_NAME]: "my_tools_name",
      [SemanticConventions.TOOL_DESCRIPTION]: "my tools description",
    });
  });

  it("should not return name or description if they are not strings", () => {
    const run = getLangchainRun({
      run_type: "tool",
      name: "test_tool",
      serialized: {
        name: 1,
        description: 1,
      },
    });
    const result = safelyFormatToolCalls(run);
    expect(result).toEqual({
      [SemanticConventions.TOOL_NAME]: "test_tool",
    });
  });
});

describe("formatMetadata", () => {
  it("should return null if run.extra or run.extra.metadata is not an object", () => {
    const run1 = getLangchainRun();
    const run2 = getLangchainRun({ extra: { metadata: null } });
    const run3 = getLangchainRun({ extra: { metadata: "invalid" } });

    expect(safelyFormatMetadata(run1)).toBeNull();
    expect(safelyFormatMetadata(run2)).toBeNull();
    expect(safelyFormatMetadata(run3)).toBeNull();
  });

  it("should return the formatted metadata if run.extra.metadata is an object", () => {
    const run = getLangchainRun({ extra: { metadata: { key: "value" } } });
    const expected = { metadata: JSON.stringify({ key: "value" }) };

    expect(safelyFormatMetadata(run)).toEqual(expected);
  });
});
