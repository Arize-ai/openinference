import { createStuffDocumentsChain } from "@langchain/classic/chains/combine_documents";
import { createRetrievalChain } from "@langchain/classic/chains/retrieval";
import { RecursiveCharacterTextSplitter } from "@langchain/classic/text_splitter";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import * as CallbackManager from "@langchain/core/callbacks/manager";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import "dotenv/config";
import { trace } from "@opentelemetry/api";
import { context } from "@opentelemetry/api";
import { registerInstrumentations } from "@opentelemetry/instrumentation";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { tool } from "langchain";
import { http, HttpResponse } from "msw";
import { setupServer } from "msw/node";

import { OITracer, setAttributes, setSession } from "@arizeai/openinference-core";
import {
  MESSAGE_FUNCTION_CALL_NAME,
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import { isPatched, LangChainInstrumentation } from "../src";
import { LangChainTracer } from "../src/tracer";
import {
  completionsResponse,
  functionCallResponse,
  getLangchainMessage,
  getLangchainRun,
} from "./fixtures";

// Set up MSW server to mock API calls
const server = setupServer(
  http.post("https://api.openai.com/v1/chat/completions", async ({ request }) => {
    const body = await request.text();
    const requestData = JSON.parse(body);

    // Check if this is a streaming request
    if (requestData.stream === true) {
      // Return streaming response
      const encoder = new TextEncoder();
      const stream = new ReadableStream({
        start(controller) {
          const chunks = [
            'data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1234567890,"model":"gpt-3.5-turbo","choices":[{"index":0,"delta":{"role":"assistant","content":"This is "},"finish_reason":null}]}\n\n',
            'data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1234567890,"model":"gpt-3.5-turbo","choices":[{"index":0,"delta":{"content":"a test stream."},"finish_reason":null}]}\n\n',
            'data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1234567890,"model":"gpt-3.5-turbo","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":13,"completion_tokens":6,"total_tokens":19}}\n\n',
            "data: [DONE]\n\n",
          ];

          chunks.forEach((chunk) => {
            controller.enqueue(encoder.encode(chunk));
          });
          controller.close();
        },
      });

      return new Response(stream, {
        headers: {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-cache",
          Connection: "keep-alive",
        },
      });
    }

    // Return regular completion response
    return HttpResponse.json(completionsResponse);
  }),
  http.post("https://api.openai.com/v1/embeddings", () => {
    return HttpResponse.json({
      object: "list",
      data: [
        { embedding: [1, 2, 3], index: 0 },
        { embedding: [4, 5, 6], index: 1 },
        { embedding: [7, 8, 9], index: 2 },
      ],
    });
  }),
);

// Start server before all tests
beforeAll(() => server.listen({ onUnhandledRequest: "error" }));
// Reset handlers after each test
afterEach(() => server.resetHandlers());
// Clean up after all tests
afterAll(() => server.close());

const memoryExporter = new InMemorySpanExporter();

const {
  INPUT_VALUE,
  LLM_INPUT_MESSAGES,
  OUTPUT_VALUE,
  LLM_OUTPUT_MESSAGES,
  INPUT_MIME_TYPE,
  OUTPUT_MIME_TYPE,
  MESSAGE_ROLE,
  MESSAGE_CONTENT,
  MESSAGE_CONTENTS,
  MESSAGE_CONTENT_TYPE,
  MESSAGE_CONTENT_TEXT,
  MESSAGE_TOOL_CALL_ID,
  MESSAGE_TOOL_CALLS,
  TOOL_CALL_ID,
  TOOL_CALL_FUNCTION_NAME,
  TOOL_CALL_FUNCTION_ARGUMENTS_JSON,
  DOCUMENT_CONTENT,
  DOCUMENT_METADATA,
  OPENINFERENCE_SPAN_KIND,
  LLM_MODEL_NAME,
  LLM_PROVIDER,
  LLM_SYSTEM,
  LLM_INVOCATION_PARAMETERS,
  LLM_FINISH_REASON,
  LLM_TOKEN_COUNT_COMPLETION,
  LLM_TOKEN_COUNT_PROMPT,
  LLM_TOKEN_COUNT_TOTAL,
  TOOL_NAME,
  LLM_FUNCTION_CALL,
  PROMPT_TEMPLATE_TEMPLATE,
  PROMPT_TEMPLATE_VARIABLES,
  RETRIEVAL_DOCUMENTS,
  LLM_TOOLS,
  TOOL_JSON_SCHEMA,
} = SemanticConventions;

describe("LangChainInstrumentation", () => {
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();
  const instrumentation = new LangChainInstrumentation();
  instrumentation.disable();

  const provider = new NodeTracerProvider();
  provider.getTracer("default");

  instrumentation.setTracerProvider(tracerProvider);

  const PROMPT_TEMPLATE = `Use the context below to answer the question.
  ----------------
  {context}
    
  Question:
  {input}
  `;
  const prompt = ChatPromptTemplate.fromTemplate(PROMPT_TEMPLATE);

  beforeAll(() => {
    // Use manual instrumentation as intended for LangChain
    instrumentation.manuallyInstrument(CallbackManager);
    instrumentation.enable();
  });
  afterAll(() => {
    instrumentation.disable();
  });
  beforeEach(() => {
    memoryExporter.reset();
    vi.clearAllMocks();
  });
  afterEach(() => {
    vi.clearAllMocks();
    vi.restoreAllMocks();
  });
  it("should patch the callback manager module", async () => {
    // Check global patched state - this is the reliable indicator
    expect(isPatched()).toBe(true);
  });

  it("should trace an llm call", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "test-api-key",
      modelName: "gpt-3.5-turbo",
    });
    await chatModel.invoke("hello, this is a test");

    const spans = memoryExporter.getFinishedSpans();
    const llmSpan = spans.find(
      (span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM,
    );
    expect(llmSpan).toBeDefined();
    expect(llmSpan?.attributes).toMatchObject({
      [OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      [LLM_MODEL_NAME]: "gpt-3.5-turbo",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "user",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "hello, this is a test",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "This is a test.",
      [LLM_FINISH_REASON]: "stop",
      [LLM_TOKEN_COUNT_COMPLETION]: 5,
      [LLM_TOKEN_COUNT_PROMPT]: 12,
      [LLM_TOKEN_COUNT_TOTAL]: 17,
      [INPUT_MIME_TYPE]: "application/json",
      [OUTPUT_MIME_TYPE]: "application/json",
    });
  });
  it("should use the ls_model_name of chat models that leave the model out of their invocation params", async () => {
    // Like @langchain/google's chat models, the fake chat model's invocation
    // params have no model, so the model is only reported as `ls_model_name`.
    class FakeChatModelWithLsModelName extends FakeListChatModel {
      getLsParams(options: this["ParsedCallOptions"]) {
        return { ...super.getLsParams(options), ls_model_name: "gemini-2.5-flash" };
      }
    }
    const chatModel = new FakeChatModelWithLsModelName({ responses: ["This is a test."] });
    await chatModel.invoke("hello, this is a test");

    const spans = memoryExporter.getFinishedSpans();
    const llmSpan = spans.find(
      (span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM,
    );
    expect(llmSpan).toBeDefined();
    expect(llmSpan?.attributes[LLM_MODEL_NAME]).toBe("gemini-2.5-flash");
  });

  it("should record standard tool calls and tool_call_id for Anthropic-shaped messages", async () => {
    /** Chat model returning the `@langchain/anthropic` tool-call message shape. */
    class AnthropicLikeChatModel extends BaseChatModel {
      /** Returns the fake model identifier. */
      _llmType() {
        return "anthropic-like";
      }

      /** Produces an `AIMessage` whose tool call exists only in `tool_calls`. */
      async _generate() {
        const outputMessage = new AIMessage({
          content: [
            {
              type: "tool_use",
              id: "toolu_2",
              name: "get_weather",
              input: { city: "Paris" },
            },
          ],
          tool_calls: [
            {
              id: "toolu_2",
              name: "get_weather",
              args: { city: "Paris" },
              type: "tool_call",
            },
          ],
        });
        return { generations: [{ text: "", message: outputMessage }] };
      }
    }

    await new AnthropicLikeChatModel({}).invoke([
      new HumanMessage("What is the weather in Rome and Paris?"),
      new AIMessage({
        content: "",
        tool_calls: [
          {
            id: "toolu_1",
            name: "get_weather",
            args: { city: "Rome" },
            type: "tool_call",
          },
        ],
      }),
      new ToolMessage({ content: "sunny", tool_call_id: "toolu_1" }),
    ]);

    const spans = memoryExporter.getFinishedSpans();
    const llmSpan = spans.find(
      (span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM,
    );
    expect(llmSpan).toBeDefined();
    expect(llmSpan?.attributes).toMatchObject({
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "user",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "What is the weather in Rome and Paris?",
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_CONTENT}`]: "",
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]: "toolu_1",
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_NAME}`]: "get_weather",
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        '{"city":"Rome"}',
      [`${LLM_INPUT_MESSAGES}.2.${MESSAGE_ROLE}`]: "tool",
      [`${LLM_INPUT_MESSAGES}.2.${MESSAGE_CONTENT}`]: "sunny",
      [`${LLM_INPUT_MESSAGES}.2.${MESSAGE_TOOL_CALL_ID}`]: "toolu_1",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]: "toolu_2",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_NAME}`]:
        "get_weather",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        '{"city":"Paris"}',
    });
  });

  it("should record standard tool calls for Bedrock Converse-shaped invoke and stream responses", async () => {
    /** Chat model returning the `@langchain/aws` `ChatBedrockConverse` tool-call shape. */
    class BedrockConverseLikeChatModel extends BaseChatModel {
      /** Returns the fake model identifier. */
      _llmType() {
        return "bedrock-converse-like";
      }

      /** Produces an `AIMessage` with text and `tool_use` content blocks plus standard `tool_calls`. */
      async _generate() {
        const outputMessage = new AIMessage({
          content: [
            { type: "text", text: "Checking weather in London." },
            {
              type: "tool_use",
              id: "tooluse_bedrock_1",
              name: "get_weather",
              input: { city: "London" },
            },
          ],
          tool_calls: [
            {
              id: "tooluse_bedrock_1",
              name: "get_weather",
              args: { city: "London" },
              type: "tool_call",
            },
          ],
        });
        return { generations: [{ text: "", message: outputMessage }] };
      }

      /** Streams `AIMessageChunk` tool call chunks that LangChain merges into standard `tool_calls`. */
      async *_streamResponseChunks() {
        yield new ChatGenerationChunk({
          text: "",
          message: new AIMessageChunk({
            content: "",
            tool_call_chunks: [
              {
                id: "tooluse_bedrock_stream_1",
                name: "get_weather",
                args: '{"city":',
                index: 0,
                type: "tool_call_chunk",
              },
            ],
          }),
        });
        yield new ChatGenerationChunk({
          text: "",
          message: new AIMessageChunk({
            content: "",
            tool_call_chunks: [
              {
                args: '"Berlin"}',
                index: 0,
                type: "tool_call_chunk",
              },
            ],
          }),
        });
      }
    }

    const bedrockModel = new BedrockConverseLikeChatModel({});
    await bedrockModel.invoke([new HumanMessage("Weather in London?")]);

    const invokeSpan = memoryExporter
      .getFinishedSpans()
      .find((span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM);
    expect(invokeSpan).toBeDefined();
    expect(invokeSpan?.attributes).toMatchObject({
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENTS}.0.${MESSAGE_CONTENT_TYPE}`]: "text",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENTS}.0.${MESSAGE_CONTENT_TEXT}`]:
        "Checking weather in London.",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]: "tooluse_bedrock_1",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_NAME}`]:
        "get_weather",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        '{"city":"London"}',
    });

    memoryExporter.reset();
    const stream = await bedrockModel.stream([new HumanMessage("Weather in Berlin?")]);
    for await (const _chunk of stream) {
      // Consume stream so the tracer ends the LLM span.
    }

    const streamSpan = memoryExporter
      .getFinishedSpans()
      .find((span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM);
    expect(streamSpan).toBeDefined();
    expect(streamSpan?.attributes).toMatchObject({
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]:
        "tooluse_bedrock_stream_1",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_NAME}`]:
        "get_weather",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        '{"city":"Berlin"}',
    });
  });

  it("should record parallel standard tool calls for Google Generative AI-shaped messages", async () => {
    /** Chat model returning the `@langchain/google-genai` tool-call message shape. */
    class GoogleGenAILikeChatModel extends BaseChatModel {
      /** Returns the fake model identifier. */
      _llmType() {
        return "google-genai-like";
      }

      /** Produces an `AIMessage` with parallel tool calls (including one without an `id`). */
      async _generate() {
        const outputMessage = new AIMessage({
          content: "",
          tool_calls: [
            {
              id: "call_gemini_1",
              name: "get_weather",
              args: { city: "Tokyo" },
              type: "tool_call",
            },
            {
              name: "get_current_time",
              args: {},
              type: "tool_call",
            },
          ],
        });
        return { generations: [{ text: "", message: outputMessage }] };
      }
    }

    await new GoogleGenAILikeChatModel({}).invoke([new HumanMessage("Weather and time in Tokyo?")]);

    const llmSpan = memoryExporter
      .getFinishedSpans()
      .find((span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM);
    expect(llmSpan).toBeDefined();
    expect(llmSpan?.attributes).toMatchObject({
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]: "call_gemini_1",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_NAME}`]:
        "get_weather",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        '{"city":"Tokyo"}',
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.1.${TOOL_CALL_FUNCTION_NAME}`]:
        "get_current_time",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.1.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        "{}",
    });
    expect(
      llmSpan?.attributes[`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.1.${TOOL_CALL_ID}`],
    ).toBeUndefined();
  });

  it("should record tool_call.id and tool_call_id for ChatOpenAI without duplicating tool calls", async () => {
    server.use(
      http.post("https://api.openai.com/v1/chat/completions", () => {
        return HttpResponse.json({
          id: "chatcmpl-tool-calls",
          object: "chat.completion",
          created: 1712910548,
          model: "gpt-4o-mini",
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content: null,
                tool_calls: [
                  {
                    id: "call_openai_out_1",
                    type: "function",
                    function: {
                      name: "get_weather",
                      arguments: '{"city":"Paris"}',
                    },
                  },
                ],
              },
              logprobs: null,
              finish_reason: "tool_calls",
            },
          ],
          usage: {
            prompt_tokens: 20,
            completion_tokens: 10,
            total_tokens: 30,
          },
        });
      }),
    );

    const chatModel = new ChatOpenAI({
      apiKey: "test-api-key",
      modelName: "gpt-4o-mini",
    });

    await chatModel.invoke([
      new HumanMessage("What is the weather in Rome and Paris?"),
      new AIMessage({
        content: "",
        additional_kwargs: {
          tool_calls: [
            {
              id: "call_openai_in_1",
              type: "function",
              function: {
                name: "get_weather",
                arguments: '{"city":"Rome"}',
              },
            },
          ],
        },
        tool_calls: [
          {
            id: "call_openai_in_1",
            name: "get_weather",
            args: { city: "Rome" },
            type: "tool_call",
          },
        ],
      }),
      new ToolMessage({ content: "sunny", tool_call_id: "call_openai_in_1" }),
    ]);

    const llmSpan = memoryExporter
      .getFinishedSpans()
      .find((span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM);
    expect(llmSpan).toBeDefined();
    expect(llmSpan?.attributes).toMatchObject({
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]: "call_openai_in_1",
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_NAME}`]: "get_weather",
      [`${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        '{"city":"Rome"}',
      [`${LLM_INPUT_MESSAGES}.2.${MESSAGE_TOOL_CALL_ID}`]: "call_openai_in_1",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]: "call_openai_out_1",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_NAME}`]:
        "get_weather",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
        '{"city":"Paris"}',
    });
    expect(
      llmSpan?.attributes[
        `${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALLS}.1.${TOOL_CALL_FUNCTION_NAME}`
      ],
    ).toBeUndefined();
    expect(
      llmSpan?.attributes[
        `${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.1.${TOOL_CALL_FUNCTION_NAME}`
      ],
    ).toBeUndefined();
  });

  const testDocuments = ["dogs are cute", "rainbows are colorful", "water is wet"];

  it("should properly nest spans", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "test-api-key",
      modelName: "gpt-3.5-turbo",
    });
    const textSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
    });
    const docs = await textSplitter.createDocuments(testDocuments);
    const vectorStore = await MemoryVectorStore.fromDocuments(
      docs,
      new OpenAIEmbeddings({
        apiKey: "test-api-key",
      }),
    );
    const combineDocsChain = await createStuffDocumentsChain({
      llm: chatModel,
      prompt,
    });
    const chain = await createRetrievalChain({
      combineDocsChain: combineDocsChain,
      retriever: vectorStore.asRetriever(),
    });

    await chain.invoke({
      input: "What are cats?",
    });

    const spans = memoryExporter.getFinishedSpans();
    const rootSpan = spans.find((span) => span.parentSpanId == null);
    const llmSpan = spans.find(
      (span) =>
        span.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM,
    );
    const retrieverSpan = spans.find(
      (span) =>
        span.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND] ===
        OpenInferenceSpanKind.RETRIEVER,
    );

    const retrievalChainSpan = spans.find((span) => span.name === "retrieval_chain");

    const retrieveDocumentsSpan = spans.find((span) => span.name === "retrieve_documents");

    // Langchain creates a ton of generic spans that are deeply nested. This is a simple test to ensure we have the spans we care about and they are at least nested under something. It is not possible to test the exact nesting structure because it is too complex and generic.
    expect(rootSpan).toBe(retrievalChainSpan);
    expect(retrieverSpan).toBeDefined();
    expect(llmSpan).toBeDefined();

    expect(retrieverSpan?.parentSpanId).toBe(retrieveDocumentsSpan?.spanContext().spanId);
    expect(llmSpan?.parentSpanId).toBeDefined();
  });

  it("should add attributes to llm spans", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "test-api-key",
      modelName: "gpt-3.5-turbo",
      temperature: 0,
    });

    await chatModel.invoke("hello, this is a test");

    const spans = memoryExporter.getFinishedSpans();
    const llmSpan = spans.find(
      (span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM,
    );
    expect(llmSpan).toBeDefined();

    expect(llmSpan?.attributes).toMatchObject({
      [OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      [LLM_MODEL_NAME]: "gpt-3.5-turbo",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "user",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "hello, this is a test",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "This is a test.",
      [LLM_FINISH_REASON]: "stop",
      [LLM_TOKEN_COUNT_COMPLETION]: 5,
      [LLM_TOKEN_COUNT_PROMPT]: 12,
      [LLM_TOKEN_COUNT_TOTAL]: 17,
      [INPUT_MIME_TYPE]: "application/json",
      [OUTPUT_MIME_TYPE]: "application/json",
    });

    // Test that invocation parameters contain expected fields
    const invocationParams = JSON.parse(String(llmSpan?.attributes[LLM_INVOCATION_PARAMETERS]));
    expect(invocationParams.model).toBe("gpt-3.5-turbo");
    expect(invocationParams.temperature).toBe(0);
  });

  it("should add attributes to llm spans when streaming", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "test-api-key",
      modelName: "gpt-3.5-turbo",
      streaming: true,
    });

    await chatModel.invoke("hello, this is a test");

    const span = memoryExporter.getFinishedSpans()[0];
    expect(span).toBeDefined();

    // Test basic structure for streaming
    expect(span.attributes).toMatchObject({
      [OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      [LLM_MODEL_NAME]: "gpt-3.5-turbo",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "user",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "hello, this is a test",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "This is a test stream.",
      [LLM_FINISH_REASON]: "stop",
      [LLM_TOKEN_COUNT_COMPLETION]: 6,
      [LLM_TOKEN_COUNT_PROMPT]: 13,
      [LLM_TOKEN_COUNT_TOTAL]: 19,
      [INPUT_MIME_TYPE]: "application/json",
      [OUTPUT_MIME_TYPE]: "application/json",
    });

    // Test that invocation parameters contain streaming fields
    const invocationParams = JSON.parse(String(span.attributes[LLM_INVOCATION_PARAMETERS]));
    expect(invocationParams.model).toBe("gpt-3.5-turbo");
    expect(invocationParams.stream).toBe(true);
    expect(invocationParams.stream_options).toBeDefined();
  });

  it("should add documents to retriever spans", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
    });

    const textSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
    });
    const docs = await textSplitter.createDocuments(testDocuments);
    const vectorStore = await MemoryVectorStore.fromDocuments(
      docs,
      new OpenAIEmbeddings({
        apiKey: "my-api-key",
      }),
    );
    const combineDocsChain = await createStuffDocumentsChain({
      llm: chatModel,
      prompt,
    });
    const chain = await createRetrievalChain({
      combineDocsChain: combineDocsChain,
      retriever: vectorStore.asRetriever(),
    });

    await chain.invoke({
      input: "What are cats?",
    });

    const spans = memoryExporter.getFinishedSpans();
    const retrieverSpan = spans.find(
      (span) =>
        span.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND] ===
        OpenInferenceSpanKind.RETRIEVER,
    );

    expect(retrieverSpan).toBeDefined();

    expect(retrieverSpan?.attributes).toStrictEqual({
      [OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.RETRIEVER,
      [OUTPUT_MIME_TYPE]: "application/json",
      [OUTPUT_VALUE]:
        '{"documents":[{"pageContent":"dogs are cute","metadata":{"loc":{"lines":{"from":1,"to":1}}}},{"pageContent":"rainbows are colorful","metadata":{"loc":{"lines":{"from":1,"to":1}}}},{"pageContent":"water is wet","metadata":{"loc":{"lines":{"from":1,"to":1}}}}]}',
      [INPUT_MIME_TYPE]: "text/plain",
      [INPUT_VALUE]: "What are cats?",
      [`${RETRIEVAL_DOCUMENTS}.0.${DOCUMENT_CONTENT}`]: "dogs are cute",
      [`${RETRIEVAL_DOCUMENTS}.0.${DOCUMENT_METADATA}`]: JSON.stringify({
        loc: {
          lines: {
            from: 1,
            to: 1,
          },
        },
      }),
      [`${RETRIEVAL_DOCUMENTS}.1.${DOCUMENT_CONTENT}`]: "rainbows are colorful",
      [`${RETRIEVAL_DOCUMENTS}.1.${DOCUMENT_METADATA}`]: JSON.stringify({
        loc: {
          lines: {
            from: 1,
            to: 1,
          },
        },
      }),
      [`${RETRIEVAL_DOCUMENTS}.2.${DOCUMENT_CONTENT}`]: "water is wet",
      [`${RETRIEVAL_DOCUMENTS}.2.${DOCUMENT_METADATA}`]: JSON.stringify({
        loc: {
          lines: {
            from: 1,
            to: 1,
          },
        },
      }),
      metadata: "{}",
    });
  });

  it("should add a prompt template to a span if found ", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
    });
    const chain = prompt.pipe(chatModel);
    await chain.invoke({
      context: "This is a test.",
      input: "What is this?",
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans).toBeDefined();

    const promptSpan = spans.find((span) => span.name === "ChatPromptTemplate");

    expect(promptSpan).toBeDefined();
    expect(promptSpan?.attributes).toStrictEqual({
      [OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.PROMPT,
      [PROMPT_TEMPLATE_TEMPLATE]: PROMPT_TEMPLATE,
      [PROMPT_TEMPLATE_VARIABLES]: JSON.stringify({
        context: "This is a test.",
        input: "What is this?",
      }),
      [INPUT_VALUE]: '{"context":"This is a test.","input":"What is this?"}',
      [INPUT_MIME_TYPE]: "application/json",
      [OUTPUT_VALUE]:
        '{"lc":1,"type":"constructor","id":["langchain_core","prompt_values","ChatPromptValue"],"kwargs":{"messages":[{"lc":1,"type":"constructor","id":["langchain_core","messages","HumanMessage"],"kwargs":{"content":"Use the context below to answer the question.\\n  ----------------\\n  This is a test.\\n    \\n  Question:\\n  What is this?\\n  ","additional_kwargs":{},"response_metadata":{}}}]}}',
      [OUTPUT_MIME_TYPE]: "application/json",
      metadata: "{}",
    });
    setTimeout(() => {}, 10000);
  });

  it("should add function calls to spans", async () => {
    // Override the default handler for this test
    server.use(
      http.post("https://api.openai.com/v1/chat/completions", () => {
        return HttpResponse.json(functionCallResponse);
      }),
    );

    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
      temperature: 1,
    });

    const weatherFunction = {
      name: "get_current_weather",
      description: "Get the current weather in a given location",
      parameters: {
        type: "object",
        properties: {
          location: {
            type: "string",
            description: "The city and state, e.g. San Francisco, CA",
          },
          unit: { type: "string", enum: ["celsius", "fahrenheit"] },
        },
        required: ["location"],
      },
    };

    await chatModel.invoke("whats the weather like in seattle, wa in fahrenheit?", {
      functions: [weatherFunction],
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans).toBeDefined();

    const llmSpan = spans.find(
      (span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM,
    );
    expect(llmSpan).toBeDefined();
    // We strip out the input and output values because they are unstable
    const {
      [INPUT_VALUE]: inputValue,
      [OUTPUT_VALUE]: outputValue,
      ...attributes
    } = llmSpan?.attributes || {};
    expect(attributes).toStrictEqual({
      [OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      [LLM_MODEL_NAME]: "gpt-3.5-turbo",
      [LLM_PROVIDER]: "openai",
      [LLM_SYSTEM]: "openai",
      [LLM_FINISH_REASON]: "function_call",
      [LLM_FUNCTION_CALL]:
        '{"name":"get_current_weather","arguments":"{\\"location\\":\\"Seattle, WA\\",\\"unit\\":\\"fahrenheit\\"}"}',
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "user",
      [`${LLM_INPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]:
        "whats the weather like in seattle, wa in fahrenheit?",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_FUNCTION_CALL_NAME}`]: "get_current_weather",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_CONTENT}`]: "",
      [`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_ROLE}`]: "assistant",
      [LLM_TOKEN_COUNT_COMPLETION]: 22,
      [LLM_TOKEN_COUNT_PROMPT]: 88,
      [LLM_TOKEN_COUNT_TOTAL]: 110,
      [LLM_INVOCATION_PARAMETERS]:
        '{"model":"gpt-3.5-turbo","temperature":1,"stream":false,"functions":[{"name":"get_current_weather","description":"Get the current weather in a given location","parameters":{"type":"object","properties":{"location":{"type":"string","description":"The city and state, e.g. San Francisco, CA"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]}}]}',
      [INPUT_MIME_TYPE]: "application/json",
      [OUTPUT_MIME_TYPE]: "application/json",
      metadata:
        '{"ls_provider":"openai","ls_model_name":"gpt-3.5-turbo","ls_model_type":"chat","ls_temperature":1}',
    });
    // Make sure the input and output values are set
    expect(inputValue).toBeDefined();
    expect(outputValue).toBeDefined();
  });

  it("should capture tool json schema in llm spans for bound tools", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-4o-mini",
      temperature: 1,
    });

    const multiply = tool(
      async ({ a, b }: { a: number; b: number }): Promise<number> => {
        return a * b;
      },
      {
        name: "multiply",
        description: "Multiply two numbers",
      },
    );

    const modelWithTools = chatModel.bindTools([multiply]);
    await modelWithTools.invoke("What is 2 * 3?");

    const spans = memoryExporter.getFinishedSpans();
    expect(spans).toBeDefined();

    const llmSpan = spans.find(
      (span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.LLM,
    );
    expect(llmSpan).toBeDefined();
    const toolSchema = JSON.parse(
      String(llmSpan?.attributes[`${LLM_TOOLS}.0.${TOOL_JSON_SCHEMA}`]),
    );
    expect(toolSchema).toMatchObject({
      type: "function",
      function: {
        name: "multiply",
        description: "Multiply two numbers",
        parameters: {
          type: "object",
          properties: {
            input: {
              type: "string",
            },
          },
          additionalProperties: false,
          $schema: "http://json-schema.org/draft-07/schema#",
        },
      },
    });
  });

  it("should add tool information to tool spans", async () => {
    const simpleTool = tool(async () => Promise.resolve("this is a test tool"), {
      name: "test_tool",
      description: "call this to get the value of a test, input should be an empty string",
    });

    await simpleTool.invoke("hello");

    const spans = memoryExporter.getFinishedSpans();
    expect(spans).toBeDefined();

    const toolSpan = spans.find(
      (span) => span.attributes[OPENINFERENCE_SPAN_KIND] === OpenInferenceSpanKind.TOOL,
    );
    expect(toolSpan).toBeDefined();
    expect(toolSpan?.attributes).toMatchObject({
      [OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
      [TOOL_NAME]: "test_tool",
      [INPUT_VALUE]: '{"input":"hello"}',
      [INPUT_MIME_TYPE]: "application/json",
      [OUTPUT_VALUE]: "this is a test tool",
      [OUTPUT_MIME_TYPE]: "text/plain",
      metadata: "{}",
    });
  });

  it("should capture context attributes and add them to spans", async () => {
    await context.with(
      setSession(
        setAttributes(context.active(), {
          "test-attribute": "test-value",
        }),
        { sessionId: "session-id" },
      ),
      async () => {
        const chatModel = new ChatOpenAI({
          apiKey: "my-api-key",
          modelName: "gpt-3.5-turbo",
          temperature: 0,
        });
        await chatModel.invoke("hello, this is a test");
      },
    );

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    // Check all attributes except for the input and output values
    const {
      ["input.value"]: inputValue,
      ["output.value"]: outputValue,
      ...attributes
    } = span.attributes;
    expect(attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "hello, this is a test",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo","temperature":0,"stream":false}",
        "llm.model_name": "gpt-3.5-turbo",
        "llm.output_messages.0.message.content": "This is a test.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.total": 17,
        "metadata": "{"ls_provider":"openai","ls_model_name":"gpt-3.5-turbo","ls_model_type":"chat","ls_temperature":0}",
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "session.id": "session-id",
        "test-attribute": "test-value",
      }
    `);
    expect(inputValue).toBeDefined();
    expect(outputValue).toBeDefined();
  });

  it("should extract session ID from run metadata with session_id", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
    });

    await chatModel.invoke("test message", {
      metadata: {
        session_id: "test-session-123",
      },
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("test-session-123");
  });

  it("should extract session ID from run metadata with thread_id", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
    });

    await chatModel.invoke("test message", {
      metadata: {
        thread_id: "thread-456",
      },
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("thread-456");
  });

  it("should extract session ID from run metadata with conversation_id", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
    });

    await chatModel.invoke("test message", {
      metadata: {
        conversation_id: "conv-789",
      },
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("conv-789");
  });

  it("should prioritize session_id over thread_id and conversation_id", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
    });

    await chatModel.invoke("test message", {
      metadata: {
        session_id: "session-123",
        thread_id: "thread-456",
        conversation_id: "conv-789",
      },
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("session-123");
  });

  it("should handle missing session identifiers in metadata", async () => {
    const chatModel = new ChatOpenAI({
      apiKey: "my-api-key",
      modelName: "gpt-3.5-turbo",
    });

    await chatModel.invoke("test message", {
      metadata: {
        other_field: "some-value",
      },
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBeUndefined();
  });
});

describe("LangChainInstrumentation with TraceConfigOptions", () => {
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();
  const instrumentation = new LangChainInstrumentation({
    traceConfig: {
      hideInputs: true,
    },
  });
  instrumentation.disable();
  const provider = new NodeTracerProvider();
  provider.getTracer("default");
  instrumentation.setTracerProvider(tracerProvider);

  beforeAll(() => {
    // Use manual instrumentation as intended for LangChain
    instrumentation.manuallyInstrument(CallbackManager);
    instrumentation.enable();
  });
  afterAll(() => {
    instrumentation.disable();
  });
  beforeEach(() => {
    memoryExporter.reset();
    vi.clearAllMocks();
  });
  afterEach(() => {
    vi.clearAllMocks();
    vi.restoreAllMocks();
  });
  it("should patch the callback manager module", async () => {
    // Check global patched state - this is the reliable indicator
    expect(isPatched()).toBe(true);
  });

  it("should respect trace config options", async () => {
    await context.with(
      setSession(
        setAttributes(context.active(), {
          "test-attribute": "test-value",
        }),
        { sessionId: "session-id" },
      ),
      async () => {
        const chatModel = new ChatOpenAI({
          apiKey: "my-api-key",
          modelName: "gpt-3.5-turbo",
          temperature: 0,
        });
        await chatModel.invoke("hello, this is a test");
      },
    );

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.attributes["input.value"]).toBe("__REDACTED__");
    const invocationParams = JSON.parse(String(span.attributes["llm.invocation_parameters"]));
    expect(invocationParams.model).toBe("gpt-3.5-turbo");
    expect(invocationParams.temperature).toBe(0);
    expect(span.attributes["test-attribute"]).toBe("test-value");
    expect(span.attributes["llm.model_name"]).toBe("gpt-3.5-turbo");
    expect(span.attributes["llm.output_messages.0.message.content"]).toBe("This is a test.");
    expect(span.attributes["llm.output_messages.0.message.role"]).toBe("assistant");
    expect(span.attributes["llm.token_count.completion"]).toBe(5);
    expect(span.attributes["llm.token_count.prompt"]).toBe(12);
    expect(span.attributes["llm.token_count.total"]).toBe(17);
    expect(span.attributes["metadata"]).toBe(
      `{"ls_provider":"openai","ls_model_name":"gpt-3.5-turbo","ls_model_type":"chat","ls_temperature":0}`,
    );
    expect(span.attributes["openinference.span.kind"]).toBe("LLM");
    expect(span.attributes["output.mime_type"]).toBe("application/json");
    // Output value is unstable, so we don't check it
    expect(span.attributes["session.id"]).toBe("session-id");
  });

  it("should hide input tool calls and tool_call_id when hideInputs is enabled", async () => {
    /** Chat model returning a standard tool call while inputs are redacted by TraceConfig. */
    class StandardToolCallChatModel extends BaseChatModel {
      /** Returns the fake model identifier. */
      _llmType() {
        return "standard-tool-call";
      }

      /** Produces an `AIMessage` with a standard tool call. */
      async _generate() {
        return {
          generations: [
            {
              text: "",
              message: new AIMessage({
                content: "",
                tool_calls: [
                  {
                    id: "toolu_out",
                    name: "get_weather",
                    args: { city: "Paris" },
                    type: "tool_call",
                  },
                ],
              }),
            },
          ],
        };
      }
    }

    await new StandardToolCallChatModel({}).invoke([
      new AIMessage({
        content: "",
        tool_calls: [
          {
            id: "toolu_in",
            name: "get_weather",
            args: { city: "Rome" },
            type: "tool_call",
          },
        ],
      }),
      new ToolMessage({ content: "sunny", tool_call_id: "toolu_in" }),
    ]);

    const spans = memoryExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    const spanAttributes = spans[0].attributes;
    expect(
      spanAttributes[`${LLM_INPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`],
    ).toBeUndefined();
    expect(spanAttributes[`${LLM_INPUT_MESSAGES}.1.${MESSAGE_TOOL_CALL_ID}`]).toBeUndefined();
    expect(spanAttributes[`${LLM_OUTPUT_MESSAGES}.0.${MESSAGE_TOOL_CALLS}.0.${TOOL_CALL_ID}`]).toBe(
      "toolu_out",
    );
  });
});

describe("LangChainInstrumentation with a custom tracer provider", () => {
  describe("LangChainInstrumentation with custom TracerProvider passed in", () => {
    const customMemoryExporter = new InMemorySpanExporter();
    const customTracerProvider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(customMemoryExporter)],
    });

    // Instantiate instrumentation with the custom provider
    const instrumentation = new LangChainInstrumentation({
      tracerProvider: customTracerProvider,
    });
    instrumentation.disable();

    beforeAll(() => {
      // Use manual instrumentation as intended for LangChain
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      instrumentation.manuallyInstrument(CallbackManager as any);
      instrumentation.enable();
    });

    afterAll(() => {
      instrumentation.disable();
    });

    beforeEach(() => {
      memoryExporter.reset();
      customMemoryExporter.reset();
    });

    afterEach(() => {
      vi.clearAllMocks();
      vi.restoreAllMocks();
    });

    it("should use the provided tracer provider instead of the global one", async () => {
      const chatModel = new ChatOpenAI({
        apiKey: "my-api-key",
        modelName: "gpt-3.5-turbo",
      });

      await chatModel.invoke("test message", {
        metadata: {
          conversation_id: "conv-789",
        },
      });

      const spans = customMemoryExporter.getFinishedSpans();
      const globalSpans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(globalSpans.length).toBe(0);
    });
  });

  describe("LangChainInstrumentation with custom TracerProvider set", () => {
    const customMemoryExporter = new InMemorySpanExporter();
    const customTracerProvider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(customMemoryExporter)],
    });

    // Instantiate instrumentation with the custom provider
    const instrumentation = new LangChainInstrumentation();
    instrumentation.disable();

    beforeAll(() => {
      // Set tracer provider BEFORE manual instrumentation to ensure correct tracer is used
      instrumentation.setTracerProvider(customTracerProvider);
      // Use manual instrumentation as intended for LangChain
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      instrumentation.manuallyInstrument(CallbackManager as any);
      instrumentation.enable();
    });

    afterAll(() => {
      instrumentation.disable();
    });

    beforeEach(() => {
      memoryExporter.reset();
      customMemoryExporter.reset();
      vi.clearAllMocks();
    });

    afterEach(() => {
      vi.clearAllMocks();
      vi.restoreAllMocks();
    });

    it("should use the provided tracer provider instead of the global one", async () => {
      const chatModel = new ChatOpenAI({
        apiKey: "my-api-key",
        modelName: "gpt-3.5-turbo",
      });
      await chatModel.invoke("test message");

      const spans = customMemoryExporter.getFinishedSpans();
      const globalSpans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(globalSpans.length).toBe(0);
    });
  });

  describe("LangChainInstrumentation with custom TracerProvider set via registerInstrumentations", () => {
    const customMemoryExporter = new InMemorySpanExporter();
    const customTracerProvider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(customMemoryExporter)],
    });

    // Instantiate instrumentation with the custom provider
    const instrumentation = new LangChainInstrumentation();
    registerInstrumentations({
      instrumentations: [instrumentation],
      tracerProvider: customTracerProvider,
    });
    instrumentation.disable();

    beforeAll(() => {
      // For manual instrumentation, we need to explicitly set the tracer provider
      instrumentation.setTracerProvider(customTracerProvider);
      // Use manual instrumentation as intended for LangChain
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      instrumentation.manuallyInstrument(CallbackManager as any);
      instrumentation.enable();
    });

    afterAll(() => {
      instrumentation.disable();
    });

    beforeEach(() => {
      memoryExporter.reset();
      customMemoryExporter.reset();
      vi.clearAllMocks();
    });

    afterEach(() => {
      vi.clearAllMocks();
      vi.restoreAllMocks();
    });

    it("should use the provided tracer provider instead of the global one", async () => {
      const chatModel = new ChatOpenAI({
        apiKey: "my-api-key",
        modelName: "gpt-3.5-turbo",
      });
      await chatModel.invoke("test message");

      const spans = customMemoryExporter.getFinishedSpans();
      const globalSpans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(globalSpans.length).toBe(0);
    });
  });
});

describe("LangChainTracer", () => {
  const testSerialized = {
    lc: 1,
    type: "not_implemented" as const,
    id: [],
  };
  it("should delete runs after they are ended", async () => {
    const oiTracer = new OITracer({ tracer: trace.getTracer("default") });
    const langChainTracer = new LangChainTracer(oiTracer);
    for (let i = 0; i < 10; i++) {
      await langChainTracer.handleLLMStart(testSerialized, [], "runId");
      expect(Object.keys(langChainTracer["runs"]).length).toBe(1);

      await langChainTracer.handleRetrieverStart(testSerialized, "", "runId2");
      expect(Object.keys(langChainTracer["runs"]).length).toBe(2);

      await langChainTracer.handleLLMEnd({ generations: [] }, "runId");
      expect(Object.keys(langChainTracer["runs"]).length).toBe(1);

      await langChainTracer.handleRetrieverEnd([], "runId2");
      expect(Object.keys(langChainTracer["runs"]).length).toBe(0);
    }

    expect(langChainTracer["runs"]).toBeDefined();
    expect(Object.keys(langChainTracer["runs"]).length).toBe(0);
  });

  it("should keep session, model, token-count, metadata, and IO attributes when message history exceeds the span attribute limit", async () => {
    const attributeCountLimit = 16;
    const limitedExporter = new InMemorySpanExporter();
    const limitedProvider = new NodeTracerProvider({
      spanLimits: { attributeCountLimit },
      spanProcessors: [new SimpleSpanProcessor(limitedExporter)],
    });
    const oiTracer = new OITracer({ tracer: limitedProvider.getTracer("test") });
    const langChainTracer = new LangChainTracer(oiTracer);

    const historyLength = 40;
    const inputMessages = Array.from({ length: historyLength }, (_, i) =>
      getLangchainMessage({
        lc_kwargs: { content: `user message ${i}` },
      }),
    );
    const run = getLangchainRun({
      id: "attribute-priority-run",
      inputs: { messages: [inputMessages] },
      outputs: {
        generations: [
          [
            {
              generationInfo: { finish_reason: "stop" },
              message: getLangchainMessage({
                lc_id: ["ai"],
                lc_kwargs: { content: "This is a test." },
              }),
            },
          ],
        ],
        llmOutput: {
          tokenUsage: {
            completionTokens: 5,
            promptTokens: 12,
            totalTokens: 17,
          },
        },
      },
      extra: {
        invocation_params: {
          model_name: "gpt-3.5-turbo",
        },
        metadata: {
          session_id: "session-under-limit",
          ls_provider: "openai",
        },
      },
    });

    await langChainTracer.startTracing(run);
    await langChainTracer["_endTrace"](run);

    const spans = limitedExporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    const attrs = spans[0].attributes;

    expect(Object.keys(attrs).length).toBeLessThanOrEqual(attributeCountLimit);
    expect(spans[0].droppedAttributesCount).toBeGreaterThan(0);

    expect(attrs[OPENINFERENCE_SPAN_KIND]).toBe(OpenInferenceSpanKind.LLM);
    expect(attrs[INPUT_VALUE]).toBeDefined();
    expect(attrs[INPUT_MIME_TYPE]).toBeDefined();
    expect(attrs[OUTPUT_VALUE]).toBeDefined();
    expect(attrs[OUTPUT_MIME_TYPE]).toBeDefined();
    expect(attrs[LLM_MODEL_NAME]).toBe("gpt-3.5-turbo");
    expect(attrs[LLM_FINISH_REASON]).toBe("stop");
    expect(attrs[LLM_TOKEN_COUNT_COMPLETION]).toBe(5);
    expect(attrs[LLM_TOKEN_COUNT_PROMPT]).toBe(12);
    expect(attrs[LLM_TOKEN_COUNT_TOTAL]).toBe(17);
    expect(attrs.metadata).toBe('{"session_id":"session-under-limit","ls_provider":"openai"}');
    expect(attrs[SemanticConventions.SESSION_ID]).toBe("session-under-limit");

    expect(attrs[`${LLM_INPUT_MESSAGES}.${historyLength - 1}.${MESSAGE_CONTENT}`]).toBeUndefined();
  });
});
