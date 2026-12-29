import { context, SpanStatusCode } from "@opentelemetry/api";
import { suppressTracing } from "@opentelemetry/core";
import { registerInstrumentations } from "@opentelemetry/instrumentation";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import OpenAI, { APIPromise, AzureOpenAI } from "openai";
import { zodResponseFormat } from "openai/helpers/zod";
import type { CreateEmbeddingResponse } from "openai/resources/embeddings";
import { Stream } from "openai/streaming";
import { vi } from "vitest";
import { z } from "zod";

import { setPromptTemplate, setSession } from "@arizeai/openinference-core";
import { LLMProvider } from "@arizeai/openinference-semantic-conventions";

import {
  HOST_SUFFIX_TO_PROVIDER,
  getProviderFromHost,
  isPatched,
  OpenAIInstrumentation,
} from "../src";
import { mockAPIPromise } from "./mockAPIPromise";

const ALL_PROVIDER_VALUES = new Set(Object.values(LLMProvider));

// Providers that are not reachable through an OpenAI-compatible endpoint, and so
// intentionally have no host suffix entry here. They are traced by their own
// instrumentation package instead.
const PROVIDERS_WITHOUT_OPENAI_COMPATIBLE_HOST = new Set<string>([LLMProvider.TYPESAFE]);

// Function tools
async function getCurrentLocation() {
  return "Boston"; // Simulate lookup
}

async function getWeather(_args: { location: string }) {
  return { temperature: 52, precipitation: "rainy" };
}

process.env.OPENAI_API_KEY = "fake-api-key";

const memoryExporter = new InMemorySpanExporter();

describe("OpenAIInstrumentation", () => {
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();
  const instrumentation = new OpenAIInstrumentation();
  instrumentation.disable();
  let openai: OpenAI;

  instrumentation.setTracerProvider(tracerProvider);
  // @ts-expect-error the moduleExports property is private. This is needed to make the test work with auto-mocking
  instrumentation._modules[0].moduleExports = OpenAI;

  beforeAll(() => {
    instrumentation.enable();
    openai = new OpenAI({
      apiKey: "fake-api-key",
    });
  });
  afterAll(() => {
    instrumentation.disable();
  });
  beforeEach(() => {
    memoryExporter.reset();
  });
  afterEach(() => {
    vi.clearAllMocks();
  });
  it("is patched", () => {
    expect((OpenAI as { openInferencePatched?: boolean }).openInferencePatched).toBe(true);
    expect(isPatched()).toBe(true);
  });
  it("sets a patched flag correctly to track whether or not openai is instrumented", () => {
    instrumentation.disable();
    expect(isPatched()).toBe(false);
    instrumentation.enable();
    expect(isPatched()).toBe(true);
  });
  it.each([
    ["https://ai-gateway.vercel.sh/v1", "ai-gateway.vercel.sh", 443],
    ["http://localhost:8000/v1", "localhost", 8000],
    ["http://vllm.internal/v1", "vllm.internal", 80],
    ["http://[::1]:8000/v1", "::1", 8000],
  ])(
    "records the server address and port for %s, which has no known provider",
    async (baseURL, serverAddress, serverPort) => {
      const client = new OpenAI({ apiKey: "fake-api-key", baseURL });
      vi.spyOn(client, "post").mockImplementation(
        mockAPIPromise(client, async () => ({
          id: "chatcmpl-1",
          object: "chat.completion",
          created: 1703743645,
          model: "gpt-3.5-turbo-0613",
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: "This is a test." },
              logprobs: null,
              finish_reason: "stop",
            },
          ],
        })),
      );
      await client.chat.completions.create({
        messages: [{ role: "user", content: "Say this is a test" }],
        model: "gpt-3.5-turbo",
      });
      const [span] = memoryExporter.getFinishedSpans();
      expect(span.attributes["server.address"]).toBe(serverAddress);
      expect(span.attributes["server.port"]).toBe(serverPort);
      expect(span.attributes["llm.provider"]).toBeUndefined();
    },
  );
  it("creates a span for chat completions", async () => {
    const response = {
      id: "chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p",
      object: "chat.completion",
      created: 1703743645,
      model: "gpt-3.5-turbo-0613",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "This is a test.",
          },
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: 12,
        completion_tokens: 5,
        total_tokens: 17,
      },
    };
    // Mock out the chat completions endpoint
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );
    await openai.chat.completions.create({
      messages: [{ role: "user", content: "Say this is a test" }],
      model: "gpt-3.5-turbo",
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":"Say this is a test"}],"model":"gpt-3.5-turbo"}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "Say this is a test",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo"}",
        "llm.model_name": "gpt-3.5-turbo-0613",
        "llm.output_messages.0.message.content": "This is a test.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.response.model_name": "gpt-3.5-turbo-0613",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.total": 17,
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p","object":"chat.completion","created":1703743645,"model":"gpt-3.5-turbo-0613","choices":[{"index":0,"message":{"role":"assistant","content":"This is a test."},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  it("captures llm.finish_reason of 'length' on truncated chat completions", async () => {
    const response = {
      id: "chatcmpl-truncated",
      object: "chat.completion",
      created: 1703743645,
      model: "gpt-3.5-turbo-0613",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "This response was truncat",
          },
          logprobs: null,
          finish_reason: "length",
        },
      ],
      usage: {
        prompt_tokens: 12,
        completion_tokens: 5,
        total_tokens: 17,
      },
    };
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );
    await openai.chat.completions.create({
      messages: [{ role: "user", content: "Write a long essay" }],
      model: "gpt-3.5-turbo",
      max_tokens: 5,
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.attributes["llm.finish_reason"]).toBe("length");
  });
  it("captures the token count details for caching", async () => {
    const response = {
      id: "chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p",
      object: "chat.completion",
      created: 1703743645,
      model: "gpt-4o-mini",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "This is a test.",
          },
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: 12,
        completion_tokens: 5,
        total_tokens: 17,
        prompt_tokens_details: {
          cached_tokens: 1,
          cache_write_tokens: 2,
        },
      },
    };
    // Mock out the chat completions endpoint
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );
    await openai.chat.completions.create({
      messages: [{ role: "user", content: "Say this is a test" }],
      model: "gpt-4o-mini",
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":"Say this is a test"}],"model":"gpt-4o-mini"}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "Say this is a test",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-4o-mini"}",
        "llm.model_name": "gpt-4o-mini",
        "llm.output_messages.0.message.content": "This is a test.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-4o-mini",
        "llm.response.model_name": "gpt-4o-mini",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.prompt_details.cache_read": 1,
        "llm.token_count.prompt_details.cache_write": 2,
        "llm.token_count.total": 17,
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p","object":"chat.completion","created":1703743645,"model":"gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":"This is a test."},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":1,"cache_write_tokens":2}}}",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  it("creates a span for completions", async () => {
    const response = {
      id: "cmpl-8fZu1H3VijJUWev9asnxaYyQvJTC9",
      object: "text_completion",
      created: 1704920149,
      model: "gpt-3.5-turbo-instruct",
      choices: [
        {
          text: "This is a test",
          index: 0,
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17 },
    };
    // Mock out the completions endpoint
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );
    await openai.completions.create({
      prompt: "Say this is a test",
      model: "gpt-3.5-turbo-instruct",
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "text/plain",
        "input.value": "Say this is a test",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo-instruct"}",
        "llm.model_name": "gpt-3.5-turbo-instruct",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo-instruct",
        "llm.response.model_name": "gpt-3.5-turbo-instruct",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.total": 17,
        "openinference.span.kind": "LLM",
        "output.mime_type": "text/plain",
        "output.value": "This is a test",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  it("creates a span for embedding create", async () => {
    const response: CreateEmbeddingResponse = {
      object: "list",
      data: [{ object: "embedding", index: 0, embedding: [1, 2, 3] }],
      model: "text-embedding-ada-003-small",
      usage: { prompt_tokens: 4, total_tokens: 4 },
    };

    // Mock out the embedding create endpoint
    vi.spyOn(openai, "post").mockImplementation(() => {
      return new APIPromise(
        openai,
        Promise.resolve({
          requestLogID: "123",
          retryOfRequestLogID: "123",
          startTime: 123,
          response: {
            json: () => Promise.resolve(response),
            text: () => Promise.resolve(JSON.stringify(response)),
            clone: () => ({
              json: () => Promise.resolve(response),
              text: () => Promise.resolve(JSON.stringify(response)),
            }),
            headers: new Headers({ "content-type": "application/json" }),
            status: 200,
            statusText: "OK",
            ok: true,
          } as Response,
          options: {
            method: "post",
            path: "/embeddings",
          },
          controller: new AbortController(),
        }),
      );
    });

    await openai.embeddings.create({
      input: "A happy moment",
      model: "text-embedding-ada-003-small",
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Embeddings");
    // Check the attributes
    expect(span.attributes["embedding.embeddings.0.embedding.text"]).toBe("A happy moment");
    expect(span.attributes["embedding.model_name"]).toBe("text-embedding-ada-003-small");
    expect(span.attributes["input.mime_type"]).toBe("text/plain");
    expect(span.attributes["input.value"]).toBe("A happy moment");
    expect(span.attributes["openinference.span.kind"]).toBe("EMBEDDING");
    expect(span.attributes["llm.provider"]).toBe("openai");
    expect(span.attributes["llm.system"]).toBe("openai");
    expect(span.attributes["llm.token_count.prompt"]).toBe(4);
    expect(span.attributes["llm.token_count.total"]).toBe(4);
    expect(span.attributes["server.address"]).toBe("api.openai.com");
    expect(span.attributes["server.port"]).toBe(443);
  });
  it("can handle streaming responses", async () => {
    // Mock out the post endpoint to return a stream
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        const iterator = () =>
          (async function* () {
            yield { choices: [{ delta: { content: "This is " } }] };
            yield { choices: [{ delta: { content: "a test." } }] };
            yield { choices: [{ delta: {}, finish_reason: "stop" }] };
          })();
        const controller = new AbortController();
        return new Stream(iterator, controller);
      }),
    );
    const stream = await openai.chat.completions.create({
      messages: [{ role: "user", content: "Say this is a test" }],
      model: "gpt-3.5-turbo",
      stream: true,
    });

    let response = "";
    for await (const chunk of stream) {
      if (chunk.choices[0].delta.content) response += chunk.choices[0].delta.content;
    }
    expect(response).toBe("This is a test.");
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":"Say this is a test"}],"model":"gpt-3.5-turbo","stream":true}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "Say this is a test",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo","stream":true}",
        "llm.model_name": "gpt-3.5-turbo",
        "llm.output_messages.0.message.content": "This is a test.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.system": "openai",
        "openinference.span.kind": "LLM",
        "output.mime_type": "text/plain",
        "output.value": "This is a test.",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  it("should capture tool calls", async () => {
    // Mock out the embedding create endpoint
    const response1 = {
      id: "chatcmpl-8hhqZDFTRD0vzExhqWnMLE7viVl7E",
      object: "chat.completion",
      created: 1705427343,
      model: "gpt-3.5-turbo-0613",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_5ERYvu4iTGSvDlcDQjDP3g3J",
                type: "function",
                function: { name: "getCurrentLocation", arguments: "{}" },
              },
            ],
          },
          logprobs: null,
          finish_reason: "tool_calls",
        },
      ],
      usage: { prompt_tokens: 70, completion_tokens: 7, total_tokens: 77 },
      system_fingerprint: null,
    };
    const response2 = {
      id: "chatcmpl-8hhsP9eAplUFYB3mHUJxBkq7IwnjZ",
      object: "chat.completion",
      created: 1705427457,
      model: "gpt-3.5-turbo-0613",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_0LCdYLkdRUt3rV3dawoIFHBf",
                type: "function",
                function: {
                  name: "getWeather",
                  arguments: '{\n  "location": "Boston"\n}',
                },
              },
            ],
          },
          logprobs: null,
          finish_reason: "tool_calls",
        },
      ],
      usage: { prompt_tokens: 86, completion_tokens: 15, total_tokens: 101 },
      system_fingerprint: null,
    };
    const response3 = {
      id: "chatcmpl-8hhtfzSD33tsG7XJiBg4F9MqnXKDp",
      object: "chat.completion",
      created: 1705427535,
      model: "gpt-3.5-turbo-0613",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content:
              "The weather in Boston this week is expected to be rainy with a temperature of 52 degrees.",
          },
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 121, completion_tokens: 20, total_tokens: 141 },
      system_fingerprint: null,
    };
    vi.spyOn(openai, "post")
      .mockImplementationOnce(
        mockAPIPromise(openai, async () => {
          return response1;
        }),
      )
      .mockImplementationOnce(
        mockAPIPromise(openai, async () => {
          return response2;
        }),
      )
      .mockImplementationOnce(
        mockAPIPromise(openai, async () => {
          return response3;
        }),
      );

    const messages = [];
    const runner = openai.chat.completions
      .runTools({
        model: "gpt-3.5-turbo",
        messages: [{ role: "user", content: "How is the weather this week?" }],
        tools: [
          {
            type: "function",
            function: {
              function: getCurrentLocation,
              parameters: { type: "object", properties: {} },
              description: "Get the current location of the user.",
            },
          },
          {
            type: "function",
            function: {
              function: getWeather,
              parse: JSON.parse, // or use a validation library like zod for typesafe parsing.
              description: "Get the weather for a location.",
              parameters: {
                type: "object",
                properties: {
                  location: { type: "string" },
                },
              },
            },
          },
        ],
      })
      .on("message", (message) => messages.push(message));

    const _finalContent = await runner.finalContent();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(3);
    const [span1, span2, span3] = spans;
    expect(span1.name).toBe("OpenAI Chat Completions");
    expect(span1.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"How is the weather this week?"}],"tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}],"tool_choice":"auto","stream":false}",
        "llm.finish_reason": "tool_calls",
        "llm.input_messages.0.message.content": "How is the weather this week?",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo","tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}],"tool_choice":"auto","stream":false}",
        "llm.model_name": "gpt-3.5-turbo-0613",
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": "{}",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "getCurrentLocation",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_5ERYvu4iTGSvDlcDQjDP3g3J",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.response.model_name": "gpt-3.5-turbo-0613",
        "llm.system": "openai",
        "llm.token_count.completion": 7,
        "llm.token_count.prompt": 70,
        "llm.token_count.total": 77,
        "llm.tools.0.tool.json_schema": "{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}}",
        "llm.tools.1.tool.json_schema": "{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}",
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-8hhqZDFTRD0vzExhqWnMLE7viVl7E","object":"chat.completion","created":1705427343,"model":"gpt-3.5-turbo-0613","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_5ERYvu4iTGSvDlcDQjDP3g3J","type":"function","function":{"name":"getCurrentLocation","arguments":"{}"}}]},"logprobs":null,"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":70,"completion_tokens":7,"total_tokens":77},"system_fingerprint":null}",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
    expect(span2.name).toBe("OpenAI Chat Completions");
    expect(span2.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"How is the weather this week?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_5ERYvu4iTGSvDlcDQjDP3g3J","type":"function","function":{"arguments":"{}","name":"getCurrentLocation"}}]},{"role":"tool","tool_call_id":"call_5ERYvu4iTGSvDlcDQjDP3g3J","content":"Boston"}],"tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}],"tool_choice":"auto","stream":false}",
        "llm.finish_reason": "tool_calls",
        "llm.input_messages.0.message.content": "How is the weather this week?",
        "llm.input_messages.0.message.role": "user",
        "llm.input_messages.1.message.role": "assistant",
        "llm.input_messages.1.message.tool_calls.0.tool_call.function.arguments": "{}",
        "llm.input_messages.1.message.tool_calls.0.tool_call.function.name": "getCurrentLocation",
        "llm.input_messages.1.message.tool_calls.0.tool_call.id": "call_5ERYvu4iTGSvDlcDQjDP3g3J",
        "llm.input_messages.2.message.content": "Boston",
        "llm.input_messages.2.message.role": "tool",
        "llm.input_messages.2.message.tool_call_id": "call_5ERYvu4iTGSvDlcDQjDP3g3J",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo","tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}],"tool_choice":"auto","stream":false}",
        "llm.model_name": "gpt-3.5-turbo-0613",
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": "{
        "location": "Boston"
      }",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "getWeather",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_0LCdYLkdRUt3rV3dawoIFHBf",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.response.model_name": "gpt-3.5-turbo-0613",
        "llm.system": "openai",
        "llm.token_count.completion": 15,
        "llm.token_count.prompt": 86,
        "llm.token_count.total": 101,
        "llm.tools.0.tool.json_schema": "{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}}",
        "llm.tools.1.tool.json_schema": "{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}",
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-8hhsP9eAplUFYB3mHUJxBkq7IwnjZ","object":"chat.completion","created":1705427457,"model":"gpt-3.5-turbo-0613","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_0LCdYLkdRUt3rV3dawoIFHBf","type":"function","function":{"name":"getWeather","arguments":"{\\n  \\"location\\": \\"Boston\\"\\n}"}}]},"logprobs":null,"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":86,"completion_tokens":15,"total_tokens":101},"system_fingerprint":null}",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
    expect(span3.name).toBe("OpenAI Chat Completions");
    expect(span3.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"How is the weather this week?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_5ERYvu4iTGSvDlcDQjDP3g3J","type":"function","function":{"arguments":"{}","name":"getCurrentLocation"}}]},{"role":"tool","tool_call_id":"call_5ERYvu4iTGSvDlcDQjDP3g3J","content":"Boston"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_0LCdYLkdRUt3rV3dawoIFHBf","type":"function","function":{"arguments":"{\\n  \\"location\\": \\"Boston\\"\\n}","name":"getWeather"}}]},{"role":"tool","tool_call_id":"call_0LCdYLkdRUt3rV3dawoIFHBf","content":"{\\"temperature\\":52,\\"precipitation\\":\\"rainy\\"}"}],"tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}],"tool_choice":"auto","stream":false}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "How is the weather this week?",
        "llm.input_messages.0.message.role": "user",
        "llm.input_messages.1.message.role": "assistant",
        "llm.input_messages.1.message.tool_calls.0.tool_call.function.arguments": "{}",
        "llm.input_messages.1.message.tool_calls.0.tool_call.function.name": "getCurrentLocation",
        "llm.input_messages.1.message.tool_calls.0.tool_call.id": "call_5ERYvu4iTGSvDlcDQjDP3g3J",
        "llm.input_messages.2.message.content": "Boston",
        "llm.input_messages.2.message.role": "tool",
        "llm.input_messages.2.message.tool_call_id": "call_5ERYvu4iTGSvDlcDQjDP3g3J",
        "llm.input_messages.3.message.role": "assistant",
        "llm.input_messages.3.message.tool_calls.0.tool_call.function.arguments": "{
        "location": "Boston"
      }",
        "llm.input_messages.3.message.tool_calls.0.tool_call.function.name": "getWeather",
        "llm.input_messages.3.message.tool_calls.0.tool_call.id": "call_0LCdYLkdRUt3rV3dawoIFHBf",
        "llm.input_messages.4.message.content": "{"temperature":52,"precipitation":"rainy"}",
        "llm.input_messages.4.message.role": "tool",
        "llm.input_messages.4.message.tool_call_id": "call_0LCdYLkdRUt3rV3dawoIFHBf",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo","tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}],"tool_choice":"auto","stream":false}",
        "llm.model_name": "gpt-3.5-turbo-0613",
        "llm.output_messages.0.message.content": "The weather in Boston this week is expected to be rainy with a temperature of 52 degrees.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.response.model_name": "gpt-3.5-turbo-0613",
        "llm.system": "openai",
        "llm.token_count.completion": 20,
        "llm.token_count.prompt": 121,
        "llm.token_count.total": 141,
        "llm.tools.0.tool.json_schema": "{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}}",
        "llm.tools.1.tool.json_schema": "{"type":"function","function":{"name":"getWeather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"description":"Get the weather for a location."}}",
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-8hhtfzSD33tsG7XJiBg4F9MqnXKDp","object":"chat.completion","created":1705427535,"model":"gpt-3.5-turbo-0613","choices":[{"index":0,"message":{"role":"assistant","content":"The weather in Boston this week is expected to be rainy with a temperature of 52 degrees."},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":121,"completion_tokens":20,"total_tokens":141},"system_fingerprint":null}",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  it("should capture tool calls with streaming", async () => {
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        const iterator = () =>
          (async function* () {
            yield {
              id: "chatcmpl-8iA39kCtuVHIVDr9AnBdJZjgSjNWL",
              object: "chat.completion.chunk",
              created: 1705535755,
              model: "gpt-3.5-turbo-0613",
              system_fingerprint: null,
              choices: [
                {
                  index: 0,
                  delta: {
                    role: "assistant",
                    content: null,
                    tool_calls: [
                      {
                        index: 0,
                        id: "call_PGkcUg2u6vYrCpTn0e9ofykY",
                        type: "function",
                        function: { name: "getWeather", arguments: "" },
                      },
                    ],
                  },
                  logprobs: null,
                  finish_reason: null,
                },
              ],
            };
            yield {
              id: "chatcmpl-8iA39kCtuVHIVDr9AnBdJZjgSjNWL",
              object: "chat.completion.chunk",
              created: 1705535755,
              model: "gpt-3.5-turbo-0613",
              system_fingerprint: null,
              choices: [
                {
                  index: 0,
                  delta: {
                    tool_calls: [{ index: 0, function: { arguments: "{}" } }],
                  },
                  logprobs: null,
                  finish_reason: null,
                },
              ],
            };
            yield {
              id: "chatcmpl-8iA39kCtuVHIVDr9AnBdJZjgSjNWL",
              object: "chat.completion.chunk",
              created: 1705535755,
              model: "gpt-3.5-turbo-0613",
              system_fingerprint: null,
              choices: [
                {
                  index: 0,
                  delta: {},
                  logprobs: null,
                  finish_reason: "tool_calls",
                },
              ],
            };
          })();
        const controller = new AbortController();
        return new Stream(iterator, controller);
      }),
    );
    const stream = await openai.chat.completions.create({
      messages: [{ role: "user", content: "What's the weather today?" }],
      model: "gpt-3.5-turbo",
      tools: [
        {
          type: "function",
          function: {
            name: "getCurrentLocation",
            parameters: { type: "object", properties: {} },
            description: "Get the current location of the user.",
          },
        },
        {
          type: "function",
          function: {
            name: "getWeather",
            description: "Get the weather for a location.",
            parameters: {
              type: "object",
              properties: {
                location: { type: "string" },
              },
            },
          },
        },
      ],
      stream: true,
    });

    let response = "";
    for await (const chunk of stream) {
      if (chunk.choices[0].delta.content) response += chunk.choices[0].delta.content;
    }
    // When a tool is called, the content is empty
    expect(response).toBe("");
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":"What's the weather today?"}],"model":"gpt-3.5-turbo","tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","description":"Get the weather for a location.","parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}],"stream":true}",
        "llm.finish_reason": "tool_calls",
        "llm.input_messages.0.message.content": "What's the weather today?",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo","tools":[{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}},{"type":"function","function":{"name":"getWeather","description":"Get the weather for a location.","parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}],"stream":true}",
        "llm.model_name": "gpt-3.5-turbo-0613",
        "llm.output_messages.0.message.content": "",
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": "{}",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "getWeather",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_PGkcUg2u6vYrCpTn0e9ofykY",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.response.model_name": "gpt-3.5-turbo-0613",
        "llm.system": "openai",
        "llm.tools.0.tool.json_schema": "{"type":"function","function":{"name":"getCurrentLocation","parameters":{"type":"object","properties":{}},"description":"Get the current location of the user."}}",
        "llm.tools.1.tool.json_schema": "{"type":"function","function":{"name":"getWeather","description":"Get the weather for a location.","parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}",
        "openinference.span.kind": "LLM",
        "output.mime_type": "text/plain",
        "output.value": "",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  describe("parallel tool calls with streaming", () => {
    // Streams one chunk per entry, each carrying the given tool call deltas
    const streamToolCallDeltas = async (toolCallDeltas: object[][]) => {
      vi.spyOn(openai, "post").mockImplementation(
        mockAPIPromise(openai, async () => {
          const iterator = () =>
            (async function* () {
              for (const tool_calls of toolCallDeltas) {
                yield {
                  id: "chatcmpl-parallel",
                  object: "chat.completion.chunk",
                  created: 1705535755,
                  model: "gpt-4o-mini",
                  choices: [{ index: 0, delta: { tool_calls }, finish_reason: null }],
                };
              }
              yield {
                id: "chatcmpl-parallel",
                object: "chat.completion.chunk",
                created: 1705535755,
                model: "gpt-4o-mini",
                choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
              };
            })();
          return new Stream(iterator, new AbortController());
        }),
      );
      const stream = await openai.chat.completions.create({
        messages: [{ role: "user", content: "What's the weather in Paris and Tokyo?" }],
        model: "gpt-4o-mini",
        stream: true,
      });
      for await (const _chunk of stream) {
        // consume the stream
      }
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      return Object.fromEntries(
        Object.entries(spans[0].attributes).filter(([key]) => key.includes(".tool_calls.")),
      );
    };

    it("keys each tool call by its index when calls arrive in separate chunks", async () => {
      const attributes = await streamToolCallDeltas([
        [
          {
            index: 0,
            id: "call_paris",
            type: "function",
            function: { name: "get_weather", arguments: "" },
          },
        ],
        [{ index: 0, function: { arguments: '{"city":' } }],
        [{ index: 0, function: { arguments: '"Paris"}' } }],
        [
          {
            index: 1,
            id: "call_tokyo",
            type: "function",
            function: { name: "get_weather", arguments: "" },
          },
        ],
        [{ index: 1, function: { arguments: '{"city":"Tokyo"}' } }],
      ]);
      expect(attributes).toEqual({
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_paris",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "get_weather",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments":
          '{"city":"Paris"}',
        "llm.output_messages.0.message.tool_calls.1.tool_call.id": "call_tokyo",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.name": "get_weather",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments":
          '{"city":"Tokyo"}',
      });
    });

    it("keys each tool call by its index when several calls share a chunk", async () => {
      const attributes = await streamToolCallDeltas([
        [
          {
            index: 0,
            id: "call_paris",
            type: "function",
            function: { name: "get_weather", arguments: "" },
          },
          {
            index: 1,
            id: "call_tokyo",
            type: "function",
            function: { name: "get_weather", arguments: "" },
          },
        ],
        [{ index: 1, function: { arguments: '{"city":"Tokyo"}' } }],
        [{ index: 0, function: { arguments: '{"city":"Paris"}' } }],
      ]);
      expect(attributes).toEqual({
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_paris",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "get_weather",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments":
          '{"city":"Paris"}',
        "llm.output_messages.0.message.tool_calls.1.tool_call.id": "call_tokyo",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.name": "get_weather",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments":
          '{"city":"Tokyo"}',
      });
    });

    it("separates tool calls that arrive without an index", async () => {
      // Gemini's OpenAI-compatible endpoint omits the index
      const attributes = await streamToolCallDeltas([
        [
          {
            id: "call_paris",
            type: "function",
            function: { name: "get_weather", arguments: '{"city":"Paris"}' },
          },
        ],
        [
          {
            id: "call_tokyo",
            type: "function",
            function: { name: "get_weather", arguments: '{"city":' },
          },
        ],
        [{ function: { arguments: '"Tokyo"}' } }],
        [{ type: "function", function: { name: "get_time", arguments: '{"city":"Lima"}' } }],
      ]);
      expect(attributes).toEqual({
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_paris",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "get_weather",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments":
          '{"city":"Paris"}',
        "llm.output_messages.0.message.tool_calls.1.tool_call.id": "call_tokyo",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.name": "get_weather",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments":
          '{"city":"Tokyo"}',
        "llm.output_messages.0.message.tool_calls.2.tool_call.function.name": "get_time",
        "llm.output_messages.0.message.tool_calls.2.tool_call.function.arguments":
          '{"city":"Lima"}',
      });
    });
  });
  describe("streaming span status", () => {
    const contentChunk = (content: string, finish_reason: string | null = null) => ({
      id: "chatcmpl-status",
      object: "chat.completion.chunk",
      created: 1705535755,
      model: "gpt-4o-mini",
      choices: [{ index: 0, delta: { content }, finish_reason }],
    });
    // Mocks a stream that yields the given chunks and then awaits `end`, which can throw
    const mockStream = (chunks: object[], end?: (signal: AbortSignal) => Promise<void>) => {
      const controller = new AbortController();
      vi.spyOn(openai, "post").mockImplementation(
        mockAPIPromise(openai, async () => {
          const iterator = () =>
            (async function* () {
              for (const chunk of chunks) {
                yield chunk;
              }
              await end?.(controller.signal);
            })();
          return new Stream(iterator, controller);
        }),
      );
      return controller;
    };
    const createStream = () =>
      openai.chat.completions.create({
        messages: [{ role: "user", content: "Say this is a test" }],
        model: "gpt-4o-mini",
        stream: true,
      });

    it("ends the span with status OK when the stream completes", async () => {
      mockStream([contentChunk("This is "), contentChunk("a test.", "stop")]);
      for await (const _chunk of await createStream()) {
        // consume the stream
      }
      const [span] = memoryExporter.getFinishedSpans();
      expect(span.status).toEqual({ code: SpanStatusCode.OK });
      expect(span.attributes["output.value"]).toBe("This is a test.");
    });

    it("ends the span with status ERROR when the stream fails", async () => {
      mockStream([contentChunk("This is ")], async () => {
        throw new Error("connection reset");
      });
      const stream = await createStream();
      await expect(async () => {
        for await (const _chunk of stream) {
          // consume the stream
        }
      }).rejects.toThrow("connection reset");
      await vi.waitFor(() => expect(memoryExporter.getFinishedSpans()).toHaveLength(1));
      const [span] = memoryExporter.getFinishedSpans();
      expect(span.status).toEqual({ code: SpanStatusCode.ERROR, message: "connection reset" });
      expect(span.events.map((event) => event.name)).toEqual(["exception"]);
      expect(span.events[0].attributes?.["exception.message"]).toBe("connection reset");
      // What was streamed before the failure is still recorded
      expect(span.attributes["output.value"]).toBe("This is ");
    });

    it("leaves the status unset when the stream is aborted", async () => {
      // Like the SDK, the stream waits on the server and then ends quietly once aborted
      const controller = mockStream(
        [contentChunk("This is ")],
        (signal) => new Promise((resolve) => signal.addEventListener("abort", () => resolve())),
      );
      for await (const _chunk of await createStream()) {
        controller.abort();
      }
      await vi.waitFor(() => expect(memoryExporter.getFinishedSpans()).toHaveLength(1));
      const [span] = memoryExporter.getFinishedSpans();
      expect(span.status).toEqual({ code: SpanStatusCode.UNSET });
      expect(span.attributes["output.value"]).toBe("This is ");
    });
  });
  it("should capture a function call with streaming", async () => {
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        const iterator = () =>
          (async function* () {
            yield {
              id: "chatcmpl-8iA39kCtuVHIVDr9AnBdJZjgSjNWL",
              object: "chat.completion.chunk",
              created: 1705535755,
              model: "gpt-3.5-turbo-0613",
              system_fingerprint: null,
              choices: [
                {
                  index: 0,
                  delta: {
                    role: "assistant",
                    content: null,
                    function_call: { name: "getWeather", arguments: "" },
                  },
                  logprobs: null,
                  finish_reason: null,
                },
              ],
            };
            yield {
              id: "chatcmpl-8iA39kCtuVHIVDr9AnBdJZjgSjNWL",
              object: "chat.completion.chunk",
              created: 1705535755,
              model: "gpt-3.5-turbo-0613",
              system_fingerprint: null,
              choices: [
                {
                  index: 0,
                  delta: { function_call: { arguments: "{}" } },
                  logprobs: null,
                  finish_reason: null,
                },
              ],
            };
            yield {
              id: "chatcmpl-8iA39kCtuVHIVDr9AnBdJZjgSjNWL",
              object: "chat.completion.chunk",
              created: 1705535755,
              model: "gpt-3.5-turbo-0613",
              system_fingerprint: null,
              choices: [
                {
                  index: 0,
                  delta: {},
                  logprobs: null,
                  finish_reason: "function_call",
                },
              ],
            };
          })();
        const controller = new AbortController();
        return new Stream(iterator, controller);
      }),
    );
    const stream = await openai.chat.completions.create({
      messages: [{ role: "user", content: "What's the weather today?" }],
      model: "gpt-3.5-turbo",
      functions: [
        {
          name: "getWeather",
          description: "Get the weather for a location.",
          parameters: {
            type: "object",
            properties: {
              location: { type: "string" },
            },
          },
        },
        {
          name: "getCurrentLocation",
          description: "Get the current location of the user.",
          parameters: { type: "object", properties: {} },
        },
      ],
      stream: true,
    });

    let response = "";
    for await (const chunk of stream) {
      if (chunk.choices[0].delta.content) response += chunk.choices[0].delta.content;
    }
    // When a tool is called, the content is empty
    expect(response).toBe("");
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":"What's the weather today?"}],"model":"gpt-3.5-turbo","functions":[{"name":"getWeather","description":"Get the weather for a location.","parameters":{"type":"object","properties":{"location":{"type":"string"}}}},{"name":"getCurrentLocation","description":"Get the current location of the user.","parameters":{"type":"object","properties":{}}}],"stream":true}",
        "llm.finish_reason": "function_call",
        "llm.input_messages.0.message.content": "What's the weather today?",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo","functions":[{"name":"getWeather","description":"Get the weather for a location.","parameters":{"type":"object","properties":{"location":{"type":"string"}}}},{"name":"getCurrentLocation","description":"Get the current location of the user.","parameters":{"type":"object","properties":{}}}],"stream":true}",
        "llm.model_name": "gpt-3.5-turbo-0613",
        "llm.output_messages.0.message.content": "",
        "llm.output_messages.0.message.function_call_arguments_json": "{}",
        "llm.output_messages.0.message.function_call_name": "getWeather",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.response.model_name": "gpt-3.5-turbo-0613",
        "llm.system": "openai",
        "openinference.span.kind": "LLM",
        "output.mime_type": "text/plain",
        "output.value": "",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  it("should not emit a span if tracing is suppressed", async () => {
    const response = {
      id: "chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p",
      object: "chat.completion",
      created: 1703743645,
      model: "gpt-3.5-turbo-0613",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "This is a test.",
          },
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: 12,
        completion_tokens: 5,
        total_tokens: 17,
      },
    };
    // Mock out the chat completions endpoint
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );
    const _response = await new Promise((resolve, _reject) => {
      context.with(suppressTracing(context.active()), () => {
        resolve(
          openai.chat.completions.create({
            messages: [{ role: "user", content: "Say this is a test" }],
            model: "gpt-3.5-turbo",
          }),
        );
      });
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(0);
  });
  it("should capture image in request", async () => {
    const response = {
      id: "chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p",
      object: "chat.completion",
      created: 1703743645,
      model: "gpt-3.5-turbo-0613",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "This is a test.",
          },
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: 12,
        completion_tokens: 5,
        total_tokens: 17,
      },
    };
    // Mock out the chat completions endpoint
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );
    await openai.chat.completions.create({
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "Say this is a test" },
            {
              type: "image_url",
              image_url: {
                url: "data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw==",
              },
            },
          ],
        },
      ],
      model: "gpt-3.5-turbo",
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":[{"type":"text","text":"Say this is a test"},{"type":"image_url","image_url":{"url":"data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw=="}}]}],"model":"gpt-3.5-turbo"}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.contents.0.message_content.text": "Say this is a test",
        "llm.input_messages.0.message.contents.0.message_content.type": "text",
        "llm.input_messages.0.message.contents.1.message_content.image.image.url": "data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw==",
        "llm.input_messages.0.message.contents.1.message_content.type": "image",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo"}",
        "llm.model_name": "gpt-3.5-turbo-0613",
        "llm.output_messages.0.message.content": "This is a test.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo",
        "llm.response.model_name": "gpt-3.5-turbo-0613",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.total": 17,
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p","object":"chat.completion","created":1703743645,"model":"gpt-3.5-turbo-0613","choices":[{"index":0,"message":{"role":"assistant","content":"This is a test."},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });

  it("should capture context attributes and add them to spans", async () => {
    const response = {
      id: "cmpl-8fZu1H3VijJUWev9asnxaYyQvJTC9",
      object: "text_completion",
      created: 1704920149,
      model: "gpt-3.5-turbo-instruct",
      choices: [
        {
          text: "This is a test",
          index: 0,
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17 },
    };
    // Mock out the completions endpoint
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );
    await context.with(
      setSession(
        setPromptTemplate(context.active(), {
          template: "hello {name}",
          variables: { name: "world" },
          version: "V1.0",
        }),
        { sessionId: "session-id" },
      ),
      async () => {
        await openai.completions.create({
          prompt: "Say this is a test",
          model: "gpt-3.5-turbo-instruct",
        });
      },
    );
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "text/plain",
        "input.value": "Say this is a test",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo-instruct"}",
        "llm.model_name": "gpt-3.5-turbo-instruct",
        "llm.prompt_template.template": "hello {name}",
        "llm.prompt_template.variables": "{"name":"world"}",
        "llm.prompt_template.version": "V1.0",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo-instruct",
        "llm.response.model_name": "gpt-3.5-turbo-instruct",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.total": 17,
        "openinference.span.kind": "LLM",
        "output.mime_type": "text/plain",
        "output.value": "This is a test",
        "server.address": "api.openai.com",
        "server.port": 443,
        "session.id": "session-id",
      }
    `);
  });
  it("creates a span for chat completions parse", async () => {
    const response = {
      id: "chatcmpl-parseTest",
      object: "chat.completion",
      created: 1706000000,
      model: "gpt-4o-2024-08-06",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: '{"name":"science fair","date":"Friday","participants":["Alice","Bob"]}',
          },
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
    };

    // Mock out the post method that chat completions uses internally
    vi.spyOn(openai, "post").mockImplementation(() => {
      // Create a full APIPromise-like object that satisfies all OpenAI SDK expectations
      const apiPromise = new APIPromise(
        openai,
        Promise.resolve({
          requestLogID: "123",
          retryOfRequestLogID: "123",
          startTime: 123,
          response: {
            json: () => Promise.resolve(response),
            text: () => Promise.resolve(JSON.stringify(response)),
            clone: () => ({
              json: () => Promise.resolve(response),
              text: () => Promise.resolve(JSON.stringify(response)),
            }),
            headers: new Headers({ "content-type": "application/json" }),
            status: 200,
            statusText: "OK",
            ok: true,
          } as Response,
          options: {
            method: "post",
            path: "/chat/completions",
          },
          controller: new AbortController(),
        }),
      );
      return apiPromise;
    });

    const CalendarEvent = z.object({
      name: z.string(),
      date: z.string(),
      participants: z.array(z.string()),
    });

    // Invoke the helper method under test
    await openai.chat.completions.parse({
      model: "gpt-4o-2024-08-06",
      messages: [
        { role: "system", content: "Extract the event information." },
        {
          role: "user",
          content: "Alice and Bob are going to a science fair on Friday.",
        },
      ],
      response_format: zodResponseFormat(CalendarEvent, "event"),
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"model":"gpt-4o-2024-08-06","messages":[{"role":"system","content":"Extract the event information."},{"role":"user","content":"Alice and Bob are going to a science fair on Friday."}],"response_format":{"type":"json_schema","json_schema":{"name":"event","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"date":{"type":"string"},"participants":{"type":"array","items":{"type":"string"}}},"required":["name","date","participants"],"additionalProperties":false,"$schema":"http://json-schema.org/draft-07/schema#"}}}}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "Extract the event information.",
        "llm.input_messages.0.message.role": "system",
        "llm.input_messages.1.message.content": "Alice and Bob are going to a science fair on Friday.",
        "llm.input_messages.1.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-4o-2024-08-06","response_format":{"type":"json_schema","json_schema":{"name":"event","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"date":{"type":"string"},"participants":{"type":"array","items":{"type":"string"}}},"required":["name","date","participants"],"additionalProperties":false,"$schema":"http://json-schema.org/draft-07/schema#"}}}}",
        "llm.model_name": "gpt-4o-2024-08-06",
        "llm.output_messages.0.message.content": "{"name":"science fair","date":"Friday","participants":["Alice","Bob"]}",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-4o-2024-08-06",
        "llm.response.model_name": "gpt-4o-2024-08-06",
        "llm.system": "openai",
        "llm.token_count.completion": 10,
        "llm.token_count.prompt": 20,
        "llm.token_count.total": 30,
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-parseTest","object":"chat.completion","created":1706000000,"model":"gpt-4o-2024-08-06","choices":[{"index":0,"message":{"role":"assistant","content":"{\\"name\\":\\"science fair\\",\\"date\\":\\"Friday\\",\\"participants\\":[\\"Alice\\",\\"Bob\\"]}"},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}}",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
  // https://github.com/Arize-ai/openinference/issues/3845: a rejected create() must
  // still end its span, otherwise failed calls vanish from traces.
  describe("rejected create() (#3845)", () => {
    const rejectPost = (reason: unknown) =>
      vi
        .spyOn(openai, "post")
        .mockImplementation(
          () => new APIPromise(openai, Promise.reject(reason), () => undefined as never),
        );

    it.each([
      [
        "chat.completions",
        "OpenAI Chat Completions",
        () =>
          openai.chat.completions.create({
            messages: [{ role: "user", content: "boom" }],
            model: "gpt-3.5-turbo",
          }),
      ],
      [
        "streaming chat.completions",
        "OpenAI Chat Completions",
        () =>
          openai.chat.completions.create({
            messages: [{ role: "user", content: "boom" }],
            model: "gpt-3.5-turbo",
            stream: true,
          }),
      ],
      [
        "completions",
        "OpenAI Completions",
        () => openai.completions.create({ prompt: "boom", model: "gpt-3.5-turbo-instruct" }),
      ],
      [
        "embeddings",
        "OpenAI Embeddings",
        () => openai.embeddings.create({ input: "boom", model: "text-embedding-ada-002" }),
      ],
      [
        "responses",
        "OpenAI Responses",
        () => openai.responses.create({ input: "boom", model: "gpt-4o" }),
      ],
    ])(
      "ends the span with an ERROR status when %s.create() rejects",
      async (_, spanName, create) => {
        rejectPost(new Error("request failed"));

        await expect(create()).rejects.toThrow("request failed");

        const spans = memoryExporter.getFinishedSpans();
        expect(spans.length).toBe(1);
        expect(spans[0].name).toBe(spanName);
        expect(spans[0].status).toEqual({ code: SpanStatusCode.ERROR, message: "request failed" });
        expect(spans[0].events.map((event) => event.name)).toEqual(["exception"]);
      },
    );

    it("ends the span when create() rejects with a non-Error value", async () => {
      rejectPost("plain string rejection");

      await expect(
        openai.chat.completions.create({
          messages: [{ role: "user", content: "boom" }],
          model: "gpt-3.5-turbo",
        }),
      ).rejects.toBe("plain string rejection");

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].status).toEqual({
        code: SpanStatusCode.ERROR,
        message: "plain string rejection",
      });
      expect(spans[0].events.map((event) => event.name)).toEqual(["exception"]);
    });

    it("leaves the body readable for callers of asResponse()", async () => {
      // Observing the rejection must not parse the response: that would consume the
      // body before a caller of asResponse() could read it.
      const completion = { id: "chatcmpl-1", object: "chat.completion", choices: [] };
      // A stub fetch, not a post mock: a vi.spyOn mock awaits the returned
      // APIPromise to record its result, which would itself consume the body.
      const client = new OpenAI({
        apiKey: "fake-api-key",
        fetch: async () =>
          new Response(JSON.stringify(completion), {
            headers: { "content-type": "application/json" },
          }),
      });

      const response = await client.chat.completions
        .create({ messages: [{ role: "user", content: "hi" }], model: "gpt-3.5-turbo" })
        .asResponse();

      expect(await response.json()).toEqual(completion);
      // The span ends in a timer: let it finish so it does not reach the next test.
      await vi.waitFor(() => expect(memoryExporter.getFinishedSpans().length).toBe(1));
    });
  });

  describe("create() without a parsed result", () => {
    // A stub fetch, not a post mock: a vi.spyOn mock awaits the returned
    // APIPromise to record its result, which would itself parse the body.
    const createClient = (body: string) =>
      new OpenAI({
        apiKey: "fake-api-key",
        fetch: async () => new Response(body, { headers: { "content-type": "application/json" } }),
      });
    const messages = [{ role: "user" as const, content: "hi" }];
    // The span of a raw response ends in a timer, to leave time to await the result too.
    const afterTimers = () => new Promise((resolve) => setTimeout(resolve, 5));

    const createCalls: Array<[string, (client: OpenAI) => APIPromise<unknown>]> = [
      [
        "OpenAI Chat Completions",
        (client) => client.chat.completions.create({ model: "gpt-4o", messages }),
      ],
      [
        "OpenAI Completions",
        (client) => client.completions.create({ model: "gpt-3.5-turbo-instruct", prompt: "hi" }),
      ],
      [
        "OpenAI Embeddings",
        (client) => client.embeddings.create({ model: "text-embedding-3-small", input: "hi" }),
      ],
      ["OpenAI Responses", (client) => client.responses.create({ model: "gpt-4o", input: "hi" })],
      [
        "OpenAI Decisions",
        (client) =>
          client.decisions.create({
            model: "gpt-4o",
            input: "hi",
            decisions: [],
          } as unknown as Parameters<typeof client.decisions.create>[0]),
      ],
    ];

    it.each(createCalls)("ends the %s span for callers of asResponse()", async (name, create) => {
      const response = await create(createClient(`{"id":"1"}`)).asResponse();

      expect(await response.json()).toEqual({ id: "1" });
      await afterTimers();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.map((span) => span.name)).toEqual([name]);
      expect(spans[0].status).toEqual({ code: SpanStatusCode.OK });
    });

    it.each(createCalls)("ends the %s span when the body is not JSON", async (name, create) => {
      await expect(create(createClient("not json")).then((result) => result)).rejects.toThrow(
        SyntaxError,
      );

      const spans = memoryExporter.getFinishedSpans();
      expect(spans.map((span) => span.name)).toEqual([name]);
      expect(spans[0].status.code).toBe(SpanStatusCode.ERROR);
      expect(spans[0].events.map((event) => event.name)).toEqual(["exception"]);
    });

    // parse() derives a new APIPromise from the one create() returns.
    const parseCalls: Array<[string, (client: OpenAI) => APIPromise<unknown>]> = [
      [
        "OpenAI Chat Completions",
        (client) => client.chat.completions.parse({ model: "gpt-4o", messages }),
      ],
      ["OpenAI Responses", (client) => client.responses.parse({ model: "gpt-4o", input: "hi" })],
    ];

    it.each(parseCalls)(
      "ends the %s span for callers of parse().asResponse()",
      async (name, parse) => {
        await parse(createClient(`{"id":"1"}`)).asResponse();
        await afterTimers();

        const spans = memoryExporter.getFinishedSpans();
        expect(spans.map((span) => span.name)).toEqual([name]);
        expect(spans[0].status).toEqual({ code: SpanStatusCode.OK });
      },
    );

    it.each(parseCalls)(
      "ends the %s span when the body given to parse() is not JSON",
      async (name, parse) => {
        await expect(parse(createClient("not json")).then((result) => result)).rejects.toThrow(
          SyntaxError,
        );

        const spans = memoryExporter.getFinishedSpans();
        expect(spans.map((span) => span.name)).toEqual([name]);
        expect(spans[0].status.code).toBe(SpanStatusCode.ERROR);
      },
    );

    it("records the result once for callers of withResponse()", async () => {
      const completion = { id: "1", object: "chat.completion", model: "gpt-4o", choices: [] };
      const { data } = await createClient(JSON.stringify(completion))
        .chat.completions.create({ model: "gpt-4o", messages })
        .withResponse();

      expect(data).toEqual(completion);
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].attributes["output.value"]).toBe(JSON.stringify(completion));
    });

    it("records the result for callers that await after asResponse()", async () => {
      const completion = { id: "1", object: "chat.completion", model: "gpt-4o", choices: [] };
      const request = createClient(JSON.stringify(completion)).chat.completions.create({
        model: "gpt-4o",
        messages,
      });
      await request.asResponse();

      expect(await request).toEqual(completion);
      await afterTimers();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].attributes["output.value"]).toBe(JSON.stringify(completion));
    });

    it("records embeddings for callers that await after asResponse()", async () => {
      const embeddings = {
        object: "list",
        model: "text-embedding-3-small",
        data: [{ object: "embedding", index: 0, embedding: [0.5, 0.25] }],
        usage: { prompt_tokens: 3, total_tokens: 3 },
      };
      const request = createClient(JSON.stringify(embeddings)).embeddings.create({
        model: "text-embedding-3-small",
        input: "hi",
        encoding_format: "float",
      });
      await request.asResponse();
      await request;

      await afterTimers();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].attributes["llm.token_count.prompt"]).toBe(3);
    });
  });
});

describe("OpenAIInstrumentation with TraceConfig", () => {
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();
  const instrumentation = new OpenAIInstrumentation({
    traceConfig: { hideInputs: true },
  });
  instrumentation.disable();
  let openai: OpenAI;

  instrumentation.setTracerProvider(tracerProvider);
  // @ts-expect-error the moduleExports property is private. This is needed to make the test work with auto-mocking
  instrumentation._modules[0].moduleExports = OpenAI;

  beforeAll(() => {
    instrumentation.enable();
    openai = new OpenAI({
      apiKey: "fake-api-key",
    });
  });
  afterAll(() => {
    instrumentation.disable();
  });
  beforeEach(() => {
    memoryExporter.reset();
  });
  afterEach(() => {
    vi.clearAllMocks();
  });
  it("is patched", () => {
    expect((OpenAI as { openInferencePatched?: boolean }).openInferencePatched).toBe(true);
    expect(isPatched()).toBe(true);
  });
  it("should respect a trace config and mask attributes accordingly", async () => {
    const response = {
      id: "cmpl-8fZu1H3VijJUWev9asnxaYyQvJTC9",
      object: "text_completion",
      created: 1704920149,
      model: "gpt-3.5-turbo-instruct",
      choices: [
        {
          text: "This is a test",
          index: 0,
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17 },
    };
    // Mock out the completions endpoint
    vi.spyOn(openai, "post").mockImplementation(
      mockAPIPromise(openai, async () => {
        return response;
      }),
    );

    await openai.completions.create({
      prompt: "Say this is a test",
      model: "gpt-3.5-turbo-instruct",
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.value": "__REDACTED__",
        "llm.invocation_parameters": "{"model":"gpt-3.5-turbo-instruct"}",
        "llm.model_name": "gpt-3.5-turbo-instruct",
        "llm.provider": "openai",
        "llm.request.model_name": "gpt-3.5-turbo-instruct",
        "llm.response.model_name": "gpt-3.5-turbo-instruct",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.total": 17,
        "openinference.span.kind": "LLM",
        "output.mime_type": "text/plain",
        "output.value": "This is a test",
        "server.address": "api.openai.com",
        "server.port": 443,
      }
    `);
  });
});

describe("AzureOpenAIInstrumentation", () => {
  const tracerProvider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  tracerProvider.register();
  const instrumentation = new OpenAIInstrumentation();
  instrumentation.disable();
  let azureOpenai: AzureOpenAI;

  instrumentation.setTracerProvider(tracerProvider);
  // @ts-expect-error the moduleExports property is private. This is needed to make the test work with auto-mocking
  instrumentation._modules[0].moduleExports = OpenAI;

  beforeAll(() => {
    instrumentation.enable();
    azureOpenai = new AzureOpenAI({
      apiKey: "fake-api-key",
      endpoint: "https://my-azure-openai.openai.azure.com",
      apiVersion: "2024-02-15-preview",
    });
  });
  afterAll(() => {
    instrumentation.disable();
  });
  beforeEach(() => {
    memoryExporter.reset();
  });
  afterEach(() => {
    vi.clearAllMocks();
  });

  it("is patched", () => {
    expect((OpenAI as { openInferencePatched?: boolean }).openInferencePatched).toBe(true);
    expect(isPatched()).toBe(true);
  });

  it("creates a span for chat completions", async () => {
    const response = {
      id: "chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p",
      object: "chat.completion",
      created: 1703743645,
      model: "gpt-35-turbo",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "This is a test.",
          },
          logprobs: null,
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: 12,
        completion_tokens: 5,
        total_tokens: 17,
      },
    };
    // Mock out the chat completions endpoint
    vi.spyOn(azureOpenai, "post").mockImplementation(
      mockAPIPromise(azureOpenai, async () => {
        return response;
      }),
    );
    await azureOpenai.chat.completions.create({
      messages: [{ role: "user", content: "Say this is a test" }],
      model: "gpt-35-turbo",
    });
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":"Say this is a test"}],"model":"gpt-35-turbo"}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "Say this is a test",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-35-turbo"}",
        "llm.model_name": "gpt-35-turbo",
        "llm.output_messages.0.message.content": "This is a test.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "azure",
        "llm.request.model_name": "gpt-35-turbo",
        "llm.response.model_name": "gpt-35-turbo",
        "llm.system": "openai",
        "llm.token_count.completion": 5,
        "llm.token_count.prompt": 12,
        "llm.token_count.total": 17,
        "openinference.span.kind": "LLM",
        "output.mime_type": "application/json",
        "output.value": "{"id":"chatcmpl-8adq9JloOzNZ9TyuzrKyLpGXexh6p","object":"chat.completion","created":1703743645,"model":"gpt-35-turbo","choices":[{"index":0,"message":{"role":"assistant","content":"This is a test."},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}",
        "server.address": "my-azure-openai.openai.azure.com",
        "server.port": 443,
      }
    `);
  });

  it("creates a span for embeddings", async () => {
    const response: CreateEmbeddingResponse = {
      object: "list",
      data: [{ object: "embedding", index: 0, embedding: [1, 2, 3] }],
      model: "text-embedding-ada-002",
      usage: { prompt_tokens: 4, total_tokens: 4 },
    };

    // Mock out the embedding create endpoint
    vi.spyOn(azureOpenai, "post").mockImplementation(() => {
      return new APIPromise(
        azureOpenai,
        Promise.resolve({
          requestLogID: "123",
          retryOfRequestLogID: "123",
          startTime: 123,
          response: {
            json: () => Promise.resolve(response),
            text: () => Promise.resolve(JSON.stringify(response)),
            clone: () => ({
              json: () => Promise.resolve(response),
              text: () => Promise.resolve(JSON.stringify(response)),
            }),
            headers: new Headers({ "content-type": "application/json" }),
            status: 200,
            statusText: "OK",
            ok: true,
          } as Response,
          options: {
            method: "post",
            path: "/embeddings",
          },
          controller: new AbortController(),
        }),
      );
    });

    await azureOpenai.embeddings.create({
      input: "A happy moment",
      model: "text-embedding-ada-002",
    });

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Embeddings");
    // Check the attributes
    expect(span.attributes["embedding.embeddings.0.embedding.text"]).toBe("A happy moment");
    expect(span.attributes["embedding.model_name"]).toBe("text-embedding-ada-002");
    expect(span.attributes["input.mime_type"]).toBe("text/plain");
    expect(span.attributes["input.value"]).toBe("A happy moment");
    expect(span.attributes["openinference.span.kind"]).toBe("EMBEDDING");
    expect(span.attributes["llm.provider"]).toBe("azure");
    expect(span.attributes["llm.system"]).toBe("openai");
    expect(span.attributes["llm.token_count.prompt"]).toBe(4);
    expect(span.attributes["llm.token_count.total"]).toBe(4);
  });

  it("can handle streaming responses", async () => {
    // Mock out the post endpoint to return a stream
    vi.spyOn(azureOpenai, "post").mockImplementation(
      mockAPIPromise(azureOpenai, async () => {
        const iterator = () =>
          (async function* () {
            yield { choices: [{ delta: { content: "This is " } }] };
            yield { choices: [{ delta: { content: "a test." } }] };
            yield { choices: [{ delta: {}, finish_reason: "stop" }] };
          })();
        const controller = new AbortController();
        return new Stream(iterator, controller);
      }),
    );
    const stream = await azureOpenai.chat.completions.create({
      messages: [{ role: "user", content: "Say this is a test" }],
      model: "gpt-35-turbo",
      stream: true,
    });

    let response = "";
    for await (const chunk of stream) {
      if (chunk.choices[0].delta.content) response += chunk.choices[0].delta.content;
    }
    expect(response).toBe("This is a test.");
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const span = spans[0];
    expect(span.name).toBe("OpenAI Chat Completions");
    expect(span.attributes).toMatchInlineSnapshot(`
      {
        "input.mime_type": "application/json",
        "input.value": "{"messages":[{"role":"user","content":"Say this is a test"}],"model":"gpt-35-turbo","stream":true}",
        "llm.finish_reason": "stop",
        "llm.input_messages.0.message.content": "Say this is a test",
        "llm.input_messages.0.message.role": "user",
        "llm.invocation_parameters": "{"model":"gpt-35-turbo","stream":true}",
        "llm.model_name": "gpt-35-turbo",
        "llm.output_messages.0.message.content": "This is a test.",
        "llm.output_messages.0.message.role": "assistant",
        "llm.provider": "azure",
        "llm.request.model_name": "gpt-35-turbo",
        "llm.system": "openai",
        "openinference.span.kind": "LLM",
        "output.mime_type": "text/plain",
        "output.value": "This is a test.",
        "server.address": "my-azure-openai.openai.azure.com",
        "server.port": 443,
      }
    `);
  });
});

describe("OpenAIInstrumentation with a custom tracer provider", () => {
  describe("OpenAIInstrumentation with custom TracerProvider passed in", () => {
    const customMemoryExporter = new InMemorySpanExporter();
    const customTracerProvider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(customMemoryExporter)],
    });
    let openai: OpenAI;

    // Instantiate instrumentation with the custom provider
    const instrumentation = new OpenAIInstrumentation({
      tracerProvider: customTracerProvider,
    });
    instrumentation.disable();

    // Mock the module exports like in other tests
    // @ts-expect-error the moduleExports property is private. This is needed to make the test work with auto-mocking
    instrumentation._modules[0].moduleExports = OpenAI;

    beforeAll(() => {
      instrumentation.enable();
      openai = new OpenAI({
        apiKey: "fake-api-key",
      });
    });

    afterAll(() => {
      instrumentation.disable();
    });

    beforeEach(() => {
      memoryExporter.reset();
      customMemoryExporter.reset();
    });

    afterEach(() => {
      vi.resetAllMocks();
      vi.clearAllMocks();
    });

    it("should use the provided tracer provider instead of the global one", async () => {
      const response = {
        id: "chatcmpl-test",
        object: "chat.completion",
        created: 1703743645,
        model: "gpt-3.5-turbo-0613",
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: "This is a test.",
            },
            logprobs: null,
            finish_reason: "stop",
          },
        ],
        usage: {
          prompt_tokens: 12,
          completion_tokens: 5,
          total_tokens: 17,
        },
      };

      vi.spyOn(openai, "post").mockImplementation(
        mockAPIPromise(openai, async () => {
          return response;
        }),
      );

      await openai.chat.completions.create({
        messages: [{ role: "user", content: "Say this is a test" }],
        model: "gpt-3.5-turbo",
      });

      const spans = customMemoryExporter.getFinishedSpans();
      const globalSpans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(globalSpans.length).toBe(0);
      const span = spans[0];
      expect(span.name).toBe("OpenAI Chat Completions");
      expect(span.attributes["llm.provider"]).toBe("openai");
      expect(span.attributes["llm.model_name"]).toBe("gpt-3.5-turbo-0613");
    });
  });

  describe("OpenAIInstrumentation with custom TracerProvider set", () => {
    const customMemoryExporter = new InMemorySpanExporter();
    const customTracerProvider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(customMemoryExporter)],
    });
    let openai: OpenAI;

    // Instantiate instrumentation with the custom provider
    const instrumentation = new OpenAIInstrumentation();
    instrumentation.setTracerProvider(customTracerProvider);
    instrumentation.disable();

    // Mock the module exports like in other tests
    // @ts-expect-error the moduleExports property is private. This is needed to make the test work with auto-mocking
    instrumentation._modules[0].moduleExports = OpenAI;

    beforeAll(() => {
      instrumentation.enable();
      openai = new OpenAI({
        apiKey: "fake-api-key",
      });
    });

    afterAll(() => {
      instrumentation.disable();
    });

    beforeEach(() => {
      memoryExporter.reset();
      customMemoryExporter.reset();
    });

    afterEach(() => {
      vi.resetAllMocks();
      vi.clearAllMocks();
    });

    it("should use the provided tracer provider instead of the global one", async () => {
      const response = {
        id: "chatcmpl-test",
        object: "chat.completion",
        created: 1703743645,
        model: "gpt-3.5-turbo-0613",
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: "This is a test.",
            },
            logprobs: null,
            finish_reason: "stop",
          },
        ],
        usage: {
          prompt_tokens: 12,
          completion_tokens: 5,
          total_tokens: 17,
        },
      };

      vi.spyOn(openai, "post").mockImplementation(
        mockAPIPromise(openai, async () => {
          return response;
        }),
      );

      await openai.chat.completions.create({
        messages: [{ role: "user", content: "Say this is a test" }],
        model: "gpt-3.5-turbo",
      });

      const spans = customMemoryExporter.getFinishedSpans();
      const globalSpans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(globalSpans.length).toBe(0);
      const span = spans[0];
      expect(span.name).toBe("OpenAI Chat Completions");
      expect(span.attributes["llm.provider"]).toBe("openai");
      expect(span.attributes["llm.model_name"]).toBe("gpt-3.5-turbo-0613");
    });
  });

  describe("OpenAIInstrumentation with custom TracerProvider set via registerInstrumentations", () => {
    const customMemoryExporter = new InMemorySpanExporter();
    const customTracerProvider = new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(customMemoryExporter)],
    });
    let openai: OpenAI;

    // Instantiate instrumentation with the custom provider
    const instrumentation = new OpenAIInstrumentation();
    registerInstrumentations({
      instrumentations: [instrumentation],
      tracerProvider: customTracerProvider,
    });
    instrumentation.disable();

    // Mock the module exports like in other tests
    // @ts-expect-error the moduleExports property is private. This is needed to make the test work with auto-mocking
    instrumentation._modules[0].moduleExports = OpenAI;

    beforeAll(() => {
      instrumentation.enable();
      openai = new OpenAI({
        apiKey: "fake-api-key",
      });
    });

    afterAll(() => {
      instrumentation.disable();
    });

    beforeEach(() => {
      memoryExporter.reset();
      customMemoryExporter.reset();
    });

    afterEach(() => {
      vi.resetAllMocks();
      vi.clearAllMocks();
    });

    it("should use the provided tracer provider instead of the global one", async () => {
      const response = {
        id: "chatcmpl-test",
        object: "chat.completion",
        created: 1703743645,
        model: "gpt-3.5-turbo-0613",
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: "This is a test.",
            },
            logprobs: null,
            finish_reason: "stop",
          },
        ],
        usage: {
          prompt_tokens: 12,
          completion_tokens: 5,
          total_tokens: 17,
        },
      };

      vi.spyOn(openai, "post").mockImplementation(
        mockAPIPromise(openai, async () => {
          return response;
        }),
      );

      await openai.chat.completions.create({
        messages: [{ role: "user", content: "Say this is a test" }],
        model: "gpt-3.5-turbo",
      });

      const spans = customMemoryExporter.getFinishedSpans();
      const globalSpans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(globalSpans.length).toBe(0);
      const span = spans[0];
      expect(span.name).toBe("OpenAI Chat Completions");
      expect(span.attributes["llm.provider"]).toBe("openai");
      expect(span.attributes["llm.model_name"]).toBe("gpt-3.5-turbo-0613");
    });
  });
});

describe("getProviderFromHost", () => {
  it.each([
    ["api.openai.com", LLMProvider.OPENAI],
    ["openai.azure.com", LLMProvider.AZURE],
    ["services.ai.azure.com", LLMProvider.AZURE],
    ["cognitiveservices.azure.com", LLMProvider.AZURE],
    ["api.anthropic.com", LLMProvider.ANTHROPIC],
    ["api.cohere.com", LLMProvider.COHERE],
    ["api.cohere.ai", LLMProvider.COHERE],
    ["api.mistral.ai", LLMProvider.MISTRALAI],
    ["generativelanguage.googleapis.com", LLMProvider.GOOGLE],
    ["aiplatform.googleapis.com", LLMProvider.GOOGLE],
    ["bedrock-runtime.amazonaws.com", LLMProvider.AWS],
    ["bedrock-runtime.us-east-1.amazonaws.com", LLMProvider.AWS],
    ["bedrock-runtime.eu-west-1.amazonaws.com", LLMProvider.AWS],
    ["api.x.ai", LLMProvider.XAI],
    ["api.deepseek.com", LLMProvider.DEEPSEEK],
    ["api.groq.com", LLMProvider.GROQ],
    ["api.fireworks.ai", LLMProvider.FIREWORKS],
    ["api.moonshot.cn", LLMProvider.MOONSHOT],
    ["api.cerebras.ai", LLMProvider.CEREBRAS],
    ["api.perplexity.ai", LLMProvider.PERPLEXITY],
    ["api.together.ai", LLMProvider.TOGETHER],
    ["api.together.xyz", LLMProvider.TOGETHER],
    ["api.meta.ai", LLMProvider.META],
    ["api.z.ai", LLMProvider.ZAI],
    ["api.minimax.io", LLMProvider.MINIMAX],
    ["api.minimaxi.com", LLMProvider.MINIMAX],
    ["api.minimax.chat", LLMProvider.MINIMAX],
    ["inference.generativeai.us-chicago-1.oci.oraclecloud.com", LLMProvider.ORACLE],
    ["us-south.ml.cloud.ibm.com", LLMProvider.IBM],
    ["api.doubleword.ai", LLMProvider.DOUBLEWORD],
  ])("resolves %s to %s", (host, expected) => {
    expect(getProviderFromHost(host)).toBe(expected);
  });

  it.each(["API.OPENAI.COM", "Api.Openai.Com"])("is case-insensitive for %s", (host) => {
    expect(getProviderFromHost(host)).toBe(LLMProvider.OPENAI);
  });

  it.each(["  api.openai.com  ", "\tapi.openai.com\t"])("strips whitespace for %s", (host) => {
    expect(getProviderFromHost(host)).toBe(LLMProvider.OPENAI);
  });

  it.each(["api.unknown-provider.com", "storage.googleapis.com", ""])(
    "returns undefined for unrecognised host %s",
    (host) => {
      expect(getProviderFromHost(host)).toBeUndefined();
    },
  );

  it("every provider has at least one host entry", () => {
    const mapped = new Set(Object.values(HOST_SUFFIX_TO_PROVIDER));
    const missing = [...ALL_PROVIDER_VALUES].filter(
      (p) => !mapped.has(p) && !PROVIDERS_WITHOUT_OPENAI_COMPATIBLE_HOST.has(p),
    );
    expect(missing).toEqual([]);
  });

  it("all suffix values are valid provider values", () => {
    const invalid = Object.values(HOST_SUFFIX_TO_PROVIDER).filter(
      (p) => !ALL_PROVIDER_VALUES.has(p),
    );
    expect(invalid).toEqual([]);
  });
});
