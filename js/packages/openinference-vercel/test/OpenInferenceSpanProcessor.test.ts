import type { Attributes } from "@opentelemetry/api";
import { context, SpanStatusCode, trace } from "@opentelemetry/api";
import type { SpanProcessor } from "@opentelemetry/sdk-trace-base";
import { BasicTracerProvider, InMemorySpanExporter } from "@opentelemetry/sdk-trace-base";
import { afterEach, beforeEach, describe, expect, it, test } from "vitest";

import { setSession, setUser } from "@arizeai/openinference-core";
import {
  DecisionProvider,
  DecisionSystem,
  MimeType,
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import type { SpanFilter } from "../src";
import {
  enrichSpanWithOpenInference,
  isOpenInferenceSpan,
  OpenInferenceBatchSpanProcessor,
  OpenInferenceSimpleSpanProcessor,
} from "../src";
import {
  EveOperationNameToSpanKindMap,
  VercelSDKFunctionNameToSpanKindMap,
} from "../src/constants";
import { getParentSpanId } from "../src/typeUtils";
import { VercelAISemanticConventions } from "../src/VercelAISemanticConventions";
import embedDoEmbedFixture from "./__fixtures__/v6-spans/ai-embed-doEmbed.json";
import generateObjectDoGenerateFixture from "./__fixtures__/v6-spans/ai-generateObject-doGenerate.json";
// Import real AI SDK v6 fixtures
import generateTextDoGenerateFixture from "./__fixtures__/v6-spans/ai-generateText-doGenerate.json";
import streamTextDoStreamFixture from "./__fixtures__/v6-spans/ai-streamText-doStream.json";

// Spans from SDK 2.x and later expose the parent as `parentSpanContext`.
const parentSpanIdOf = (span?: object) => (span ? getParentSpanId(span) : undefined);

type SpanProcessorTestCase = [
  string,
  {
    vercelFunctionName: string;
    vercelAttributes: Attributes;
    expectedOpenInferenceAttributes: Partial<Attributes>;
  },
];

/**
 * Generate test cases from real AI SDK v6 fixtures
 */
const generateV6FixtureTestCases = (): SpanProcessorTestCase[] => {
  const testCases: SpanProcessorTestCase[] = [];

  // Test generateText.doGenerate
  const generateTextSpan = generateTextDoGenerateFixture[0];
  testCases.push([
    "AI SDK v6 generateText.doGenerate span",
    {
      vercelFunctionName: "ai.generateText.doGenerate",
      vercelAttributes: generateTextSpan.attributes as Attributes,
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        // gen_ai.response.model takes precedence over gen_ai.request.model
        [SemanticConventions.LLM_MODEL_NAME]: "gpt-4o-mini-2024-07-18",
        // gen_ai.usage.* should be converted
        [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 14,
        [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 20,
        [SemanticConventions.LLM_FINISH_REASON]: "stop",
        // Metadata should be extracted
        [`${SemanticConventions.METADATA}.testCategory`]: "text-generation",
        [`${SemanticConventions.METADATA}.customField`]: "custom-value",
        // Output should be set
        [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.TEXT,
      },
    },
  ]);

  // Test streamText.doStream
  const streamTextSpan = streamTextDoStreamFixture[0];
  testCases.push([
    "AI SDK v6 streamText.doStream span with streaming metrics",
    {
      vercelFunctionName: "ai.streamText.doStream",
      vercelAttributes: streamTextSpan.attributes as Attributes,
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        // gen_ai.response.model takes precedence over gen_ai.request.model
        [SemanticConventions.LLM_MODEL_NAME]: "gpt-4o-mini-2024-07-18",
        [SemanticConventions.LLM_FINISH_REASON]: "stop",
        // Streaming metrics should be stored as metadata
        [`${SemanticConventions.METADATA}.ai.response.msToFirstChunk`]:
          streamTextSpan.attributes["ai.response.msToFirstChunk"],
        [`${SemanticConventions.METADATA}.ai.response.msToFinish`]:
          streamTextSpan.attributes["ai.response.msToFinish"],
      },
    },
  ]);

  // Test embed.doEmbed
  const embedSpan = embedDoEmbedFixture[0];
  testCases.push([
    "AI SDK v6 embed.doEmbed span",
    {
      vercelFunctionName: "ai.embed.doEmbed",
      vercelAttributes: embedSpan.attributes as Attributes,
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
        [SemanticConventions.EMBEDDING_MODEL_NAME]: "text-embedding-3-small",
      },
    },
  ]);

  // Test generateObject.doGenerate
  const generateObjectSpan = generateObjectDoGenerateFixture[0];
  testCases.push([
    "AI SDK v6 generateObject.doGenerate span",
    {
      vercelFunctionName: "ai.generateObject.doGenerate",
      vercelAttributes: generateObjectSpan.attributes as Attributes,
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        [SemanticConventions.LLM_FINISH_REASON]: "stop",
        [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
      },
    },
  ]);

  return testCases;
};

/**
 * Generate test cases for AI SDK v7 GenAI semantic convention spans.
 */
const generateV7GenAITestCases = (): SpanProcessorTestCase[] => [
  [
    "AI SDK v7 invoke_agent span",
    {
      vercelFunctionName: "invoke_agent gpt-4o-mini",
      vercelAttributes: {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "gpt-4o-mini",
        "gen_ai.agent.name": "story-agent",
        "gen_ai.usage.input_tokens": 12,
        "gen_ai.usage.output_tokens": 8,
        "gen_ai.usage.cache_read.input_tokens": 3,
        "gen_ai.usage.cache_creation.input_tokens": 2,
        "ai.settings.context.requestId": "req-123",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
        [SemanticConventions.AGENT_NAME]: "story-agent",
        [SemanticConventions.LLM_SYSTEM]: "openai",
        [SemanticConventions.LLM_MODEL_NAME]: "gpt-4o-mini",
        [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 12,
        [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 8,
        [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 20,
        [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]: 3,
        [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE]: 2,
        [`${SemanticConventions.METADATA}.requestId`]: "req-123",
      },
    },
  ],
  [
    "AI SDK v7 chat span",
    {
      vercelFunctionName: "chat gpt-4o-mini",
      vercelAttributes: {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "gpt-4o-mini",
        "gen_ai.system_instructions": JSON.stringify([
          { type: "text", content: "You are a helpful assistant." },
        ]),
        "gen_ai.input.messages": JSON.stringify([
          { role: "user", parts: [{ type: "text", content: "Hello" }] },
        ]),
        "gen_ai.output.messages": JSON.stringify([
          { role: "assistant", finish_reason: "stop", parts: [{ type: "text", content: "Hi" }] },
        ]),
        "gen_ai.tool.definitions": JSON.stringify([
          {
            type: "function",
            name: "weather",
            inputSchema: { type: "object", properties: { location: { type: "string" } } },
            description: "Get weather",
          },
        ]),
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        [SemanticConventions.LLM_SYSTEM]: "openai",
        [SemanticConventions.LLM_MODEL_NAME]: "gpt-4o-mini",
        [SemanticConventions.INPUT_VALUE]: JSON.stringify([
          { role: "user", parts: [{ type: "text", content: "Hello" }] },
        ]),
        [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
        [SemanticConventions.OUTPUT_VALUE]: JSON.stringify([
          { role: "assistant", finish_reason: "stop", parts: [{ type: "text", content: "Hi" }] },
        ]),
        [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
          "system",
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENTS}.0.${SemanticConventions.MESSAGE_CONTENT_TYPE}`]:
          "text",
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENTS}.0.${SemanticConventions.MESSAGE_CONTENT_TEXT}`]:
          "You are a helpful assistant.",
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]: "user",
        [`${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
          "assistant",
        [`${SemanticConventions.LLM_TOOLS}.0.${SemanticConventions.TOOL_JSON_SCHEMA}`]:
          JSON.stringify({
            type: "function",
            function: {
              name: "weather",
              description: "Get weather",
              parameters: { type: "object", properties: { location: { type: "string" } } },
            },
          }),
      },
    },
  ],
  [
    "AI SDK v7 execute_tool span",
    {
      vercelFunctionName: "execute_tool weather",
      vercelAttributes: {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "weather",
        "gen_ai.tool.call.id": "call-1",
        "gen_ai.tool.type": "function",
        "gen_ai.tool.call.arguments": JSON.stringify({ location: "Boston" }),
        "gen_ai.tool.call.result": JSON.stringify({ forecast: "sunny" }),
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
        [SemanticConventions.TOOL_NAME]: "weather",
        [SemanticConventions.TOOL_CALL_ID]: "call-1",
        [SemanticConventions.TOOL_PARAMETERS]: JSON.stringify({ location: "Boston" }),
        [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
        [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
      },
    },
  ],
  [
    "AI SDK v7 embeddings span",
    {
      vercelFunctionName: "embeddings text-embedding-3-small",
      vercelAttributes: {
        "gen_ai.operation.name": "embeddings",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "text-embedding-3-small",
        [VercelAISemanticConventions.EMBEDDING_TEXT]: JSON.stringify("hello"),
        [VercelAISemanticConventions.EMBEDDING_VECTOR]: JSON.stringify([0.1, 0.2]),
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
        [SemanticConventions.EMBEDDING_MODEL_NAME]: "text-embedding-3-small",
        [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.0.${SemanticConventions.EMBEDDING_TEXT}`]:
          "hello",
      },
    },
  ],
  [
    "AI SDK v7 rerank span",
    {
      vercelFunctionName: "rerank test-reranker",
      vercelAttributes: {
        "gen_ai.operation.name": "rerank",
        "gen_ai.provider.name": "test-provider",
        "gen_ai.request.model": "test-reranker",
        [VercelAISemanticConventions.RERANK_DOCUMENTS]: [
          JSON.stringify({ text: "first" }),
          JSON.stringify({ text: "second" }),
        ],
        [VercelAISemanticConventions.RERANKING_OUTPUT]: [JSON.stringify({ index: 0, score: 0.9 })],
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.RERANKER,
        [SemanticConventions.RERANKER_MODEL_NAME]: "test-reranker",
        [`${SemanticConventions.RERANKER_INPUT_DOCUMENTS}.0.document.content`]: JSON.stringify({
          text: "first",
        }),
        [`${SemanticConventions.RERANKER_OUTPUT_DOCUMENTS}.0.document.content`]: JSON.stringify({
          index: 0,
          score: 0.9,
        }),
      },
    },
  ],
  [
    "eve agent.step span",
    {
      vercelFunctionName: "agent.step",
      vercelAttributes: {
        "operation.name": "agent.step",
        "agent.framework.name": "eve",
        "agent.step.index": 0,
        "gen_ai.conversation.id": "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
        "gen_ai.generation.id": "gen_01M3MT17AY0GD5CM9F9EJGJMHY",
        "gen_ai.usage.cost": 0.0020226,
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
        [SemanticConventions.SESSION_ID]: "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
    },
  ],
  [
    "eve agent.action span",
    {
      vercelFunctionName: "agent.action",
      vercelAttributes: {
        "operation.name": "agent.action",
        "agent.action.kind": "tool-call",
        "agent.action.name": "get_weather",
        "gen_ai.conversation.id": "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
        "gen_ai.tool.call.arguments": JSON.stringify({ city: "Brooklyn" }),
        "gen_ai.tool.call.result": JSON.stringify({ city: "Brooklyn", condition: "Sunny" }),
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
        [SemanticConventions.SESSION_ID]: "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
    },
  ],
  [
    "eve agent.action span for a subagent call",
    {
      vercelFunctionName: "agent.action",
      vercelAttributes: {
        "operation.name": "agent.action",
        "agent.action.kind": "subagent-call",
        "agent.action.name": "researcher",
        "agent.invocation.role": "caller",
        "gen_ai.agent.name": "researcher",
        "gen_ai.conversation.id": "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
        [SemanticConventions.AGENT_NAME]: "researcher",
      },
    },
  ],
  [
    "eve agent.action span for a remote-agent call",
    {
      vercelFunctionName: "agent.action",
      vercelAttributes: {
        "operation.name": "agent.action",
        "agent.action.kind": "remote-agent-call",
        "agent.action.name": "billing",
        "agent.invocation.role": "caller",
        "gen_ai.agent.name": "billing",
        "gen_ai.conversation.id": "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
      },
    },
  ],
  [
    "eve agent.action span for a workflow",
    {
      vercelFunctionName: "invoke_workflow",
      vercelAttributes: {
        "operation.name": "invoke_workflow",
        "agent.action.kind": "tool-call",
        "gen_ai.operation.name": "invoke_workflow",
        "gen_ai.workflow.name": "refund",
        "gen_ai.conversation.id": "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
      },
    },
  ],
  [
    "eve agent.approval span",
    {
      vercelFunctionName: "agent.approval",
      vercelAttributes: {
        "operation.name": "agent.approval",
        "agent.approval.kind": "tool-approval",
        "agent.approval.outcome": "approved",
        "agent.action.name": "issue_refund",
        "gen_ai.conversation.id": "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
        [SemanticConventions.SESSION_ID]: "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
    },
  ],
  [
    // eve 0.76+: operation.name is "workflow" and the span name moves to resource.name.
    "eve 0.76 agent.step span",
    {
      vercelFunctionName: "workflow",
      vercelAttributes: {
        "operation.name": "workflow",
        "gen_ai.operation.name": "workflow",
        "resource.name": "agent.step",
        "agent.framework.name": "eve",
        "agent.name": "eve-agent",
        "agent.step.index": 0,
        "agent.model.id": "anthropic/claude-sonnet-4.6",
        "gen_ai.conversation.id": "wrun_01M4HDKF0PZ70MMZ0EJ9VD6E56",
        "gen_ai.generation.id": "gen_01M4HDKFBBK6AHEKX0MEJMZAX4",
        "gen_ai.usage.cost": 0.01799025,
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
        [SemanticConventions.SESSION_ID]: "wrun_01M4HDKF0PZ70MMZ0EJ9VD6E56",
      },
    },
  ],
  [
    "eve 0.76 agent.approval span",
    {
      vercelFunctionName: "workflow",
      vercelAttributes: {
        "operation.name": "workflow",
        "gen_ai.operation.name": "workflow",
        "resource.name": "agent.approval",
        "agent.approval.kind": "tool-approval",
        "agent.approval.outcome": "approved",
        "agent.step.index": 0,
        "gen_ai.conversation.id": "wrun_01M4HDKF0PZ70MMZ0EJ9VD6E56",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
        [SemanticConventions.SESSION_ID]: "wrun_01M4HDKF0PZ70MMZ0EJ9VD6E56",
      },
    },
  ],
  [
    // eve 0.75 and earlier set both operation.name and resource.name to the span name.
    "eve 0.75 agent.step span with resource.name",
    {
      vercelFunctionName: "agent.step",
      vercelAttributes: {
        "operation.name": "agent.step",
        "resource.name": "agent.step",
        "agent.framework.name": "eve",
        "agent.step.index": 0,
        "gen_ai.conversation.id": "wrun_01M3MT16Z5VT0ECJBR61JAVF76",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
      },
    },
  ],
  [
    // An agent identity keeps the eve map from applying, as it does for operation.name.
    "eve 0.76-shaped span with an agent identity",
    {
      vercelFunctionName: "workflow",
      vercelAttributes: {
        "operation.name": "workflow",
        "gen_ai.operation.name": "workflow",
        "resource.name": "agent.step",
        "gen_ai.agent.name": "researcher",
        "gen_ai.conversation.id": "wrun_01M4HDKF0PZ70MMZ0EJ9VD6E56",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
      },
    },
  ],
  [
    // A recognized gen_ai.operation.name takes precedence over resource.name.
    "span with resource.name agent.step and gen_ai.operation.name chat",
    {
      vercelFunctionName: "custom.operation",
      vercelAttributes: {
        "operation.name": "custom.operation",
        "gen_ai.operation.name": "chat",
        "resource.name": "agent.step",
        "gen_ai.request.model": "gpt-4o",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ],
  [
    // Without gen_ai.operation.name "workflow", resource.name is not matched against the eve map.
    "span with resource.name agent.step and no gen_ai.operation.name",
    {
      vercelFunctionName: "custom.operation",
      vercelAttributes: {
        "operation.name": "custom.operation",
        "resource.name": "agent.step",
        "gen_ai.conversation.id": "conversation-1",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ],
  [
    // The AI SDK sets resource.name to the functionId; its operation.name kind still applies.
    "AI SDK span whose functionId is agent.step",
    {
      vercelFunctionName: "ai.generateText",
      vercelAttributes: {
        "operation.name": "ai.generateText",
        "resource.name": "agent.step",
        "ai.telemetry.functionId": "agent.step",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
      },
    },
  ],
];

/**
 * Generate test cases for Vercel-specific attribute handling
 */
const generateVercelAttributeTestCases = (): SpanProcessorTestCase[] => {
  const testCases: SpanProcessorTestCase[] = [];

  // Model ID mapping
  testCases.push(
    [
      `${VercelAISemanticConventions.MODEL_ID} to ${SemanticConventions.LLM_MODEL_NAME} for LLM`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.MODEL_ID]: "test-llm",
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.LLM_MODEL_NAME]: "test-llm",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.MODEL_ID} to ${SemanticConventions.EMBEDDING_MODEL_NAME} for embeddings`,
      {
        vercelFunctionName: "ai.embed.doEmbed",
        vercelAttributes: {
          [VercelAISemanticConventions.MODEL_ID]: "test-embedding-model",
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.EMBEDDING_MODEL_NAME]: "test-embedding-model",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
        },
      },
    ],
  );

  // Metadata mapping
  testCases.push([
    `${VercelAISemanticConventions.METADATA} to ${SemanticConventions.METADATA}`,
    {
      vercelFunctionName: "ai.generateText.doGenerate",
      vercelAttributes: {
        [`${VercelAISemanticConventions.METADATA}.key1`]: "value1",
        [`${VercelAISemanticConventions.METADATA}.key2`]: "value2",
      },
      expectedOpenInferenceAttributes: {
        [`${SemanticConventions.METADATA}.key1`]: "value1",
        [`${SemanticConventions.METADATA}.key2`]: "value2",
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ]);

  // Settings to invocation parameters
  testCases.push([
    `${VercelAISemanticConventions.SETTINGS} to ${SemanticConventions.LLM_INVOCATION_PARAMETERS}`,
    {
      vercelFunctionName: "ai.generateText.doGenerate",
      vercelAttributes: {
        [`${VercelAISemanticConventions.SETTINGS}.key1`]: "value1",
        [`${VercelAISemanticConventions.SETTINGS}.key2`]: "value2",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.LLM_INVOCATION_PARAMETERS]: JSON.stringify({
          key1: "value1",
          key2: "value2",
        }),
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ]);

  // Token counts
  testCases.push(
    [
      `${VercelAISemanticConventions.TOKEN_COUNT_COMPLETION} to ${SemanticConventions.LLM_TOKEN_COUNT_COMPLETION}`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.TOKEN_COUNT_COMPLETION]: 10,
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 10,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.TOKEN_COUNT_PROMPT} to ${SemanticConventions.LLM_TOKEN_COUNT_PROMPT}`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.TOKEN_COUNT_PROMPT]: 10,
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 10,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      "ai.usage total, reasoning and cached input tokens to OpenInference token counts",
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.TOKEN_COUNT_PROMPT]: 100,
          [VercelAISemanticConventions.TOKEN_COUNT_COMPLETION]: 50,
          [VercelAISemanticConventions.TOKEN_COUNT_TOTAL]: 150,
          [VercelAISemanticConventions.TOKEN_COUNT_REASONING]: 30,
          [VercelAISemanticConventions.TOKEN_COUNT_CACHED_INPUT]: 40,
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 100,
          [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 50,
          [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 150,
          [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING]: 30,
          [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]: 40,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      "gen_ai.usage token counts take precedence over ai.usage token counts",
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          "gen_ai.usage.input_tokens": 12,
          "gen_ai.usage.output_tokens": 8,
          "gen_ai.usage.cache_read.input_tokens": 3,
          [VercelAISemanticConventions.TOKEN_COUNT_INPUT]: 99,
          [VercelAISemanticConventions.TOKEN_COUNT_OUTPUT]: 99,
          [VercelAISemanticConventions.TOKEN_COUNT_TOTAL]: 99,
          [VercelAISemanticConventions.TOKEN_COUNT_REASONING]: 5,
          [VercelAISemanticConventions.TOKEN_COUNT_CACHED_INPUT]: 99,
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.LLM_TOKEN_COUNT_PROMPT]: 12,
          [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION]: 8,
          [SemanticConventions.LLM_TOKEN_COUNT_TOTAL]: 20,
          [SemanticConventions.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING]: 5,
          [SemanticConventions.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ]: 3,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      "Token counts should not be mapped for CHAIN spans",
      {
        vercelFunctionName: "ai.embed",
        vercelAttributes: {
          [VercelAISemanticConventions.TOKEN_COUNT_COMPLETION]: 10,
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN,
        },
      },
    ],
  );

  // Response text to output
  testCases.push([
    `${VercelAISemanticConventions.RESPONSE_TEXT} to ${SemanticConventions.OUTPUT_VALUE}`,
    {
      vercelFunctionName: "ai.generateText.doGenerate",
      vercelAttributes: {
        [VercelAISemanticConventions.RESPONSE_TEXT]: "hello",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OUTPUT_VALUE]: "hello",
        [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.TEXT,
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ]);

  // Response finish reason
  testCases.push([
    `${VercelAISemanticConventions.RESPONSE_FINISH_REASON} to ${SemanticConventions.LLM_FINISH_REASON}`,
    {
      vercelFunctionName: "ai.generateText.doGenerate",
      vercelAttributes: {
        [VercelAISemanticConventions.RESPONSE_FINISH_REASON]: "length",
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.LLM_FINISH_REASON]: "length",
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ]);

  // Response object to output
  testCases.push([
    `${VercelAISemanticConventions.RESPONSE_OBJECT} to ${SemanticConventions.OUTPUT_VALUE}`,
    {
      vercelFunctionName: "ai.generateObject.doGenerate",
      vercelAttributes: {
        [VercelAISemanticConventions.RESPONSE_OBJECT]: JSON.stringify({
          key: "value",
        }),
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OUTPUT_VALUE]: JSON.stringify({ key: "value" }),
        [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ]);

  // Prompt to input
  testCases.push(
    [
      `${VercelAISemanticConventions.PROMPT} to ${SemanticConventions.INPUT_VALUE} (text)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT]: "hello",
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.INPUT_VALUE]: "hello",
          [SemanticConventions.INPUT_MIME_TYPE]: MimeType.TEXT,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.PROMPT} to ${SemanticConventions.INPUT_VALUE} (JSON)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT]: JSON.stringify({}),
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.INPUT_VALUE]: "{}",
          [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
  );

  // Prompt messages to input messages
  const firstInputMessageContentsPrefix = `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENTS}`;
  testCases.push(
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (string content)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            { role: "assistant", content: "hello" },
            { role: "user", content: "world" },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "assistant",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            "hello",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]:
            "user",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_CONTENT}`]:
            "world",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (object content)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "assistant",
              content: [
                { type: "text", text: "hello" },
                { type: "image", image: "image.com" },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "assistant",
          [`${firstInputMessageContentsPrefix}.0.${SemanticConventions.MESSAGE_CONTENT_TYPE}`]:
            "text",
          [`${firstInputMessageContentsPrefix}.0.${SemanticConventions.MESSAGE_CONTENT_TEXT}`]:
            "hello",
          [`${firstInputMessageContentsPrefix}.1.${SemanticConventions.MESSAGE_CONTENT_TYPE}`]:
            "image",
          [`${firstInputMessageContentsPrefix}.1.${SemanticConventions.MESSAGE_CONTENT_IMAGE}`]:
            "image.com",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (tool calls)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "assistant",
              content: [
                {
                  type: "tool_call",
                  toolCallId: "test-tool-id",
                  toolName: "test-tool",
                  input: { testInput: "test" },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "assistant",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
            JSON.stringify({ testInput: "test" }),
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]:
            "test-tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_ID}`]:
            "test-tool-id",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // Tool calls are numbered on their own, not by their position among the content parts
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (tool call after a text part)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "assistant",
              content: [
                { type: "text", text: "Let me check the weather." },
                {
                  type: "tool-call",
                  toolCallId: "call-1",
                  toolName: "weather",
                  input: { city: "Paris" },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "assistant",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENTS}.0.${SemanticConventions.MESSAGE_CONTENT_TEXT}`]:
            "Let me check the weather.",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_ID}`]:
            "call-1",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]:
            "weather",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
            JSON.stringify({ city: "Paris" }),
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.1.${SemanticConventions.TOOL_CALL_ID}`]:
            undefined,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // A provider-executed tool result in an assistant message is not a tool call
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (assistant message with a provider-executed tool result)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "assistant",
              content: [
                {
                  type: "tool-call",
                  toolCallId: "search-1",
                  toolName: "web_search",
                  input: { query: "weather Paris" },
                  providerExecuted: true,
                },
                {
                  type: "tool-result",
                  toolCallId: "search-1",
                  toolName: "web_search",
                  output: { type: "json", value: { results: ["sunny"] } },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_ID}`]:
            "search-1",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
            JSON.stringify({ query: "weather Paris" }),
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.1.${SemanticConventions.TOOL_CALL_ID}`]:
            undefined,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // AI SDK tool result outputs are { type, value } wrappers; the content is the value
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (tool results with { type, value } outputs)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "call-1",
                  toolName: "weather",
                  output: { type: "text", value: "sunny" },
                },
                {
                  type: "tool-result",
                  toolCallId: "call-2",
                  toolName: "forecast",
                  output: { type: "json", value: { temperatureF: 72 } },
                },
                {
                  type: "tool-result",
                  toolCallId: "call-3",
                  toolName: "alerts",
                  output: { type: "error-text", value: "service unavailable" },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            "sunny",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "call-1",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ temperatureF: 72 }),
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "call-2",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.2.${SemanticConventions.MESSAGE_CONTENT}`]:
            "service unavailable",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.2.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // A denied tool execution keeps the denial and its reason, as in gen_ai.input.messages
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (tool result with an execution-denied output)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "call-1",
                  toolName: "deleteFile",
                  output: { type: "execution-denied", reason: "Not approved" },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ denied: true, reason: "Not approved" }),
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "call-1",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // Tool result messages (role: "tool") - AI SDK v6 format with output
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (tool results with output)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "test-tool-call-id",
                  toolName: "weather",
                  output: { location: "Boston", temperature: 72 },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "test-tool-call-id",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ location: "Boston", temperature: 72 }),
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // Tool result messages with string output
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (tool results with string output)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "calc-tool-id",
                  toolName: "calculator",
                  output: "2503",
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "calc-tool-id",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            "2503",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // Legacy tool result format with 'result' property
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (tool results with legacy result property)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "legacy-tool-id",
                  toolName: "legacyTool",
                  result: { data: "legacy result" },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "legacy-tool-id",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ data: "legacy result" }),
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // Multiple tool result messages (separate messages for each tool result)
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (multiple tool result messages)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "weather-call-id",
                  toolName: "weather",
                  output: { location: "Boston", temperature: 72 },
                },
              ],
            },
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "calculator-call-id",
                  toolName: "calculator",
                  output: { expression: "100 * 25 + 3", value: 2503 },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          // First tool result message
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "weather-call-id",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ location: "Boston", temperature: 72 }),
          // Second tool result message
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "calculator-call-id",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ expression: "100 * 25 + 3", value: 2503 }),
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
    // Multiple tool results within a single Vercel message get expanded into separate OpenInference messages
    // Per OpenInference spec, each tool result should be a separate message with:
    // - message.role: "tool"
    // - message.content: the result content
    // - message.tool_call_id: linking back to the original tool call
    [
      `${VercelAISemanticConventions.PROMPT_MESSAGES} to ${SemanticConventions.LLM_INPUT_MESSAGES} (multiple tool results expanded to separate messages)`,
      {
        vercelFunctionName: "ai.generateText.doGenerate",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT_MESSAGES]: JSON.stringify([
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "weather-call-id",
                  toolName: "weather",
                  output: { location: "Boston", temperature: 72 },
                },
                {
                  type: "tool-result",
                  toolCallId: "calculator-call-id",
                  toolName: "calculator",
                  output: { expression: "100 * 25 + 3", value: 2503 },
                },
              ],
            },
          ]),
        },
        expectedOpenInferenceAttributes: {
          // First tool result becomes message index 0
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ location: "Boston", temperature: 72 }),
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "weather-call-id",
          // Second tool result becomes message index 1
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]:
            "tool",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_CONTENT}`]:
            JSON.stringify({ expression: "100 * 25 + 3", value: 2503 }),
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`]:
            "calculator-call-id",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
        },
      },
    ],
  );

  // Response tool calls to output messages
  const firstOutputMessageToolPrefix = `${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}`;
  testCases.push([
    `${VercelAISemanticConventions.RESPONSE_TOOL_CALLS} to ${SemanticConventions.LLM_OUTPUT_MESSAGES} tool calls`,
    {
      vercelFunctionName: "ai.toolCall",
      vercelAttributes: {
        [VercelAISemanticConventions.RESPONSE_TOOL_CALLS]: JSON.stringify([
          {
            toolCallId: "call_1",
            toolName: "test-tool-1",
            args: { test1: "test-1" },
          },
          {
            toolCallId: "call_2",
            toolName: "test-tool-2",
            input: { test2: "test-2" },
          },
        ]),
      },
      expectedOpenInferenceAttributes: {
        [`${firstOutputMessageToolPrefix}.0.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]:
          "test-tool-1",
        [`${firstOutputMessageToolPrefix}.0.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
          JSON.stringify({ test1: "test-1" }),
        [`${firstOutputMessageToolPrefix}.0.${SemanticConventions.TOOL_CALL_ID}`]: "call_1",
        [`${firstOutputMessageToolPrefix}.1.${SemanticConventions.TOOL_CALL_FUNCTION_NAME}`]:
          "test-tool-2",
        [`${firstOutputMessageToolPrefix}.1.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`]:
          JSON.stringify({ test2: "test-2" }),
        [`${firstOutputMessageToolPrefix}.1.${SemanticConventions.TOOL_CALL_ID}`]: "call_2",
        [`${SemanticConventions.LLM_OUTPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
          "assistant",
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
      },
    },
  ]);

  // Input messages extracted from ai.prompt (outer AGENT spans like ai.streamText, ai.generateText)
  testCases.push(
    [
      `${VercelAISemanticConventions.PROMPT} to ${SemanticConventions.LLM_INPUT_MESSAGES} (messages with system)`,
      {
        vercelFunctionName: "ai.streamText",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT]: JSON.stringify({
            system: "You are a helpful assistant.",
            messages: [{ role: "user", content: "What is the weather?" }],
          }),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "system",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            "You are a helpful assistant.",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]:
            "user",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_CONTENT}`]:
            "What is the weather?",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.PROMPT} to ${SemanticConventions.LLM_INPUT_MESSAGES} (messages array only)`,
      {
        vercelFunctionName: "ai.generateText",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT]: JSON.stringify([
            { role: "user", content: "Hello" },
          ]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "user",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            "Hello",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.PROMPT} to ${SemanticConventions.LLM_INPUT_MESSAGES} (messages without system)`,
      {
        vercelFunctionName: "ai.streamText",
        vercelAttributes: {
          [VercelAISemanticConventions.PROMPT]: JSON.stringify({
            messages: [
              { role: "user", content: "Tell me a joke" },
              {
                role: "assistant",
                content: "Why did the chicken cross the road?",
              },
            ],
          }),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
            "user",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
            "Tell me a joke",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]:
            "assistant",
          [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_CONTENT}`]:
            "Why did the chicken cross the road?",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
        },
      },
    ],
  );

  // Output value fallback from tool calls when response text is empty
  testCases.push([
    `${VercelAISemanticConventions.RESPONSE_TOOL_CALLS} falls back to ${SemanticConventions.OUTPUT_VALUE} when response text is empty`,
    {
      vercelFunctionName: "ai.streamText.doStream",
      vercelAttributes: {
        [VercelAISemanticConventions.RESPONSE_TEXT]: "",
        [VercelAISemanticConventions.RESPONSE_TOOL_CALLS]: JSON.stringify([
          {
            toolCallId: "call_abc",
            toolName: "get_weather",
            args: { location: "Boston" },
          },
        ]),
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.OUTPUT_VALUE]: JSON.stringify([
          {
            toolCallId: "call_abc",
            toolName: "get_weather",
            args: { location: "Boston" },
          },
        ]),
        [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.JSON,
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ]);

  // Input value fallback from prompt messages on LLM spans
  const promptMessagesJSON = JSON.stringify([
    { role: "system", content: "You are helpful." },
    { role: "user", content: "Hi" },
  ]);
  testCases.push([
    `${VercelAISemanticConventions.PROMPT_MESSAGES} falls back to ${SemanticConventions.INPUT_VALUE} when ai.prompt is absent`,
    {
      vercelFunctionName: "ai.generateText.doGenerate",
      vercelAttributes: {
        [VercelAISemanticConventions.PROMPT_MESSAGES]: promptMessagesJSON,
      },
      expectedOpenInferenceAttributes: {
        [SemanticConventions.INPUT_VALUE]: promptMessagesJSON,
        [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_ROLE}`]:
          "system",
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENT}`]:
          "You are helpful.",
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_ROLE}`]: "user",
        [`${SemanticConventions.LLM_INPUT_MESSAGES}.1.${SemanticConventions.MESSAGE_CONTENT}`]:
          "Hi",
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.LLM,
      },
    },
  ]);

  // Embeddings
  testCases.push(
    [
      `${VercelAISemanticConventions.EMBEDDING_TEXT} to ${SemanticConventions.EMBEDDING_TEXT}`,
      {
        vercelFunctionName: "ai.embed.doEmbed",
        vercelAttributes: {
          [VercelAISemanticConventions.EMBEDDING_TEXT]: "hello",
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.0.${SemanticConventions.EMBEDDING_TEXT}`]:
            "hello",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.EMBEDDING_TEXTS} to ${SemanticConventions.EMBEDDING_TEXT} (multiple)`,
      {
        vercelFunctionName: "ai.embedMany.doEmbed",
        vercelAttributes: {
          [VercelAISemanticConventions.EMBEDDING_TEXTS]: ["hello", "world"],
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.0.${SemanticConventions.EMBEDDING_TEXT}`]:
            "hello",
          [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.1.${SemanticConventions.EMBEDDING_TEXT}`]:
            "world",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.EMBEDDING_VECTOR} to ${SemanticConventions.EMBEDDING_VECTOR}`,
      {
        vercelFunctionName: "ai.embedMany.doEmbed",
        vercelAttributes: {
          [VercelAISemanticConventions.EMBEDDING_VECTOR]: JSON.stringify([1, 2]),
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.0.${SemanticConventions.EMBEDDING_VECTOR}`]:
            [1, 2],
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.EMBEDDING_VECTORS} to ${SemanticConventions.EMBEDDING_VECTOR} (multiple)`,
      {
        vercelFunctionName: "ai.embedMany.doEmbed",
        vercelAttributes: {
          [VercelAISemanticConventions.EMBEDDING_VECTORS]: ["[1, 2]", "[3, 4]"],
        },
        expectedOpenInferenceAttributes: {
          [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.0.${SemanticConventions.EMBEDDING_VECTOR}`]:
            [1, 2],
          [`${SemanticConventions.EMBEDDING_EMBEDDINGS}.1.${SemanticConventions.EMBEDDING_VECTOR}`]:
            [3, 4],
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.EMBEDDING,
        },
      },
    ],
  );

  // Tool call spans
  testCases.push(
    [
      `${VercelAISemanticConventions.TOOL_CALL_ID} to ${SemanticConventions.TOOL_CALL_ID}`,
      {
        vercelFunctionName: "ai.toolCall",
        vercelAttributes: {
          [VercelAISemanticConventions.TOOL_CALL_ID]: "test-tool-id",
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.TOOL_CALL_ID]: "test-tool-id",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.TOOL_CALL_NAME} to ${SemanticConventions.TOOL_NAME}`,
      {
        vercelFunctionName: "ai.toolCall",
        vercelAttributes: {
          [VercelAISemanticConventions.TOOL_CALL_NAME]: "test-tool",
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.TOOL_NAME]: "test-tool",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.TOOL_CALL_ARGS} to ${SemanticConventions.TOOL_PARAMETERS} and ${SemanticConventions.INPUT_VALUE}`,
      {
        vercelFunctionName: "ai.toolCall",
        vercelAttributes: {
          [VercelAISemanticConventions.TOOL_CALL_ARGS]: JSON.stringify({
            test1: "test-1",
          }),
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.TOOL_PARAMETERS]: JSON.stringify({
            test1: "test-1",
          }),
          [SemanticConventions.INPUT_VALUE]: JSON.stringify({
            test1: "test-1",
          }),
          [SemanticConventions.INPUT_MIME_TYPE]: MimeType.JSON,
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
        },
      },
    ],
    [
      `${VercelAISemanticConventions.TOOL_CALL_RESULT} to ${SemanticConventions.OUTPUT_VALUE}`,
      {
        vercelFunctionName: "ai.toolCall",
        vercelAttributes: {
          [VercelAISemanticConventions.TOOL_CALL_RESULT]: "test-result",
        },
        expectedOpenInferenceAttributes: {
          [SemanticConventions.OUTPUT_MIME_TYPE]: MimeType.TEXT,
          [SemanticConventions.OUTPUT_VALUE]: "test-result",
          [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
        },
      },
    ],
  );

  return testCases;
};

let traceProvider = new BasicTracerProvider();
let memoryExporter = new InMemorySpanExporter();
let processor: OpenInferenceSimpleSpanProcessor | OpenInferenceBatchSpanProcessor;

function setupTraceProvider({
  Processor,
  spanFilter,
}: {
  Processor: typeof OpenInferenceBatchSpanProcessor | typeof OpenInferenceSimpleSpanProcessor;
  spanFilter?: SpanFilter;
}) {
  memoryExporter.reset();
  trace.disable();
  memoryExporter = new InMemorySpanExporter();
  processor = new Processor({
    exporter: memoryExporter,
    spanFilter,
  });
  traceProvider = new BasicTracerProvider({ spanProcessors: [processor] });
  trace.setGlobalTracerProvider(traceProvider);
}

describe("enrichSpanWithOpenInference", () => {
  it("classifies the decide operation as CHAIN and the decision model call as DECISION", () => {
    expect(
      enrichSpanWithOpenInference({
        spanType: "operation",
        operationId: "ai.decide",
        callId: "test-call",
        runtimeContext: undefined,
      }),
    ).toEqual({ [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.CHAIN });
    expect(
      enrichSpanWithOpenInference({
        spanType: "experimental_decision",
        operationId: "ai.decide.doDecide",
        callId: "test-call",
        runtimeContext: undefined,
      }),
    ).toEqual({ [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.DECISION });
  });

  it("leaves other spans to the processor's mapping", () => {
    expect(
      enrichSpanWithOpenInference({
        spanType: "languageModel",
        operationId: "ai.generateText",
        callId: "test-call",
        runtimeContext: undefined,
      }),
    ).toBeUndefined();
  });
});

describe.each([
  ["OpenInferenceSimpleSpanProcessor", OpenInferenceSimpleSpanProcessor],
  ["OpenInferenceBatchSpanProcessor", OpenInferenceBatchSpanProcessor],
] as const)("%s with enrichSpanWithOpenInference", (_name, Processor) => {
  beforeEach(() => {
    setupTraceProvider({ Processor });
  });
  afterEach(() => {
    trace.disable();
  });

  it("distinguishes the decide operation from the decision model call", async () => {
    const tracer = trace.getTracer("test-tracer");
    // The AI SDK emits the same gen_ai.* attributes on both spans.
    const decisionAttributes = {
      "gen_ai.operation.name": "decide",
      "gen_ai.provider.name": "typesafe.decision",
      "gen_ai.request.model": "jev-latest",
      "ai.decision.state": JSON.stringify("Customer asks about an invoice."),
      "ai.decision.questions": JSON.stringify({ route: { type: "choice" } }),
    };
    const operationAttributes = enrichSpanWithOpenInference({
      spanType: "operation",
      operationId: "ai.decide",
      callId: "test-call",
      runtimeContext: undefined,
    });
    const modelCallAttributes = enrichSpanWithOpenInference({
      spanType: "experimental_decision",
      operationId: "ai.decide.doDecide",
      callId: "test-call",
      runtimeContext: undefined,
    });

    const operation = tracer.startSpan("decide jev-latest", {
      attributes: { ...decisionAttributes, ...operationAttributes },
    });
    const modelCall = tracer.startSpan(
      "decide jev-latest",
      { attributes: { ...decisionAttributes, ...modelCallAttributes } },
      trace.setSpan(context.active(), operation),
    );
    modelCall.setAttributes({
      "gen_ai.usage.input_tokens": 24,
      "gen_ai.usage.output_tokens": 2,
      "ai.decision.answers": JSON.stringify({ route: { choice: "billing" } }),
    });
    modelCall.end();
    operation.setAttribute("ai.decision.answers", JSON.stringify({ route: { choice: "billing" } }));
    operation.end();
    await processor.forceFlush();

    const spans = memoryExporter.getFinishedSpans();
    const exportedOperation = spans.find(
      (span) => span.spanContext().spanId === operation.spanContext().spanId,
    );
    const exportedModelCall = spans.find(
      (span) => span.spanContext().spanId === modelCall.spanContext().spanId,
    );
    expect(exportedOperation?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.CHAIN,
    );
    expect(parentSpanIdOf(exportedModelCall)).toBe(operation.spanContext().spanId);
    expect(exportedModelCall?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.DECISION,
    );
    expect(exportedModelCall?.attributes[SemanticConventions.DECISION_MODEL_NAME]).toBe(
      "jev-latest",
    );
    expect(exportedModelCall?.attributes[SemanticConventions.DECISION_TOKEN_COUNT_INPUT]).toBe(24);
    expect(exportedOperation?.attributes[SemanticConventions.INPUT_VALUE]).toBeDefined();
    expect(exportedOperation?.attributes[SemanticConventions.OUTPUT_VALUE]).toBeDefined();
    // Model identity and usage live on the DECISION span only, so they are not double counted.
    expect(
      Object.keys(exportedOperation?.attributes ?? {}).some(
        (key) => key.startsWith("decision.") || key.startsWith("llm."),
      ),
    ).toBe(false);
  });
});

describe("OpenInferenceSimpleSpanProcessor", () => {
  beforeEach(() => {
    setupTraceProvider({ Processor: OpenInferenceSimpleSpanProcessor });
  });
  afterEach(() => {
    trace.disable();
  });

  it("should get the span kind from attributes", () => {
    const tracer = trace.getTracer("test-tracer");
    VercelSDKFunctionNameToSpanKindMap.forEach((spanKind, functionName) => {
      const span = tracer.startSpan(functionName);
      span.setAttribute("operation.name", functionName);
      span.end();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(spanKind);
      memoryExporter.reset();
    });
  });

  it("should get the span kind from eve operation names", () => {
    const tracer = trace.getTracer("test-tracer");
    EveOperationNameToSpanKindMap.forEach((spanKind, operationName) => {
      const span = tracer.startSpan(operationName);
      // eve control-flow spans carry gen_ai.* context but no gen_ai.operation.name.
      span.setAttributes({
        "operation.name": operationName,
        "gen_ai.conversation.id": "conversation-1",
      });
      span.end();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      expect(spans[0].attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(spanKind);
      memoryExporter.reset();
    });
  });

  it("should give eve 0.76 control-flow spans the same attributes as eve 0.75", () => {
    const tracer = trace.getTracer("test-tracer");
    // The attributes eve sets on an agent.step span other than its operation names.
    const shared = {
      "resource.name": "agent.step",
      "agent.framework.name": "eve",
      "agent.name": "eve-agent",
      "agent.step.index": 0,
      "agent.model.id": "anthropic/claude-sonnet-4.6",
      "agent.usage.input_tokens": 4582,
      "agent.usage.output_tokens": 54,
      "gen_ai.conversation.id": "wrun_01M4HDKF0PZ70MMZ0EJ9VD6E56",
      "gen_ai.generation.id": "gen_01M4HDKFBBK6AHEKX0MEJMZAX4",
      "gen_ai.usage.cost": 0.01799025,
    };
    const v075 = tracer.startSpan("agent.step");
    v075.setAttributes({ ...shared, "operation.name": "agent.step" });
    v075.end();
    const v076 = tracer.startSpan("agent.step");
    v076.setAttributes({
      ...shared,
      "operation.name": "workflow",
      "gen_ai.operation.name": "workflow",
    });
    v076.end();
    const [span075, span076] = memoryExporter.getFinishedSpans();
    const { "operation.name": _op075, ...rest075 } = span075.attributes;
    const {
      "operation.name": _op076,
      "gen_ai.operation.name": _genAIOp076,
      ...rest076
    } = span076.attributes;
    expect(rest076).toEqual(rest075);
    expect(rest076[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(OpenInferenceSpanKind.CHAIN);
  });

  test.each(generateVercelAttributeTestCases())(
    "should map %s",
    (_name, { vercelFunctionName, vercelAttributes, expectedOpenInferenceAttributes }) => {
      const tracer = trace.getTracer("test-tracer");
      const span = tracer.startSpan(vercelFunctionName);
      const vercelAttributesWithOperationName = {
        ...vercelAttributes,
        "operation.name": vercelFunctionName,
      };
      span.setAttributes(vercelAttributesWithOperationName);
      span.end();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      // Check that expected attributes are present
      Object.entries(expectedOpenInferenceAttributes).forEach(([key, value]) => {
        expect(spans[0].attributes[key]).toEqual(value);
      });
    },
  );

  test.each(generateV6FixtureTestCases())(
    "should correctly process %s",
    (_name, { vercelFunctionName, vercelAttributes, expectedOpenInferenceAttributes }) => {
      const tracer = trace.getTracer("test-tracer");
      const span = tracer.startSpan(vercelFunctionName);
      span.setAttributes(vercelAttributes);
      span.end();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      // Check that expected attributes are present
      Object.entries(expectedOpenInferenceAttributes).forEach(([key, value]) => {
        expect(spans[0].attributes[key]).toEqual(value);
      });
    },
  );

  test.each(generateV7GenAITestCases())(
    "should correctly process %s",
    (_name, { vercelAttributes, expectedOpenInferenceAttributes }) => {
      const tracer = trace.getTracer("test-tracer");
      const span = tracer.startSpan(_name);
      span.setAttributes(vercelAttributes);
      span.end();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      Object.entries(expectedOpenInferenceAttributes).forEach(([key, value]) => {
        expect(spans[0].attributes[key]).toEqual(value);
      });
    },
  );

  it("converts AI SDK v7 decision model telemetry without LLM attributes", () => {
    const span = trace.getTracer("test-tracer").startSpan("decide jev-latest");
    span.setAttributes({
      "gen_ai.operation.name": "decide",
      "gen_ai.provider.name": "typesafe.decision",
      "gen_ai.request.model": "jev-latest",
      "gen_ai.usage.input_tokens": 24,
      "gen_ai.usage.output_tokens": 2,
      "ai.decision.state": JSON.stringify("Customer asks about an invoice."),
      "ai.decision.questions": JSON.stringify({ route: { type: "choice" } }),
      "ai.decision.answers": JSON.stringify({ route: { type: "choice", choice: "billing" } }),
    });
    span.end();

    const attributes = memoryExporter.getFinishedSpans()[0].attributes;
    expect(attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.DECISION,
    );
    expect(attributes[SemanticConventions.DECISION_MODEL_NAME]).toBe("jev-latest");
    expect(attributes[SemanticConventions.DECISION_REQUEST_MODEL_NAME]).toBe("jev-latest");
    expect(attributes[SemanticConventions.DECISION_RESPONSE_MODEL_NAME]).toBeUndefined();
    expect(attributes[SemanticConventions.DECISION_SYSTEM]).toBe(DecisionSystem.TYPESAFE);
    expect(attributes[SemanticConventions.DECISION_PROVIDER]).toBe(DecisionProvider.TYPESAFE);
    expect(attributes[SemanticConventions.DECISION_TOKEN_COUNT_INPUT]).toBe(24);
    expect(attributes[SemanticConventions.DECISION_TOKEN_COUNT_OUTPUT]).toBe(2);
    expect(JSON.parse(attributes[SemanticConventions.INPUT_VALUE] as string)).toEqual({
      state: "Customer asks about an invoice.",
      questions: { route: { type: "choice" } },
    });
    expect(JSON.parse(attributes[SemanticConventions.OUTPUT_VALUE] as string)).toEqual({
      route: { type: "choice", choice: "billing" },
    });
    expect(attributes[SemanticConventions.INPUT_MIME_TYPE]).toBe(MimeType.JSON);
    expect(attributes[SemanticConventions.OUTPUT_MIME_TYPE]).toBe(MimeType.JSON);
    expect(Object.keys(attributes).filter((key) => key.startsWith("llm."))).toEqual([]);
    // The GenAI model and usage keys are removed so downstream GenAI converters do not
    // re-label the decision model as an LLM.
    expect(attributes["gen_ai.provider.name"]).toBeUndefined();
    expect(attributes["gen_ai.request.model"]).toBeUndefined();
    expect(attributes["gen_ai.usage.input_tokens"]).toBeUndefined();
    expect(attributes["gen_ai.operation.name"]).toBe("decide");
  });

  it("records partial decision input when only the state is recorded", () => {
    const span = trace.getTracer("test-tracer").startSpan("decide jev-latest");
    span.setAttributes({
      "gen_ai.operation.name": "decide",
      "gen_ai.provider.name": "typesafe.decision",
      "gen_ai.request.model": "jev-latest",
      "ai.decision.state": JSON.stringify("Customer asks about an invoice."),
    });
    span.end();

    const attributes = memoryExporter.getFinishedSpans()[0].attributes;
    expect(JSON.parse(attributes[SemanticConventions.INPUT_VALUE] as string)).toEqual({
      state: "Customer asks about an invoice.",
    });
    expect(attributes[SemanticConventions.INPUT_MIME_TYPE]).toBe(MimeType.JSON);
    expect(attributes[SemanticConventions.OUTPUT_VALUE]).toBeUndefined();
  });

  it("normalizes decision provider names to OpenInference provider values", () => {
    const span = trace.getTracer("test-tracer").startSpan("decide decision-1");
    span.setAttributes({
      "gen_ai.operation.name": "decide",
      "gen_ai.provider.name": "OpenAI.decision",
      "gen_ai.request.model": "decision-1",
    });
    span.end();

    const attributes = memoryExporter.getFinishedSpans()[0].attributes;
    expect(attributes[SemanticConventions.DECISION_SYSTEM]).toBe(DecisionSystem.OPENAI);
    expect(attributes[SemanticConventions.DECISION_PROVIDER]).toBe(DecisionProvider.OPENAI);
  });

  it("identifies a gateway-hosted decision model from its model ID", () => {
    const span = trace.getTracer("test-tracer").startSpan("decide typesafe-ai/jev");
    span.setAttributes({
      "gen_ai.operation.name": "decide",
      "gen_ai.provider.name": "vercel",
      "gen_ai.request.model": "typesafe-ai/jev",
      "ai.response.model": "jev-1.13.0",
    });
    span.end();

    const attributes = memoryExporter.getFinishedSpans()[0].attributes;
    expect(attributes[SemanticConventions.DECISION_SYSTEM]).toBe(DecisionSystem.TYPESAFE);
    expect(attributes[SemanticConventions.DECISION_PROVIDER]).toBe("vercel");
    expect(attributes[SemanticConventions.DECISION_REQUEST_MODEL_NAME]).toBe("typesafe-ai/jev");
    expect(attributes[SemanticConventions.DECISION_RESPONSE_MODEL_NAME]).toBe("jev-1.13.0");
    expect(attributes[SemanticConventions.DECISION_MODEL_NAME]).toBe("jev-1.13.0");
  });

  it("converts legacy AI SDK decision attributes", () => {
    const span = trace.getTracer("test-tracer").startSpan("ai.decide.doDecide");
    span.setAttributes({
      "operation.name": "ai.decide.doDecide",
      "ai.model.id": "jev-latest",
      "ai.model.provider": "typesafe-ai",
      "ai.usage.inputTokens": 12,
      "ai.usage.outputTokens": 1,
    });
    span.end();

    const attributes = memoryExporter.getFinishedSpans()[0].attributes;
    expect(attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.DECISION,
    );
    expect(attributes[SemanticConventions.DECISION_MODEL_NAME]).toBe("jev-latest");
    expect(attributes[SemanticConventions.DECISION_REQUEST_MODEL_NAME]).toBe("jev-latest");
    expect(attributes[SemanticConventions.DECISION_PROVIDER]).toBe(DecisionProvider.TYPESAFE);
    expect(attributes[SemanticConventions.DECISION_SYSTEM]).toBe(DecisionSystem.TYPESAFE);
    expect(attributes[SemanticConventions.DECISION_TOKEN_COUNT_INPUT]).toBe(12);
    expect(attributes[SemanticConventions.DECISION_TOKEN_COUNT_OUTPUT]).toBe(1);
    expect(Object.keys(attributes).filter((key) => key.startsWith("llm."))).toEqual([]);
  });

  it("converts the legacy AI SDK decide operation to a CHAIN without model attributes", () => {
    const span = trace.getTracer("test-tracer").startSpan("ai.decide");
    span.setAttributes({
      "operation.name": "ai.decide",
      "ai.model.id": "jev-latest",
      "ai.model.provider": "typesafe-ai",
      "ai.usage.inputTokens": 12,
      "ai.usage.outputTokens": 1,
      "ai.decision.state": JSON.stringify("Customer asks about an invoice."),
      "ai.decision.questions": JSON.stringify({ route: { type: "choice" } }),
      "ai.decision.answers": JSON.stringify({ route: { choice: "billing" } }),
    });
    span.end();

    const attributes = memoryExporter.getFinishedSpans()[0].attributes;
    expect(attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.CHAIN,
    );
    expect(JSON.parse(attributes[SemanticConventions.INPUT_VALUE] as string)).toEqual({
      state: "Customer asks about an invoice.",
      questions: { route: { type: "choice" } },
    });
    expect(JSON.parse(attributes[SemanticConventions.OUTPUT_VALUE] as string)).toEqual({
      route: { choice: "billing" },
    });
    expect(
      Object.keys(attributes).filter(
        (key) => key.startsWith("decision.") || key.startsWith("llm."),
      ),
    ).toEqual([]);
  });

  it("should expand AI SDK v7 multi-tool response messages into separate tool messages", () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("chat gpt-4o-mini");
    span.setAttributes({
      "gen_ai.operation.name": "chat",
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o-mini",
      "gen_ai.input.messages": JSON.stringify([
        { role: "user", parts: [{ type: "text", content: "Use both tools." }] },
        {
          role: "assistant",
          parts: [
            {
              type: "tool_call",
              id: "weather-call-id",
              name: "weather",
              arguments: { location: "Boston, MA" },
            },
            {
              type: "tool_call",
              id: "calculator-call-id",
              name: "calculator",
              arguments: { expression: "100 * 25 + 3" },
            },
          ],
        },
        {
          role: "tool",
          parts: [
            {
              type: "tool_call_response",
              id: "weather-call-id",
              response: { forecast: "sunny", temperatureF: 70 },
            },
            {
              type: "tool_call_response",
              id: "calculator-call-id",
              response: { expression: "100 * 25 + 3", value: 2503 },
            },
          ],
        },
      ]),
    });
    span.end();

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const attributes = spans[0].attributes;

    expect(
      attributes[`${SemanticConventions.LLM_INPUT_MESSAGES}.2.${SemanticConventions.MESSAGE_ROLE}`],
    ).toBe("tool");
    expect(
      attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.2.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`
      ],
    ).toBe("weather-call-id");
    expect(
      attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.2.${SemanticConventions.MESSAGE_CONTENT}`
      ],
    ).toBe(JSON.stringify({ forecast: "sunny", temperatureF: 70 }));
    expect(
      attributes[`${SemanticConventions.LLM_INPUT_MESSAGES}.3.${SemanticConventions.MESSAGE_ROLE}`],
    ).toBe("tool");
    expect(
      attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.3.${SemanticConventions.MESSAGE_TOOL_CALL_ID}`
      ],
    ).toBe("calculator-call-id");
    expect(
      attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.3.${SemanticConventions.MESSAGE_CONTENT}`
      ],
    ).toBe(JSON.stringify({ expression: "100 * 25 + 3", value: 2503 }));
  });

  it("should use dense content indices for AI SDK v7 messages with mixed part types", () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("chat gpt-4o-mini");
    span.setAttributes({
      "gen_ai.operation.name": "chat",
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o-mini",
      "gen_ai.input.messages": JSON.stringify([
        {
          role: "assistant",
          parts: [
            {
              type: "tool_call",
              id: "weather-call-id",
              name: "weather",
              arguments: { location: "Boston" },
            },
            { type: "text", content: "I will check that." },
          ],
        },
      ]),
    });
    span.end();

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    const attributes = spans[0].attributes;

    expect(
      attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENTS}.0.${SemanticConventions.MESSAGE_CONTENT_TEXT}`
      ],
    ).toBe("I will check that.");
    expect(
      attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_CONTENTS}.1.${SemanticConventions.MESSAGE_CONTENT_TEXT}`
      ],
    ).toBeUndefined();
    expect(
      attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_ID}`
      ],
    ).toBe("weather-call-id");
  });

  it("should not export non-AI spans", () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("ai.generateText");
    span.setAttribute("operation.name", "ai.generateText");
    span.end();
    const nonOpenInferenceSpan = tracer.startSpan("non-ai-span");
    nonOpenInferenceSpan.end();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(2);
  });

  it("should export all spans if there is no filter", () => {
    setupTraceProvider({
      Processor: OpenInferenceSimpleSpanProcessor,
    });

    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("not ai");
    span.setAttribute("operation.name", "not ai stuff");
    span.end();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
  });

  it("should not export spans that do not pass the filter", () => {
    setupTraceProvider({
      Processor: OpenInferenceSimpleSpanProcessor,
      spanFilter: isOpenInferenceSpan,
    });
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("not ai");
    span.setAttribute("operation.name", "not ai stuff");
    span.end();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(0);
  });

  it("should not overwrite existing openinference.span.kind", () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("ai.generateText.doGenerate");

    // Set the span kind manually first
    span.setAttribute(SemanticConventions.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKind.CHAIN);
    span.setAttribute("operation.name", "ai.generateText.doGenerate");

    span.end();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);

    // The span kind should remain as CHAIN, not be overwritten to LLM
    expect(spans[0].attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.CHAIN,
    );
  });

  it("should rename root span to operation.name when present", () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("original-name");
    span.setAttribute("operation.name", "ai.generateText my-function");
    span.setAttribute("ai.operationId", "ai.generateText");
    span.end();

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    expect(spans[0].name).toBe("ai.generateText my-function");
  });

  it("should remove ai.stream.* events from spans", () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("ai.streamText.doStream");
    span.setAttribute("operation.name", "ai.streamText.doStream");
    span.addEvent("ai.stream.firstChunk", { "ai.stream.msToFirstChunk": 150 });
    span.addEvent("ai.stream.finish", {
      "ai.stream.msToFinish": 1200,
      "ai.usage.completionTokens": 42,
    });
    span.addEvent("other.event", { foo: "bar" });
    span.end();

    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
    // ai.stream.* events should be removed
    const eventNames = spans[0].events.map((e) => e.name);
    expect(eventNames).not.toContain("ai.stream.firstChunk");
    expect(eventNames).not.toContain("ai.stream.finish");
    // Non ai.stream.* events should be preserved
    expect(eventNames).toContain("other.event");
  });
});

describe("OpenInferenceBatchSpanProcessor", () => {
  beforeEach(() => {
    setupTraceProvider({ Processor: OpenInferenceBatchSpanProcessor });
  });

  test.each(generateVercelAttributeTestCases())(
    "should map %s",
    async (_name, { vercelFunctionName, vercelAttributes, expectedOpenInferenceAttributes }) => {
      const tracer = trace.getTracer("test-tracer");
      const span = tracer.startSpan(vercelFunctionName);
      const vercelAttributesWithOperationName = {
        ...vercelAttributes,
        "operation.name": vercelFunctionName,
      };

      span.setAttributes(vercelAttributesWithOperationName);
      span.end();
      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBe(1);
      // Check that expected attributes are present
      Object.entries(expectedOpenInferenceAttributes).forEach(([key, value]) => {
        expect(spans[0].attributes[key]).toEqual(value);
      });
    },
  );

  it("should not export non-AI spans", async () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("ai.generateText");
    span.setAttribute("operation.name", "ai.generateText");
    span.end();
    const nonOpenInferenceSpan = tracer.startSpan("non-ai-span");
    nonOpenInferenceSpan.end();
    const spans = memoryExporter.getFinishedSpans();
    await processor.forceFlush();
    expect(spans.length).toBe(2);
  });

  it("should export all spans if there is no filter", async () => {
    setupTraceProvider({
      Processor: OpenInferenceBatchSpanProcessor,
    });

    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("not ai");
    span.setAttribute("operation.name", "not ai stuff");
    span.end();
    await processor.forceFlush();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);
  });

  it("should not export spans that do not pass the filter", async () => {
    setupTraceProvider({
      Processor: OpenInferenceBatchSpanProcessor,
      spanFilter: isOpenInferenceSpan,
    });
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("not ai");
    span.setAttribute("operation.name", "not ai stuff");
    span.end();
    await processor.forceFlush();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(0);
  });

  it("should not overwrite existing openinference.span.kind", async () => {
    const tracer = trace.getTracer("test-tracer");
    const span = tracer.startSpan("ai.generateText.doGenerate");

    // Set the span kind manually first
    span.setAttribute(SemanticConventions.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKind.CHAIN);
    span.setAttribute("operation.name", "ai.generateText.doGenerate");

    span.end();
    await processor.forceFlush();
    const spans = memoryExporter.getFinishedSpans();
    expect(spans.length).toBe(1);

    // The span kind should remain as CHAIN, not be overwritten to LLM
    expect(spans[0].attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.CHAIN,
    );
  });
});

describe("Trace aggregate behavior", () => {
  describe.each([
    ["OpenInferenceSimpleSpanProcessor", OpenInferenceSimpleSpanProcessor],
    ["OpenInferenceBatchSpanProcessor", OpenInferenceBatchSpanProcessor],
  ])("%s", (_name, Processor) => {
    beforeEach(() => {
      setupTraceProvider({ Processor });
    });
    afterEach(() => {
      trace.disable();
    });

    it("should propagate error status from child span to root span", async () => {
      const tracer = trace.getTracer("test-tracer");

      // Create a root AI SDK span
      const rootSpan = tracer.startSpan("ai.generateText");
      rootSpan.setAttribute("operation.name", "ai.generateText");

      // Create a child span within the root's context
      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("ai.generateText.doGenerate", undefined, rootContext);
      childSpan.setAttribute("operation.name", "ai.generateText.doGenerate");

      // Set error status on child span
      childSpan.setStatus({
        code: SpanStatusCode.ERROR,
        message: "Test error",
      });
      childSpan.end();

      // End root span (status should be UNSET initially, then set to ERROR)
      rootSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      // Find the root span (no parent)
      const exportedRootSpan = spans.find((s) => parentSpanIdOf(s) == null);
      expect(exportedRootSpan).toBeDefined();
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.ERROR);
      expect(exportedRootSpan!.status.message).toBe("Test error");
    });

    it("should set OK status on root span when no errors occur", async () => {
      const tracer = trace.getTracer("test-tracer");

      // Create a root AI SDK span
      const rootSpan = tracer.startSpan("ai.generateText");
      rootSpan.setAttribute("operation.name", "ai.generateText");

      // Create a child span within the root's context
      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("ai.generateText.doGenerate", undefined, rootContext);
      childSpan.setAttribute("operation.name", "ai.generateText.doGenerate");

      // End both spans without error
      childSpan.end();
      rootSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      // Find the root span
      const exportedRootSpan = spans.find((s) => parentSpanIdOf(s) == null);
      expect(exportedRootSpan).toBeDefined();
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.OK);

      // Find the child span - should also have OK status
      const exportedChildSpan = spans.find((s) => parentSpanIdOf(s) != null);
      expect(exportedChildSpan).toBeDefined();
      expect(exportedChildSpan!.status.code).toBe(SpanStatusCode.OK);
    });

    it("should detect error from ai.response.finishReason=error", async () => {
      const tracer = trace.getTracer("test-tracer");

      const rootSpan = tracer.startSpan("ai.generateText");
      rootSpan.setAttribute("operation.name", "ai.generateText");

      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("ai.generateText.doGenerate", undefined, rootContext);
      childSpan.setAttribute("operation.name", "ai.generateText.doGenerate");
      childSpan.setAttribute("ai.response.finishReason", "error");
      childSpan.end();

      rootSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      const exportedRootSpan = spans.find((s) => parentSpanIdOf(s) == null);
      expect(exportedRootSpan).toBeDefined();
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.ERROR);
    });

    it("should detect error from gen_ai.response.finish_reasons containing error", async () => {
      const tracer = trace.getTracer("test-tracer");

      const rootSpan = tracer.startSpan("ai.generateText");
      rootSpan.setAttribute("operation.name", "ai.generateText");

      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("ai.generateText.doGenerate", undefined, rootContext);
      childSpan.setAttribute("operation.name", "ai.generateText.doGenerate");
      childSpan.setAttribute("gen_ai.response.finish_reasons", ["stop", "error"]);
      childSpan.end();

      rootSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      const exportedRootSpan = spans.find((s) => parentSpanIdOf(s) == null);
      expect(exportedRootSpan).toBeDefined();
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.ERROR);
    });

    it("should not modify root span status if already set", async () => {
      const tracer = trace.getTracer("test-tracer");

      const rootSpan = tracer.startSpan("ai.generateText");
      rootSpan.setAttribute("operation.name", "ai.generateText");
      // Explicitly set OK status before any child errors
      rootSpan.setStatus({ code: SpanStatusCode.OK });

      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("ai.generateText.doGenerate", undefined, rootContext);
      childSpan.setAttribute("operation.name", "ai.generateText.doGenerate");
      childSpan.setStatus({
        code: SpanStatusCode.ERROR,
        message: "Test error",
      });
      childSpan.end();

      rootSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      const exportedRootSpan = spans.find((s) => parentSpanIdOf(s) == null);
      expect(exportedRootSpan).toBeDefined();
      // Status should remain OK since it was explicitly set
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.OK);
    });

    it("should only track AI SDK spans for aggregate state", async () => {
      const tracer = trace.getTracer("test-tracer");

      // Create a non-AI SDK span first
      const nonAISpan = tracer.startSpan("http-request");
      nonAISpan.setAttribute("http.method", "GET");

      // Create an AI SDK root span
      const rootSpan = tracer.startSpan("ai.generateText");
      rootSpan.setAttribute("operation.name", "ai.generateText");

      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("ai.generateText.doGenerate", undefined, rootContext);
      childSpan.setAttribute("operation.name", "ai.generateText.doGenerate");
      childSpan.setStatus({
        code: SpanStatusCode.ERROR,
        message: "Test error",
      });
      childSpan.end();

      rootSpan.end();

      // End the non-AI span - this should not affect aggregate tracking
      nonAISpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      // Find the AI root span
      const exportedRootSpan = spans.find(
        (s) => parentSpanIdOf(s) == null && s.attributes["operation.name"] === "ai.generateText",
      );
      expect(exportedRootSpan).toBeDefined();
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.ERROR);
    });

    it("should not set status on non-AI SDK root spans", async () => {
      const tracer = trace.getTracer("test-tracer");

      // Create a non-AI SDK root span
      const rootSpan = tracer.startSpan("http-request");
      rootSpan.setAttribute("http.method", "GET");

      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("db-query", undefined, rootContext);
      childSpan.setStatus({ code: SpanStatusCode.ERROR, message: "DB error" });
      childSpan.end();

      rootSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      const exportedRootSpan = spans.find((s) => parentSpanIdOf(s) == null);
      expect(exportedRootSpan).toBeDefined();
      // Status should remain UNSET for non-AI SDK spans
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.UNSET);
    });

    it("should handle spans detected via gen_ai.* attributes", async () => {
      const tracer = trace.getTracer("test-tracer");

      // Create a root span with gen_ai.* attributes (AI SDK v6 style)
      const rootSpan = tracer.startSpan("chat");
      rootSpan.setAttribute("gen_ai.system", "openai");

      const rootContext = trace.setSpan(context.active(), rootSpan);
      const childSpan = tracer.startSpan("llm-call", undefined, rootContext);
      childSpan.setAttribute("gen_ai.request.model", "gpt-4");
      childSpan.setStatus({ code: SpanStatusCode.ERROR, message: "API error" });
      childSpan.end();

      rootSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();

      const exportedRootSpan = spans.find((s) => parentSpanIdOf(s) == null);
      expect(exportedRootSpan).toBeDefined();
      expect(exportedRootSpan!.status.code).toBe(SpanStatusCode.ERROR);
    });

    it("should clear aggregate state on shutdown", async () => {
      const tracer = trace.getTracer("test-tracer");

      // Start a span but don't end it (simulating abandoned span)
      const span = tracer.startSpan("ai.generateText");
      span.setAttribute("operation.name", "ai.generateText");

      // Shutdown should clear internal state without error
      await processor.shutdown();

      // The processor should not throw or leak memory
      // We can't easily verify internal state, but at least verify no errors occur
      expect(true).toBe(true);
    });

    it("should clear aggregate state on forceFlush", async () => {
      const tracer = trace.getTracer("test-tracer");

      // Start a span but don't end it (simulating abandoned span)
      const span = tracer.startSpan("ai.generateText");
      span.setAttribute("operation.name", "ai.generateText");

      // forceFlush should clear internal state without error
      await processor.forceFlush();

      // Create and complete a new span to verify processor still works
      const newSpan = tracer.startSpan("ai.generateText");
      newSpan.setAttribute("operation.name", "ai.generateText");
      newSpan.end();

      await processor.forceFlush();
      const spans = memoryExporter.getFinishedSpans();
      expect(spans.length).toBeGreaterThan(0);
    });
  });
});

describe.each([
  ["OpenInferenceSimpleSpanProcessor", OpenInferenceSimpleSpanProcessor],
  ["OpenInferenceBatchSpanProcessor", OpenInferenceBatchSpanProcessor],
] as [string, typeof OpenInferenceSimpleSpanProcessor | typeof OpenInferenceBatchSpanProcessor][])(
  "%s — reparentOrphanedSpans",
  (_name, Processor) => {
    const build = (reparentOrphanedSpans?: boolean) => {
      const exporter = new InMemorySpanExporter();
      const proc = new Processor({
        exporter,
        spanFilter: isOpenInferenceSpan,
        reparentOrphanedSpans,
      });
      const provider = new BasicTracerProvider({ spanProcessors: [proc] });
      return { exporter, provider, tracer: provider.getTracer("test") };
    };

    // Emits: GET /chat (non-AI root) -> ai.generateText -> ai.generateText.doGenerate
    const emitHttpWrappedAI = (tracer: ReturnType<typeof build>["tracer"]) => {
      const http = tracer.startSpan("GET /chat", {
        attributes: { "http.request.method": "GET", "http.route": "/chat" },
      });
      const top = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText" } },
        trace.setSpan(context.active(), http),
      );
      const llm = tracer.startSpan(
        "ai.generateText.doGenerate",
        { attributes: { "operation.name": "ai.generateText.doGenerate" } },
        trace.setSpan(context.active(), top),
      );
      llm.end();
      top.end();
      http.end();
      return {
        httpId: http.spanContext().spanId,
        topId: top.spanContext().spanId,
        llmId: llm.spanContext().spanId,
      };
    };

    it("re-roots the top AI span when its non-AI parent is filtered out", async () => {
      const { exporter, provider, tracer } = build(true);
      const { topId } = emitHttpWrappedAI(tracer);

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // Non-AI HTTP span filtered out; AI spans exported.
      expect(spans.find((s) => s.name === "GET /chat")).toBeUndefined();
      const top = spans.find((s) => s.name === "ai.generateText");
      expect(parentSpanIdOf(top)).toBeUndefined(); // re-rooted
      // Subtree intact: the LLM child stays parented to the (now-root) top AI span.
      const llm = spans.find((s) => s.name === "ai.generateText.doGenerate");
      expect(parentSpanIdOf(llm)).toBe(topId);
    });

    it("leaves the top AI span orphaned when reparentOrphanedSpans is off (default)", async () => {
      const { exporter, provider, tracer } = build(); // default: off
      const { httpId } = emitHttpWrappedAI(tracer);

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans.find((s) => s.name === "GET /chat")).toBeUndefined();
      const top = spans.find((s) => s.name === "ai.generateText");
      // Still points at the filtered-out HTTP parent → orphaned.
      expect(parentSpanIdOf(top)).toBe(httpId);
    });

    it("re-roots multiple sibling AI spans under one non-AI parent", async () => {
      const { exporter, provider, tracer } = build(true);

      const http = tracer.startSpan("GET /batch", {
        attributes: { "http.request.method": "POST", "http.route": "/batch" },
      });
      const httpCtx = trace.setSpan(context.active(), http);
      const a = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText turn-a" } },
        httpCtx,
      );
      const b = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText turn-b" } },
        httpCtx,
      );
      a.end();
      b.end();
      http.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // Re-rooted root spans are renamed to their operation.name (with functionId suffix).
      const aiSpans = spans.filter((s) => s.name.startsWith("ai.generateText"));
      expect(aiSpans).toHaveLength(2);
      // Both sibling AI spans are re-rooted (neither is orphaned).
      expect(aiSpans.every((s) => parentSpanIdOf(s) == null)).toBe(true);
    });

    it("does not re-root an AI span nested under an AI parent", async () => {
      const { exporter, provider, tracer } = build(true);

      const top = tracer.startSpan("ai.streamText", {
        attributes: { "operation.name": "ai.streamText" },
      });
      const llm = tracer.startSpan(
        "ai.streamText.doStream",
        { attributes: { "operation.name": "ai.streamText.doStream" } },
        trace.setSpan(context.active(), top),
      );
      llm.end();
      top.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const child = spans.find((s) => s.name === "ai.streamText.doStream");
      // Parent is an AI span → the child keeps its parent (subtree preserved).
      expect(parentSpanIdOf(child)).toBe(top.spanContext().spanId);
    });

    it("preserves a kind-less AI wrapper root (e.g. ai.eve.turn) as a promoted AGENT root", async () => {
      const { exporter, provider, tracer } = build(true);

      // Non-AI workflow/HTTP span that the filter drops.
      const workflow = tracer.startSpan("vercel.workflow");
      // A framework wrapper with an ai.* operation name the kind map does NOT recognize,
      // so conversion leaves it kind-less. (Matched by shape, not by name.)
      const turn = tracer.startSpan(
        "ai.eve.turn",
        { attributes: { "operation.name": "ai.eve.turn" } },
        trace.setSpan(context.active(), workflow),
      );
      // A recognized LLM child.
      const llm = tracer.startSpan(
        "ai.streamText.doStream",
        { attributes: { "operation.name": "ai.streamText.doStream" } },
        trace.setSpan(context.active(), turn),
      );
      llm.end();
      turn.end();
      workflow.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // Non-AI workflow span is filtered out.
      expect(spans.find((s) => s.name === "vercel.workflow")).toBeUndefined();

      // The kind-less wrapper is re-rooted AND promoted to an AGENT so it survives the filter.
      const promoted = spans.find((s) => s.name === "ai.eve.turn");
      expect(promoted).toBeDefined();
      expect(parentSpanIdOf(promoted)).toBeUndefined();
      expect(promoted?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
        OpenInferenceSpanKind.AGENT,
      );

      // The LLM child stays attached to the promoted root.
      const child = spans.find((s) => s.name === "ai.streamText.doStream");
      expect(parentSpanIdOf(child)).toBe(promoted?.spanContext().spanId);
    });

    // Real-world eve shape: the per-turn wrapper's `operation.name` is "eve" (NOT ai.*),
    // it has no gen_ai.* attributes, and is marked only by the AI SDK telemetry attribute
    // `ai.telemetry.functionId`. It must still be recognized as AI so it is kept as the single
    // root with the agent subtree nested under it — otherwise its AI children are each
    // re-rooted into separate roots (the orphan-spans bug seen in eve traces).
    it("recognizes a wrapper marked only by ai.telemetry.* attrs (real ai.eve.turn shape)", async () => {
      const { exporter, provider, tracer } = build(true);

      // Non-AI workflow span the filter drops.
      const workflow = tracer.startSpan("step.execute", {
        attributes: { "operation.name": "workflow" },
      });
      // The eve turn wrapper as actually emitted: operation.name "eve", no gen_ai.*, only
      // an ai.telemetry.* marker. The kind map does not recognize it (kind-less).
      const turn = tracer.startSpan(
        "ai.eve.turn",
        {
          attributes: {
            "operation.name": "eve",
            "ai.telemetry.functionId": "weatherbot",
          },
        },
        trace.setSpan(context.active(), workflow),
      );
      const turnId = turn.spanContext().spanId;
      // A real AI SDK child (gen_ai invoke_agent) under the turn.
      const agent = tracer.startSpan(
        "invoke_agent",
        { attributes: { "gen_ai.operation.name": "invoke_agent" } },
        trace.setSpan(context.active(), turn),
      );
      const agentId = agent.spanContext().spanId;
      agent.end();
      turn.end();
      workflow.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // The turn wrapper survives as the single promoted AGENT root. (Re-rooted AI roots are
      // renamed to their operation.name, so match by spanId rather than name.)
      const promoted = spans.find((s) => s.spanContext().spanId === turnId);
      expect(promoted).toBeDefined();
      expect(parentSpanIdOf(promoted)).toBeUndefined();
      expect(promoted?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
        OpenInferenceSpanKind.AGENT,
      );

      // The agent child stays nested under the turn — NOT re-rooted into its own root.
      const child = spans.find((s) => s.spanContext().spanId === agentId);
      expect(parentSpanIdOf(child)).toBe(turnId);
    });

    // The root-span rename surfaces the AI SDK operation.name (e.g. "ai.generateText <fnId>").
    // A framework wrapper like ai.eve.turn has operation.name "eve" — renaming would clobber
    // the meaningful span name with "eve". Only rename when operation.name is itself ai.*.
    it("does not rename a re-rooted wrapper whose operation.name is not ai.* (keeps ai.eve.turn)", async () => {
      const { exporter, provider, tracer } = build(true);

      const workflow = tracer.startSpan("step.execute", {
        attributes: { "operation.name": "workflow" },
      });
      const turn = tracer.startSpan(
        "ai.eve.turn",
        {
          attributes: {
            "operation.name": "eve",
            "ai.telemetry.functionId": "weatherbot",
          },
        },
        trace.setSpan(context.active(), workflow),
      );
      const turnId = turn.spanContext().spanId;
      turn.end();
      workflow.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const promoted = spans.find((s) => s.spanContext().spanId === turnId);
      // Name is preserved — NOT clobbered to the "eve" operation.name.
      expect(promoted?.name).toBe("ai.eve.turn");
    });

    // Real eve topology: ONE ai.eve.turn wrapper under a non-AI workflow span, with MULTIPLE
    // invoke_agent children (one per agent step). The wrapper must become the single root with
    // ALL children nested under it — not split into one root per child (the orphan-spans bug).
    it("keeps multiple AI children under one re-rooted wrapper (single root, no split)", async () => {
      const { exporter, provider, tracer } = build(true);

      const workflow = tracer.startSpan("step.execute", {
        attributes: { "operation.name": "workflow" },
      });
      const turn = tracer.startSpan(
        "ai.eve.turn",
        { attributes: { "operation.name": "eve", "ai.telemetry.functionId": "weatherbot" } },
        trace.setSpan(context.active(), workflow),
      );
      const turnId = turn.spanContext().spanId;
      const turnCtx = trace.setSpan(context.active(), turn);
      const agentA = tracer.startSpan(
        "invoke_agent",
        { attributes: { "gen_ai.operation.name": "invoke_agent" } },
        turnCtx,
      );
      const agentB = tracer.startSpan(
        "invoke_agent",
        { attributes: { "gen_ai.operation.name": "invoke_agent" } },
        turnCtx,
      );
      const aId = agentA.spanContext().spanId;
      const bId = agentB.spanContext().spanId;
      agentA.end();
      agentB.end();
      turn.end();
      workflow.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // Exactly one root: the turn wrapper.
      const roots = spans.filter((s) => parentSpanIdOf(s) == null);
      expect(roots).toHaveLength(1);
      expect(roots[0]?.spanContext().spanId).toBe(turnId);
      // Both invoke_agent children stay nested under it — neither is re-rooted.
      expect(parentSpanIdOf(spans.find((s) => s.spanContext().spanId === aId))).toBe(turnId);
      expect(parentSpanIdOf(spans.find((s) => s.spanContext().spanId === bId))).toBe(turnId);
    });

    // Across an async/durable boundary (e.g. eve workflow steps) a later AI span starts with
    // its parent represented as a bare, non-recording SpanContext — the parent's attributes are
    // not inspectable, even though its spanId is correct and the parent is itself exported.
    // The re-root check must NOT treat "can't inspect parent" as "parent is non-AI", or it
    // orphans the child off an exported AI parent.
    it("does not re-root an AI span whose parent is a non-recording (propagated) span", async () => {
      const { exporter, provider, tracer } = build(true);

      // The eve turn wrapper — a real recording AI span that is exported as the root.
      const turn = tracer.startSpan("ai.eve.turn", {
        attributes: { "operation.name": "eve", "ai.telemetry.functionId": "weatherbot" },
      });
      const turnId = turn.spanContext().spanId;

      // Simulate the boundary: the child starts under a context that carries only the turn's
      // SpanContext (a non-recording span — no attributes), as happens after a workflow hop.
      const propagated = trace.setSpanContext(context.active(), turn.spanContext());
      const agent = tracer.startSpan(
        "invoke_agent",
        { attributes: { "gen_ai.operation.name": "invoke_agent" } },
        propagated,
      );
      const agentId = agent.spanContext().spanId;
      agent.end();
      turn.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // The child stays attached to the exported turn — NOT re-rooted into a second root.
      const child = spans.find((s) => s.spanContext().spanId === agentId);
      expect(parentSpanIdOf(child)).toBe(turnId);
    });

    // Proves the AGENT promotion is keyed off the `ai.` shape, NOT the `ai.eve.turn` name:
    // arbitrary unrecognized ai.* wrappers are promoted too, and a non-AI-prefixed wrapper
    // is not.
    it.each([
      ["ai.eve.turn", true],
      ["ai.workflow.run", true],
      ["ai.customAgent.session", true],
      ["acme.workflow.run", false], // not ai.*-prefixed → not AI-like → not promoted
    ] as [string, boolean][])(
      "promotes kind-less wrapper %s only when it is AI-like (name-agnostic)",
      async (wrapperName, expectPromoted) => {
        const { exporter, provider, tracer } = build(true);

        const outer = tracer.startSpan("vercel.workflow");
        const wrapper = tracer.startSpan(
          wrapperName,
          { attributes: { "operation.name": wrapperName } },
          trace.setSpan(context.active(), outer),
        );
        tracer
          .startSpan(
            "ai.streamText.doStream",
            { attributes: { "operation.name": "ai.streamText.doStream" } },
            trace.setSpan(context.active(), wrapper),
          )
          .end();
        wrapper.end();
        outer.end();

        await provider.forceFlush();
        const spans = exporter.getFinishedSpans();
        await provider.shutdown();

        const promoted = spans.find((s) => s.name === wrapperName);
        if (expectPromoted) {
          expect(parentSpanIdOf(promoted)).toBeUndefined();
          expect(promoted?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
            OpenInferenceSpanKind.AGENT,
          );
        } else {
          // Not AI-like → never re-rooted or promoted → dropped by the filter.
          expect(promoted).toBeUndefined();
        }
      },
    );

    it("promotes multiple sibling kind-less AI wrappers, each to its own AGENT root", async () => {
      const { exporter, provider, tracer } = build(true);

      const http = tracer.startSpan("GET /chat", { attributes: { "http.route": "/chat" } });
      const httpCtx = trace.setSpan(context.active(), http);
      // Two independent unrecognized ai.* turn wrappers in one trace (non-eve names).
      for (const id of ["a", "b"]) {
        const turn = tracer.startSpan(
          "ai.agent.turn",
          { attributes: { "operation.name": `ai.agent.turn ${id}` } },
          httpCtx,
        );
        tracer
          .startSpan(
            "ai.streamText.doStream",
            { attributes: { "operation.name": `ai.streamText.doStream ${id}` } },
            trace.setSpan(context.active(), turn),
          )
          .end();
        turn.end();
      }
      http.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // Both wrappers are promoted to parentless AGENT roots (renamed to operation.name).
      const wrappers = spans.filter((s) => s.name.startsWith("ai.agent.turn"));
      expect(wrappers).toHaveLength(2);
      expect(
        wrappers.every(
          (s) =>
            parentSpanIdOf(s) == null &&
            s.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND] ===
              OpenInferenceSpanKind.AGENT,
        ),
      ).toBe(true);
      // Each LLM child is attached to one of the promoted roots (none orphaned).
      const wrapperIds = new Set(wrappers.map((s) => s.spanContext().spanId));
      const llms = spans.filter((s) => s.name.startsWith("ai.streamText.doStream"));
      expect(llms).toHaveLength(2);
      expect(llms.every((s) => wrapperIds.has(parentSpanIdOf(s) ?? ""))).toBe(true);
    });

    it("re-roots a recognized AI span (ai.embed) while keeping its mapped kind (CHAIN, not AGENT)", async () => {
      const { exporter, provider, tracer } = build(true);

      // Non-AI parent the filter drops.
      const http = tracer.startSpan("GET /embed", { attributes: { "http.route": "/embed" } });
      // `ai.embed` IS recognized by the kind map → CHAIN. The AGENT promotion only ever
      // fires on kind-less wrappers, so re-rooting must leave this span's mapped kind intact.
      const embed = tracer.startSpan(
        "ai.embed",
        { attributes: { "operation.name": "ai.embed" } },
        trace.setSpan(context.active(), http),
      );
      embed.end();
      http.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans.find((s) => s.name === "GET /embed")).toBeUndefined();
      const reRooted = spans.find((s) => s.name.startsWith("ai.embed"));
      expect(parentSpanIdOf(reRooted)).toBeUndefined(); // re-rooted
      // Kept CHAIN from the kind map — NOT overridden to AGENT by promotion.
      expect(reRooted?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
        OpenInferenceSpanKind.CHAIN,
      );
    });
  },
);

describe.each([
  ["OpenInferenceSimpleSpanProcessor", OpenInferenceSimpleSpanProcessor],
  ["OpenInferenceBatchSpanProcessor", OpenInferenceBatchSpanProcessor],
] as [string, typeof OpenInferenceSimpleSpanProcessor | typeof OpenInferenceBatchSpanProcessor][])(
  "%s — propagateContextAttributes",
  (_name, Processor) => {
    const build = (propagateContextAttributes?: boolean) => {
      const exporter = new InMemorySpanExporter();
      const proc = new Processor({
        exporter,
        spanFilter: isOpenInferenceSpan,
        reparentOrphanedSpans: true,
        propagateContextAttributes,
      });
      const provider = new BasicTracerProvider({ spanProcessors: [proc] });
      return { exporter, provider, tracer: provider.getTracer("test") };
    };

    it("stamps session.id from the OpenInference context onto an AI span", async () => {
      const { exporter, provider, tracer } = build(true);

      const ctx = setSession(context.active(), { sessionId: "session-123" });
      const span = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText" } },
        ctx,
      );
      span.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans.length).toBe(1);
      expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("session-123");
    });

    it("keeps a context session.id over gen_ai.conversation.id", async () => {
      const { exporter, provider, tracer } = build(true);

      const ctx = setSession(context.active(), { sessionId: "session-123" });
      const span = tracer.startSpan(
        "chat gpt-4o-mini",
        {
          attributes: {
            "gen_ai.operation.name": "chat",
            "gen_ai.conversation.id": "conversation-456",
          },
        },
        ctx,
      );
      span.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans.length).toBe(1);
      expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("session-123");
    });

    it("propagates multiple context attributes (session + user)", async () => {
      const { exporter, provider, tracer } = build(true);

      const ctx = setUser(setSession(context.active(), { sessionId: "session-abc" }), {
        userId: "user-42",
      });
      const span = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText" } },
        ctx,
      );
      span.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("session-abc");
      expect(spans[0].attributes[SemanticConventions.USER_ID]).toBe("user-42");
    });

    it("does NOT stamp context attributes when explicitly disabled", async () => {
      const { exporter, provider, tracer } = build(false);

      const ctx = setSession(context.active(), { sessionId: "session-123" });
      const span = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText" } },
        ctx,
      );
      span.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans.length).toBe(1);
      expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBeUndefined();
    });

    it("stamps context attributes by default when the option is omitted", async () => {
      const { exporter, provider, tracer } = build();

      const ctx = setSession(context.active(), { sessionId: "session-123" });
      const span = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText" } },
        ctx,
      );
      span.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans.length).toBe(1);
      expect(spans[0].attributes[SemanticConventions.SESSION_ID]).toBe("session-123");
    });

    it("keeps session.id on a re-rooted AI span whose non-AI parent is filtered out", async () => {
      const { exporter, provider, tracer } = build(true);

      // Session lives on the context; the HTTP span that would normally carry it is
      // filtered out and the AI span is re-rooted — session.id must survive on the root.
      const sessionCtx = setSession(context.active(), { sessionId: "session-xyz" });
      const http = tracer.startSpan(
        "GET /chat",
        { attributes: { "http.route": "/chat" } },
        sessionCtx,
      );
      const aiCtx = trace.setSpan(sessionCtx, http);
      const ai = tracer.startSpan(
        "ai.generateText",
        { attributes: { "operation.name": "ai.generateText" } },
        aiCtx,
      );
      const child = tracer.startSpan(
        "ai.generateText.doGenerate",
        { attributes: { "operation.name": "ai.generateText.doGenerate" } },
        trace.setSpan(aiCtx, ai),
      );
      child.end();
      ai.end();
      http.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      // HTTP parent dropped by the filter.
      expect(spans.find((s) => s.name === "GET /chat")).toBeUndefined();
      const root = spans.find(
        (s) => s.name.startsWith("ai.generateText") && parentSpanIdOf(s) == null,
      );
      expect(root).toBeDefined();
      expect(root?.attributes[SemanticConventions.SESSION_ID]).toBe("session-xyz");
      // Every exported AI span carries the session id.
      for (const s of spans) {
        expect(s.attributes[SemanticConventions.SESSION_ID]).toBe("session-xyz");
      }
    });
  },
);

describe.each([
  ["OpenInferenceSimpleSpanProcessor", OpenInferenceSimpleSpanProcessor],
  ["OpenInferenceBatchSpanProcessor", OpenInferenceBatchSpanProcessor],
] as [string, typeof OpenInferenceSimpleSpanProcessor | typeof OpenInferenceBatchSpanProcessor][])(
  "%s — OpenTelemetry SDK 1.x span shape",
  (_name, Processor) => {
    // OpenTelemetry JS SDK 1.x exposed the parent as `parentSpanIdOf(ReadableSpan)`; 2.x
    // replaced it with `parentSpanContext`. The rest of this suite runs on the 2.x+ shape,
    // so this processor runs first and rewrites each span into the 1.x shape, which an
    // app still produces when it passes these processors to an SDK 1.x tracer provider.
    const toSdk1SpanShape: SpanProcessor = {
      onStart: (span) => {
        const parentSpanContext: unknown = Reflect.get(span, "parentSpanContext");
        const parentSpanId: unknown =
          typeof parentSpanContext === "object" && parentSpanContext !== null
            ? Reflect.get(parentSpanContext, "spanId")
            : undefined;
        Reflect.deleteProperty(span, "parentSpanContext");
        Reflect.set(
          span,
          "parentSpanId",
          typeof parentSpanId === "string" ? parentSpanId : undefined,
        );
      },
      onEnd: () => {},
      forceFlush: () => Promise.resolve(),
      shutdown: () => Promise.resolve(),
    };

    const build = (reparentOrphanedSpans?: boolean, spanFilter?: SpanFilter) => {
      const exporter = new InMemorySpanExporter();
      const openInferenceSpanProcessor = new Processor({
        exporter,
        reparentOrphanedSpans,
        spanFilter,
      });
      const provider = new BasicTracerProvider({
        spanProcessors: [toSdk1SpanShape, openInferenceSpanProcessor],
      });
      return { exporter, provider, tracer: provider.getTracer("test") };
    };

    it("treats only the parentless span as the trace root", async () => {
      const { exporter, provider, tracer } = build();

      const root = tracer.startSpan("ai.generateText", {
        attributes: { "operation.name": "ai.generateText my-fn" },
      });
      const rootCtx = trace.setSpan(context.active(), root);
      const failed = tracer.startSpan(
        "ai.generateText.doGenerate",
        { attributes: { "operation.name": "ai.generateText.doGenerate my-fn" } },
        rootCtx,
      );
      failed.setStatus({ code: SpanStatusCode.ERROR, message: "Test error" });
      failed.end();
      const retried = tracer.startSpan(
        "ai.generateText.doGenerate",
        { attributes: { "operation.name": "ai.generateText.doGenerate my-fn" } },
        rootCtx,
      );
      retried.end();
      root.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const findExportedSpanById = (id: string) =>
        spans.find((exportedSpan) => exportedSpan.spanContext().spanId === id);
      const exportedRoot = findExportedSpanById(root.spanContext().spanId);
      const exportedFailed = findExportedSpanById(failed.spanContext().spanId);
      const exportedRetried = findExportedSpanById(retried.spanContext().spanId);

      // The root is renamed and carries the aggregated trace error.
      expect(exportedRoot?.name).toBe("ai.generateText my-fn");
      expect(exportedRoot?.status).toEqual({ code: SpanStatusCode.ERROR, message: "Test error" });

      // Children keep their names and their own status; an earlier sibling's error does not
      // stick to a later sibling that succeeded.
      expect(exportedFailed?.name).toBe("ai.generateText.doGenerate");
      expect(exportedFailed?.status).toEqual({ code: SpanStatusCode.ERROR, message: "Test error" });
      expect(exportedRetried?.name).toBe("ai.generateText.doGenerate");
      expect(exportedRetried?.status).toEqual({ code: SpanStatusCode.OK });
    });

    it("does not promote a kind-less AI span nested under an AI parent", async () => {
      const { exporter, provider, tracer } = build(true);

      const top = tracer.startSpan("ai.generateText", {
        attributes: { "operation.name": "ai.generateText" },
      });
      const nested = tracer.startSpan(
        "ai.eve.turn",
        { attributes: { "operation.name": "ai.eve.turn" } },
        trace.setSpan(context.active(), top),
      );
      nested.end();
      top.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      const exportedNested = spans.find(
        (exportedSpan) => exportedSpan.spanContext().spanId === nested.spanContext().spanId,
      );
      expect(exportedNested).toBeDefined();
      expect(
        exportedNested?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND],
      ).toBeUndefined();
    });

    it("re-roots and promotes a kind-less AI wrapper under a non-AI parent", async () => {
      const { exporter, provider, tracer } = build(true, isOpenInferenceSpan);

      const workflow = tracer.startSpan("vercel.workflow");
      const turn = tracer.startSpan(
        "ai.eve.turn",
        { attributes: { "operation.name": "ai.eve.turn" } },
        trace.setSpan(context.active(), workflow),
      );
      const llm = tracer.startSpan(
        "ai.streamText.doStream",
        { attributes: { "operation.name": "ai.streamText.doStream" } },
        trace.setSpan(context.active(), turn),
      );
      llm.end();
      turn.end();
      workflow.end();

      await provider.forceFlush();
      const spans = exporter.getFinishedSpans();
      await provider.shutdown();

      expect(spans.find((exportedSpan) => exportedSpan.name === "vercel.workflow")).toBeUndefined();
      const promoted = spans.find((exportedSpan) => exportedSpan.name === "ai.eve.turn");
      expect(promoted).toBeDefined();
      expect(Reflect.get(promoted ?? {}, "parentSpanId")).toBeUndefined();
      expect(promoted?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
        OpenInferenceSpanKind.AGENT,
      );
      const child = spans.find((exportedSpan) => exportedSpan.name === "ai.streamText.doStream");
      expect(Reflect.get(child ?? {}, "parentSpanId")).toBe(turn.spanContext().spanId);
    });
  },
);
