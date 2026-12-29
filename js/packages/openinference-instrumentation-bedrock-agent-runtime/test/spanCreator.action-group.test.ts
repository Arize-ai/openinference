import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

import { OITracer } from "@arizeai/openinference-core";
import {
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";

import { CallbackHandler } from "../src/callbackHandler";
import { interceptAgentResponse } from "../src/streamUtils";

/** An event of the InvokeAgent response stream: an output chunk or a trace event. */
type AgentEvent = { chunk?: { bytes?: Uint8Array }; trace?: object };

/** The trace id that ties the action group's invocation input to its observation. */
const TRACE_ID = "aaaaaaaa-1111-2222-3333-444444444444-0";

/** The parameters of the action group function call, as Bedrock sends them. */
const PARAMETERS = [
  { name: "n1", type: "number", value: "10" },
  { name: "n2", type: "number", value: "20" },
];

/**
 * Builds an orchestration trace event, as the agent response stream carries it.
 * @param orchestrationTrace - The content of the orchestration trace
 */
function getOrchestrationTraceEvent(orchestrationTrace: object): AgentEvent {
  return { trace: { trace: { orchestrationTrace } } };
}

/**
 * Yields the given events.
 * @param events - The events to yield
 */
async function* getEventStream(events: AgentEvent[]): AsyncGenerator<AgentEvent> {
  for (const event of events) {
    yield event;
  }
}

describe("action group TOOL spans", () => {
  const memoryExporter = new InMemorySpanExporter();
  const provider = new NodeTracerProvider({
    spanProcessors: [new SimpleSpanProcessor(memoryExporter)],
  });
  const oiTracer = new OITracer({ tracer: provider.getTracer("test") });

  beforeEach(() => {
    memoryExporter.reset();
  });

  afterAll(async () => {
    await provider.shutdown();
  });

  /**
   * Reads an agent response with one action group invocation to the end, and returns the
   * action group's span.
   * @param actionGroupInvocationInput - The action group invocation input of the trace
   */
  async function getActionGroupSpan(
    actionGroupInvocationInput: object,
  ): Promise<ReadableSpan | undefined> {
    const events: AgentEvent[] = [
      getOrchestrationTraceEvent({
        invocationInput: {
          traceId: TRACE_ID,
          invocationType: "ACTION_GROUP",
          actionGroupInvocationInput,
        },
      }),
      getOrchestrationTraceEvent({
        observation: {
          traceId: TRACE_ID,
          type: "ACTION_GROUP",
          actionGroupInvocationOutput: {
            text: "The result of adding 10 and 20 is 30",
            metadata: {
              clientRequestId: "request-1",
              startTime: "2025-08-11T03:28:54.107Z",
              endTime: "2025-08-11T03:28:54.859Z",
              totalTimeMs: 752,
            },
          },
        },
      }),
      { chunk: { bytes: new TextEncoder().encode("30") } },
    ];
    const span = oiTracer.startSpan("bedrock.invoke_agent");
    const stream = interceptAgentResponse(
      getEventStream(events),
      new CallbackHandler(oiTracer, span),
    );
    for await (const event of stream) {
      expect(event).toBeDefined();
    }
    return memoryExporter.getFinishedSpans().find((span) => span.name === "action_group");
  }

  it("records the function's parameters as tool.parameters and the invocation details as metadata", async () => {
    const span = await getActionGroupSpan({
      actionGroupName: "math",
      function: "add_two_numbers",
      executionType: "LAMBDA",
      invocationId: "invocation-1",
      parameters: PARAMETERS,
    });

    expect(span).toBeDefined();
    expect(span?.attributes[SemanticConventions.OPENINFERENCE_SPAN_KIND]).toBe(
      OpenInferenceSpanKind.TOOL,
    );
    expect(span?.attributes[SemanticConventions.TOOL_NAME]).toBe("add_two_numbers");
    expect(span?.attributes[SemanticConventions.TOOL_PARAMETERS]).toBe(JSON.stringify(PARAMETERS));
    expect(
      span?.attributes[
        `${SemanticConventions.LLM_INPUT_MESSAGES}.0.${SemanticConventions.MESSAGE_TOOL_CALLS}.0.${SemanticConventions.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}`
      ],
    ).toBe(JSON.stringify(PARAMETERS));
    // The trace metadata is merged in, and the timing fields are left out as before
    expect(JSON.parse(String(span?.attributes[SemanticConventions.METADATA]))).toEqual({
      invocation_type: "action_group_invocation",
      action_group_name: "math",
      execution_type: "LAMBDA",
      invocation_id: "invocation-1",
      clientRequestId: "request-1",
    });
    expect(span?.attributes[SemanticConventions.OUTPUT_VALUE]).toBe(
      "The result of adding 10 and 20 is 30",
    );
  });

  it("records the API path and verb of an API schema action group as metadata", async () => {
    const span = await getActionGroupSpan({
      actionGroupName: "math_api",
      apiPath: "/sum",
      verb: "post",
      executionType: "LAMBDA",
      parameters: PARAMETERS,
    });

    expect(span?.attributes[SemanticConventions.TOOL_PARAMETERS]).toBe(JSON.stringify(PARAMETERS));
    expect(JSON.parse(String(span?.attributes[SemanticConventions.METADATA]))).toEqual({
      invocation_type: "action_group_invocation",
      action_group_name: "math_api",
      execution_type: "LAMBDA",
      verb: "post",
      api_path: "/sum",
      clientRequestId: "request-1",
    });
  });
});
