import {
  getInputAttributes,
  getOutputAttributes,
  getToolAttributes,
  OITracer,
  setSession,
} from "@arizeai/openinference-core";
import {
  MimeType,
  OpenInferenceSpanKind,
  SemanticConventions,
} from "@arizeai/openinference-semantic-conventions";
import type { Context, Span } from "@opentelemetry/api";
import { context, SpanStatusCode, trace } from "@opentelemetry/api";
import OpenAI from "openai";
import type {
  ResponseFunctionToolCall,
  ResponseInputItem,
} from "openai/resources/responses/responses";

import { LOOKUP_CUSTOMER_TOOL, lookupCustomer } from "./customers";
import { SentenceSplitter } from "./sentences";
import { checkSentence } from "./shield";
import { setupTracing } from "./tracing";

/** The OpenAI model that answers. */
const MODEL = "gpt-6-luna";

/** The message sent on page load, so that a reply starts streaming at once. */
const OPENING_MESSAGE =
  "Look up customer 4821 and write a handoff note for the next support agent: who they are, how to reach them, what went wrong with their last order, and what to do next.";

/** System instructions for the model. */
const INSTRUCTIONS =
  "You are a support assistant for an office furniture store. Use lookup_customer to read customer records. Write in plain sentences, without markdown, lists or tables.";

const provider = setupTracing();
const tracer = new OITracer({ tracer: provider.getTracer("pii-shield-chat") });
const sessionContext = setSession(context.active(), { sessionId: crypto.randomUUID() });

/**
 * The browser calls OpenAI through the dev server's `/openai` proxy, which
 * adds the real API key. The key here is a placeholder, so nothing secret is
 * exposed by `dangerouslyAllowBrowser`.
 */
const openai = new OpenAI({
  apiKey: "added-by-dev-server-proxy",
  baseURL: new URL("/openai/v1", window.location.origin).href,
  dangerouslyAllowBrowser: true,
});

/** The conversation so far, in Responses API input format. */
const conversation: ResponseInputItem[] = [];

/** Running totals shown in the header. */
const stats = { checks: 0, hidden: 0, totalLatencyMs: 0 };

const log = document.querySelector<HTMLOListElement>("#log")!;
const form = document.querySelector<HTMLFormElement>("#composer")!;
const messageInput = document.querySelector<HTMLInputElement>("#message")!;
const statsLine = document.querySelector<HTMLParagraphElement>("#stats")!;

/**
 * Appends a message to the chat log.
 *
 * @param role - Who the message is from; also its CSS class.
 * @param text - Plain text to show, if any.
 * @returns The new list item.
 */
function addMessage(role: "user" | "assistant" | "tool" | "error", text = ""): HTMLLIElement {
  const item = document.createElement("li");
  item.className = role;
  item.textContent = text;
  log.append(item);
  item.scrollIntoView({ block: "end" });
  return item;
}

/** Shows the running Jev totals in the header. */
function renderStats(): void {
  const average = stats.checks ? Math.round(stats.totalLatencyMs / stats.checks) : 0;
  statsLine.textContent = `Jev checked ${stats.checks} sentences, hid ${stats.hidden}, average ${average} ms per check.`;
}

/**
 * Asks Jev about a finished sentence and shows or hides it.
 *
 * @param params.element - The element that holds the sentence; blurred until the check returns.
 * @param params.sentence - The sentence text.
 * @param params.previous - The sentence before it, for context.
 * @param params.turnContext - The context of the chat turn, so the DECISION span nests under it.
 */
async function shieldSentence({
  element,
  sentence,
  previous,
  turnContext,
}: {
  element: HTMLSpanElement;
  sentence: string;
  previous?: string;
  turnContext: Context;
}): Promise<void> {
  try {
    const verdict = await context.with(turnContext, () => checkSentence({ sentence, previous }));
    stats.checks += 1;
    stats.totalLatencyMs += verdict.latencyMs;
    element.classList.remove("pending");
    if (verdict.hide) {
      stats.hidden += 1;
      element.classList.add("hidden");
      element.dataset.label = `${verdict.kind} · ${verdict.personal.toFixed(2)} · click to reveal`;
      element.addEventListener("click", () => element.classList.toggle("revealed"));
    } else {
      element.classList.add("clear");
    }
    element.title = `Jev: personal ${verdict.personal.toFixed(2)}, ${verdict.kind}, ${verdict.latencyMs} ms`;
  } catch (error) {
    element.classList.remove("pending");
    element.classList.add("hidden");
    element.dataset.label = "check failed · click to reveal";
    element.addEventListener("click", () => element.classList.toggle("revealed"));
    console.error(error);
  }
  renderStats();
}

/**
 * Runs a tool call inside a TOOL span and records it in the chat.
 *
 * @param params.call - The function call from the model.
 * @param params.turnContext - The context of the chat turn.
 * @returns The tool output to send back to the model.
 */
function runTool({
  call,
  turnContext,
}: {
  call: ResponseFunctionToolCall;
  turnContext: Context;
}): string {
  const span = tracer.startSpan(
    call.name,
    {
      attributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.TOOL,
        ...getToolAttributes({
          name: LOOKUP_CUSTOMER_TOOL.name,
          description: LOOKUP_CUSTOMER_TOOL.description ?? undefined,
          parameters: LOOKUP_CUSTOMER_TOOL.parameters ?? {},
        }),
        ...getInputAttributes({ value: call.arguments, mimeType: MimeType.JSON }),
      },
    },
    turnContext,
  );
  const output = lookupCustomer(call.arguments);
  span.setAttributes(getOutputAttributes({ value: output, mimeType: MimeType.JSON }));
  span.setStatus({ code: SpanStatusCode.OK });
  span.end();
  addMessage("tool", `${call.name}(${call.arguments}) returned a customer record (not shown)`);
  return output;
}

/**
 * Sends one user message and streams the reply, with each sentence checked by Jev.
 *
 * @param params.text - The user's message.
 * @param params.turnSpan - The AGENT span for this turn.
 * @param params.turnContext - The context with `turnSpan` active.
 * @returns The full reply text.
 */
async function streamReply({
  text,
  turnSpan,
  turnContext,
}: {
  text: string;
  turnSpan: Span;
  turnContext: Context;
}): Promise<string> {
  conversation.push({ role: "user", content: text });
  const bubble = addMessage("assistant");
  const live = document.createElement("span");
  live.className = "seg pending";
  const splitter = new SentenceSplitter();
  const checks: Promise<void>[] = [];
  let reply = "";
  let previous: string | undefined;

  const finishSentence = (sentence: string) => {
    const element = document.createElement("span");
    element.className = "seg pending";
    element.textContent = sentence;
    bubble.insertBefore(element, live);
    checks.push(shieldSentence({ element, sentence, previous, turnContext }));
    previous = sentence;
  };

  // The model may call the tool before it answers; allow a few rounds.
  for (let round = 0; round < 4; round++) {
    const stream = await context.with(turnContext, () =>
      openai.responses.create({
        model: MODEL,
        instructions: INSTRUCTIONS,
        input: conversation,
        tools: [LOOKUP_CUSTOMER_TOOL],
        stream: true,
      }),
    );
    const calls: ResponseFunctionToolCall[] = [];
    bubble.append(live);
    for await (const event of stream) {
      if (event.type === "response.output_text.delta") {
        reply += event.delta;
        splitter.push(event.delta).forEach(finishSentence);
        live.textContent = splitter.pending;
        bubble.scrollIntoView({ block: "end" });
      } else if (event.type === "response.output_item.done" && event.item.type === "function_call") {
        calls.push(event.item);
      }
    }
    if (calls.length === 0) {
      break;
    }
    for (const call of calls) {
      const output = runTool({ call, turnContext });
      conversation.push(call, { type: "function_call_output", call_id: call.call_id, output });
    }
    // Keep the reply below the tool messages.
    log.append(bubble);
  }

  const last = splitter.flush();
  if (last) {
    finishSentence(last);
  }
  live.remove();
  await Promise.all(checks);
  conversation.push({ role: "assistant", content: reply });
  turnSpan.setAttribute("pii_shield.hidden_sentences", bubble.querySelectorAll(".hidden").length);
  return reply;
}

/**
 * Runs one chat turn inside an AGENT span.
 *
 * @param text - The user's message.
 */
async function runTurn(text: string): Promise<void> {
  addMessage("user", text);
  form.inert = true;
  const turnSpan = tracer.startSpan(
    "pii-shield-chat.turn",
    {
      attributes: {
        [SemanticConventions.OPENINFERENCE_SPAN_KIND]: OpenInferenceSpanKind.AGENT,
        ...getInputAttributes(text),
      },
    },
    sessionContext,
  );
  const turnContext = trace.setSpan(sessionContext, turnSpan);
  try {
    const reply = await streamReply({ text, turnSpan, turnContext });
    turnSpan.setAttributes(getOutputAttributes(reply));
    turnSpan.setStatus({ code: SpanStatusCode.OK });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    turnSpan.recordException(error instanceof Error ? error : message);
    turnSpan.setStatus({ code: SpanStatusCode.ERROR, message });
    addMessage("error", message);
  } finally {
    turnSpan.end();
    form.inert = false;
    messageInput.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = messageInput.value.trim();
  if (text) {
    messageInput.value = "";
    void runTurn(text);
  }
});

renderStats();
void runTurn(OPENING_MESSAGE);
