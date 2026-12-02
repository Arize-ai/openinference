import { diag } from "@opentelemetry/api";
import type { StreamChunk, Tool as TanStackTool } from "@tanstack/ai";

import { isObjectWithStringKeys, isString } from "@arizeai/openinference-core";

/**
 * Runs a middleware hook body and swallows anything it throws.
 *
 * TanStack AI fails the whole `chat()` run when a middleware hook throws, so a
 * tracing bug must never escape into the user's run. Errors are reported with
 * `diag.warn` instead.
 *
 * @param params - The hook to run.
 * @param params.hookName - The hook name, used in the diagnostic message.
 * @param params.run - The hook body.
 * @returns What the hook body returned, or `undefined` when it threw.
 */
export function runSafely<Result>({
  hookName,
  run,
}: {
  hookName: string;
  run: () => Result;
}): Result | undefined {
  try {
    return run();
  } catch (error) {
    diag.warn(`@arizeai/openinference-tanstack-ai: ${hookName} failed`, error);
    return undefined;
  }
}

/**
 * Reads the subagent run a stream chunk belongs to.
 *
 * When a run streams a child agent, the child's chunks pass through the
 * parent's middleware carrying the child's `subagentRunId`. The parent must
 * not record them as its own model output.
 *
 * @param chunk - A chunk seen by `onChunk`.
 * @returns The child run id, or `undefined` for a chunk of the run itself.
 */
export function getChunkSubagentRunId(chunk: StreamChunk): string | undefined {
  const subagentRunId: unknown = Reflect.get(chunk, "subagentRunId");
  return isString(subagentRunId) ? subagentRunId : undefined;
}

/**
 * Tells whether a tool runs on the server, inside the agent loop.
 *
 * Client tools (no `execute`) are run by the browser and get no TOOL span.
 *
 * @param tool - The tool of a tool call, when TanStack found one.
 */
export function isServerTool(
  tool: TanStackTool | undefined,
): tool is TanStackTool & { execute: NonNullable<TanStackTool["execute"]> } {
  return tool?.execute != null;
}

/**
 * Normalizes tool arguments into an object for the core attribute helpers.
 * A non-object value is kept under `value`.
 *
 * @param value - The parsed tool arguments.
 */
export function toRecord(value: unknown): Record<string, unknown> {
  if (isObjectWithStringKeys(value)) {
    return value;
  }
  return { value };
}

/**
 * Reads a readable message from an unknown thrown value.
 *
 * @param params - The error and the message to use when it has none.
 * @param params.error - What was thrown or reported.
 * @param params.fallback - The message used when `error` is not an `Error`.
 */
export function getErrorMessage({ error, fallback }: { error: unknown; fallback: string }): string {
  return error instanceof Error ? error.message : fallback;
}
