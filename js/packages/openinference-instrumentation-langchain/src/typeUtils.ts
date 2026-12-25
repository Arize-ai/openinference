/**
 * Utility function that uses the type system to check if a switch statement is exhaustive.
 * If the switch statement is not exhaustive, there will be a type error caught in typescript
 *
 * See https://stackoverflow.com/questions/39419170/how-do-i-check-that-a-switch-block-is-exhaustive-in-typescript for more details.
 */
export function assertUnreachable(_: never): never {
  throw new Error("Unreachable");
}

/**
 * A type-guard function for checking if a value is an object
 */
export function isObject(value: unknown): value is Record<string | number | symbol, unknown> {
  return typeof value === "object" && value != null && !Array.isArray(value);
}

/**
 * Tells whether an error is one that LangGraph throws to steer the graph, such as an interrupt or a
 * handoff to the parent graph. LangGraph marks these with `is_bubble_up`; nothing has failed.
 * @param error - The value that was thrown
 * @returns Whether the error is a LangGraph control-flow signal
 * @see https://github.com/langchain-ai/langgraphjs/blob/main/libs/langgraph-core/src/errors.ts
 */
export function isGraphBubbleUp(error: unknown): boolean {
  return isObject(error) && error.is_bubble_up === true;
}

export function isString(value: unknown): value is string {
  return typeof value === "string";
}

/**
 * Returns the value trimmed if it is a string that isn't blank, otherwise undefined.
 */
export function getNonBlankString(value: unknown): string | undefined {
  if (!isString(value)) {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed === "" ? undefined : trimmed;
}

export function isNumber(value: unknown): value is number {
  return typeof value === "number";
}

export function isNonEmptyArray(value: unknown): value is unknown[] {
  return value != null && Array.isArray(value) && value.length > 0;
}
