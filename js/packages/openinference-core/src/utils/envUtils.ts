/**
 * Reads an environment variable from `process.env`.
 *
 * Browser bundles, such as web apps and Electron renderer processes, may have
 * no `process` global. There the result is `undefined`.
 *
 * @param key - The name of the environment variable.
 * @returns The variable's value, or `undefined` if it is not set or there is no `process.env`.
 */
export function getEnvironmentVariable(key: string): string | undefined {
  if (typeof process === "undefined") {
    return undefined;
  }
  return process.env?.[key];
}
