import { afterEach, describe, expect, it, vi } from "vitest";

import { getEnvironmentVariable } from "../../src/utils/envUtils";

describe("getEnvironmentVariable", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it("returns the value of a set variable", () => {
    vi.stubEnv("OPENINFERENCE_ENV_UTILS_TEST", "42");
    expect(getEnvironmentVariable("OPENINFERENCE_ENV_UTILS_TEST")).toBe("42");
  });

  it("returns undefined for an unset variable", () => {
    expect(getEnvironmentVariable("OPENINFERENCE_ENV_UTILS_UNSET")).toBeUndefined();
  });

  it("returns undefined where there is no process global, as in a browser bundle", () => {
    vi.stubGlobal("process", undefined);
    const value = getEnvironmentVariable("PATH");
    vi.unstubAllGlobals();
    expect(value).toBeUndefined();
  });
});
