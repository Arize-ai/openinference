import { playwright } from "@vitest/browser-playwright";
import { defineConfig } from "vitest/config";

/**
 * Runs the tests in headless Chromium so that the instrumentors load the
 * browser build of `@opentelemetry/instrumentation`, as a web app bundle would.
 */
export default defineConfig({
  test: {
    dir: "test",
    globals: true,
    browser: {
      enabled: true,
      headless: true,
      // The page is blank, so failure screenshots carry no information.
      screenshotFailures: false,
      provider: playwright(),
      instances: [{ browser: "chromium" }],
    },
  },
});
