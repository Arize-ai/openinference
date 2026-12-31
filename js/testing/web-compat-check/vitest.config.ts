import { playwright } from "@vitest/browser-playwright";
import { defineConfig } from "vitest/config";

/**
 * Runs the tests in headless Chromium so that the instrumentors load the
 * browser build of `@opentelemetry/instrumentation`, as they do in a web app or
 * an Electron renderer process. Chromium is also the engine of Electron renderers.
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
