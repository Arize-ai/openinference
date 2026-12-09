# Web compatibility check

This is a CI check, not an example app. For a web app that traces OpenAI and TypeSafe calls in the browser, see [`../pii-shield-chat`](../pii-shield-chat).

The check runs each OpenInference JS instrumentor whose SDK runs in a browser under the browser build of `@opentelemetry/instrumentation`, in headless Chromium with a `WebTracerProvider`.

Web app bundlers such as Vite and webpack resolve `@opentelemetry/instrumentation` to its browser build. In that build, `InstrumentationBase` calls `this.enable()` from its constructor but does not define `enable()`, `disable()` or `isEnabled()`; each instrumentor must provide them. Bundled apps also load SDKs as ES modules, so instrumentors cannot patch them on `require` and apps call `manuallyInstrument` instead.

For each instrumentor, the check:

- constructs it, registers it, then disables and enables it, and checks `isEnabled()` after each step
- for OpenAI and TypeSafe, patches the real SDK with `manuallyInstrument` and checks that `disable()` removes the patch

A missing method or a Node.js-only global (such as `process`) fails the test. The instrumentors under test are listed in `WEB_INSTRUMENTORS` in [`test/enable.test.ts`](./test/enable.test.ts), with the reasons that other packages are not listed. Each instrumentor has its own test case, so the output shows which ones fail.

## Run locally

From `js/`:

```bash
pnpm install --frozen-lockfile -r
pnpm run -r prebuild && pnpm run -r build   # the check imports each package's built dist/
cd examples/web-compat-check
pnpm run test:browser:install                # one time: downloads Chromium for Playwright
pnpm run test:browser
```

After you change an instrumentor, rebuild that package (`pnpm --filter <package> build`) before you run the check again.

## CI

[`.github/workflows/typescript-web-CI.yaml`](../../../.github/workflows/typescript-web-CI.yaml) runs the same steps on pull requests that change JS packages or this check.
