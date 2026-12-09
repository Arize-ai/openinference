# Browser bundle compatibility check

This is a CI check, not an example app. It makes sure the OpenInference JS instrumentors work in browser bundles: web apps, and renderer processes of desktop apps built with Electron and similar frameworks. For an app that traces OpenAI and TypeSafe calls this way, see [`../pii-shield-chat`](../pii-shield-chat).

## Why browser bundles are different

Bundlers such as Vite and webpack resolve `@opentelemetry/instrumentation` to its browser build when they build for the browser. Electron renderer code is usually built the same way. In that build, `InstrumentationBase` calls `this.enable()` from its constructor but does not define `enable()`, `disable()` or `isEnabled()`, so each instrumentor must define them. Bundled code also loads SDKs as ES modules, which instrumentors cannot patch on `require`; apps call `manuallyInstrument` instead. Node.js-only globals and modules, such as `process` and `stream`, may not exist.

## What it checks

The check runs in headless Chromium, the engine of Electron renderers, with a `WebTracerProvider`. For each instrumentor in `WEB_INSTRUMENTORS` in [`test/enable.test.ts`](./test/enable.test.ts), it:

- imports the package, constructs and registers the instrumentor, then disables and enables it, and checks `isEnabled()` after each step
- for OpenAI and TypeSafe, patches the real SDK with `manuallyInstrument` and checks that `disable()` removes the patch

Each instrumentor has its own test case, so the output shows which ones fail. The same file lists the packages that are left out, and why.

## If it fails

- `enable is not a function`, `isEnabled is not a function`: the instrumentor relies on a method that only the Node.js build of `InstrumentationBase` has. Define `enable()`, `disable()` and `isEnabled()` the way the other instrumentors do (for example, `OpenAIInstrumentation`).
- `process is not defined`, or `Module "stream" has been externalized for browser compatibility`: code that runs when the package loads, or when the instrumentor is constructed, uses Node.js-only APIs. Guard the access, or use an API that exists in both environments.
- If the SDK itself cannot run in a browser bundle, remove the package from `WEB_INSTRUMENTORS` and add it to the list of packages that are left out, with the reason.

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
