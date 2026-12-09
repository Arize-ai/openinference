# Web tracing check

Checks that each OpenInference JS instrumentor whose SDK runs in a browser can be constructed, enabled and disabled in a web page.

Web app bundlers such as Vite and webpack resolve `@opentelemetry/instrumentation` to its browser build. In that build, `InstrumentationBase` calls `this.enable()` from its constructor but does not define `enable()` or `disable()`; each instrumentor must provide them. This check runs the instrumentors under that build in headless Chromium, with a `WebTracerProvider`, so that a missing method or a Node.js-only global (such as `process`) fails the test.

The instrumentors under test are listed in `WEB_INSTRUMENTORS` in [`test/enable.test.ts`](./test/enable.test.ts), with the reasons that other packages are not listed. Each instrumentor has its own test case, so the output shows which ones fail.

## Run locally

From `js/`:

```bash
pnpm install --frozen-lockfile -r
pnpm run -r prebuild && pnpm run -r build   # the check imports each package's built dist/
cd examples/web-tracing
pnpm run test:browser:install                # one time: downloads Chromium for Playwright
pnpm run test:browser
```

After you change an instrumentor, rebuild that package (`pnpm --filter <package> build`) before you run the check again.

## CI

[`.github/workflows/typescript-web-CI.yaml`](../../../.github/workflows/typescript-web-CI.yaml) runs the same steps on pull requests that change JS packages or this example.
