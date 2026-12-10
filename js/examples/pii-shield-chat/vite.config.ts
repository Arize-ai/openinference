import type { ProxyOptions } from "vite";
import { defineConfig, loadEnv } from "vite";

/**
 * Builds a dev-server proxy that adds a bearer token on the server side, so
 * that API keys never reach the browser.
 *
 * @param params.target - The upstream origin.
 * @param params.prefix - The local path prefix to strip before forwarding.
 * @param params.apiKey - The token to send upstream, if any.
 * @returns The Vite proxy options.
 */
function authorizedProxy({
  target,
  prefix,
  apiKey,
}: {
  target: string;
  prefix?: string;
  apiKey?: string;
}): ProxyOptions {
  return {
    target,
    changeOrigin: true,
    rewrite: prefix ? (path) => path.slice(prefix.length) : undefined,
    configure: (proxy) => {
      proxy.on("proxyReq", (request) => {
        request.removeHeader("authorization");
        if (apiKey) {
          request.setHeader("authorization", `Bearer ${apiKey}`);
        }
      });
    },
  };
}

/**
 * The browser talks only to this dev server. It forwards:
 * - `/openai/*` to the OpenAI API with `OPENAI_API_KEY`
 * - `/typesafe/*` to the TypeSafe API with `TYPESAFE_API_KEY`
 * - `/v1/traces` to Phoenix (`PHOENIX_COLLECTOR_ENDPOINT`, default `http://localhost:6006`), with `PHOENIX_API_KEY` if set
 *
 * Values are read from the environment or from a `.env` file in this folder.
 */
export default defineConfig(({ mode }) => {
  const env = { ...loadEnv(mode, process.cwd(), ""), ...process.env };
  return {
    server: {
      proxy: {
        "/openai": authorizedProxy({
          target: "https://api.openai.com",
          prefix: "/openai",
          apiKey: env.OPENAI_API_KEY,
        }),
        "/typesafe": authorizedProxy({
          target: env.TYPESAFE_BASE_URL ?? "https://api.typesafe.ai",
          prefix: "/typesafe",
          apiKey: env.TYPESAFE_API_KEY,
        }),
        "/v1/traces": authorizedProxy({
          target: env.PHOENIX_COLLECTOR_ENDPOINT ?? "http://localhost:6006",
          apiKey: env.PHOENIX_API_KEY,
        }),
      },
    },
  };
});
