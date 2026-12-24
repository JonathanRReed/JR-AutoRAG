// Development server with hot reloading. `bun start` runs src/serve.ts.
import { serve } from "bun";
import index from "./index.html";
import { proxyApiRequest } from "./lib/api-proxy";

const server = serve({
  idleTimeout: 255,
  routes: {
    // Do not expose bare FastAPI routes through the web server. The UI should
    // call the configured browser API origin directly instead.
    "/__api/*": () => new Response("API proxy disabled", { status: 404 }),

    // Preserve the legacy /api proxy only for backend routes that already live
    // under FastAPI's /api prefix, such as /api/artifacts/status. Bare backend
    // routes must be reached through the configured browser API origin instead
    // of being exposed through the web server.
    "/api/*": (req) => proxyApiRequest(req, ""),

    // Every other address serves the console.
    "/*": index,
  },

  // Browser console messages are echoed to this terminal.
  development: { hmr: true, console: true },
});

console.log(`Server running at ${server.url}`);
