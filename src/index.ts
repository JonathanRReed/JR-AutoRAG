import { serve } from "bun";
import index from "./index.html";
import { proxyApiRequest } from "./lib/api-proxy";

const iconFile = Bun.file(new URL("./HWC-Icon.png", import.meta.url));

const server = serve({
  idleTimeout: 255,
  routes: {
    // Static asset and API routes are registered before the "/*" catch-all so
    // Bun's matcher cannot shadow them with the index.html fallback.
    "/HWC-Icon.png": () =>
      new Response(iconFile, {
        headers: {
          "Content-Type": iconFile.type || "image/png",
          "Cache-Control": "public, max-age=86400",
        },
      }),

    // Do not expose bare FastAPI routes through the web server. The UI should
    // call the configured browser API origin directly instead.
    "/__api/*": () => new Response("API proxy disabled", { status: 404 }),

    // Preserve the legacy /api proxy only for backend routes that already live
    // under FastAPI's /api prefix, such as /api/artifacts/status. Bare backend
    // routes must be reached through the configured browser API origin instead
    // of being exposed through the web server.
    "/api/*": (req) => proxyApiRequest(req, ""),

    // Serve index.html for all unmatched routes. Registered last so the more
    // specific API and asset routes above are matched first.
    "/*": index,
  },

  development: process.env.NODE_ENV !== "production" && {
    hmr: true,

    // Echo console logs from the browser to the server
    console: true,
  },
});

console.log(`Server running at ${server.url}`);
