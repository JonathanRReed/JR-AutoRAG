// Development server with hot reloading. `bun start` runs src/serve.ts.
import { serve } from "bun";
import index from "./index.html";
import { printedAddress, webHost } from "./web-host";

// The browser talks to the API itself. This server never passes a request on.
const notHere = () => new Response("Not found", { status: 404 });

const server = serve({
  hostname: webHost(),
  idleTimeout: 255,
  routes: {
    "/api/*": notHere,
    "/__api/*": notHere,

    // Every other address serves the console.
    "/*": index,
  },

  // Browser console messages are echoed to this terminal.
  development: { hmr: true, console: true },
});

console.log(`Server running at ${printedAddress(server)}`);
