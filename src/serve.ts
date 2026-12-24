/**
 * Production web server: builds the console once, keeps it in memory already
 * compressed, and serves it. The API address comes from BUN_PUBLIC_* at start.
 */
import { promisify } from "node:util";
import { brotliCompress, constants, gzip } from "node:zlib";
import { proxyApiRequest } from "./lib/api-proxy";
import { CONTENT_POLICY_HEADER, buildConsole } from "./bundle";

export type Asset = { type: string; raw: Uint8Array<ArrayBuffer>; br?: Uint8Array<ArrayBuffer>; gzip?: Uint8Array<ArrayBuffer> };

const brotli = promisify(brotliCompress);
const deflate = promisify(gzip);

export async function buildAssets(): Promise<Map<string, Asset>> {
  // Absolute addresses, because every page address serves the same index.html.
  const files = await buildConsole({ publicPath: "/" });
  return new Map(await Promise.all(files.map(async ({ name, type, bytes: raw }): Promise<[string, Asset]> => {
    const asset: Asset = { type, raw };
    // Pictures and fonts are already compressed.
    if (/^(text\/|image\/svg|application\/(json|javascript))/.test(type)) {
      [asset.br, asset.gzip] = await Promise.all([
        brotli(raw, { params: { [constants.BROTLI_PARAM_SIZE_HINT]: raw.length } }).then(b => new Uint8Array(b)),
        deflate(raw).then(b => new Uint8Array(b)),
      ]);
    }
    return ["/" + name, asset];
  })));
}

/** Pick the smallest form the browser says it can read. */
export function respond(asset: Asset, name: string, acceptEncoding: string): Response {
  const accepts = (encoding: string) => acceptEncoding.split(",").some(part => {
    const [token, ...parameters] = part.trim().toLowerCase().split(";");
    return token === encoding && !parameters.some(p => /^\s*q=0(\.0*)?\s*$/.test(p));
  });
  const encoding = asset.br && accepts("br") ? "br" : asset.gzip && accepts("gzip") ? "gzip" : undefined;
  const headers = new Headers({
    "Content-Type": asset.type,
    // Every file except the page itself has its content hash in its name.
    "Cache-Control": name === "/index.html" ? "no-cache" : "public, max-age=31536000, immutable",
    "Vary": "Accept-Encoding",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
  });
  if (encoding) headers.set("Content-Encoding", encoding);
  if (name === "/index.html") headers.set("Content-Security-Policy", CONTENT_POLICY_HEADER);
  return new Response(encoding ? asset[encoding] : asset.raw, { headers });
}

export function handler(assets: Map<string, Asset>) {
  return (request: Request): Response => {
    const { pathname } = new URL(request.url);
    const asset = assets.get(pathname);
    const accept = request.headers.get("accept-encoding") ?? "";
    if (asset) return respond(asset, pathname, accept);
    // A missing file is a 404. Only page addresses fall back to the console.
    if (pathname.startsWith("/__api/") || /\.[a-z0-9]+$/i.test(pathname)) return new Response("Not found", { status: 404 });
    return respond(assets.get("/index.html")!, "/index.html", accept);
  };
}

if (import.meta.main) {
  const server = Bun.serve({
    idleTimeout: 255,
    routes: { "/api/*": request => proxyApiRequest(request, "") },
    fetch: handler(await buildAssets()),
    development: false,
  });
  console.log(`Server running at ${server.url}`);
}
