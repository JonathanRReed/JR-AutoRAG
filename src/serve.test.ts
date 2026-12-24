import { beforeAll, describe, expect, test } from "bun:test";
import { brotliDecompressSync, gunzipSync } from "node:zlib";
import { CONTENT_POLICY } from "./bundle";
import { buildAssets, handler, type Asset } from "./serve";

let assets: Map<string, Asset>;
let get: (path: string, encoding?: string) => Response;

beforeAll(async () => {
  assets = await buildAssets();
  const handle = handler(assets);
  get = (path, encoding = "") => handle(new Request(`http://console.test${path}`, { headers: { "accept-encoding": encoding } }));
});

const script = () => [...assets.keys()].find(name => name.endsWith(".js"))!;

describe("the production web server", () => {
  test("the page names only files this server holds, and no other site", async () => {
    const page = await get("/").text();
    const links = [...page.matchAll(/(?:src|href)="([^"]+)"/g)].map(match => match[1]!);
    expect(links.length).toBeGreaterThan(1);
    expect(links.filter(link => !assets.has(link))).toEqual([]);
  });

  test("fonts are separate files, named by the script and fetched from this server", () => {
    const text = (name: string) => new TextDecoder().decode(assets.get(name)!.raw);
    const fonts = [...assets.keys()].filter(name => name.endsWith(".woff2"));
    expect(fonts.length).toBe(4);
    const entry = [...assets.keys()].filter(name => name.endsWith(".js")).map(text).join("");
    for (const font of fonts) expect(entry).toContain(`"${font}"`);
    // The content policy refuses fonts from data: addresses and other sites.
    for (const name of assets.keys()) if (name.endsWith(".css")) expect(text(name)).not.toMatch(/data:font|url\(["']?(https?:)?\/\//);
  });

  test("files are sent compressed, and unpack to the same bytes", async () => {
    const name = script();
    const raw = assets.get(name)!.raw;
    for (const [encoding, unpack] of [["br", brotliDecompressSync], ["gzip", gunzipSync]] as const) {
      const response = get(name, encoding);
      expect(response.headers.get("content-encoding")).toBe(encoding);
      const sent = new Uint8Array(await response.arrayBuffer());
      expect(sent.length).toBeLessThan(raw.length / 2);
      expect(Buffer.compare(unpack(sent), raw)).toBe(0);
    }
  });

  test("a browser that refuses or does not know an encoding gets the plain file", () => {
    for (const refusal of ["", "br;q=0", "br; q=0.0, identity", "zstd"]) {
      expect(get(script(), refusal).headers.get("content-encoding")).toBeNull();
    }
    expect(get(script(), "br;q=0, gzip").headers.get("content-encoding")).toBe("gzip");
    expect(get(script(), "gzip, br;q=0.9").headers.get("content-encoding")).toBe("br");
  });

  test("hashed files are kept for a year and the page is checked every time", () => {
    expect(get(script()).headers.get("cache-control")).toContain("immutable");
    expect(get("/").headers.get("cache-control")).toBe("no-cache");
    expect(get("/index.html").headers.get("cache-control")).toBe("no-cache");
  });

  test("the page forbids pictures, fonts and scripts from other sites", () => {
    const policy = get("/some/page").headers.get("content-security-policy")!;
    expect(policy).toContain("default-src 'self'");
    expect(policy.match(/img-src ([^;]+)/)![1]).toBe("'self' data: blob:");
    expect(policy).not.toMatch(/(script|font|img|default)-src[^;]*(https?:|\*)/);
  });

  test("the built page carries the same rules, ahead of everything they govern", async () => {
    const page = await get("/").text();
    const rules = page.indexOf(`<meta http-equiv="Content-Security-Policy" content="${CONTENT_POLICY}"`);
    expect(rules).toBeGreaterThan(-1);
    expect(rules).toBeLessThan(page.search(/<(link|script|style)/));
    expect(get("/").headers.get("content-security-policy")).toBe(`${CONTENT_POLICY}; frame-ancestors 'none'`);
  });

  test("a missing file is a 404, not the page", () => {
    for (const path of ["/chunk-gone.js", "/HWC-Icon.png", "/__api/traces"]) expect(get(path).status).toBe(404);
    expect(get("/library").status).toBe(200);
  });
});
