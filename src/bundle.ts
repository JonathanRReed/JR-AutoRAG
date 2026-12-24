import path from "node:path";
import tailwind from "bun-plugin-tailwind";

const RULES = [
  "default-src 'self'",
  "connect-src 'self' http: https:",
  "img-src 'self' data: blob:",
  "font-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'self'",
];

/**
 * The console talks to the API address the user types in. Pictures, fonts and
 * scripts come only from the console itself. The page carries these rules, so they
 * hold on any static host.
 */
export const CONTENT_POLICY = RULES.join("; ");

/** Sent by our own server. Browsers accept the framing rule only as a header. */
export const CONTENT_POLICY_HEADER = `${CONTENT_POLICY}; frame-ancestors 'none'`;

export type BuiltFile = { name: string; kind: Bun.BuildArtifact["kind"]; type: string; bytes: Uint8Array<ArrayBuffer> };

/** Builds the console in memory, for both `bun run build` and the production server. */
export async function buildConsole(options: Pick<Bun.BuildConfig, "publicPath" | "sourcemap"> = {}): Promise<BuiltFile[]> {
  const { outputs } = await Bun.build({
    entrypoints: [path.join(import.meta.dir, "index.html")],
    plugins: [tailwind],
    minify: true,
    splitting: true,
    target: "browser",
    env: "BUN_PUBLIC_*",
    define: { "process.env.NODE_ENV": JSON.stringify("production") },
    ...options,
  });
  return Promise.all(outputs.map(async output => {
    const name = path.basename(output.path);
    const content = name === "index.html" ? withPolicy(await output.text()) : await output.arrayBuffer();
    return { name, kind: output.kind, type: output.type, bytes: typeof content === "string" ? new TextEncoder().encode(content) : new Uint8Array(content) };
  }));
}

/** The rules must come before anything they govern, so they go first in the head. */
function withPolicy(page: string): string {
  return new HTMLRewriter()
    .on("head", { element: head => void head.prepend(`<meta http-equiv="Content-Security-Policy" content="${CONTENT_POLICY}" />`, { html: true }) })
    .transform(page);
}
