#!/usr/bin/env bun
// Writes the console to dist/ for any static host: bun run build [--outdir <folder>]
import { mkdir, rm } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import { buildConsole } from "./src/bundle";

const { values } = parseArgs({ args: Bun.argv.slice(2), options: { outdir: { type: "string", default: "dist" } } });
const outdir = path.resolve(values.outdir);
if (path.relative(import.meta.dir, outdir) === "" || import.meta.dir.startsWith(outdir + path.sep)) {
  throw new Error(`Refusing to clear ${outdir}: it holds the project itself`);
}

const start = performance.now();
const files = await buildConsole({ sourcemap: "external" });
await rm(outdir, { recursive: true, force: true });
await mkdir(outdir, { recursive: true });
await Promise.all(files.map(file => Bun.write(path.join(outdir, file.name), file.bytes)));
console.table(files.filter(file => file.kind !== "sourcemap").map(file => ({
  File: file.name,
  Type: file.kind,
  KB: Number((file.bytes.length / 1000).toFixed(1)),
})));
console.log(`Built in ${Math.round(performance.now() - start)} ms`);
