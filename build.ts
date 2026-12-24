#!/usr/bin/env bun
// Writes the console to dist/ for any static host: bun run build [--outdir <folder>]
import { mkdir, readdir, rm } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import { buildConsole } from "./src/bundle";

const { values } = parseArgs({ args: Bun.argv.slice(2), options: { outdir: { type: "string", default: "dist" } } });
const outdir = path.resolve(values.outdir);
if (path.relative(import.meta.dir, outdir) === "" || import.meta.dir.startsWith(outdir + path.sep)) {
  throw new Error(`Refusing to clear ${outdir}: it holds the project itself`);
}
// The folder is emptied first, so it must be new, empty or an earlier build. A built page names a chunk; src/index.html doesn't.
const present: string[] = await readdir(outdir).catch(error => {
  if (error.code === "ENOENT") return [];
  throw error;
});
const page = present.includes("index.html") ? await Bun.file(path.join(outdir, "index.html")).text() : "";
if (present.length > 0 && !/(src|href)="[^"]*chunk-\w+\.(js|css)"/.test(page)) {
  throw new Error(`Refusing to clear ${outdir}: it holds files that are not an earlier build of the console`);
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
