import { expect, test } from "bun:test";
import { mkdtemp, mkdir, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

const build = async (outdir: string) => {
  const run = Bun.spawn([process.execPath, path.join(import.meta.dir, "build.ts"), "--outdir", outdir], { stdout: "ignore", stderr: "pipe" });
  const [error, code] = await Promise.all([new Response(run.stderr).text(), run.exited]);
  return { code, error };
};

test("a build clears only an empty folder or an earlier build", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "console-build-"));
  try {
    const mine = path.join(root, "mine");
    // The names in src/: a page that is not a build, next to someone's work.
    await Bun.write(path.join(mine, "index.html"), '<script type="module" src="./frontend.tsx"></script>');
    await Bun.write(path.join(mine, "notes.txt"), "keep me");
    const refused = await build(mine);
    expect(refused.code).not.toBe(0);
    expect(refused.error).toContain("Refusing to clear");
    expect((await readdir(mine)).sort()).toEqual(["index.html", "notes.txt"]);

    const out = path.join(root, "out");
    await mkdir(out);
    expect((await build(out)).code).toBe(0);
    await Bun.write(path.join(out, "chunk-old.js"), "");
    expect((await build(out)).code).toBe(0);
    expect(await readdir(out)).not.toContain("chunk-old.js");
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}, 60_000);
