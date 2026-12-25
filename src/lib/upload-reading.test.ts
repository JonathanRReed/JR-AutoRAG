import { afterEach, expect, test } from "bun:test";
import { setAskEveryMsForTests, waitUntilRead } from "./upload-reading";

const upload = { upload_id: "u1", title: "scan", status: "reading" as const };
const answer = (status: number, body: unknown = {}) => new Response(JSON.stringify(body), { status });

const wait = (answers: Array<Response | Error>) => {
  setAskEveryMsForTests(1);
  return waitUntilRead(upload, "scan.pdf", async () => {
    const next = answers.shift();
    if (!next || next instanceof Error) throw next ?? new Error("asked too often");
    return next;
  }, () => {}, () => {});
};

afterEach(() => setAskEveryMsForTests(null));

test("lost answers and server errors do not end the wait", async () => {
  const lost = Array.from({ length: 30 }, () => new TypeError("network"));
  const stored = answer(200, { ...upload, status: "stored", document_id: "d1", chunk_count: 2 });
  expect(await wait([...lost, answer(502), stored])).toEqual({ document_id: "d1", title: "scan", chunk_count: 2 });
});

test("after a restart of the app the person is told to upload the file again", async () => {
  await expect(wait([answer(404, { detail: "Upload not found" })])).rejects.toThrow("upload it again");
});

test("401 and 403 stop at once and ask the person to sign in again", async () => {
  for (const status of [401, 403]) {
    let calls = 0;
    setAskEveryMsForTests(1);
    await expect(
      waitUntilRead(upload, "scan.pdf", async () => {
        calls += 1;
        return answer(status, { detail: "API key required" });
      }, () => {}, () => {}),
    ).rejects.toThrow(/sign in again/i);
    expect(calls).toBe(1);
  }
});

test("a 200 with broken JSON is retried like a network error", async () => {
  const broken = new Response("{truncated", { status: 200 });
  const stored = answer(200, { ...upload, status: "stored", document_id: "d1", chunk_count: 2 });
  expect(await wait([broken, stored])).toEqual({ document_id: "d1", title: "scan", chunk_count: 2 });
});
