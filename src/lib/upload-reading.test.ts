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
  expect(wait([answer(404, { detail: "Upload not found" })])).rejects.toThrow("upload it again");
});
