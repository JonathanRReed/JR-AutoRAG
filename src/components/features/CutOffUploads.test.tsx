import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, expect, setDefaultTimeout, test } from "bun:test";

setDefaultTimeout(15_000);

GlobalRegistrator.register({ url: "http://localhost:3000/" });
const realMatchMedia = window.matchMedia.bind(window);
window.matchMedia = (query: string) => {
  const media = realMatchMedia(query);
  if (query.includes("prefers-reduced-motion")) {
    Object.defineProperty(media, "matches", { configurable: true, value: !query.includes("no-preference") });
  }
  return media;
};

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const { act, createElement } = await import("react");
const { createRoot } = await (async () => {
  const timeStamp = console.timeStamp;
  try {
    console.timeStamp = undefined as unknown as typeof console.timeStamp;
    return await import("react-dom/client");
  } finally {
    console.timeStamp = timeStamp;
  }
})();

const { CutOffUploads } = await import("./CutOffUploads");

const realFetch = globalThis.fetch;
let root: ReturnType<typeof createRoot> | null = null;

afterEach(async () => {
  await act(async () => root?.unmount());
  document.body.replaceChildren();
  globalThis.fetch = realFetch;
});
afterAll(() => GlobalRegistrator.unregister());

const settle = () => act(async () => new Promise<void>(resolve => setTimeout(resolve, 5)));

test("a file that a restart cut off is named until its owner has seen it", async () => {
  const cutOff = { upload_id: "u1", title: "Fees", status: "failed", error: "The app stopped while it was reading this file." };
  let files: object[] = [cutOff, { upload_id: "u2", title: "Rules", status: "reading" }];
  let deleteStatus = 500;
  const asked: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const method = init?.method ?? "GET";
    asked.push(`${method} ${new URL(String(input)).pathname} ${new Headers(init?.headers).get("X-API-Key")}`);
    return method === "GET" ? Response.json(files) : new Response(null, { status: deleteStatus });
  }) as typeof fetch;
  const box = document.createElement("div");
  document.body.append(box);
  root = createRoot(box);
  const show = (documentCount: number) =>
    act(async () => root!.render(createElement(CutOffUploads, { baseUrl: "http://127.0.0.1:9", apiKey: "key", documentCount })));
  const dismiss = () => act(async () => box.querySelector("button")!.click());

  await show(0);
  await settle();
  expect(box.textContent).toBe("Fees: The app stopped while it was reading this file.");
  await dismiss();
  await settle();
  expect(box.textContent).toContain("Fees"); // The server did not take it, so it is not forgotten.

  deleteStatus = 204;
  await dismiss();
  await settle();
  expect(box.textContent).toBe("");
  expect(asked).toEqual(["GET /documents/reading key", "DELETE /documents/reading/u1 key", "DELETE /documents/reading/u1 key"]);

  // Sent again: the note goes when the file is in the Library.
  await show(1);
  await settle();
  expect(box.textContent).toContain("Fees");
  files = [];
  await show(2);
  await settle();
  expect(box.textContent).toBe("");
});
