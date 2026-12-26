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

const { OlderIndexNote } = await import("./OlderIndexNote");

const realFetch = globalThis.fetch;
let root: ReturnType<typeof createRoot> | null = null;

afterEach(async () => {
  await act(async () => root?.unmount());
  document.body.replaceChildren();
  globalThis.fetch = realFetch;
  localStorage.clear();
});
afterAll(() => GlobalRegistrator.unregister());

const settle = () => act(async () => new Promise<void>(resolve => setTimeout(resolve, 5)));

type Answers = { older?: Response; rebuild?: () => Promise<Response> };
const show = async ({ older, rebuild }: Answers, start = true) => {
  const asked: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const method = init?.method ?? "GET";
    asked.push(`${method} ${new URL(String(input)).pathname} ${new Headers(init?.headers).get("X-API-Key")}`);
    return method === "GET" ? older!.clone() : rebuild!();
  }) as typeof fetch;
  await act(async () => root?.unmount());
  const box = document.createElement("div");
  document.body.append(box);
  root = createRoot(box);
  let rebuilt = 0;
  const connected = async (isConnected: boolean) => {
    await act(async () => root!.render(createElement(OlderIndexNote, { baseUrl: "http://127.0.0.1:9", apiKey: "key", isConnected, onRebuilt: () => rebuilt++ })));
    await settle();
  };
  await connected(start);
  const press = async (name: string) => {
    const button = [...box.querySelectorAll("button")].find(b => (b.getAttribute("aria-label") ?? b.textContent) === name)!;
    await act(async () => button.click());
    await settle();
  };
  return { box, asked, press, connected, rebuilt: () => rebuilt };
};

test("a rebuild is offered for an older index, and starts only when asked", async () => {
  let finish = (_: Response) => {};
  const note = await show({
    older: Response.json({ older: true, rebuild_seconds: 130 }),
    rebuild: () => new Promise<Response>(resolve => { finish = resolve; }),
  });
  expect(note.box.textContent).toContain("Your files stay. It takes about 3 minutes.");
  expect(note.asked).toEqual(["GET /api/cache/older-index key"]);

  await note.press("Rebuild the library");
  await note.press("Rebuilding…");
  expect(note.asked.length).toBe(2);
  finish(new Response("The disk is full.", { status: 500 }));
  await settle();
  expect(note.box.querySelector('[role="alert"]')!.textContent).toContain("The disk is full.");
  expect(note.rebuilt()).toBe(0);

  await note.press("Rebuild the library");
  finish(Response.json({ status: "rebuilt" }));
  await settle();
  expect(note.box.querySelector('[role="status"]')!.textContent).toBe("Your library is rebuilt.");
  expect(note.rebuilt()).toBe(1);
  expect(document.activeElement).toBe(note.box.querySelector('[role="status"]'));
});

test("a rebuild whose end is unknown is not offered a second time", async () => {
  const unknown = [
    () => Promise.resolve(new Response("Request timed out", { status: 504 })),
    () => Promise.reject(new Error("The connection broke, but the app may have got the request.")),
  ];
  for (const rebuild of unknown) {
    const note = await show({ older: Response.json({ older: true, rebuild_seconds: 130 }), rebuild });
    await note.press("Rebuild the library");
    expect(note.box.querySelector('[role="status"]')!.textContent).toContain("may still be being rebuilt");
    expect(note.box.textContent).not.toContain("Rebuild the library");
    expect(note.rebuilt()).toBe(0);
    await note.connected(false);
    await note.connected(true);
    expect(note.box.textContent).not.toContain("Rebuild the library");
  }
});

test("a lost connection does not offer a second rebuild while one is running", async () => {
  const note = await show({ older: Response.json({ older: true, rebuild_seconds: 130 }), rebuild: () => new Promise<Response>(() => {}) });
  await note.press("Rebuild the library");
  await note.connected(false);
  await note.connected(true);
  expect(note.box.textContent).toContain("Rebuilding…");
});

test("the offer comes once the app can be reached", async () => {
  const note = await show({ older: Response.json({ older: true, rebuild_seconds: 130 }) }, false);
  expect(note.asked).toEqual([]);
  expect(note.box.textContent).toBe("");
  await note.connected(true);
  expect(note.box.textContent).toContain("Rebuild the library");
});

test("the end of a rebuild leaves the keyboard with someone who is typing", async () => {
  let finish = (_: Response) => {};
  const note = await show({
    older: Response.json({ older: true, rebuild_seconds: 130 }),
    rebuild: () => new Promise<Response>(resolve => { finish = resolve; }),
  });
  const field = document.body.appendChild(document.createElement("input"));
  await note.press("Rebuild the library");
  field.focus();
  finish(Response.json({ status: "rebuilt" }));
  await settle();
  expect(note.box.textContent).toContain("Your library is rebuilt.");
  expect(document.activeElement).toBe(field);
});

test("a dismissed offer does not come back", async () => {
  const older = Response.json({ older: true, rebuild_seconds: null });
  const note = await show({ older });
  expect(note.box.textContent).toContain("It can take several minutes with a large library.");
  await note.press("Dismiss the note about the older index");
  expect(note.box.textContent).toBe("");
  const again = await show({ older });
  expect(again.box.textContent).toBe("");
  expect(again.asked).toEqual([]);
});

test("nothing is shown for a current index, a smaller key or an older API", async () => {
  for (const older of [Response.json({ older: false, rebuild_seconds: null }), Response.json({ detail: "No right" }, { status: 403 }), new Response("Not found", { status: 404 })]) {
    expect((await show({ older })).box.textContent).toBe("");
  }
});
