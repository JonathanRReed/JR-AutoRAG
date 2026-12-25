import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, beforeEach, describe, expect, setDefaultTimeout, test } from "bun:test";

setDefaultTimeout(15_000);

const UI_ORIGIN = "http://localhost:3000";
GlobalRegistrator.register({ url: `${UI_ORIGIN}/`, width: 1440, height: 900 });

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
const { App } = await import("./App");
const { ToastProvider } = await import("@/components/ui/toast");

type DocSpec = { id: string; title: string };
type StreamHandle = {
  body: Record<string, unknown>;
  signal: AbortSignal | undefined;
  send: (...events: Array<Record<string, unknown>>) => void;
  close: () => void;
  fail: (reason?: unknown) => void;
};

type FakeServer = {
  docs: DocSpec[];
  docsGate?: Promise<unknown>;
  docsStatus?: number;
  queryBodies: Array<Record<string, unknown>>;
  streams: StreamHandle[];
};

const makeDoc = (id: string, title = `${id}.txt`): DocSpec => ({ id, title });

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

const deferred = () => {
  let resolve!: () => void;
  const promise = new Promise<void>(res => {
    resolve = res;
  });
  return { promise, resolve };
};

let server: FakeServer;
let traceSeq = 0;
const realFetch = globalThis.fetch;
const realConfirm = window.confirm;
const realConsoleError = console.error;

const fakeFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = new URL(String(input), location.href);
  const path = url.pathname;
  const signal = init?.signal ?? undefined;

  if (url.origin === UI_ORIGIN) {
    return new Response("<!doctype html>", { status: 200, headers: { "Content-Type": "text/html" } });
  }
  if (path === "/healthz") return jsonResponse({ status: "ok" });
  if (path === "/security/posture") {
    return jsonResponse({
      level: "local_only",
      summary: "synthetic",
      settings: {
        auth_enabled: false,
        api_keys_configured: false,
        exposed_mode: false,
        rate_limit_enabled: true,
        allowed_origin_count: 1,
        wildcard_cors: false,
        docs_public: true,
        original_pages_allowed: true,
      },
      checks: [],
      recommendations: [],
    });
  }
  if (path === "/documents") {
    if (server.docsGate) {
      await server.docsGate;
    }
    if (server.docsStatus && server.docsStatus >= 400) {
      return jsonResponse({ detail: "documents unavailable" }, server.docsStatus);
    }
    return jsonResponse(
      server.docs.map(doc => ({
        id: doc.id,
        title: doc.title,
        text: `text of ${doc.title}`,
        metadata: { processing_status: "ready" },
      })),
    );
  }
  if (path === "/config") {
    return jsonResponse({
      profile: "Default",
      deployment_profile: "local_only",
      provider: { name: "Synthetic", base_url: "http://127.0.0.1:9" },
      provider_profiles: [],
      retrieval: { preset_id: "balanced" },
      ingest: {},
      backends: {},
      fallbacks: {},
      query_mode: "grounded",
    });
  }
  if (path === "/config/policy") return jsonResponse({});
  if (path === "/monitoring/cache") return jsonResponse({});
  if (path === "/monitoring/traces" || path === "/providers/local") return jsonResponse([]);
  if (path === "/onboarding") {
    return jsonResponse({
      flow: { steps: [], current_step: 0, progress: 0, is_complete: false },
      demo_mode: false,
      demo_seeded: false,
      document_count: server.docs.length,
      demo_document_count: 0,
      sample_documents: [],
      example_queries: [],
    });
  }
  if (path === "/query/cancel") return jsonResponse({ ok: true });
  if (path === "/query/stream") {
    const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    server.queryBodies.push(body);
    const encoder = new TextEncoder();
    let controller!: ReadableStreamDefaultController<Uint8Array>;
    const stream = new ReadableStream<Uint8Array>({
      start(ctrl) {
        controller = ctrl;
      },
      cancel() {
        try {
          controller.close();
        } catch {
          // already closed
        }
      },
    });
    signal?.addEventListener(
      "abort",
      () => {
        try {
          controller.error(new DOMException("The operation was aborted.", "AbortError"));
        } catch {
          // already closed
        }
      },
      { once: true },
    );
    const handle: StreamHandle = {
      body,
      signal,
      send(...events) {
        for (const event of events) {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
        }
      },
      close() {
        try {
          controller.close();
        } catch {
          // already closed
        }
      },
      fail(reason = new TypeError("network cut")) {
        try {
          controller.error(reason);
        } catch {
          // already closed
        }
      },
    };
    server.streams.push(handle);
    return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  }
  return jsonResponse({ detail: "not modelled" }, 404);
}) as typeof fetch;

let container: HTMLElement;
let root: ReturnType<typeof createRoot> | null = null;

const settle = async (rounds = 10) => {
  for (let i = 0; i < rounds; i += 1) {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0));
    });
  }
};

const buttons = () => [...container.querySelectorAll("button")] as HTMLButtonElement[];
const findButton = (pred: (button: HTMLButtonElement) => boolean) => buttons().find(pred);

const clickButton = async (label: string, pred: (button: HTMLButtonElement) => boolean) => {
  const button = findButton(pred);
  if (!button) throw new Error(`Button not found: ${label}`);
  if (button.disabled) throw new Error(`Button is disabled: ${label}`);
  await act(async () => {
    button.click();
  });
  await settle();
};

const mount = async () => {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  await act(async () => {
    root!.render(createElement(ToastProvider, null, createElement(App)));
  });
  await settle();
  await clickButton("Ask tab", b => b.getAttribute("aria-label") === "Ask" || b.textContent?.trim() === "Ask");
  await settle();
  const showHistory = findButton(b => b.getAttribute("aria-label") === "Show chat history sidebar");
  if (showHistory) {
    await clickButton("Show history", b => b.getAttribute("aria-label") === "Show chat history sidebar");
  }
};

const unmount = async () => {
  if (root) {
    await act(async () => {
      root!.unmount();
    });
    root = null;
  }
  container?.remove();
};

const reload = async () => {
  await unmount();
  server.streams = [];
  await mount();
};

const composer = () => container.querySelector('textarea[aria-label="Ask a grounded question"]') as HTMLTextAreaElement;

const typeQuestion = async (text: string) => {
  const area = composer();
  const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!;
  await act(async () => {
    setter.call(area, text);
    area.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await settle(4);
};

const startAsk = async (text: string) => {
  const before = server.streams.length;
  await typeQuestion(text);
  await clickButton("Ask", b => b.getAttribute("aria-label") === "Ask grounded question");
  expect(server.streams.length).toBe(before + 1);
  return server.streams[server.streams.length - 1]!;
};

const resultEvent = (answer: string, traceId = `trace-${++traceSeq}`) => ({
  type: "result",
  data: {
    answer,
    chunks: [],
    sources: [],
    trace_id: traceId,
    metrics: {},
    steps: [],
  },
});

const tokenEvent = (text: string) => ({
  type: "token",
  data: { text },
});

const askAndFinish = async (question: string, answer: string) => {
  const stream = await startAsk(question);
  await act(async () => {
    stream.send(resultEvent(answer));
    stream.close();
  });
  await settle();
};

const openSession = (title: string) =>
  clickButton(`Load ${title}`, b => b.getAttribute("aria-label") === `Load chat session: ${title}`);

const deleteSession = (title: string) =>
  clickButton(`Delete ${title}`, b => b.getAttribute("aria-label") === `Delete chat session: ${title}`);

const clickSidebarNewChat = () => clickButton("Sidebar New chat", b => b.title === "New chat");

const clickClearHistory = () =>
  clickButton("Clear history", b => b.getAttribute("aria-label") === "Clear all chat history");

const queryPanelText = () => (container.querySelector("#tabpanel-query") as HTMLElement)?.textContent ?? "";

const savedSessionsFromStorage = () =>
  JSON.parse(localStorage.getItem("savedSessions") ?? "[]") as Array<{
    id: string;
    title: string;
    history: Array<{ role: string; content: string; screening_proof?: string | null }>;
    queryResult: { answer?: string } | null;
  }>;

const chatHistoryFromStorage = () =>
  JSON.parse(localStorage.getItem("chatHistory") ?? "[]") as Array<{ role: string; content: string }>;

const scopePillButton = () =>
  findButton(b => b.getAttribute("aria-expanded") !== null && b.className.includes("rounded-full"))!;

const pickDocumentInTray = async (title: string) => {
  await clickButton("Scope pill", b => b === scopePillButton());
  const label = [...container.querySelectorAll("#tabpanel-query label")].find(el =>
    el.textContent?.includes(title),
  ) as HTMLElement | undefined;
  if (!label) throw new Error(`Document checkbox not found: ${title}`);
  const checkbox = label.querySelector('input[type="checkbox"]') as HTMLInputElement;
  await act(async () => {
    checkbox.click();
  });
  await settle();
  const done = findButton(b => b.textContent?.trim() === "Done");
  if (done) {
    await clickButton("Done", b => b.textContent?.trim() === "Done");
  }
};

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  traceSeq = 0;
  window.confirm = () => true;
  console.error = () => {};
  server = {
    docs: [makeDoc("d1"), makeDoc("d2")],
    queryBodies: [],
    streams: [],
  };
  globalThis.fetch = fakeFetch;
});

afterEach(async () => {
  await unmount();
  window.confirm = realConfirm;
  console.error = realConsoleError;
  globalThis.fetch = realFetch;
  performance.clearMarks();
  performance.clearMeasures();
  Bun.gc(true);
});

afterAll(async () => {
  await GlobalRegistrator.unregister();
});

describe("Chat failed question ownership (T02-V1, T01-V9, T02-V8)", () => {
  test("a failed question and Retry belong only to the chat that asked, and return when opening it again", async () => {
    await mount();
    await askAndFinish("B question", "B answer");
    await clickSidebarNewChat();

    const failed = await startAsk("X question");
    await act(async () => {
      failed.fail(new TypeError("network cut"));
    });
    await settle();

    expect(queryPanelText()).toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeTruthy();

    // Opening chat B must not show chat X's error or Retry.
    await openSession("B question");
    expect(queryPanelText()).toContain("B answer");
    expect(queryPanelText()).not.toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeUndefined();

    // A new chat must not show chat X's error or Retry.
    await clickSidebarNewChat();
    expect(queryPanelText()).not.toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeUndefined();

    // Coming back to chat X still offers its error and Retry, and Retry answers X without touching B.
    await openSession("X question");
    expect(queryPanelText()).toContain("Answer interrupted");
    const retryBtn = findButton(b => b.textContent?.trim() === "Retry");
    expect(retryBtn).toBeTruthy();

    const beforeStreams = server.streams.length;
    await clickButton("Retry", b => b.textContent?.trim() === "Retry");
    expect(server.streams.length).toBe(beforeStreams + 1);
    const retryStream = server.streams[server.streams.length - 1]!;
    expect(retryStream.body.question).toBe("X question");

    await act(async () => {
      retryStream.send(resultEvent("X answer"));
      retryStream.close();
    });
    await settle();

    const sessions = savedSessionsFromStorage();
    const sessionB = sessions.find(s => s.title === "B question");
    const sessionX = sessions.find(s => s.title === "X question");
    expect(sessionB?.history).toEqual([
      { role: "user", content: "B question" },
      { role: "assistant", content: "B answer", screening_proof: null },
    ]);
    expect(sessionX?.history).toEqual([
      { role: "user", content: "X question" },
      { role: "assistant", content: "X answer", screening_proof: null },
    ]);
    expect(queryPanelText()).not.toContain("Answer interrupted");
  });

  test("two chats with a question running in one: switching to another chat or New chat isolates spinner, failure, and Retry", async () => {
    await mount();
    await askAndFinish("B question", "B answer");
    await clickSidebarNewChat();

    const runningX = await startAsk("X running");
    await act(async () => {
      runningX.send(tokenEvent("partial X"));
    });
    await settle();

    // Switch to New chat while X is running (T01-V9).
    await clickSidebarNewChat();
    expect(queryPanelText()).not.toContain("partial X");
    expect(findButton(b => b.textContent?.trim() === "Cancel")).toBeUndefined();

    // Switch to chat B while X is running: B shows its answer once, without X's Cancel or partial text.
    await openSession("B question");
    expect(queryPanelText().split("B answer").length - 1).toBe(1);
    expect([...container.querySelectorAll('#tabpanel-query [aria-live="polite"]')].some(el => el.textContent?.includes("B answer"))).toBe(false);
    expect(queryPanelText()).not.toContain("partial X");
    expect(findButton(b => b.textContent?.trim() === "Cancel")).toBeUndefined();

    // X fails while user is viewing chat B.
    await act(async () => {
      runningX.fail(new TypeError("stream dropped"));
    });
    await settle();

    expect(queryPanelText()).not.toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeUndefined();

    // Coming back to X offers Retry and error.
    await openSession("X running");
    expect(queryPanelText()).toContain("Answer interrupted");
    expect(queryPanelText()).toContain("stream dropped");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeTruthy();

    // Clearing all history removes the error and Retry.
    await clickClearHistory();
    expect(queryPanelText()).not.toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeUndefined();
  });

  test("two chats with a question running in one: finishing while viewing the other chat saves into the right chat", async () => {
    await mount();
    await askAndFinish("B question", "B answer");
    await clickSidebarNewChat();

    const runningA = await startAsk("A question");
    await openSession("B question");
    expect(queryPanelText()).toContain("B answer");

    await act(async () => {
      runningA.send(resultEvent("A answer"));
      runningA.close();
    });
    await settle();

    // Chat B stays untouched on screen and in storage.
    expect(queryPanelText()).toContain("B answer");
    expect(queryPanelText()).not.toContain("A answer");
    const sessions = savedSessionsFromStorage();
    expect(sessions.find(s => s.title === "B question")?.history.map(t => t.content)).toEqual(["B question", "B answer"]);
    expect(sessions.find(s => s.title === "A question")?.history.map(t => t.content)).toEqual(["A question", "A answer"]);

    await openSession("A question");
    expect(queryPanelText()).toContain("A answer");
  });

  test("deleting a chat that already has a failed question clears its error and Retry immediately", async () => {
    await mount();
    const failed = await startAsk("Broken chat");
    await act(async () => {
      failed.fail(new TypeError("failed first"));
    });
    await settle();

    expect(queryPanelText()).toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeTruthy();

    await deleteSession("Broken chat");
    expect(queryPanelText()).not.toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeUndefined();
  });

  test("a failed question in a chat that was deleted since never shows an error or Retry and does not resurrect the chat", async () => {
    await mount();
    await askAndFinish("Keep me", "Kept answer");
    await clickSidebarNewChat();

    const running = await startAsk("Delete me");
    await deleteSession("Delete me");

    await act(async () => {
      running.fail(new TypeError("gone chat failure"));
    });
    await settle();

    expect(queryPanelText()).not.toContain("Answer interrupted");
    expect(queryPanelText()).not.toContain("gone chat failure");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeUndefined();
    expect(savedSessionsFromStorage().map(s => s.title)).toEqual(["Keep me"]);

    await openSession("Keep me");
    expect(queryPanelText()).not.toContain("Answer interrupted");
    expect(findButton(b => b.textContent?.trim() === "Retry")).toBeUndefined();
  });
});

describe("Deleting the open chat", () => {
  for (const [name, remove] of [
    ["deleting it", () => deleteSession("First question")],
    ["clearing the history", () => clickClearHistory()],
  ] as const) {
    test(`after ${name}, the next answer and the next error are shown`, async () => {
      await mount();
      await askAndFinish("First question", "First answer");
      await typeQuestion("half typed");
      await remove();
      expect(queryPanelText()).not.toContain("First answer");
      expect(composer().value).toBe("half typed");

      await askAndFinish("Second question", "Second answer");
      expect(queryPanelText()).toContain("Second answer");
      expect(savedSessionsFromStorage().map(s => s.title)).toEqual(["Second question"]);

      const failing = await startAsk("Third question");
      await act(async () => {
        failing.fail(new TypeError("cut off"));
      });
      await settle();
      expect(queryPanelText()).toContain("Answer interrupted");
    });

    test(`${name} while its question runs stops the question`, async () => {
      await mount();
      const running = await startAsk("First question");
      await remove();
      expect(running.signal?.aborted).toBe(true);
      expect(savedSessionsFromStorage()).toEqual([]);
      await askAndFinish("Second question", "Second answer");
      expect(queryPanelText()).toContain("Second answer");
    });
  }

  test("after a reload, deleting the chat on screen clears it, and deleting another one does not", async () => {
    await mount();
    await askAndFinish("Old question", "Old answer");
    await clickSidebarNewChat();
    await askAndFinish("First question", "First answer");
    await reload();
    await deleteSession("Old question");
    expect(queryPanelText()).toContain("First answer");
    await deleteSession("First question");
    expect(queryPanelText()).not.toContain("First answer");
    await askAndFinish("Second question", "Second answer");
    expect(savedSessionsFromStorage().map(s => s.history.length)).toEqual([2]);
  });

  test("deleting another chat leaves the running question alone, and a chat without it says why it cannot ask", async () => {
    await mount();
    await askAndFinish("Old question", "Old answer");
    await clickSidebarNewChat();
    const running = await startAsk("Running question");
    await openSession("Old question");
    expect(queryPanelText()).toContain("A question is running in another chat.");
    await clickSidebarNewChat();
    await deleteSession("Old question");
    expect(running.signal?.aborted).toBe(false);
  });
});

describe("Damaged saved chats", () => {
  test.each(["{}", "[null]", "7", '[{"id":"a"}]', '[{"id":"a","title":"A","history":[null,{"role":"user","content":"Hi"}]}]'])(
    "the page still opens with %s",
    async saved => {
      localStorage.setItem("savedSessions", saved);
      localStorage.setItem("chatHistory", saved);
      await mount();
      expect(composer()).toBeTruthy();
    },
  );
});

describe("Regenerate preserves the old answer until the new one arrives in full (T02-V2)", () => {
  test("a [1] in the new text does not open a source of the old answer", async () => {
    await mount();
    const first = await startAsk("Q cite");
    const event = resultEvent("Old text [1].");
    await act(async () => {
      first.send({ ...event, data: { ...event.data, sources: [{ id: "s1", document_id: "d1", title: "OLD SOURCE", citation_number: 1, score: 1 }] } });
      first.close();
    });
    await settle();
    const oldMarks = () => buttons().filter(b => b.getAttribute("aria-label")?.startsWith("Citation 1"));
    for (let i = 0; i < 50 && !oldMarks().length; i += 1) await settle();
    expect(oldMarks().length).toBe(1);
    await clickButton("Regenerate", b => b.getAttribute("aria-label") === "Regenerate response");
    await act(async () => {
      server.streams.at(-1)!.send(tokenEvent("New text [1]."));
    });
    await settle();
    expect(queryPanelText()).toContain("New text");
    expect(oldMarks().map(b => b.getAttribute("aria-label")?.includes("OLD SOURCE"))).toEqual([true, false]);
    await act(async () => oldMarks()[1]!.click());
    await settle();
    expect(container.querySelector('[role="dialog"]')).toBeNull();
  });

  test("cancelling Regenerate leaves the old answer on screen and in saved chats", async () => {
    await mount();
    await askAndFinish("Q cancel", "Good old answer");

    await clickButton("Regenerate", b => b.getAttribute("aria-label") === "Regenerate response");
    const regenStream = server.streams[server.streams.length - 1]!;
    await act(async () => {
      regenStream.send(tokenEvent("halfway replacement"));
    });
    await settle();

    await clickButton("Cancel", b => b.textContent?.trim() === "Cancel");

    expect(queryPanelText()).toContain("Good old answer");
    expect(chatHistoryFromStorage().map(t => t.content)).toEqual(["Q cancel", "Good old answer"]);
    expect(savedSessionsFromStorage()[0]?.history.map(t => t.content)).toEqual(["Q cancel", "Good old answer"]);
  });

  test("failing Regenerate leaves the old answer on screen and in saved chats, and Retry replaces it only on full result", async () => {
    await mount();
    await askAndFinish("Q fail", "Solid answer");

    await clickButton("Regenerate", b => b.getAttribute("aria-label") === "Regenerate response");
    const regenStream = server.streams[server.streams.length - 1]!;
    await act(async () => {
      regenStream.send(tokenEvent("broken partial"));
      regenStream.fail(new TypeError("upstream timeout"));
    });
    await settle();

    expect(queryPanelText()).toContain("Solid answer");
    expect(queryPanelText()).toContain("Answer interrupted");
    expect(chatHistoryFromStorage().map(t => t.content)).toEqual(["Q fail", "Solid answer"]);
    expect(savedSessionsFromStorage()[0]?.history.map(t => t.content)).toEqual(["Q fail", "Solid answer"]);

    // Retrying still keeps Solid answer until the full result arrives.
    await clickButton("Retry", b => b.textContent?.trim() === "Retry");
    const retryStream = server.streams[server.streams.length - 1]!;
    await act(async () => {
      retryStream.send(tokenEvent("streaming replacement"));
    });
    await settle();

    expect(savedSessionsFromStorage()[0]?.history.map(t => t.content)).toEqual(["Q fail", "Solid answer"]);

    await act(async () => {
      retryStream.send(resultEvent("Brand new full answer"));
      retryStream.close();
    });
    await settle();

    expect(queryPanelText()).toContain("Brand new full answer");
    expect(queryPanelText()).not.toContain("Solid answer");
    expect(chatHistoryFromStorage().map(t => t.content)).toEqual(["Q fail", "Brand new full answer"]);
    expect(savedSessionsFromStorage()[0]?.history.map(t => t.content)).toEqual(["Q fail", "Brand new full answer"]);
  });

  test("Regenerate cut off by a reload or by opening another chat leaves the old answer intact", async () => {
    await mount();
    await askAndFinish("Chat B", "Answer B");
    await clickSidebarNewChat();
    await askAndFinish("Chat A", "Old Answer A");

    await clickButton("Regenerate", b => b.getAttribute("aria-label") === "Regenerate response");
    const regenStream = server.streams[server.streams.length - 1]!;
    await act(async () => {
      regenStream.send(tokenEvent("incomplete A"));
    });
    await settle();

    // Opening another chat while Regenerate is running leaves Old Answer A in saved chats.
    await openSession("Chat B");
    const savedA = savedSessionsFromStorage().find(s => s.title === "Chat A");
    expect(savedA?.history.map(t => t.content)).toEqual(["Chat A", "Old Answer A"]);

    // Switching back to Chat A still shows Old Answer A.
    await openSession("Chat A");
    expect(queryPanelText()).toContain("Old Answer A");

    // Reloading before Regenerate completes leaves Old Answer A on screen and in saved chats.
    await reload();
    expect(queryPanelText()).toContain("Old Answer A");
    expect(chatHistoryFromStorage().map(t => t.content)).toEqual(["Chat A", "Old Answer A"]);
    expect(savedSessionsFromStorage().find(s => s.title === "Chat A")?.history.map(t => t.content)).toEqual([
      "Chat A",
      "Old Answer A",
    ]);
  });
});

describe("Picked documents survive reload and handle missing documents (T02-V12, T02-V14)", () => {
  test("picked documents survive reload and a question asked before the list loads sends them", async () => {
    await mount();
    await pickDocumentInTray("d1.txt");
    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d1"]');

    // Hold GET /documents across reload.
    const docsGate = deferred();
    server.docsGate = docsGate.promise;
    await reload();

    // Before the document list loads, picked docs remain stored and are sent with questions.
    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d1"]');
    expect(scopePillButton().textContent).toContain("1 selected");

    const earlyStream = await startAsk("early question");
    expect(earlyStream.body.document_ids).toEqual(["d1"]);
    await act(async () => {
      earlyStream.send(resultEvent("early answer"));
      earlyStream.close();
    });
    await settle();

    // Now let GET /documents finish with d1 still present.
    docsGate.resolve();
    server.docsGate = undefined;
    await settle();

    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d1"]');
    const afterLoad = await startAsk("after load");
    expect(afterLoad.body.document_ids).toEqual(["d1"]);
    await act(async () => {
      afterLoad.send(resultEvent("after answer"));
      afterLoad.close();
    });
    await settle();
  });

  test("a failed document list load clears nothing", async () => {
    localStorage.setItem("jr-autorag-selected-docs", JSON.stringify(["d1"]));
    server.docsStatus = 500;
    await mount();

    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d1"]');
    expect(scopePillButton().textContent).toContain("1 selected");

    const stream = await startAsk("question during docs outage");
    expect(stream.body.document_ids).toEqual(["d1"]);
    await act(async () => {
      stream.send(resultEvent("scoped answer"));
      stream.close();
    });
    await settle();
  });

  test("missing picked documents are dropped, and if none remain the app blocks silent all-doc search and lets the user choose", async () => {
    // Part 1: two picked, one gone -> drop only the gone one and keep the other.
    localStorage.setItem("jr-autorag-selected-docs", JSON.stringify(["d1", "d2"]));
    server.docs = [makeDoc("d2")];
    await mount();

    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d2"]');
    const partialStream = await startAsk("partial scope question");
    expect(partialStream.body.document_ids).toEqual(["d2"]);
    await act(async () => {
      partialStream.send(resultEvent("d2 only"));
      partialStream.close();
    });
    await settle();

    // Part 2: all picked documents are gone after reload.
    server.docs = [makeDoc("d3")];
    await reload();

    expect(queryPanelText()).toMatch(/gone|no longer/i);
    await reload();
    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d2"]');
    expect(queryPanelText()).toMatch(/gone|no longer/i);

    // Asking must be blocked rather than silently searching all documents.
    await typeQuestion("should not silently search all");
    const askBtn = findButton(b => b.getAttribute("aria-label") === "Ask grounded question");
    expect(askBtn?.disabled).toBe(true);
    const bodiesBefore = server.queryBodies.length;
    await act(async () => {
      composer().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle();
    expect(server.queryBodies.length).toBe(bodiesBefore);

    // User can choose another document directly from the missing-picked-documents alert.
    await clickButton("Choose documents", b => b.textContent?.trim() === "Choose documents");
    const label = [...container.querySelectorAll("#tabpanel-query label")].find(el =>
      el.textContent?.includes("d3.txt"),
    ) as HTMLElement | undefined;
    expect(label).toBeTruthy();
    await act(async () => {
      (label!.querySelector('input[type="checkbox"]') as HTMLInputElement).click();
    });
    await settle();
    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d3"]');
    const pickedReplacement = await startAsk("question on d3");
    expect(pickedReplacement.body.document_ids).toEqual(["d3"]);
    await act(async () => {
      pickedReplacement.send(resultEvent("d3 answer"));
      pickedReplacement.close();
    });
    await settle();

    // Part 3: d3 is also removed on reload, and user chooses to search all documents explicitly.
    server.docs = [makeDoc("d4")];
    await reload();
    expect(queryPanelText()).toMatch(/gone|no longer/i);

    await clickButton("Search all documents", b => b.textContent?.trim() === "Search all documents");
    const allStream = await startAsk("explicit all docs");
    expect("document_ids" in allStream.body).toBe(false);
    await act(async () => {
      allStream.send(resultEvent("all docs answer"));
      allStream.close();
    });
    await settle();
  });
});

describe("Browser storage written by the present version", () => {
  test("opens saved chats and picked documents written by the present version without data loss", async () => {
    localStorage.setItem(
      "chatHistory",
      JSON.stringify([
        { role: "user", content: "Legacy question" },
        { role: "assistant", content: "Legacy answer" },
      ]),
    );
    localStorage.setItem(
      "savedSessions",
      JSON.stringify([
        {
          id: "legacy-session-1",
          title: "Legacy question",
          history: [
            { role: "user", content: "Legacy question" },
            { role: "assistant", content: "Legacy answer" },
          ],
          queryResult: {
            answer: "Legacy answer",
            chunks: [],
            sources: [],
            trace_id: "trace-legacy",
            metrics: {},
            steps: [],
          },
          createdAt: "2026-12-20T12:00:00.000Z",
        },
      ]),
    );
    localStorage.setItem("jr-autorag-selected-docs", JSON.stringify(["d1"]));

    await mount();

    expect(queryPanelText()).toContain("Legacy answer");
    expect(localStorage.getItem("jr-autorag-selected-docs")).toBe('["d1"]');

    // Open the legacy session from History, regenerate, and cancel -> legacy answer survives.
    await openSession("Legacy question");
    await clickButton("Regenerate", b => b.getAttribute("aria-label") === "Regenerate response");
    await clickButton("Cancel", b => b.textContent?.trim() === "Cancel");

    expect(queryPanelText()).toContain("Legacy answer");
    expect(savedSessionsFromStorage()[0]?.history.map(t => t.content)).toEqual([
      "Legacy question",
      "Legacy answer",
    ]);
  });
});
