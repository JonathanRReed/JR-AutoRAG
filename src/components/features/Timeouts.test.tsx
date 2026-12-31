import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, beforeEach, describe, expect, setDefaultTimeout, test } from "bun:test";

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

const { ToastProvider } = await import("@/components/ui/toast");
const { WatchedFoldersCard } = await import("@/components/features/WatchedFoldersCard");
const { QualityCockpit } = await import("@/components/features/QualityCockpit");
const { EnterpriseStatusPanel } = await import("@/components/features/EnterpriseStatusPanel");
const { DocumentReaderDrawer } = await import("@/components/features/DocumentReaderDrawer");

type HeldTimer = { id: object; ms: number; fn: () => void; cleared: boolean };
type FakeCall = {
  method: string;
  path: string;
  aborted: () => boolean;
  done: boolean;
  reply: (status: number, body: unknown) => void;
};

const API = "http://127.0.0.1:9";
const realFetch = globalThis.fetch;
const realSetTimeout = globalThis.setTimeout;
const realClearTimeout = globalThis.clearTimeout;
const realSetInterval = globalThis.setInterval;
const realClearInterval = globalThis.clearInterval;
const realCreateObjectURL = URL.createObjectURL;
const realRevokeObjectURL = URL.revokeObjectURL;

let heldTimers: HeldTimer[] = [];
let calls: FakeCall[] = [];
let autoReply: (call: FakeCall) => [number, unknown] | null = () => null;
let box: HTMLElement;
let root: ReturnType<typeof createRoot> | null = null;

const makeResponse = (status: number, body: unknown) =>
  new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "Content-Type": typeof body === "string" ? "text/plain" : "application/json" },
  });

const settle = async () => {
  for (let i = 0; i < 6; i += 1) {
    await act(async () => {
      await new Promise(resolve => realSetTimeout(resolve, 0));
    });
  }
};

const mount = async (element: ReturnType<typeof createElement>) => {
  box = document.createElement("div");
  document.body.appendChild(box);
  root = createRoot(box);
  await act(async () => {
    root!.render(createElement(ToastProvider, null, element));
  });
  await settle();
};

const findButton = (label: string) =>
  [...box.querySelectorAll("button")].find(
    button => button.getAttribute("aria-label") === label || button.textContent?.trim() === label,
  ) as HTMLButtonElement | undefined;

const clickButton = async (label: string) => {
  const button = findButton(label);
  if (!button) throw new Error(`Button not found: ${label}`);
  if (button.disabled) throw new Error(`Button disabled: ${label}`);
  await act(async () => {
    button.click();
  });
  await settle();
};

const typeInput = async (ariaLabel: string, value: string) => {
  const element = box.querySelector(`input[aria-label="${ariaLabel}"]`) as HTMLInputElement;
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
  await act(async () => {
    setter.call(element, value);
    element.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await settle();
};

const fireTimers = async (ms: number) => {
  const matching = heldTimers.filter(timer => !timer.cleared && timer.ms === ms);
  if (matching.length === 0) {
    throw new Error(`No active timer for ${ms}ms (active: ${heldTimers.filter(t => !t.cleared).map(t => t.ms).join(",")})`);
  }
  await act(async () => {
    for (const timer of matching) {
      timer.cleared = true;
      timer.fn();
    }
  });
  await settle();
};

const alerts = () => [...box.querySelectorAll('[role="alert"]')].map(node => node.textContent ?? "");

const watcherStatus = (dirs: string[]) => ({
  enabled: dirs.length > 0,
  running: true,
  healthy: true,
  watch_dirs: dirs,
  interval_seconds: 5,
  recursive: false,
  tracked_files: dirs.length,
  pending_stable_files: 0,
  dead_letter_count: 0,
  dead_letter_files: [],
  roots: dirs.map(path => ({ path, status: "ok" })),
});

beforeEach(() => {
  heldTimers = [];
  calls = [];
  autoReply = () => null;
  localStorage.clear();
  sessionStorage.clear();
  URL.createObjectURL = (() => "blob:test") as typeof URL.createObjectURL;
  URL.revokeObjectURL = () => {};

  globalThis.setTimeout = ((fn: (...args: unknown[]) => void, ms?: number, ...args: unknown[]) => {
    if (typeof ms === "number" && ms >= 5_000) {
      const entry: HeldTimer = { id: {}, ms, fn: () => fn(...args), cleared: false };
      heldTimers.push(entry);
      return entry.id as unknown as ReturnType<typeof setTimeout>;
    }
    return realSetTimeout(() => fn(...args), ms);
  }) as typeof setTimeout;

  globalThis.clearTimeout = ((id: unknown) => {
    const found = heldTimers.find(timer => timer.id === id);
    if (found) {
      found.cleared = true;
      return;
    }
    realClearTimeout(id as ReturnType<typeof setTimeout>);
  }) as typeof clearTimeout;

  globalThis.setInterval = ((_fn: () => void, _ms?: number) => ({} as unknown as ReturnType<typeof setInterval>)) as typeof setInterval;
  globalThis.clearInterval = (() => {}) as typeof clearInterval;

  globalThis.fetch = ((input: RequestInfo | URL, init: RequestInit = {}) =>
    new Promise<Response>((resolve, reject) => {
      const url = new URL(String(input), location.href);
      const signal = init.signal ?? undefined;
      const call: FakeCall = {
        method: (init.method ?? "GET").toUpperCase(),
        path: url.pathname + url.search,
        done: false,
        aborted: () => Boolean(signal?.aborted),
        reply: (status: number, body: unknown) => {
          if (call.done) return;
          call.done = true;
          resolve(makeResponse(status, body));
        },
      };
      const abort = () => {
        if (call.done) return;
        call.done = true;
        reject(new DOMException("Aborted", "AbortError"));
      };
      if (signal?.aborted) {
        abort();
        return;
      }
      signal?.addEventListener("abort", abort, { once: true });
      calls.push(call);
      const immediate = autoReply(call);
      if (immediate) call.reply(immediate[0], immediate[1]);
    })) as typeof fetch;
});

afterEach(async () => {
  if (root) {
    await act(async () => root!.unmount());
    root = null;
  }
  box?.remove();
  globalThis.fetch = realFetch;
  globalThis.setTimeout = realSetTimeout;
  globalThis.clearTimeout = realClearTimeout;
  globalThis.setInterval = realSetInterval;
  globalThis.clearInterval = realClearInterval;
  URL.createObjectURL = realCreateObjectURL;
  URL.revokeObjectURL = realRevokeObjectURL;
  performance.clearMarks();
  performance.clearMeasures();
});

afterAll(async () => {
  await GlobalRegistrator.unregister();
});

describe("T01-V1 / T04-V1: WatchedFoldersCard timeouts", () => {
  test("initial load timeout stops loading text and explains what happened", async () => {
    await mount(createElement(WatchedFoldersCard, { baseUrl: API }));
    expect(box.textContent).toContain("Checking watched folders...");

    await fireTimers(6_000);

    expect(box.textContent).not.toContain("Checking watched folders...");
    expect(alerts().join(" ")).toContain("server may still be working");
  });

  test("a slow list says so only until it arrives, and never hides what a scan said", async () => {
    await mount(createElement(WatchedFoldersCard, { baseUrl: API }));
    await fireTimers(6_000);
    expect(alerts().join(" ")).toContain("Loading watched folders took too long");
    await act(async () => {
      root!.render(createElement(ToastProvider, null, createElement(WatchedFoldersCard, { baseUrl: API, streamWatchers: watcherStatus(["/a"]) })));
    });
    await settle();
    expect(alerts().join(" ")).not.toContain("Loading watched folders took too long");

    await clickButton("Scan now");
    await fireTimers(15_000);
    await fireTimers(6_000); // reading the list again takes too long as well
    expect(alerts().join(" ")).toContain("still be scanning");
  });

  test("the note about a slow list goes away when the list comes back with a scan", async () => {
    await mount(createElement(WatchedFoldersCard, { baseUrl: API }));
    await fireTimers(6_000);
    expect(alerts().join(" ")).toContain("Loading watched folders took too long");
    await clickButton("Scan now");
    calls.at(-1)!.reply(200, watcherStatus(["/a"]));
    await settle();
    expect(alerts().join(" ")).not.toContain("Loading watched folders took too long");
  });

  test("scan, add, remove, and save timeouts free their buttons, explain why, and re-read status", async () => {
    await mount(createElement(WatchedFoldersCard, { baseUrl: API }));
    calls[0]!.reply(200, watcherStatus(["/a", "/b"]));
    await settle();

    // Scan timeout (15s)
    const beforeScanGets = calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length;
    await clickButton("Scan now");
    expect(findButton("Scanning...")?.disabled).toBe(true);
    await fireTimers(15_000);
    expect(findButton("Scan now")?.disabled).toBe(false);
    expect(alerts().join(" ")).toContain("still be scanning");
    expect(calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length).toBeGreaterThan(beforeScanGets);
    calls.at(-1)!.reply(200, watcherStatus(["/a", "/b"]));
    await settle();

    // Add folder timeout (10s)
    const beforeAddGets = calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length;
    await typeInput("Local folder path", "/c");
    await clickButton("Add folder");
    expect(findButton("Add folder")?.disabled).toBe(true);
    await fireTimers(10_000);
    expect(findButton("Add folder")?.disabled).toBe(false);
    expect(alerts().join(" ")).toContain("server may still be working");
    expect(calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length).toBeGreaterThan(beforeAddGets);
    calls.at(-1)!.reply(200, watcherStatus(["/a", "/b"]));
    await settle();

    // Remove folder timeout (10s) frees all Remove buttons and re-reads state
    const beforeRemoveGets = calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length;
    await clickButton("Remove watched folder /a");
    await fireTimers(10_000);
    expect(alerts().join(" ")).toContain("server may still be working");
    expect(calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length).toBeGreaterThan(beforeRemoveGets);
    calls.at(-1)!.reply(200, watcherStatus(["/a", "/b"]));
    await settle();

    const deletesBeforeSecond = calls.filter(c => c.method === "DELETE").length;
    await clickButton("Remove watched folder /b");
    expect(calls.filter(c => c.method === "DELETE").length).toBe(deletesBeforeSecond + 1);
    calls.at(-1)!.reply(200, watcherStatus(["/a"]));
    await settle();

    // Save settings timeout (10s)
    const beforeSaveGets = calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length;
    await clickButton("Watcher settings");
    await clickButton("Save settings");
    expect(findButton("Saving...")?.disabled).toBe(true);
    await fireTimers(10_000);
    expect(findButton("Save settings")?.disabled).toBe(false);
    expect(alerts().join(" ")).toContain("server may still be applying");
    expect(calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length).toBeGreaterThan(beforeSaveGets);
  });
});

describe("T06-V1, T06-V2, T06-V6, T06-V14, T07-V1: QualityCockpit timeouts", () => {
  const docs = [{ id: "d1", title: "Doc 1", text: "hello", metadata: { processing_status: "ready" } }];
  const metrics = {
    retrieval_metrics: { recall_at_k: 0.9, mrr: 0.9, ndcg: 0.9, citation_coverage: 0.95 },
    answer_metrics: { faithfulness: 0.95, completeness: 0.9, refusal_accuracy: 1, coherence: 0.9 },
  };
  const evalRun = {
    run_id: "r1",
    golden_set_name: "client_readiness",
    timestamp: "2026-12-24T00:00:00Z",
    duration_ms: 10,
    report_sha256: "abcdef1234567890",
    ...metrics,
    audit: { golden_set: { name: "client_readiness", source_label_count: 1, tag_counts: {} } },
  };
  const experiment = {
    id: "e1",
    created_at: "2026-12-24T00:00:00Z",
    trials: [
      { ranking: { fusion_mode: "rrf", dense_weight: 0.5 }, tuning_ranks: [2], validation_ranks: [2] },
      { ranking: { fusion_mode: "rrf", dense_weight: 0.7 }, tuning_ranks: [1], validation_ranks: [1] },
    ],
    finalist: 1,
    eligible: true,
    config_snapshot: {},
    promoted_at: null,
    rolled_back_at: null,
  };
  const cockpitProps = {
    documents: docs,
    buildUrl: (path: string) => `${API}${path}`,
    buildHeaders: (extra?: HeadersInit) => new Headers(extra),
    onPresetPromoted: () => {},
  };

  test("Optimize shows the exam notice from the other view", async () => {
    const masking_note = "2 exam questions will reappear when you turn masking off.";
    autoReply = call => {
      if (call.path === "/exam") return [200, { masking_note }];
      if (call.path === "/config/recommendations") return [200, { recommendations: [] }];
      return [200, []];
    };
    await mount(createElement(QualityCockpit, cockpitProps));
    expect(document.body.textContent).toContain(masking_note);
  });

  test("refresh timeout frees Refresh and SearchOptimizer buttons and shows an alert even when only one GET hangs", async () => {
    autoReply = call => {
      if (call.path === "/experiments") return [200, [experiment]];
      if (call.path === "/evaluation/runs") return [200, [evalRun]];
      return null; // /config/recommendations hangs
    };

    await mount(createElement(QualityCockpit, cockpitProps));
    expect(findButton("Refreshing")?.disabled).toBe(true);

    await fireTimers(15_000);

    expect(findButton("Refresh")?.disabled).toBe(false);
    expect(findButton("Apply ranking")?.disabled).toBe(false);
    expect(alerts().join(" ")).toContain("server may still be working");
  });

  test("export report and document preview timeouts free buttons and show alerts", async () => {
    autoReply = call => {
      if (call.path === "/config/recommendations") return [200, { recommendations: [], document_count: 1, low_confidence_documents: 0 }];
      if (call.path === "/experiments") return [200, []];
      if (call.path === "/evaluation/runs") return [200, [evalRun]];
      return null;
    };

    await mount(createElement(QualityCockpit, cockpitProps));

    // Export timeout (T06-V6)
    await clickButton("Export");
    expect(findButton("Exporting")?.disabled).toBe(true);
    await fireTimers(15_000);
    expect(findButton("Export")?.disabled).toBe(false);
    expect(alerts().join(" ")).toContain("server may still be working");

    // Preview timeout (T06-V14)
    await clickButton("Preview");
    await fireTimers(15_000);
    expect(findButton("Preview")?.disabled).toBe(false);
    expect(alerts().join(" ")).toContain("server may still be working");
  });

  test("Client Readiness waits 900 seconds like the server and frees the button on timeout", async () => {
    autoReply = call => {
      if (call.path === "/config/recommendations") return [200, { recommendations: [], document_count: 1, low_confidence_documents: 0 }];
      if (call.path === "/experiments") return [200, []];
      if (call.path === "/evaluation/runs") return [200, []];
      if (call.path === "/evaluation/golden-sets/builtins") return [200, {}];
      return null; // /evaluation/batch/client_readiness hangs
    };

    await mount(createElement(QualityCockpit, cockpitProps));
    await clickButton("Run Client Readiness");
    expect(findButton("Running")?.disabled).toBe(true);

    // Must not use the old 120s timer; must wait 900s.
    expect(heldTimers.some(t => !t.cleared && t.ms === 120_000)).toBe(false);
    expect(heldTimers.some(t => !t.cleared && t.ms === 900_000)).toBe(true);

    await fireTimers(900_000);
    expect(findButton("Run Client Readiness")?.disabled).toBe(false);
    expect(alerts().join(" ")).toContain("server may still be working");
  });
});

describe("T08-V1: EnterpriseStatusPanel scan timeout", () => {
  test("Scan now timeout frees the button, explains the scan may continue, and re-reads watchers", async () => {
    autoReply = call => {
      if (call.path === "/api/artifacts/status") return [200, { graph_rag: { status: "ready" }, raptor: { status: "ready" }, corpus_version: "1" }];
      if (call.path === "/api/metrics/corpus/health") return [200, { overall_status: "healthy", stats: { document_count: 1, chunk_count: 2 } }];
      if (call.path === "/monitoring/watchers") return [200, watcherStatus(["/a"])];
      return null; // POST /monitoring/watchers/scan hangs
    };

    await mount(createElement(EnterpriseStatusPanel, { baseUrl: API, streamMode: "polling" }));
    const beforeGets = calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length;

    await clickButton("Scan now");
    expect(findButton("Scanning...")?.disabled).toBe(true);

    await fireTimers(10_000);

    expect(findButton("Scan now")?.disabled).toBe(false);
    expect(box.textContent).toContain("still be scanning");
    expect(calls.filter(c => c.method === "GET" && c.path === "/monitoring/watchers").length).toBeGreaterThan(beforeGets);
  });
});

describe("DocumentReaderDrawer passages", () => {
  test("a file that is still being read has no count yet", async () => {
    const drawer = (doc: object) =>
      createElement(DocumentReaderDrawer, {
        document: { id: "doc-1", title: "Handbook", text: "Text.", metadata: {}, ...doc },
        baseUrl: API, onClose: () => {}, onAskAboutDocument: () => {},
      });
    await mount(drawer({ metadata: { processing_status: "processing" }, chunk_count: null }));
    expect(box.textContent).toContain("still being read");
    expect(box.textContent).not.toContain("0 chunks");
    await mount(drawer({ metadata: { processing_status: "ready" }, chunk_count: 1 }));
    expect(box.textContent).toContain("1 chunk");
  });
});

describe("DocumentReaderDrawer preview", () => {
  test("is loaded again when what the server shows of the document changes", async () => {
    const doc = { id: "doc-1", title: "Handbook", text: "Call 214-555-0142.", metadata: { sender: "Ann" }, content_sha256: "a", chunk_count: 1 };
    const show = (document: object) =>
      act(async () => root!.render(createElement(DocumentReaderDrawer, { document: document as never, baseUrl: API, onClose: () => {}, onAskAboutDocument: () => {} })));
    const loads = () => calls.filter(call => call.path.endsWith("/preview")).length;
    await mount(createElement("div"));
    await show(doc);
    await show({ ...doc, metadata: { ...doc.metadata } });
    expect(loads()).toBe(1);
    await show({ ...doc, text: "Call ████████████." });
    expect(loads()).toBe(2);
    await show({ ...doc, text: "Call ████████████.", metadata: { sender: "███" } });
    expect(loads()).toBe(3);
  });
});

describe("T10-V1: DocumentReaderDrawer preview timeout", () => {
  test("preview timeout stops the loading spinner and says the server may still be working", async () => {
    const doc = { id: "doc-1", title: "Handbook", text: "Document body text.", metadata: {}, chunk_count: 1 };
    await mount(
      createElement(DocumentReaderDrawer, {
        document: doc,
        baseUrl: API,
        onClose: () => {},
        onAskAboutDocument: () => {},
      }),
    );
    expect(box.textContent).toContain("Loading parser details");

    await fireTimers(10_000);

    expect(box.textContent).not.toContain("Loading parser details");
    expect(box.textContent).toContain("server may still be working");
  });
});
