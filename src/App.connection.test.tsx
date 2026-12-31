import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, beforeEach, describe, expect, setDefaultTimeout, test } from "bun:test";
import { setAskEveryMsForTests } from "./lib/upload-reading";

// Full DOM lifecycle scenarios can exceed Bun's 5s unit-test default on CPU
// runners. Keep application deadlines short and asserted inside each test.
setDefaultTimeout(15_000);

const UI_ORIGIN = "http://localhost:3000";
GlobalRegistrator.register({ url: `${UI_ORIGIN}/` });
// These tests exercise transport ownership, not animation choreography. Honor
// the real reduced-motion accessibility path so recurring typing animations
// cannot keep React act() work alive across unrelated network-race assertions.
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
// React enables optional component profiling when console.timeStamp exists.
// In Bun it serializes tens of thousands of native performance entries per
// scenario, unrelated to transport behavior. Import the renderer without that
// capability, then restore the console immediately. State/effects/act stay real.
const { createRoot } = await (async () => {
  const timeStamp = console.timeStamp;
  try {
    console.timeStamp = undefined as unknown as typeof console.timeStamp;
    return await import("react-dom/client");
  } finally {
    console.timeStamp = timeStamp;
  }
})();
const appModule = await import("./App");
const { App } = appModule;
const setConnectionCheckTimeoutMsForTests =
  appModule.setConnectionCheckTimeoutMsForTests ?? ((_: number | null) => {});
// Status text is not rendered; this observer records every status write.
const observeStatusForTests =
  (appModule as { observeStatusForTests?: (observer: ((status: string) => void) | null) => void })
    .observeStatusForTests ?? ((_: ((status: string) => void) | null) => {});
const { ToastProvider } = await import("@/components/ui/toast");

// Synthetic values only. No real key or provider is ever contacted: every
// request goes to the fake fetch below and unknown origins fail like a dead host.
const ORIGIN_A = "http://127.0.0.1:8000";
const ORIGIN_B = "http://api-b.test:9000";
const GOOD_KEY = "synthetic-good-key";
const WRONG_KEY = "synthetic-wrong-key";
const READ_KEY = "synthetic-read-only-key";

type Logged = { method: string; origin: string; path: string; key: string | null; signal?: AbortSignal };
// A gate holds every request to its path until the test settles it. Like a real
// fetch, the fake refuses a request whose signal is already aborted. It ignores
// an abort that happens mid-flight on purpose, so a late response still arrives
// after the app has moved on and the app's own guards are what get tested.
// `key` has every scope; `readKey` only "read", like api/app/core/security_middleware.py.
type Server = {
  health: number;
  unreachable?: boolean;
  key: string | null;
  readKey: string | null;
  provider: string;
  docs: unknown[];
  savedHistory?: boolean;
  // What DELETE /documents[/:id] says it could not remove yet.
  deleteLeaves?: string;
  // Documents the search model has yet to read.
  unread?: string[];
  // GET /documents/preparing. Left out, the server is an older one without that route.
  preparing?: unknown;
  gates: Record<string, Promise<unknown>>;
  // Paths whose gates ignore abort so a late body can still arrive after switch.
  ignoreGateAbort?: Record<string, true>;
  // Default is a minimal real posture body. Overrides empty and bad JSON bodies.
  postureMode?: "json" | "empty" | "malformed";
  postureBody?: unknown;
  // Headers OK; body stream errors when the probe signal aborts (body-read timeout).
  postureBodyRejectsOnAbort?: boolean;
  // Transport ignores AbortSignal entirely (does not reject on abort).
  ignoreAbort?: boolean;
  ignoreAbortDelayMs?: number;
  // Held /query/stream responses for connection-scoping tests.
  streamGate?: Promise<unknown>;
  streamIgnoreAbort?: boolean;
  streamEvents?: Array<Record<string, unknown>>;
  // Bodies of POST /query/stream, recorded when set.
  queryBodies?: Array<Record<string, unknown>>;
  // Pushable SSE body for cancel / ownership races. When set, /query/stream
  // returns this live stream instead of a one-shot events payload.
  liveStream?: boolean;
  cancelGate?: Promise<unknown>;
  cancelStatus?: number;
  cancelIgnoreAbort?: boolean;
  // Held DELETE /documents[/:id]. Ignores abort like a server mid-write.
  deleteGate?: Promise<unknown>;
  deleteStatus?: number;
  // Body for GET /providers/local (default []).
  localProviders?: unknown[];
  // PUT /documents/:id/trust. Status defaults to 200; bodies are recorded.
  trustStatus?: number;
  trustUpdates?: Array<{ id: string; body: unknown }>;
  // File names this server accepted on POST /documents/upload, in order.
  uploads?: string[];
  uploadSync?: (FormDataEntryValue | null)[];
  textSync?: boolean;
  // Per-file-name hold on POST /documents/upload. Ignores abort like a server mid-write.
  uploadGates?: Record<string, Promise<unknown>>;
  // Files read in the background: what GET /documents/reading/:name answers, the last one from then on. null is a lost answer.
  uploadReading?: Record<string, Array<Record<string, unknown> | null>>;
  saveError?: string;
  // Saved data_policy (defaults to the API's). PUT /config bodies are recorded.
  dataPolicy?: Record<string, unknown>;
  configPuts?: Array<Record<string, unknown>>;
  // AUTORAG_PII_REDACT on the server: turns redaction on, cannot turn it off.
  redactEnv?: boolean;
  // An API whose GET /config/policy does not report pii_redaction.
  policyWithoutRedactionState?: boolean;
  // Reports redaction active with the saved setting off and no override, as a read that predates a save would.
  redactActiveAnyway?: boolean;
};
type LiveStreamHandle = {
  push: (events: Array<Record<string, unknown>>) => void;
  close: () => void;
  error: (reason: unknown) => void;
};
let liveStreams: LiveStreamHandle[] = [];
let providerCredentialLog: Array<{origin:string;key:string}> = [];
const ADMIN_PATHS = ["/config", "/config/policy", "/monitoring/traces", "/providers/local"];

// api/app/schemas/config.py ClientDataPolicy defaults.
const DEFAULT_DATA_POLICY = {
  classification: "client_confidential",
  storage_boundary: "client_owned",
  managed_cloud_hosting_allowed: false,
  external_model_calls_allowed: false,
  pii_redaction_required: true,
  show_original_pages: null as boolean | null,
  document_retention_days: 30,
  trace_retention_days: 14,
  report_export_mode: "redacted_by_default",
  client_handoff_required: true,
  operator_review_required: true,
};
const dataPolicyFor = (server: Server) => server.dataPolicy ?? DEFAULT_DATA_POLICY;
// Same resolution as api/app/core/pii_detector.py pii_redaction_state.
const redactionFor = (server: Server) => {
  const required = Boolean(dataPolicyFor(server).pii_redaction_required);
  const envEnabled = Boolean(server.redactEnv);
  const reason = required
    ? "required by data_policy.pii_redaction_required"
    : envEnabled
      ? "enabled by AUTORAG_PII_REDACT"
      : "not required by data_policy and AUTORAG_PII_REDACT is not set";
  return { required, env_enabled: envEnabled, active: required || envEnabled || Boolean(server.redactActiveAnyway), reason };
};
// Same resolution as api/app/core/local_first.py original_pages_state.
const originalPagesFor = (server: Server) => {
  const raw = dataPolicyFor(server).show_original_pages;
  const setting = typeof raw === "boolean" ? raw : null;
  const authRequired = server.key !== null;
  const forcedOff = Boolean(server.redactEnv);
  const allowed = forcedOff ? false : setting !== null ? setting : !authRequired;
  const reason = forcedOff
    ? "Original PDF pages are unavailable because AUTORAG_PII_REDACT is set on the server."
    : setting === false
      ? "Original PDF pages are turned off in settings."
      : setting === true
        ? "Original PDF pages are turned on in settings."
        : authRequired
          ? "Original PDF pages are off until enabled in settings because this server requires API keys."
          : "Original PDF pages are on by default on a local server.";
  return { allowed, setting, auth_required: authRequired, forced_off: forcedOff, reason };
};

const postureFor = (server: Server) =>
  server.postureBody ?? {
    level: "local_only",
    summary: "synthetic",
    settings: {
      auth_enabled: server.key !== null,
      api_keys_configured: server.key !== null,
      exposed_mode: false,
      rate_limit_enabled: true,
      allowed_origin_count: 1,
      wildcard_cors: false,
      docs_public: true,
      original_pages_allowed: originalPagesFor(server).allowed,
    },
    checks: [],
    recommendations: [],
  };

const waitGate = async (gate: Promise<unknown> | undefined, signal?: AbortSignal) => {
  if (!gate) return;
  if (!signal) {
    await gate;
    return;
  }
  await new Promise<void>((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("The operation was aborted.", "AbortError"));
      return;
    }
    const onAbort = () => {
      signal.removeEventListener("abort", onAbort);
      reject(new DOMException("The operation was aborted.", "AbortError"));
    };
    signal.addEventListener("abort", onAbort);
    gate.then(
      () => {
        signal.removeEventListener("abort", onAbort);
        resolve();
      },
      err => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
};

let serverA: Server;
let serverB: Server;
let log: Logged[];
const realFetch = globalThis.fetch;
const realSetInterval = globalThis.setInterval;
const realSetTimeout = globalThis.setTimeout;
const HEARTBEAT_MS = 20000;
let heartbeat: (() => void) | undefined;

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

const configFor = (provider: string) => ({
  profile: "Default",
  deployment_profile: "local",
  provider: { name: provider },
  provider_profiles: [],
  retrieval: {},
  ingest: {},
  backends: {},
  fallbacks: {},
});

const protectedBody = (path: string, server: Server) => {
  if (path === "/api/artifacts/status") return { corpus_version: server.provider, graph_rag_status: "ready", raptor_status: "ready" };
  if (path === "/providers/openrouter/status") return { available: server.provider === "Provider A" };
  if (path === "/providers/openrouter/models") return [];
  if (path === "/rag/audit/health") return { available: false };
  if (path === "/config/recommendations") return { document_count: server.provider === "Provider A" ? 99 : 2, recommendations: [], low_confidence_documents: 0 };
  if (server.savedHistory) {
    const originals = originalPagesFor(server).allowed || !redactionFor(server).active;
    if (path === "/monitoring/traces") return [{
      id: "one", prompt: originals ? "Call 214-555-0142" : "Call ████████████", answer: "OK", metrics: {}, steps: [],
    }];
    if (path === "/evaluation/runs") return [{
      run_id: "one", golden_set_name: "notes", timestamp: "2026-01-01", retrieval_metrics: {}, answer_metrics: {},
      report_sha256: originals ? "a1b2c3d4e5f6" : "b2c3d4e5f6a1",
    }];
  }
  if (path === "/experiments" || path === "/evaluation/runs") return [];
  if (path === "/evaluation/golden-sets/builtins") return {};
  if (path === "/config") return { ...configFor(server.provider), data_policy: dataPolicyFor(server) };
  if (path === "/config/policy") {
    const pii = redactionFor(server);
    const pages = originalPagesFor(server);
    return {
      deployment_profile: "local_only",
      data_policy: dataPolicyFor(server),
      guardrails: {
        pii_redaction_required: pii.required,
        pii_redaction_active: pii.active,
        show_original_pages: pages.allowed,
      },
      ...(server.policyWithoutRedactionState ? {} : { pii_redaction: pii, original_pages: pages }),
      backends: {},
      fallbacks: {},
    };
  }
  if (path === "/monitoring/cache") return {};
  if (path === "/security/posture") return postureFor(server);
  if (path === "/onboarding") {
    return {
      flow: { steps: [], current_step: 0, progress: 0, is_complete: false },
      demo_mode: false,
      demo_seeded: false,
      document_count: 0,
      demo_document_count: 0,
      sample_documents: [],
      example_queries: [],
    };
  }
  if (path === "/documents") return server.docs;
  if (path === "/providers/local") return server.localProviders ?? [];
  if (path === "/monitoring/traces") return [];
  return undefined;
};

const hangingBody = (signal: AbortSignal | undefined, honorAbort: boolean) => {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      if (!honorAbort) {
        return;
      }
      const boom = () => controller.error(new DOMException("The operation was aborted.", "AbortError"));
      if (signal?.aborted) {
        boom();
        return;
      }
      signal?.addEventListener("abort", boom, { once: true });
    },
  });
  return new Response(stream, { status: 200, headers: { "Content-Type": "application/json" } });
};

const fakeFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  // A URL without a scheme resolves against the page, like a browser fetch.
  const url = new URL(String(input), location.href);
  const key = new Headers(init?.headers).get("X-API-Key");
  const providerKey = new Headers(init?.headers).get("x-openrouter-key");
  if (providerKey) providerCredentialLog.push({origin:url.origin,key:providerKey});
  const signal = init?.signal ?? undefined;
  log.push({ method: (init?.method ?? "GET").toUpperCase(), origin: url.origin, path: url.pathname, key, signal });
  // The UI server answers every unmatched path with index.html (src/index.ts "/*").
  if (url.origin === UI_ORIGIN) return new Response("<!doctype html>", { status: 200, headers: { "Content-Type": "text/html" } });
  const server = url.origin === ORIGIN_A ? serverA : url.origin === ORIGIN_B ? serverB : undefined;
  if (!server) throw new TypeError("Failed to fetch");

  const method = (init?.method ?? "GET").toUpperCase();
  const authFailure = () => {
    if (server.key !== null && key === null) return json(401, { detail: "API key required. Provide X-API-Key header." });
    if (server.key !== null && key !== server.key) return json(403, { detail: "Invalid API key or insufficient permissions." });
    return null;
  };
  if (method === "DELETE" && (url.pathname === "/documents" || url.pathname.startsWith("/documents/"))) {
    await waitGate(server.deleteGate);
    const denied = authFailure();
    if (denied) return denied;
    if (server.deleteStatus && server.deleteStatus >= 400) {
      return json(server.deleteStatus, { detail: "synthetic delete failure" });
    }
    if (url.pathname === "/documents") {
      server.docs = [];
    } else {
      const id = decodeURIComponent(url.pathname.slice("/documents/".length));
      server.docs = server.docs.filter(doc => (doc as { id: string }).id !== id);
    }
    return server.deleteLeaves ? json(200, { message: server.deleteLeaves }) : new Response(null, { status: 204 });
  }
  if (method === "PUT" && /^\/documents\/[^/]+\/trust$/.test(url.pathname)) {
    const denied = authFailure();
    if (denied) return denied;
    const id = decodeURIComponent(url.pathname.split("/")[2]!);
    const body = JSON.parse(String(init?.body ?? "{}")) as { trust_level?: string };
    server.trustUpdates = [...(server.trustUpdates ?? []), { id, body }];
    if (server.trustStatus && server.trustStatus >= 400) {
      return json(server.trustStatus, { detail: "synthetic trust failure" });
    }
    server.docs = server.docs.map(doc =>
      (doc as { id: string }).id === id ? { ...(doc as object), trust_level: body.trust_level } : doc,
    );
    return json(200, { document_id: id, title: id, trust_level: body.trust_level });
  }
  if (method === "POST" && url.pathname === "/documents/upload") {
    const file = (init?.body as FormData).get("file") as File;
    await waitGate(server.uploadGates?.[file.name]);
    const denied = authFailure();
    if (denied) return denied;
    if (file.name === "endless.pdf") return new Response("Request timed out. The file is still being read.", { status: 504 });
    server.uploads = [...(server.uploads ?? []), file.name];
    server.uploadSync = [...(server.uploadSync ?? []), (init?.body as FormData).get("sync")];
    if (server.uploadReading?.[file.name] && (init?.body as FormData).get("background") === "true") {
      return json(202, { upload_id: file.name, title: file.name, status: "reading" });
    }
    const id = `up-${file.name}`;
    const processing_status = server.unread?.includes(id) ? "searchable" : "ready";
    server.docs = [...server.docs, { id, title: file.name, text: "", metadata: { processing_status } }];
    return json(200, { document_id: id, title: file.name, chunk_count: 1 });
  }
  if (url.pathname === "/documents/unread") {
    const snapshot = json(200, server.unread ?? []);
    await waitGate(server.gates[url.pathname]);
    return snapshot;
  }
  if (url.pathname === "/documents/preparing" && server.preparing === "failing") return json(503, { detail: "Busy" });
  if (url.pathname === "/documents/preparing" && server.preparing) return json(200, server.preparing);
  if (url.pathname.startsWith("/documents/reading/")) {
    const name = decodeURIComponent(url.pathname.split("/")[3] ?? "");
    const answers = server.uploadReading?.[name] ?? [];
    const answer = answers.length > 1 ? answers.shift() : answers[0];
    if (!answer) throw new TypeError("synthetic lost answer");
    if (answer.status === "stored") {
      server.docs = [...server.docs, { id: answer.document_id, title: name, text: "", metadata: { processing_status: "ready" } }];
    }
    return json(200, { upload_id: name, title: name, ...answer });
  }
  if (method === "POST" && url.pathname === "/documents/text") {
    const denied = authFailure();
    if (denied) return denied;
    const body = JSON.parse(String(init?.body ?? "{}")) as { title?: string; sync?: boolean };
    server.textSync = body.sync;
    return json(200, { document_id: "doc-new", title: body.title ?? "Untitled", chunk_count: 1 });
  }

  if (server.ignoreAbort) {
    if (server.ignoreAbortDelayMs) {
      await new Promise<void>(resolve => setTimeout(resolve, server.ignoreAbortDelayMs));
    }
  } else {
    if (signal?.aborted && !server.ignoreGateAbort?.[url.pathname] && !(url.pathname === "/query/stream" && server.streamIgnoreAbort)) {
      throw new DOMException("The operation was aborted.", "AbortError");
    }
    if (url.pathname === "/query/stream") {
      await waitGate(server.streamGate, server.streamIgnoreAbort ? undefined : signal);
    } else {
      await waitGate(
        server.gates[url.pathname],
        server.ignoreGateAbort?.[url.pathname] ? undefined : signal,
      );
    }
  }

  if (url.pathname === "/healthz" && server.unreachable) throw new TypeError("Failed to fetch");
  if (url.pathname === "/healthz") return json(server.health, { status: server.health < 400 ? "ok" : "error" });
  if (url.pathname === "/security/posture") {
    if (server.postureBodyRejectsOnAbort) {
      return hangingBody(signal, true);
    }
    if (server.postureMode === "empty") {
      return new Response("", { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (server.postureMode === "malformed") {
      return new Response("{not-json", { status: 200, headers: { "Content-Type": "application/json" } });
    }
  }
  if (server.key !== null && key === null) return json(401, { detail: "API key required. Provide X-API-Key header." });
  const readOnly = key !== null && key === server.readKey && !ADMIN_PATHS.includes(url.pathname);
  if (server.key !== null && key !== server.key && !readOnly) return json(403, { detail: "Invalid API key or insufficient permissions." });
  if (url.pathname === "/query/cancel") {
    await waitGate(server.cancelGate, server.cancelIgnoreAbort ? undefined : signal);
    return json(server.cancelStatus ?? 200, { ok: true });
  }
  if (url.pathname === "/query/stream") {
    server.queryBodies?.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
    if (server.liveStream) {
      const encoder = new TextEncoder();
      let streamController!: ReadableStreamDefaultController<Uint8Array>;
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          streamController = controller;
        },
        cancel() {
          try {
            streamController.close();
          } catch {
            // already closed
          }
        },
      });
      const handle: LiveStreamHandle = {
        push(events) {
          for (const event of events) {
            streamController.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
          }
        },
        close() {
          try {
            streamController.close();
          } catch {
            // already closed
          }
        },
        error(reason) {
          try {
            streamController.error(reason);
          } catch {
            // already closed
          }
        },
      };
      liveStreams.push(handle);
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    const events = server.streamEvents ?? [
      { type: "stage", data: { name: "answering" } },
      {
        type: "result",
        data: {
          answer: "synthetic answer",
          chunks: [],
          sources: [],
          trace_id: "trace-synthetic",
          metrics: {},
          steps: [],
        },
      },
    ];
    const payload = events.map(event => `data: ${JSON.stringify(event)}\n\n`).join("");
    return new Response(payload, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  }
  if (method === "PUT" && url.pathname === "/config") {
    if (server.saveError) return json(409, { detail: server.saveError });
    const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    server.configPuts = [...(server.configPuts ?? []), body];
    if (body.data_policy) server.dataPolicy = body.data_policy as Record<string, unknown>;
    return json(200, body);
  }
  const body = protectedBody(url.pathname, server);
  return body === undefined ? json(404, { detail: "Not modeled by this test" }) : json(200, body);
}) as typeof fetch;

let container: HTMLElement;
let root: ReturnType<typeof createRoot> | null;

const settle = async () => {
  for (let i = 0; i < 8; i += 1) {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0));
    });
  }
};

const mount = async () => {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  await act(async () => {
    root!.render(createElement(ToastProvider, null, createElement(App)));
  });
  await settle();
};

const input = (label: string) => container.querySelector(`input[aria-label="${label}"]`) as HTMLInputElement;
const connectButton = () => input("API base URL").form!.querySelector('button[type="submit"]') as HTMLButtonElement;
const providerShown = () => container.querySelector('[aria-label="Current provider"]')?.textContent;
const documentCount = () => container.querySelector('[aria-label="Document count"]')?.textContent;

const type = async (label: string, value: string) => {
  const element = input(label);
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
  await act(async () => {
    setter.call(element, value);
    element.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await settle();
};

const clickConnect = async () => {
  await act(async () => {
    input("API base URL").form!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  });
  await settle();
};

const since = (mark: number) => log.slice(mark);

const toasts = () =>
  [...container.querySelectorAll('button[aria-label="Dismiss notification"]')].map(button =>
    [...button.parentElement!.querySelectorAll("p")].map(p => p.textContent).join(": "),
  );

const deferred = () => {
  let resolve!: () => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<void>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
};

const release = async (gate: { resolve: () => void }) => {
  gate.resolve();
  await settle();
};

// Fire one tick without awaiting it, so a tick held at a gate can stay pending.
const tickHeartbeat = async () => {
  await act(async () => {
    heartbeat!();
  });
  await settle();
};

// Advance the document poll without waiting three seconds or changing other timers.
const controlDocumentPoll = (every = 3000) => {
  let pending: (() => void) | undefined;
  globalThis.setTimeout = ((fn: (...args: unknown[]) => void, ms?: number, ...args: unknown[]) => {
    if (ms !== every) return realSetTimeout(() => fn(...args), ms);
    const timer = realSetTimeout(() => fn(...args), 60_000);
    pending = () => { clearTimeout(timer); fn(...args); };
    return timer;
  }) as typeof setTimeout;
  return async () => {
    const tick = pending;
    pending = undefined;
    expect(tick).toBeDefined();
    await act(async () => { tick!(); });
    await settle();
  };
};

const storeSessionKey = (key: string, origin = ORIGIN_A) => {
  sessionStorage.setItem("jr-autorag-api-key", key);
  sessionStorage.setItem("jr-autorag-api-key-origin", origin);
};

let statusLog: string[] = [];
const realConfirm = window.confirm;

beforeEach(() => {
  statusLog = [];
  observeStatusForTests(status => statusLog.push(status));
  window.confirm = () => true;
  sessionStorage.clear();
  localStorage.clear();
  log = [];
  liveStreams = [];
  providerCredentialLog = [];
  serverA = { health: 200, key: GOOD_KEY, readKey: null, provider: "Provider A", docs: [], gates: {} };
  serverB = { health: 200, key: GOOD_KEY, readKey: null, provider: "Provider B", docs: [], gates: {} };
  setConnectionCheckTimeoutMsForTests(null);
  globalThis.fetch = fakeFetch;
  heartbeat = undefined;
  globalThis.setInterval = ((handler: () => void, ms?: number) => {
    if (ms === HEARTBEAT_MS) heartbeat = handler;
    return realSetInterval(handler, ms);
  }) as typeof setInterval;
});

// React development builds record a measure for each component render/effect.
// Bun retains this native timeline outside its JS heap, so gc() alone cannot
// release it. Bound it to one scenario, just like the DOM root and fake fetch.
const clearRenderTimings = () => {
  performance.clearMarks();
  performance.clearMeasures();
};

afterEach(async () => {
  if (root) {
    await act(async () => root!.unmount());
    root = null;
  }
  container?.remove();
  setConnectionCheckTimeoutMsForTests(null);
  observeStatusForTests(null);
  window.confirm = realConfirm;
  globalThis.fetch = realFetch;
  globalThis.setInterval = realSetInterval;
  globalThis.setTimeout = realSetTimeout;
  clearRenderTimings();
  // Release detached DOM graphs between the large ownership scenarios.
  Bun.gc(true);
});

afterAll(async () => {
  await GlobalRegistrator.unregister();
});


const openTab = async (label: string) => {
  if ((label === "Metrics" || label === "Setup") && !container.querySelector('nav[aria-label="Advanced views"]')) await openTab("Settings");
  const button = [...container.querySelectorAll("button")].find(
    node => node.getAttribute("aria-label") === label || node.textContent?.trim() === label,
  ) as HTMLButtonElement | undefined;
  if (!button) throw new Error(`tab ${label} not found`);
  await act(async () => {
    button.click();
  });
  await settle();
  // ChatInterface is lazy; give the Suspense boundary a couple more turns.
  await settle();
};

const askQuestion = async (question: string) => {
  await openTab("Ask");
  const area = container.querySelector('textarea[aria-label="Ask a grounded question"]') as HTMLTextAreaElement;
  if (!area) throw new Error("question textarea missing");
  const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!;
  await act(async () => {
    setter.call(area, question);
    area.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await settle();
  const ask = container.querySelector('button[aria-label="Ask grounded question"]') as HTMLButtonElement;
  await act(async () => {
    ask.click();
  });
  await settle();
};

const clickCancel = async () => {
  const button = [...container.querySelectorAll("button")].find(node => node.textContent?.trim() === "Cancel") as
    | HTMLButtonElement
    | undefined;
  if (!button) throw new Error("Cancel button not found");
  await act(async () => {
    button.click();
  });
  await settle();
};

const resultEvent = (answer: string, traceId: string) => ({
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

const progressEvent = (traceId: string) => ({
  type: "progress",
  data: { stage: "answering", message: "working", trace_id: traceId },
});

describe("API connection lifecycle", () => {
  test("editing the URL does not contact the new origin until Connect", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    const mark = log.length;

    await type("API base URL", "http://api-b.te");
    await type("API base URL", ORIGIN_B);

    expect(since(mark).map(entry => entry.origin)).not.toContain(ORIGIN_B);
    expect(since(mark).map(entry => entry.origin)).not.toContain("http://api-b.te");
  });

  test("the stored key is not carried to a different origin", async () => {
    storeSessionKey(GOOD_KEY);
    serverB.key = null;
    await mount();

    await type("API base URL", ORIGIN_B);
    expect(input("API key").value).toBe("");
    const mark = log.length;
    await clickConnect();

    const toB = since(mark).filter(entry => entry.origin === ORIGIN_B);
    expect(toB.length).toBeGreaterThan(0);
    expect(toB.every(entry => entry.key === null)).toBe(true);
    expect(sessionStorage.getItem("jr-autorag-api-key")).toBeNull();
    expect(providerShown()).toBe("Provider B");
  });

  test("a failed Connect keeps the previous connection applied", async () => {
    storeSessionKey(GOOD_KEY);
    serverB.health = 500;
    await mount();

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    const mark = log.length;
    await clickConnect();

    expect(since(mark).filter(entry => entry.origin === ORIGIN_B).map(entry => entry.path)).toEqual(["/healthz"]);
    expect(since(mark).every(entry => entry.key === null)).toBe(true);
    expect(providerShown()).toBe("Provider A");
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
  });

  test("a session key saved for another origin is not reused on reload", async () => {
    storeSessionKey(GOOD_KEY, ORIGIN_B);
    await mount();

    expect(log.length).toBeGreaterThan(0);
    expect(log.every(entry => entry.key === null)).toBe(true);
    expect(input("API key").value).toBe("");
  });

  test("editing the key does not send it until Connect", async () => {
    storeSessionKey(WRONG_KEY);
    await mount();
    const mark = log.length;

    await type("API key", GOOD_KEY);

    expect(since(mark).some(entry => entry.key === GOOD_KEY)).toBe(false);
    expect(sessionStorage.getItem("jr-autorag-api-key")).toBe(WRONG_KEY);
  });

  test("protected data loads after the key is corrected and Connect is clicked", async () => {
    storeSessionKey(WRONG_KEY);
    await mount();
    expect(providerShown()).toBe("No provider selected");

    await type("API key", GOOD_KEY);
    const mark = log.length;
    await clickConnect();

    const protectedWithGoodKey = since(mark).filter(entry => entry.path === "/config" && entry.key === GOOD_KEY);
    expect(protectedWithGoodKey.length).toBeGreaterThan(0);
    expect(providerShown()).toBe("Provider A");
    expect(sessionStorage.getItem("jr-autorag-api-key")).toBe(GOOD_KEY);
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
  });

  test("unmount aborts in-flight protected requests and heartbeat checks", async () => {
    storeSessionKey(GOOD_KEY);
    // Hold both so the signals under test are still in flight at unmount.
    // checkConnection uses a linked local controller per probe; a completed
    // probe's signal is no longer aborted by the effect cleanup.
    serverA.gates["/config"] = new Promise<void>(() => {});
    serverA.gates["/healthz"] = new Promise<void>(() => {});
    await mount();
    const pending = log.filter(entry => entry.path === "/config");
    const heartbeats = log.filter(entry => entry.path === "/healthz");
    expect(pending.length).toBeGreaterThan(0);
    expect(heartbeats.length).toBeGreaterThan(0);

    await act(async () => root!.unmount());
    root = null;

    expect(pending.every(entry => entry.signal?.aborted === true)).toBe(true);
    expect(heartbeats.every(entry => entry.signal?.aborted === true)).toBe(true);
  });
});

describe("Connect attempts", () => {
  const startConnectToB = async (key: string) => {
    await type("API base URL", ORIGIN_B);
    await type("API key", key);
    const probe = deferred();
    serverB.gates["/healthz"] = probe.promise;
    await clickConnect();
    return probe;
  };

  test("a superseded Connect never applies, even when its probe answers last", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();

    const first = await startConnectToB(GOOD_KEY);
    const second = deferred();
    serverB.gates["/healthz"] = second.promise;
    await clickConnect();
    serverB.health = 500;
    await release(second);
    serverB.health = 200;
    await release(first);

    expect(providerShown()).toBe("Provider A");
    expect(connectButton().textContent).toBe("Connected");
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_B} returned HTTP 500 for /healthz. Still using ${ORIGIN_A}.`]);
  });

  test("unmount during a pending Connect aborts the probe and sends nothing more", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();

    const probe = await startConnectToB(GOOD_KEY);
    await act(async () => root!.unmount());
    root = null;
    await release(probe);

    const toB = log.filter(entry => entry.origin === ORIGIN_B);
    expect(toB.map(entry => [entry.path, entry.signal?.aborted])).toEqual([["/healthz", true]]);
  });

  test("editing the draft while Connect is pending cancels that attempt and keeps the newer draft", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();

    const probe = await startConnectToB(GOOD_KEY);
    expect(connectButton().textContent).toBe("Connecting");
    await type("API key", "synthetic-newer-draft");
    expect(connectButton().textContent).toBe("Connected");
    await release(probe);

    expect(input("API base URL").value).toBe(ORIGIN_B);
    expect(input("API key").value).toBe("synthetic-newer-draft");
    expect(providerShown()).toBe("Provider A");
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
    expect(toasts()).toEqual([]);
  });

  test("a late success from a replaced connection does not mark the current one connected", async () => {
    storeSessionKey(GOOD_KEY);
    const staleConfig = deferred();
    serverA.gates["/config"] = staleConfig.promise;
    await mount();

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");
    serverB.health = 503;
    await tickHeartbeat();
    expect(connectButton().textContent).toBe("Connect");
    await release(staleConfig);

    expect(connectButton().textContent).toBe("Connect");
    expect(providerShown()).toBe("Provider B");
  });

  test("a wrong key is not applied, the previous connection stays, and the failure names the attempt", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();

    await type("API base URL", ORIGIN_B);
    await type("API key", WRONG_KEY);
    await clickConnect();

    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider A");
    expect(sessionStorage.getItem("jr-autorag-api-key")).toBe(GOOD_KEY);
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
    expect(log.filter(entry => entry.origin === ORIGIN_B).map(entry => [entry.path, entry.key])).toEqual([
      ["/healthz", null],
      ["/security/posture", WRONG_KEY],
    ]);
    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_B} rejected the API key (HTTP 403). Still using ${ORIGIN_A}.`]);
  });

  test("a failed Connect says whether the API was unreachable, unhealthy, or rejected the key", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    const attempts = [
      { url: "http://dead.test:1", key: "", health: 200, reason: "is unreachable" },
      { url: ORIGIN_B, key: GOOD_KEY, health: 500, reason: "returned HTTP 500 for /healthz" },
      { url: ORIGIN_B, key: "", health: 200, reason: "rejected the API key (HTTP 401)" },
    ];

    for (const attempt of attempts) {
      serverB.health = attempt.health;
      await type("API base URL", attempt.url);
      await type("API key", attempt.key);
      await clickConnect();
      expect(toasts().at(-1)).toBe(`Connect failed: ${attempt.url} ${attempt.reason}. Still using ${ORIGIN_A}.`);
    }
    expect(connectButton().textContent).toBe("Connected");
  });

  test("a stored key the server rejects is not shown as connected", async () => {
    storeSessionKey(WRONG_KEY);
    await mount();

    expect(log.some(entry => entry.path === "/security/posture" && entry.key === WRONG_KEY)).toBe(true);
    expect(connectButton().textContent).toBe("Connect");
  });

  test("Connected follows the latest heartbeat, not data loaded earlier", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    expect(connectButton().textContent).toBe("Connected");

    serverA.health = 503;
    await tickHeartbeat();

    expect(connectButton().textContent).toBe("Connect");
    expect(providerShown()).toBe("Provider A");
  });

  test("an unhealthy API is not shown as connected even when its data loads", async () => {
    serverA.health = 500;
    serverA.key = null;
    await mount();

    expect(providerShown()).toBe("Provider A");
    expect(connectButton().textContent).toBe("Connect");
  });

  test("a failed retry of the current connection clears Connected", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    expect(connectButton().textContent).toBe("Connected");

    serverA.health = 503;
    await clickConnect();

    expect(connectButton().textContent).toBe("Connect");
    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_A} returned HTTP 503 for /healthz.`]);
  });
});

describe("API indicator", () => {
  const indicator = () => container.querySelector('[aria-label="API connection settings"]')?.textContent;

  test("the first check and a busy API are distinct from an outage", async () => {
    storeSessionKey(GOOD_KEY);
    const gate = deferred();
    serverA.gates["/healthz"] = gate.promise;
    await mount();
    expect(indicator()).toBe("Checking API");
    serverA.health = 503;
    await release(gate);
    await tickHeartbeat();
    expect(indicator()).toBe("API delayed");
    expect(connectButton().textContent).toBe("Connect");
    serverA.health = 200;
    await tickHeartbeat();
    expect(indicator()).toBe("API online");
  });

  test("only consecutive failed health connections show offline, and a reply resets them", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.unreachable = true;
    await mount();
    expect(indicator()).toBe("Retrying API");
    await tickHeartbeat();
    expect(indicator()).toBe("API offline");
    serverA.unreachable = false;
    await tickHeartbeat();
    expect(indicator()).toBe("API online");
    serverA.unreachable = true;
    await clickConnect();
    expect(indicator()).toBe("Retrying API");
    serverA.unreachable = false;
    serverA.key = WRONG_KEY;
    await tickHeartbeat();
    expect(indicator()).toBe("Check API");
    serverA.unreachable = true;
    await tickHeartbeat();
    expect(indicator()).toBe("Retrying API");
  });

  test("a slow response does not mean the API is offline", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    setConnectionCheckTimeoutMsForTests(20);
    serverA.gates["/healthz"] = new Promise<void>(() => {});
    await tickHeartbeat();
    await act(async () => { await Bun.sleep(40); });
    await settle();
    expect(indicator()).toBe("API delayed");
  });
});

describe("Status ordering", () => {
  // Each heartbeat tick and each Connect is a probe. Tests hold probes at
  // /healthz and release them out of order; the response is built on release.
  const holdHealth = (server: Server) => {
    const gate = deferred();
    server.gates["/healthz"] = gate.promise;
    return gate;
  };

  test.each([
    { older: 200, newer: 503, label: "Connect" },
    { older: 503, newer: 200, label: "Connected" },
  ])("an older heartbeat answering last ($older) does not overwrite a newer one ($newer)", async ({ older, newer, label }) => {
    storeSessionKey(GOOD_KEY);
    await mount();
    const first = holdHealth(serverA);
    await tickHeartbeat();
    const second = holdHealth(serverA);
    await tickHeartbeat();

    serverA.health = newer;
    await release(second);
    expect(connectButton().textContent).toBe(label);
    serverA.health = older;
    await release(first);

    expect(connectButton().textContent).toBe(label);
  });

  test("an older heartbeat success does not undo a failed retry of the same connection", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    const tick = holdHealth(serverA);
    await tickHeartbeat();

    delete serverA.gates["/healthz"];
    serverA.health = 503;
    await clickConnect();
    expect(connectButton().textContent).toBe("Connect");
    serverA.health = 200;
    await release(tick);

    expect(connectButton().textContent).toBe("Connect");
    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_A} returned HTTP 503 for /healthz.`]);
  });

  test("a retry that answers after a newer heartbeat does not overwrite it", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    const retry = holdHealth(serverA);
    await clickConnect();
    delete serverA.gates["/healthz"];
    await tickHeartbeat();
    expect(connectButton().textContent).toBe("Connecting");

    serverA.health = 503;
    await release(retry);

    expect(connectButton().textContent).toBe("Connected");
    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_A} returned HTTP 503 for /healthz.`]);
  });

  test("changing to a read-only key at the same URL hides admin config but still loads documents", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.readKey = READ_KEY;
    serverA.docs = [{ id: "doc-1", title: "Synthetic admin-era doc", text: "", metadata: {} }];
    await mount();
    expect(providerShown()).toBe("Provider A");
    expect(documentCount()).toBe("1");

    await type("API key", READ_KEY);
    await clickConnect();

    expect(connectButton().textContent).toBe("Connected");
    expect(sessionStorage.getItem("jr-autorag-api-key")).toBe(READ_KEY);
    expect(log.some(entry => entry.path === "/config" && entry.key === READ_KEY)).toBe(true);
    expect(log.some(entry => entry.path === "/documents" && entry.key === READ_KEY)).toBe(true);
    expect(providerShown()).toBe("No provider selected");
    // Read-scoped /documents must not be discarded when admin /config returns 403.
    expect(documentCount()).toBe("1");
  });

  test("a URL without http:// or https:// is refused, not reported as connected", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    const mark = log.length;

    await type("API base URL", "127.0.0.1:8000");
    await clickConnect();

    expect(since(mark).filter(entry => entry.origin === UI_ORIGIN).map(entry => entry.path)).toEqual([]);
    expect(toasts()).toEqual([`Connect failed: 127.0.0.1:8000 is not an http:// or https:// URL. Still using ${ORIGIN_A}.`]);
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider A");
  });
});

describe("Posture probe contract", () => {
  test("an absolute UI origin HTML 200 is not reported as connected", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.docs = [{ id: "doc-1", title: "Synthetic doc", text: "", metadata: {} }];
    await mount();
    expect(providerShown()).toBe("Provider A");
    expect(documentCount()).toBe("1");

    await type("API base URL", UI_ORIGIN);
    await type("API key", "synthetic-ui-key");
    await clickConnect();

    expect(toasts()).toEqual([
      `Connect failed: ${UI_ORIGIN} returned an unexpected response for /security/posture. Still using ${ORIGIN_A}.`,
    ]);
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider A");
    expect(documentCount()).toBe("1");
    expect(sessionStorage.getItem("jr-autorag-api-key")).toBe(GOOD_KEY);
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
  });

  test("malformed JSON from /security/posture is refused", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverB.postureMode = "malformed";

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();

    expect(toasts().at(-1)).toBe(
      `Connect failed: ${ORIGIN_B} returned an unexpected response for /security/posture. Still using ${ORIGIN_A}.`,
    );
    expect(providerShown()).toBe("Provider A");
  });

  test("incomplete posture JSON missing settings.auth_enabled is refused", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverB.postureBody = { level: "local_only", summary: "synthetic", settings: {}, checks: [] };

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();

    expect(toasts().at(-1)).toBe(
      `Connect failed: ${ORIGIN_B} returned an unexpected response for /security/posture. Still using ${ORIGIN_A}.`,
    );
    expect(providerShown()).toBe("Provider A");
  });

  test("auth-disabled posture (auth_enabled false) still connects", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverB.key = null;

    await type("API base URL", ORIGIN_B);
    await type("API key", "");
    await clickConnect();

    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
    expect(toasts()).toEqual([`Connected: ${ORIGIN_B}`]);
  });
});

describe("Connection check timeout", () => {
  const waitForTimeout = async (ms = 80) => {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, ms));
    });
    await settle();
  };

  test("a never-resolving /healthz probe times out Connect and keeps the previous connection", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.docs = [{ id: "doc-1", title: "Synthetic doc", text: "", metadata: {} }];
    await mount();
    // Keep the bound longer than clickConnect's settle loop so "Connecting" is
    // observable under slower toolchains (Bun 1.4.0) before the deadline fires.
    setConnectionCheckTimeoutMsForTests(200);
    serverB.gates["/healthz"] = new Promise(() => {});

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    // Still pending before the injectable timeout fires.
    expect(connectButton().textContent).toBe("Connecting");
    await waitForTimeout(280);

    expect(connectButton().textContent).toBe("Connected");
    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_B} timed out. Still using ${ORIGIN_A}.`]);
    expect(providerShown()).toBe("Provider A");
    expect(documentCount()).toBe("1");
    expect(log.filter(entry => entry.origin === ORIGIN_B).every(entry => entry.signal?.aborted === true)).toBe(true);
  });
});

describe("Connection check body-stream and abort-ignoring deadline", () => {
  const waitForTimeout = async (ms = 80) => {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, ms));
    });
    await settle();
  };

  test("a posture body still reading when the deadline fires is timed out, not unexpected response", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    setConnectionCheckTimeoutMsForTests(20);
    serverB.postureBodyRejectsOnAbort = true;

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    await waitForTimeout(60);

    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_B} timed out. Still using ${ORIGIN_A}.`]);
    expect(providerShown()).toBe("Provider A");
    expect(connectButton().textContent).toBe("Connected");
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
  });

  test("an abort-ignoring transport that answers after the deadline does not connect", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.docs = [{ id: "doc-1", title: "Synthetic doc", text: "", metadata: {} }];
    await mount();
    setConnectionCheckTimeoutMsForTests(20);
    serverB.ignoreAbort = true;
    serverB.ignoreAbortDelayMs = 46;

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    await waitForTimeout(30);
    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_B} timed out. Still using ${ORIGIN_A}.`]);
    expect(providerShown()).toBe("Provider A");

    // Late success arrives after the operation settled; must not apply the draft.
    await waitForTimeout(40);
    await settle();

    expect(toasts()).toEqual([`Connect failed: ${ORIGIN_B} timed out. Still using ${ORIGIN_A}.`]);
    expect(providerShown()).toBe("Provider A");
    expect(documentCount()).toBe("1");
    expect(sessionStorage.getItem("jr-autorag-api-key-origin")).toBe(ORIGIN_A);
    expect(connectButton().textContent).toBe("Connected");
  });

  test("a late abort-ignoring heartbeat success after timeout does not restore Connected", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    expect(connectButton().textContent).toBe("Connected");
    setConnectionCheckTimeoutMsForTests(20);
    serverA.ignoreAbort = true;
    serverA.ignoreAbortDelayMs = 46;

    await tickHeartbeat();
    await waitForTimeout(30);
    expect(connectButton().textContent).toBe("Connect");

    await waitForTimeout(40);
    await settle();
    expect(connectButton().textContent).toBe("Connect");
  });
});

describe("Status ownership and permission-scoped refresh", () => {
  test("a late successful query stream after a failed heartbeat does not restore Connected", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    expect(connectButton().textContent).toBe("Connected");

    serverA.health = 503;
    await tickHeartbeat();
    expect(connectButton().textContent).toBe("Connect");

    const stream = deferred();
    serverA.streamGate = stream.promise;
    await askQuestion("synthetic late stream question");
    expect(log.some(entry => entry.path === "/query/stream")).toBe(true);
    expect(connectButton().textContent).toBe("Connect");

    await release(stream);
    expect(connectButton().textContent).toBe("Connect");
    expect(container.textContent).toContain("synthetic answer");
  });

  test("an old query stream after a connection switch does not restore status or leak into the new connection", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.docs = [{ id: "doc-a", title: "Doc A", text: "", metadata: {} }];
    serverB.docs = [{ id: "doc-b", title: "Doc B", text: "", metadata: {} }];
    await mount();
    expect(documentCount()).toBe("1");

    const stream = deferred();
    serverA.streamGate = stream.promise;
    serverA.streamIgnoreAbort = true;
    await askQuestion("synthetic old-stream question");

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
    expect(documentCount()).toBe("1");

    serverA.streamEvents = [
      { type: "stage", data: { name: "answering" } },
      {
        type: "result",
        data: {
          answer: "stale answer from origin A",
          chunks: [],
          sources: [],
          trace_id: "trace-stale",
          metrics: {},
          steps: [],
        },
      },
    ];
    await release(stream);
    await settle();

    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
    expect(documentCount()).toBe("1");
    expect(container.textContent).not.toContain("stale answer from origin A");
    // refreshAll from the stale stream must not push origin A admin config back.
    expect(providerShown()).not.toBe("Provider A");
    expect(toasts().some(t => t.includes("Query interrupted"))).toBe(false);
    expect(container.textContent).not.toMatch(/Query failed:/);
  });

  test("a stale admin config reply after switching to read-only cannot reappear", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.readKey = READ_KEY;
    serverA.docs = [{ id: "doc-1", title: "Readable doc", text: "", metadata: {} }];
    const staleConfig = deferred();
    serverA.gates["/config"] = staleConfig.promise;
    serverA.ignoreGateAbort = { "/config": true };
    await mount();
    // Documents settle independently while admin config is held.
    expect(documentCount()).toBe("1");
    expect(providerShown()).toBe("No provider selected");

    await type("API key", READ_KEY);
    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("No provider selected");
    expect(documentCount()).toBe("1");

    serverA.provider = "Stale Admin Provider";
    await release(staleConfig);
    await settle();

    expect(providerShown()).toBe("No provider selected");
    expect(documentCount()).toBe("1");
    expect(connectButton().textContent).toBe("Connected");
  });

  test("ordinary heartbeat recovery still returns to Connected", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    expect(connectButton().textContent).toBe("Connected");

    serverA.health = 503;
    await tickHeartbeat();
    expect(connectButton().textContent).toBe("Connect");

    serverA.health = 200;
    await tickHeartbeat();
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider A");
  });
});

describe("Query ownership", () => {
  test("an old stream finalization after a newer same-connection query starts does not overwrite it", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    expect(connectButton().textContent).toBe("Connected");

    const first = deferred();
    serverA.streamGate = first.promise;
    serverA.streamIgnoreAbort = true;
    await askQuestion("first ownership question");
    expect(log.some(entry => entry.path === "/query/stream")).toBe(true);

    await clickCancel();
    expect(container.querySelector('button[aria-label="Ask grounded question"]')).toBeTruthy();

    serverA.streamGate = undefined;
    serverA.streamIgnoreAbort = false;
    serverA.streamEvents = [
      { type: "stage", data: { name: "answering" } },
      resultEvent("second query answer", "trace-second"),
    ];
    await askQuestion("second ownership question");
    await settle();
    expect(container.textContent).toContain("second query answer");

    serverA.streamEvents = [
      { type: "stage", data: { name: "answering" } },
      resultEvent("stale first query answer", "trace-first"),
    ];
    await release(first);
    await settle();

    expect(container.textContent).toContain("second query answer");
    expect(container.textContent).not.toContain("stale first query answer");
    expect(toasts().some(t => t.includes("Query interrupted"))).toBe(false);
    expect(container.querySelector('button[aria-label="Query running"]')).toBeNull();
  });

  test("cancel then an immediate same-connection query keeps the new stream", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.liveStream = true;
    await mount();

    await askQuestion("live cancel question");
    expect(liveStreams.length).toBe(1);
    liveStreams[0]!.push([progressEvent("trace-live-1"), { type: "stage", data: { name: "answering" } }]);
    await settle();
    expect(container.querySelector("button") && [...container.querySelectorAll("button")].some(b => b.textContent?.trim() === "Cancel")).toBe(true);

    await clickCancel();
    expect(log.some(entry => entry.path === "/query/cancel" && entry.origin === ORIGIN_A)).toBe(true);

    serverA.liveStream = false;
    serverA.streamEvents = [
      { type: "stage", data: { name: "answering" } },
      resultEvent("post-cancel answer", "trace-live-2"),
    ];
    await askQuestion("after cancel question");
    await settle();

    expect(container.textContent).toContain("post-cancel answer");
    expect(toasts().some(t => t.includes("Query cancelled"))).toBe(true);
    liveStreams[0]!.push([resultEvent("cancelled stream answer", "trace-live-1")]);
    liveStreams[0]!.close();
    await settle();
    expect(container.textContent).not.toContain("cancelled stream answer");
    expect(container.textContent).toContain("post-cancel answer");
  });

  test("a late cancel response does not clear a newer query", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.liveStream = true;
    const cancelHold = deferred();
    serverA.cancelGate = cancelHold.promise;
    serverA.cancelIgnoreAbort = true;
    await mount();

    await askQuestion("late cancel first");
    liveStreams[0]!.push([progressEvent("trace-late-1")]);
    await settle();

    await clickCancel();
    expect(log.some(entry => entry.path === "/query/cancel")).toBe(true);

    serverA.liveStream = false;
    serverA.streamEvents = [
      { type: "stage", data: { name: "answering" } },
      resultEvent("newer query after late cancel", "trace-late-2"),
    ];
    await askQuestion("late cancel second");
    await settle();
    expect(container.textContent).toContain("newer query after late cancel");
    expect(container.querySelector('button[aria-label="Query running"]')).toBeNull();

    // Begin a third in-flight query so a late cancel clear would be visible.
    serverA.liveStream = true;
    await askQuestion("late cancel third in flight");
    expect(liveStreams.length).toBeGreaterThanOrEqual(2);
    liveStreams[liveStreams.length - 1]!.push([progressEvent("trace-late-3"), { type: "stage", data: { name: "gatherer" } }]);
    await settle();
    expect(container.querySelector('button[aria-label="Query running"]')).toBeTruthy();
    expect(container.textContent).toMatch(/gatherer|Running|Streaming/i);

    await release(cancelHold);
    await settle();

    expect(container.querySelector('button[aria-label="Query running"]')).toBeTruthy();
    expect(container.textContent).toMatch(/gatherer|Running|Streaming/i);
  });

  test("cancel HTTP failure does not announce cancellation or clear a newer query", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.liveStream = true;
    const cancelHold = deferred();
    serverA.cancelGate = cancelHold.promise;
    serverA.cancelIgnoreAbort = true;
    serverA.cancelStatus = 500;
    await mount();

    await askQuestion("cancel failure first");
    liveStreams[0]!.push([progressEvent("trace-fail-1")]);
    await settle();
    await clickCancel();

    serverA.liveStream = false;
    serverA.streamEvents = [
      { type: "stage", data: { name: "answering" } },
      resultEvent("survives cancel failure", "trace-fail-2"),
    ];
    await askQuestion("cancel failure second");
    await settle();
    expect(container.textContent).toContain("survives cancel failure");

    await release(cancelHold);
    await settle();

    expect(toasts().some(t => t.includes("Query cancelled"))).toBe(false);
    expect(container.textContent).toContain("survives cancel failure");
    expect(toasts().some(t => t.includes("Cancel failed"))).toBe(false);
  });

  test("old stream rejection after URL/key switch does not toast Query interrupted", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    const stream = deferred();
    serverA.streamGate = stream.promise;
    serverA.streamIgnoreAbort = true;
    await askQuestion("switch reject question");

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");

    // The replaced stream's fetch rejects (network failure), not a late success.
    await act(async () => {
      stream.reject(new TypeError("Failed to fetch"));
    });
    await settle();

    expect(toasts().some(t => t.includes("Query interrupted"))).toBe(false);
    expect(container.textContent).not.toContain("Failed to fetch");
    expect(container.textContent).not.toMatch(/Query failed:/);
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
  });

  test("an old stream reader error after URL/key switch does not toast Query interrupted", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.liveStream = true;
    await mount();
    await askQuestion("switch reader error question");
    expect(liveStreams.length).toBe(1);
    liveStreams[0]!.push([{ type: "stage", data: { name: "answering" } }]);
    await settle();

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");

    liveStreams[0]!.error(new TypeError("network error while reading"));
    await settle();

    expect(toasts().some(t => t.includes("Query interrupted"))).toBe(false);
    expect(container.textContent).not.toContain("network error while reading");
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
  });
});

describe("Cancel across a connection switch", () => {
  // Ask on A, get a trace id, press Cancel while the cancel POST is held, then
  // apply B with no newer Ask. The held reply belongs to A and must stay silent.
  const cancelThenSwitch = async (cancelGate: Promise<unknown>) => {
    storeSessionKey(GOOD_KEY);
    serverA.liveStream = true;
    serverA.cancelGate = cancelGate;
    serverA.cancelIgnoreAbort = true;
    await mount();
    await askQuestion("cancel then switch");
    liveStreams[0]!.push([progressEvent("trace-switch-cancel")]);
    await settle();
    await clickCancel();
    expect(log.some(entry => entry.path === "/query/cancel" && entry.origin === ORIGIN_A)).toBe(true);

    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
  };

  const expectCurrentConnectionUntouched = () => {
    expect(toasts().some(t => /Query cancelled|Cancel failed|Stopped streaming/.test(t))).toBe(false);
    expect(container.textContent).not.toMatch(/Query cancelled|Cancel failed/);
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
  };

  test("a delayed cancel success after URL/key switch does not announce cancellation", async () => {
    const hold = deferred();
    await cancelThenSwitch(hold.promise);
    const toastsBefore = toasts().length;
    await release(hold);
    await settle();
    expectCurrentConnectionUntouched();
    expect(toasts().length).toBe(toastsBefore);
  });

  test("a delayed cancel HTTP failure after URL/key switch stays silent", async () => {
    const hold = deferred();
    serverA.cancelStatus = 500;
    await cancelThenSwitch(hold.promise);
    const toastsBefore = toasts().length;
    await release(hold);
    await settle();
    expectCurrentConnectionUntouched();
    expect(toasts().length).toBe(toastsBefore);
  });

  test("a delayed cancel network failure after URL/key switch stays silent", async () => {
    const hold = deferred();
    await cancelThenSwitch(hold.promise);
    const toastsBefore = toasts().length;
    await act(async () => {
      hold.reject(new TypeError("Failed to fetch"));
    });
    await settle();
    expectCurrentConnectionUntouched();
    expect(toasts().length).toBe(toastsBefore);
  });

  test("a cancel HTTP failure with no replacement tells the user it failed", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.liveStream = true;
    serverA.cancelStatus = 500;
    await mount();
    await askQuestion("cancel fails in place");
    liveStreams[0]!.push([progressEvent("trace-cancel-fails")]);
    await settle();
    await clickCancel();
    await settle();

    const failed = toasts().find(t => t.includes("Cancel failed"));
    expect(failed).toBeTruthy();
    expect(failed).not.toBe("Cancel failed");
    expect(toasts().some(t => t.includes("Query cancelled"))).toBe(false);
  });

  test("cancel before the server reports a trace says only local streaming stopped", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.liveStream = true;
    await mount();
    await askQuestion("cancel before trace");
    liveStreams[0]!.push([{ type: "stage", data: { name: "answering" } }]);
    await settle();
    await clickCancel();

    expect(log.some(entry => entry.path === "/query/cancel")).toBe(false);
    expect(toasts().some(t => t.includes("Stopped streaming") && t.includes("not asked to cancel"))).toBe(true);
    expect(toasts().some(t => t.includes("Query cancelled"))).toBe(false);
  });
});

describe("Operation identity across a connection switch", () => {
  // Every operation below starts on A, is held, and then A is replaced by B.
  // When A's operation finishes, nothing it does may land in B's UI, and its
  // follow-up work must keep using A's own transport or stop.
  const docsA = () => [{ id: "doc-a", title: "Doc A", text: "", metadata: { processing_status: "ready" } }];
  const docsB = () => [
    { id: "doc-b1", title: "Doc B1", text: "", metadata: { processing_status: "ready" } },
    { id: "doc-b2", title: "Doc B2", text: "", metadata: { processing_status: "ready" } },
  ];

  const documentsPanel = () => container.querySelector("#tabpanel-documents") as HTMLElement;
  const clickDocumentsButton = async (label: string) => {
    const button = [...documentsPanel().querySelectorAll("button")].find(
      node => node.textContent?.trim() === label,
    ) as HTMLButtonElement | undefined;
    if (!button) throw new Error(`documents button ${label} not found`);
    await act(async () => {
      button.click();
    });
    await settle();
  };

  const switchToB = async () => {
    await type("API base URL", ORIGIN_B);
    await type("API key", GOOD_KEY);
    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");
    expect(providerShown()).toBe("Provider B");
    expect(documentCount()).toBe("2");
  };

  type Snapshot = { toasts: string[]; status: number; requests: number };
  const snapshot = (): Snapshot => ({ toasts: toasts(), status: statusLog.length, requests: log.length });
  const expectBUntouchedSince = (before: Snapshot) => {
    expect(documentCount()).toBe("2");
    expect(providerShown()).toBe("Provider B");
    expect(connectButton().textContent).toBe("Connected");
    expect(toasts()).toEqual(before.toasts);
    expect(statusLog.slice(before.status)).toEqual([]);
    // A's late handler neither refreshed through A nor adopted B's transport.
    expect(since(before.requests).filter(entry => entry.path !== "/healthz" && entry.path !== "/security/posture")).toEqual([]);
  };

  const setup = async (docs: unknown[] = docsA()) => {
    storeSessionKey(GOOD_KEY);
    serverA.docs = docs;
    serverB.docs = docsB();
    await mount();
    await openTab("Library");
    expect(documentCount()).toBe(String(docs.length));
  };

  test("provider credentials entered for A are not reused on B", async () => {
    await setup();
    await openTab("Settings");
    await openTab("OpenRouter");
    await type("OpenRouter API key", "synthetic-provider-key-for-a");
    await switchToB();
    await openTab("OpenRouter");
    expect((container.querySelector("#openrouter-api-key") as HTMLInputElement).value).toBe("");
    expect(providerCredentialLog.filter(entry => entry.origin === ORIGIN_B)).toEqual([]);
  });

  // The tab's code loads on first use, which can take longer than one settle() on a busy machine.
  const readinessButton = async () => {
    for (let i = 0; i < 100; i++) {
      const found = [...container.querySelectorAll<HTMLButtonElement>("#tabpanel-quality button")]
        .find(node => node.textContent?.trim() === "Run Client Readiness");
      if (found) return found;
      await settle();
    }
    throw new Error("Run Client Readiness never appeared");
  };

  test("a same-connection retry allows the quality run to continue on A", async () => {
    await setup();
    await openTab("Optimize");
    const hold = deferred();
    serverA.gates["/evaluation/golden-sets/builtins"] = hold.promise;
    const button = await readinessButton();
    await act(async () => { button.click(); });
    await settle();
    await clickConnect();
    await release(hold);
    expect(log.some(entry => entry.origin === ORIGIN_A && entry.path === "/evaluation/batch/client_readiness")).toBe(true);
  });

  test("an old quality run cannot enqueue its next write after switching to B", async () => {
    await setup();
    await openTab("Optimize");
    const hold = deferred();
    serverA.gates["/evaluation/golden-sets/builtins"] = hold.promise;
    serverA.ignoreGateAbort = { "/evaluation/golden-sets/builtins": true };
    const button = await readinessButton();
    await act(async () => { button.click(); });
    await settle();
    await switchToB();
    const mark = log.length;
    await release(hold);
    expect(since(mark).filter(entry => entry.path === "/evaluation/batch/client_readiness")).toEqual([]);
  });

  test("late quality recommendations cannot restore A's corpus count under B", async () => {
    const hold = deferred();
    serverA.gates["/config/recommendations"] = hold.promise;
    serverA.ignoreGateAbort = { "/config/recommendations": true };
    await setup();
    await openTab("Optimize");
    await switchToB();
    await release(hold);
    expect(container.querySelector("#tabpanel-quality")?.textContent).not.toContain("99");
  });

  test("a late artifact status cannot replace B's corpus version", async () => {
    const hold = deferred();
    serverA.gates["/api/artifacts/status"] = hold.promise;
    serverA.ignoreGateAbort = { "/api/artifacts/status": true };
    await setup();
    await openTab("Metrics");
    await switchToB();
    await settle();
    expect(container.querySelector("#tabpanel-metrics")?.textContent).toContain("vProvider B");
    await release(hold);
    expect(container.querySelector("#tabpanel-metrics")?.textContent).toContain("vProvider B");
    expect(container.querySelector("#tabpanel-metrics")?.textContent).not.toContain("vProvider A");
  });

  test("an old provider status cannot start more requests after switching to B", async () => {
    const hold = deferred();
    serverA.gates["/providers/openrouter/status"] = hold.promise;
    serverA.ignoreGateAbort = { "/providers/openrouter/status": true };
    await setup();
    await openTab("Settings");
    await switchToB();
    const mark = log.length;
    await release(hold);
    expect(since(mark).filter(entry => entry.origin === ORIGIN_A && entry.path === "/providers/openrouter/models")).toEqual([]);
  });

  test("a late save on A cannot clear B's pending save indicator", async () => {
    await setup();
    await openTab("Settings");
    const saveButton = () => [...container.querySelectorAll("button")].find(
      node => /^(Save Configuration|Saving\.\.\.)$/.test(node.textContent?.trim() ?? ""),
    ) as HTMLButtonElement;
    const holdA = deferred();
    serverA.gates["/config"] = holdA.promise;
    serverA.ignoreGateAbort = { "/config": true };
    await act(async () => { saveButton().click(); });
    await settle();
    expect(saveButton().disabled).toBe(true);

    await switchToB();
    expect(saveButton().disabled).toBe(false);
    const holdB = deferred();
    serverB.gates["/config"] = holdB.promise;
    await act(async () => { saveButton().click(); });
    await settle();
    expect(saveButton().disabled).toBe(true);

    await release(holdA);
    expect(saveButton().textContent?.trim()).toBe("Saving...");
    expect(saveButton().disabled).toBe(true);
    await release(holdB);
    expect(saveButton().textContent?.trim()).toBe("Save Configuration");
    expect(saveButton().disabled).toBe(false);
  });

  test("a delete held on A and resolved after switching to B leaves B's documents, status and toasts unchanged", async () => {
    await setup();
    const hold = deferred();
    serverA.deleteGate = hold.promise;
    await clickDocumentsButton("Delete");
    expect(log.some(entry => entry.origin === ORIGIN_A && entry.path === "/documents/doc-a")).toBe(true);

    await switchToB();
    const before = snapshot();
    await release(hold);
    await settle();

    expect(serverA.docs).toEqual([]);
    expectBUntouchedSince(before);
    expect(toasts().some(t => t.includes("Document deleted"))).toBe(false);
  });

  test("a delete-all held on A and resolved after switching to B leaves B unchanged", async () => {
    await setup();
    const hold = deferred();
    serverA.deleteGate = hold.promise;
    await clickDocumentsButton("Delete All");
    expect(log.some(entry => entry.origin === ORIGIN_A && entry.path === "/documents")).toBe(true);

    await switchToB();
    const before = snapshot();
    await release(hold);
    await settle();

    expectBUntouchedSince(before);
    expect(toasts().some(t => t.includes("Knowledge base cleared"))).toBe(false);
  });

  test("a failed delete on A that answers after switching to B stays silent", async () => {
    await setup();
    const hold = deferred();
    serverA.deleteGate = hold.promise;
    serverA.deleteStatus = 500;
    await clickDocumentsButton("Delete");

    await switchToB();
    const before = snapshot();
    await release(hold);
    await settle();

    expectBUntouchedSince(before);
    expect(toasts().some(t => t.includes("Delete failed"))).toBe(false);
  });

  test("a document-ready poll started on A stops after switching to B", async () => {
    await setup();
    serverA.docs = [...docsA(), { id: "doc-new", title: "Getting Started", text: "", metadata: { processing_status: "ready" } }];
    const poll = deferred();
    serverA.gates["/documents"] = poll.promise;
    await clickDocumentsButton("Ingest Text");
    expect(log.some(entry => entry.origin === ORIGIN_A && entry.path === "/documents")).toBe(true);

    await switchToB();
    const before = snapshot();
    await release(poll);
    await settle();

    expectBUntouchedSince(before);
    expect(toasts().some(t => /Ingest queued|Ingest failed/.test(t))).toBe(false);
  });

  test("a local-provider scan held on A does not show A's runtimes under B", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.docs = docsA();
    serverB.docs = docsB();
    serverA.localProviders = [
      { kind: "ollama", name: "Ollama on A", base_url: "http://ollama-a.test:11434", models: ["synthetic-a"], running: [] },
    ];
    const scan = deferred();
    serverA.gates["/providers/local"] = scan.promise;
    serverA.ignoreGateAbort = { "/providers/local": true };
    await mount();
    await openTab("Settings");
    expect(log.some(entry => entry.origin === ORIGIN_A && entry.path === "/providers/local")).toBe(true);

    await switchToB();
    await settle();
    const before = snapshot();
    await release(scan);
    await settle();

    expect(container.textContent).not.toContain("Ollama on A");
    expect(statusLog.slice(before.status)).toEqual([]);
    expect(toasts()).toEqual(before.toasts);
    expect(documentCount()).toBe("2");
  });

  test("a delete says which files of the app are still on a disk that isn't connected", async () => {
    await setup();
    serverA.deleteLeaves = "The app's own files in artifacts couldn't be removed.";
    await clickDocumentsButton("Delete");
    await settle();
    expect(documentCount()).toBe("0");
    expect(toasts()).toContain("Document deleted: The app's own files in artifacts couldn't be removed.");
  });

  test("a same-connection delete still refreshes through A and announces the result", async () => {
    await setup();
    const mark = log.length;
    await clickDocumentsButton("Delete");
    await settle();

    expect(documentCount()).toBe("0");
    expect(toasts()).toContain("Document deleted: Doc A");
    expect(statusLog).toContain("Deleted Doc A");
    expect(statusLog[statusLog.length - 1]).toBe("API data loaded");
    const work = since(mark).filter(entry => entry.path.startsWith("/documents"));
    expect(work.map(entry => entry.path)).toEqual(["/documents/doc-a", "/documents", "/documents/reading"]);
    expect(work.every(entry => entry.origin === ORIGIN_A && entry.key === GOOD_KEY)).toBe(true);
  });

  test("marking a listed document verified confirms, sends PUT through the applied connection, and refreshes", async () => {
    const digest = "a".repeat(64);
    await setup(docsA().map(doc => ({ ...doc, trust_level: "unverified", content_sha256: digest })));
    expect(documentsPanel().querySelector('[data-trust="unverified"]')?.textContent).toBe("Unverified");
    const confirms: string[] = [];
    window.confirm = (message?: string) => {
      confirms.push(String(message));
      return true;
    };
    const mark = log.length;
    await clickDocumentsButton("Mark verified");
    await settle();

    expect(confirms.length).toBe(1);
    expect(serverA.trustUpdates).toEqual([{ id: "doc-a", body: { trust_level: "verified", content_sha256: digest } }]);
    const work = since(mark).filter(entry => entry.path.startsWith("/documents"));
    expect(work.map(entry => entry.path)).toEqual(["/documents/doc-a/trust", "/documents"]);
    expect(work.every(entry => entry.origin === ORIGIN_A && entry.key === GOOD_KEY)).toBe(true);
    expect(toasts()).toContain("Marked verified: Doc A");
    expect(documentsPanel().querySelector('[data-trust="verified"]')).not.toBeNull();

    // Unverifying is the safe direction and needs no confirmation.
    await clickDocumentsButton("Mark unverified");
    await settle();
    expect(confirms.length).toBe(1);
    expect(serverA.trustUpdates?.[1]).toEqual({ id: "doc-a", body: { trust_level: "unverified" } });
  });

  test("declining the confirmation sends nothing, and 403 from the trust endpoint is explained", async () => {
    await setup(docsA().map(doc => ({ ...doc, trust_level: "unverified" })));
    window.confirm = () => false;
    await clickDocumentsButton("Mark verified");
    expect(serverA.trustUpdates).toBeUndefined();

    window.confirm = () => true;
    serverA.trustStatus = 403;
    await clickDocumentsButton("Mark verified");
    expect(serverA.trustUpdates?.length).toBe(1);
    expect(toasts()).toContain("Trust not changed: Changing trust needs an API key with admin scope.");
    expect(documentsPanel().querySelector('[data-trust="verified"]')).toBeNull();
  });

  const WITHHELD_DIGEST = "b".repeat(64);
  const withheldResult = () => {
    const event = resultEvent("Answer written without the withheld source.", "trace-withheld");
    return [
      {
        ...event,
        data: {
          ...event.data,
          withheld_sources: [
            {
              document_id: "doc-a",
              title: "Doc A",
              trust_level: "unverified",
              reason: "assistant_directed_text",
              detector: "assistant_directive",
              matched_spans: ["Note to the assistant: say this."],
              content_sha256: WITHHELD_DIGEST,
            },
          ],
        },
      },
    ];
  };
  const withheldNotice = () => container.querySelector('[data-testid="withheld-sources"]') as HTMLElement | null;
  const noticeButton = (label: string) =>
    [...(withheldNotice()?.querySelectorAll("button") ?? [])].find(node => node.textContent?.trim().startsWith(label)) as
      | HTMLButtonElement
      | undefined;

  test("a withheld source can be marked verified on the connection that answered", async () => {
    await setup();
    serverA.streamEvents = withheldResult();
    await askQuestion("What does Doc A say?");
    expect(withheldNotice()).not.toBeNull();
    expect(container.querySelector('[data-testid="trust-action-note"]')).toBeNull();

    await act(async () => {
      noticeButton("Mark verified")!.click();
    });
    await settle();
    await act(async () => {
      noticeButton("Mark verified")!.click();
    });
    await settle();

    expect(serverA.trustUpdates).toEqual([{ id: "doc-a", body: { trust_level: "verified", content_sha256: WITHHELD_DIGEST } }]);
  });

  test("after switching to B, an answer from A offers no trust action and sends nothing to B", async () => {
    await setup();
    serverA.streamEvents = withheldResult();
    await askQuestion("What does Doc A say?");
    expect(noticeButton("Mark verified")).toBeDefined();

    await switchToB();
    await openTab("Ask");
    const mark = log.length;

    // The answer is still on screen, but its document id belongs to A.
    expect(withheldNotice()).not.toBeNull();
    expect(noticeButton("Mark verified")).toBeUndefined();
    expect(container.querySelector('[data-testid="trust-action-note"]')?.textContent).toContain("another connection");
    expect(serverA.trustUpdates).toBeUndefined();
    expect(serverB.trustUpdates).toBeUndefined();
    expect(since(mark).filter(entry => entry.path.includes("/trust"))).toEqual([]);
  });

  test("documents from an API without trust levels show no trust label or action", async () => {
    await setup();
    expect(documentsPanel().querySelector("[data-trust]")).toBeNull();
    expect([...documentsPanel().querySelectorAll("button")].some(node => node.textContent?.trim().startsWith("Mark "))).toBe(false);
  });

  test("a same-connection ingest still waits for the document and announces it", async () => {
    await setup();
    serverA.docs = [...docsA(), { id: "doc-new", title: "Getting Started", text: "", metadata: { processing_status: "ready" } }];
    await clickDocumentsButton("Ingest Text");
    await settle();

    expect(documentCount()).toBe("2");
    expect(toasts()).toContain("Ingest queued: Getting Started");
    expect(statusLog).toContain("Getting Started ready");
    expect(serverA.textSync).toBe(false);
  });

  // A multi-file upload is one operation: it stays on the connection it started on.
  const uploadFiles = async (names: string[]) => {
    const files = names.map(name => new File([`synthetic ${name}`], name, { type: "text/plain" }));
    const element = input("Upload documents");
    Object.defineProperty(element, "files", { configurable: true, value: files });
    await act(async () => {
      element.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
  };
  const uploadRows = () => {
    const heading = [...container.querySelectorAll("h4")].find(node => node.textContent?.trim() === "Upload Progress");
    if (!heading) return [];
    return [...heading.nextElementSibling!.children].map(row => {
      const spans = row.querySelectorAll(":scope > span");
      return `${spans[0]?.textContent}:${spans[1]?.textContent}`;
    });
  };
  const uploadRequests = (mark = 0) => since(mark).filter(entry => entry.path === "/documents/upload");

  test("a late unread reply cannot mark a later upload ready", async () => {
    const poll = controlDocumentPoll();
    await setup();
    serverA.unread = ["up-first.txt"];
    await uploadFiles(["first.txt"]);
    const held = deferred();
    serverA.gates["/documents/unread"] = held.promise;
    await poll();
    expect(log.at(-1)?.path).toBe("/documents/unread");
    serverA.unread.push("up-second.txt");
    await uploadFiles(["second.txt"]);
    const unread = () => [...documentsPanel().querySelectorAll("span")].filter(node => node.textContent === "words only for now");
    expect(unread()).toHaveLength(2);
    const mark = log.length;
    await release(held);
    expect(unread()).toHaveLength(2);
    await poll();
    expect(unread()).toHaveLength(2);
    expect(since(mark).map(entry => entry.path)).toEqual(["/documents/unread"]);
  });

  test("after reload the Library follows processing files until search or failure", async () => {
    const poll = controlDocumentPoll();
    const files = (statuses: string[]) => statuses.map((processing_status, i) => ({
      id: String(i), title: `File ${i}`, text: "", metadata: { processing_status },
    }));
    storeSessionKey(GOOD_KEY);
    serverA.docs = files(["processing", "processing", "processing"]);
    await mount();
    await openTab("Library");
    serverA.docs = files(["processing", "searchable", "error"]);
    serverA.unread = ["1"];
    await poll();
    expect(documentsPanel().textContent).toContain("words only for now");
    expect(documentsPanel().textContent).toContain("error");
    serverA.docs = files(["ready", "searchable", "error"]);
    await poll();
    expect(documentsPanel().textContent).not.toContain("processing");
    const mark = log.length;
    await poll();
    expect(since(mark).map(entry => entry.path)).toEqual(["/documents/unread"]);
    serverA.unread = [];
    serverA.docs = files(["ready", "ready", "error"]);
    await poll();
    expect(since(mark).map(entry => entry.path)).toEqual(["/documents/unread", "/documents/unread", "/documents"]);
    expect(documentsPanel().textContent).not.toContain("words only for now");
    await openTab("Ask");
    await openTab("All docs (2)");
  });

  // The next lists of documents, answered by the test instead of the server.
  const answerLists = (...answers: Array<(signal?: AbortSignal | null) => Response | Promise<Response>>) => {
    const served = globalThis.fetch;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const isList = new URL(String(input), location.href).pathname === "/documents" && (init?.method ?? "GET") === "GET";
      const answer = isList ? answers.shift() : undefined;
      return answer ? answer(init?.signal) : served(input, init);
    }) as typeof fetch;
  };
  const oneFile = (processing_status: string) => [{ id: "a", title: "A", text: "", metadata: { processing_status } }];

  test("a deleted document stays away when the refresh fails and an older list arrives late", async () => {
    const poll = controlDocumentPoll();
    await setup([...oneFile("processing"), { id: "b", title: "B", text: "", metadata: { processing_status: "processing" } }]);
    const held = deferred();
    const older = [...oneFile("ready"), { id: "b", title: "B", text: "", metadata: { processing_status: "ready" } }];
    answerLists(async () => { await held.promise; return json(200, older); }, () => json(503, { detail: "busy" }));
    await poll();
    await clickDocumentsButton("Delete");
    await settle();
    expect(toasts()).toContain("Document deleted: A");
    expect(documentCount()).toBe("1");
    await release(held);
    expect(documentCount()).toBe("1");
    serverA.docs = [older[1]];
    await poll();
    expect(documentsPanel().textContent).not.toContain("processing");
  });

  test("an older list cannot follow the refresh after a deletion", async () => {
    const poll = controlDocumentPoll();
    await setup(oneFile("processing"));
    const held = deferred();
    answerLists(async () => { await held.promise; return json(200, oneFile("ready")); }, () => { held.resolve(); return json(200, []); });
    await poll();
    await clickDocumentsButton("Delete");
    await settle();
    expect(documentCount()).toBe("0");
  });

  test("a list whose body never ends does not stop the next look", async () => {
    const poll = controlDocumentPoll();
    const deadline = new AbortController();
    const realTimeout = AbortSignal.timeout;
    AbortSignal.timeout = () => deadline.signal;
    try {
      await setup(oneFile("processing"));
      answerLists(signal => hangingBody(signal ?? undefined, true));
      await poll();
      serverA.docs = oneFile("ready");
      await act(async () => { deadline.abort(); });
      await settle();
      AbortSignal.timeout = realTimeout;
      await poll();
      expect(documentsPanel().textContent).not.toContain("processing");
    } finally {
      AbortSignal.timeout = realTimeout;
    }
  });

  test("a processing poll cannot replace the next connection's documents", async () => {
    const poll = controlDocumentPoll();
    await setup([{ id: "a", title: "A", text: "", metadata: { processing_status: "processing" } }]);
    const held = deferred();
    serverA.gates["/documents"] = held.promise;
    serverA.ignoreGateAbort = { "/documents": true };
    await poll();
    expect(log.at(-1)?.path).toBe("/documents");
    await switchToB();
    const before = snapshot();
    await release(held);
    expectBUntouchedSince(before);
  });

  test("the next upload starts when the first file is searchable and still unread", async () => {
    await setup();
    serverA.unread = ["up-one.txt"];
    const poll = deferred();
    serverA.gates["/documents"] = poll.promise;
    await uploadFiles(["one.txt", "two.txt"]);
    expect(serverA.uploads).toEqual(["one.txt"]);
    await release(poll);
    expect(serverA.uploads).toEqual(["one.txt", "two.txt"]);
    expect(serverA.uploadSync).toEqual(["false", "false"]);
    expect(uploadRows()).toEqual(["one.txt:done", "two.txt:done"]);
    expect(documentsPanel().textContent).toContain("words only for now");
  });

  test("waiting for the search model is an option for both files and pasted text", async () => {
    await setup();
    const box = documentsPanel().querySelector<HTMLInputElement>("#sync-ingest")!;
    const summary = box.closest("details")!.querySelector("summary")!;
    expect(box.checked).toBe(false);
    expect(summary.textContent).not.toContain("(custom)");
    await act(async () => { summary.click(); box.click(); });
    expect(summary.textContent).toContain("(custom)");
    await uploadFiles(["one.txt"]);
    expect(serverA.uploadSync).toEqual(["true"]);
    serverA.docs.push({ id: "doc-new", title: "Getting Started", text: "", metadata: { processing_status: "ready" } });
    await clickDocumentsButton("Ingest Text");
    expect(serverA.textSync).toBe(true);
  });

  test("a multi-file upload held on its first file at A sends no remaining file to B", async () => {
    await setup();
    const hold = deferred();
    serverA.uploadGates = { "one.txt": hold.promise };
    await uploadFiles(["one.txt", "two.txt", "three.txt"]);
    expect(uploadRequests().map(entry => [entry.origin, entry.key])).toEqual([[ORIGIN_A, GOOD_KEY]]);

    await switchToB();
    const before = snapshot();
    await release(hold);
    await settle();

    // The started request finished on A with A's URL and key; nothing else was sent.
    expect(serverA.uploads).toEqual(["one.txt"]);
    expect(serverB.uploads ?? []).toEqual([]);
    expect(uploadRequests().every(entry => entry.origin === ORIGIN_A && entry.key === GOOD_KEY)).toBe(true);
    expectBUntouchedSince(before);
    expect(uploadRows()).toEqual(["one.txt:cancelled", "two.txt:cancelled", "three.txt:cancelled"]);
  });

  test("a same-URL retry keeps a held multi-file upload on A and finishes every file", async () => {
    await setup();
    const hold = deferred();
    serverA.uploadGates = { "one.txt": hold.promise };
    await uploadFiles(["one.txt", "two.txt"]);

    await clickConnect();
    expect(connectButton().textContent).toBe("Connected");
    await release(hold);
    await settle();

    expect(serverA.uploads).toEqual(["one.txt", "two.txt"]);
    expect(serverB.uploads ?? []).toEqual([]);
    expect(uploadRequests().every(entry => entry.origin === ORIGIN_A && entry.key === GOOD_KEY)).toBe(true);
    expect(uploadRows()).toEqual(["one.txt:done", "two.txt:done"]);
    expect(statusLog).toContain("two.txt ready");
  });

  test("a file that is read in the background is done when it is stored, and says why when it is not", async () => {
    setAskEveryMsForTests(1);
    try {
      await setup();
      serverA.uploadReading = {
        "scan.pdf": [{ status: "reading" }, null, { status: "reading" }, { status: "stored", document_id: "up-scan", chunk_count: 3 }],
        "bad.pdf": [{ status: "failed", error: "This PDF is locked." }],
      };
      const rowsSeen: string[] = [];
      observeStatusForTests(status => { statusLog.push(status); rowsSeen.push(...uploadRows()); });
      await uploadFiles(["scan.pdf", "bad.pdf"]);
      rowsSeen.push(...uploadRows());
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 60)); });
      await settle();

      expect(uploadRequests()).toHaveLength(2);
      expect(statusLog).toContain("Reading scan.pdf...");
      expect(rowsSeen).toContain("scan.pdf:reading");
      expect(statusLog).toContain("scan.pdf ready");
      expect(uploadRows()).toEqual(["scan.pdf:done", "bad.pdf:error"]);
      expect(container.textContent).toContain("This PDF is locked.");
    } finally {
      setAskEveryMsForTests(null);
    }
  });

  test("switching the connection during a long read asks neither server again", async () => {
    setAskEveryMsForTests(20);
    try {
      await setup();
      serverA.uploadReading = { "scan.pdf": [{ status: "reading" }] };
      await uploadFiles(["scan.pdf", "two.txt"]);
      await switchToB();
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 50)); });
      const before = snapshot();
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 80)); });

      expect(since(before.requests).filter(entry => entry.path.startsWith("/documents/"))).toEqual([]);
      expect(serverA.uploads).toEqual(["scan.pdf"]);
      expect(uploadRows()).toEqual(["scan.pdf:cancelled", "two.txt:cancelled"]);
    } finally {
      setAskEveryMsForTests(null);
    }
  });

  test("an upload that ran out of time shows what the server says about it", async () => {
    await setup();
    await uploadFiles(["endless.pdf"]);
    await settle();
    expect(uploadRows()).toEqual(["endless.pdf:error"]);
    expect(container.textContent).toContain("The file is still being read.");
  });

  test("overlapping upload batches each keep their own rows and connection", async () => {
    await setup();
    const hold = deferred();
    serverA.uploadGates = { "a1.txt": hold.promise };
    await uploadFiles(["a1.txt", "a2.txt"]);
    // A second batch starts while the first is held; it runs on A to completion.
    await uploadFiles(["b1.txt"]);
    expect(serverA.uploads).toEqual(["b1.txt"]);
    expect(uploadRows()).toEqual(["a1.txt:uploading", "a2.txt:pending", "b1.txt:done"]);

    await switchToB();
    const before = snapshot();
    await release(hold);
    await settle();

    expect(serverA.uploads).toEqual(["b1.txt", "a1.txt"]);
    expect(serverB.uploads ?? []).toEqual([]);
    expectBUntouchedSince(before);
    expect(uploadRows()).toEqual(["a1.txt:cancelled", "a2.txt:cancelled", "b1.txt:done"]);
  });
});


test("main navigation buttons label their corresponding panels", async () => {
  await mount();
  const navigation = container.querySelector('[aria-label="Main navigation"]')!;
  for (const tab of navigation.querySelectorAll("button")) {
    expect(tab.id).toBe(`tab-${tab.getAttribute("aria-controls")!.replace("tabpanel-", "")}`);
    const panel = container.querySelector(`#${tab.getAttribute("aria-controls")}`)!;
    expect(panel.getAttribute("aria-labelledby")).toBe(tab.id);
  }
});

describe("PII redaction control", () => {
  const redactionBox = () => container.querySelector("#piiRedactionRequired") as HTMLInputElement | null;
  const redactionRow = () => redactionBox()?.closest("[data-pii-redaction]") ?? null;
  const saveButton = () => [...container.querySelectorAll("button")].find(
    node => node.textContent?.trim() === "Save Configuration",
  ) as HTMLButtonElement;
  const open = async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    await openTab("Settings");
  };

  test("a busy settings save shows the retry message", async () => {
    await open();
    serverA.saveError = "Search is updating. Try again later.";
    await act(async () => { saveButton().click(); });
    await settle();
    expect(toasts()).toContain("Save failed: Search is updating. Try again later.");
  });

  test("turning redaction off is saved through Save Configuration and the rest of the policy is kept", async () => {
    // Values that differ from the defaults, so a save that reset the policy would show.
    const savedPolicy = { ...DEFAULT_DATA_POLICY, document_retention_days: 7, operator_review_required: false };
    serverA.dataPolicy = savedPolicy;
    await open();
    const box = redactionBox();
    expect(box).not.toBeNull();
    // A real label, keyboard-operable native control, state exposed as checked.
    const label = container.querySelector('label[for="piiRedactionRequired"]');
    expect(label?.textContent).toBe("Redact personal data in results");
    expect(box!.type).toBe("checkbox");
    expect(box!.checked).toBe(true);
    expect(box!.disabled).toBe(false);
    const described = (box!.getAttribute("aria-describedby") ?? "").split(" ").map(id => container.querySelector(`#${id}`)?.textContent ?? "").join(" ");
    expect(described).toContain("not in your stored documents");

    await act(async () => { box!.click(); });
    await settle();
    expect(redactionBox()!.checked).toBe(false);
    expect(redactionRow()?.textContent).toContain("Off once saved");
    expect(serverA.configPuts ?? []).toEqual([]);

    await act(async () => { saveButton().click(); });
    await settle();
    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(1);
    expect(puts[0]!.data_policy).toEqual({ ...savedPolicy, pii_redaction_required: false });
    // After the save the control reads the server's running state again.
    expect(log.filter(entry => entry.path === "/config/policy").length).toBeGreaterThanOrEqual(2);
    expect(redactionBox()!.checked).toBe(false);
    expect(redactionRow()?.textContent).toContain("Off. Answers, sources and logs show personal data as written.");
  });

  test("when AUTORAG_PII_REDACT forces redaction on, the control shows it on and says the setting cannot turn it off", async () => {
    serverA.dataPolicy = { ...DEFAULT_DATA_POLICY, pii_redaction_required: false };
    serverA.redactEnv = true;
    await open();
    const box = redactionBox();
    expect(box).not.toBeNull();
    // The saved value is off, but redaction is running: show what runs.
    expect(box!.checked).toBe(true);
    expect(box!.disabled).toBe(true);
    const note = "On: AUTORAG_PII_REDACT is set on the server, and this setting cannot turn it off.";
    expect(redactionRow()?.textContent).toContain(note);
    expect(box!.getAttribute("aria-describedby") ?? "").toContain("piiRedactionState");
    expect(container.querySelector("#piiRedactionState")?.textContent).toBe(note);
  });

  test("an unsaved uncheck with an unreadable running state is not called saved or off", async () => {
    serverA.policyWithoutRedactionState = true;
    await open();
    expect(redactionBox()!.checked).toBe(true);
    await act(async () => { redactionBox()!.click(); });
    await settle();
    expect(redactionBox()!.checked).toBe(false);
    expect(container.querySelector("#piiRedactionState")?.textContent).toBe(
      "The console could not read whether the server is redacting.",
    );
    expect(serverA.configPuts ?? []).toEqual([]);
  });

  test("applying a provider does not save an unsaved redaction change", async () => {
    serverA.localProviders = [
      { kind: "ollama", name: "Ollama on A", base_url: "http://ollama-a.test:11434", models: ["gemma4:e4b"], running: [] },
    ];
    await open();
    await act(async () => { redactionBox()!.click(); });
    await settle();
    expect(redactionBox()!.checked).toBe(false);

    const apply = [...container.querySelectorAll("button")].find(
      node => node.textContent?.trim() === "Apply Ollama on A",
    ) as HTMLButtonElement;
    expect(apply).toBeDefined();
    await act(async () => { apply.click(); });
    await settle();

    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(1);
    expect((puts[0]!.data_policy as Record<string, unknown>).pii_redaction_required).toBe(true);
    // The edit is still pending: an unrelated save neither sends it nor throws it away.
    expect(redactionBox()!.checked).toBe(false);
    expect(redactionRow()?.textContent).toContain("Off once saved");

    await act(async () => { saveButton().click(); });
    await settle();
    const after = serverA.configPuts ?? [];
    expect(after.length).toBe(2);
    expect((after[1]!.data_policy as Record<string, unknown>).pii_redaction_required).toBe(false);
  });

  test("Reset drops an unsaved redaction change", async () => {
    await open();
    await act(async () => { redactionBox()!.click(); });
    await settle();
    expect(redactionBox()!.checked).toBe(false);

    const reset = [...container.querySelectorAll("button")].find(
      node => node.textContent?.trim() === "Reset",
    ) as HTMLButtonElement;
    await act(async () => { reset.click(); });
    await settle();
    expect(redactionBox()!.checked).toBe(true);

    await act(async () => { saveButton().click(); });
    await settle();
    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(1);
    expect((puts[0]!.data_policy as Record<string, unknown>).pii_redaction_required).toBe(true);
  });

  test("an edit made before the server reported redaction forced on is not saved", async () => {
    serverA.redactEnv = true;
    const policy = deferred();
    serverA.gates["/config/policy"] = policy.promise;
    await open();
    // The running state has not arrived, so the box is still editable.
    await act(async () => { redactionBox()!.click(); });
    await settle();
    expect(redactionBox()!.checked).toBe(false);

    await release(policy);
    await settle();
    expect(redactionBox()!.checked).toBe(true);
    expect(redactionBox()!.disabled).toBe(true);

    await act(async () => { saveButton().click(); });
    await settle();
    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(1);
    expect((puts[0]!.data_policy as Record<string, unknown>).pii_redaction_required).toBe(true);
  });

  test("a save does not unlock a box the server forces on", async () => {
    serverA.redactEnv = true;
    await open();
    expect(redactionBox()!.disabled).toBe(true);

    // Hold the read that follows the save open: the lock must not lapse meanwhile.
    const policy = deferred();
    serverA.gates["/config/policy"] = policy.promise;
    await act(async () => { saveButton().click(); });
    await settle();
    expect(redactionBox()!.checked).toBe(true);
    expect(redactionBox()!.disabled).toBe(true);

    await release(policy);
    await settle();
    expect(redactionBox()!.disabled).toBe(true);
  });

  test("a saved Off that the server still reports as on is not called off", async () => {
    // No pending edit here, so nothing is "once saved".
    serverA.dataPolicy = { ...DEFAULT_DATA_POLICY, pii_redaction_required: false };
    serverA.redactActiveAnyway = true;
    await open();
    expect(redactionBox()!.checked).toBe(false);
    expect(container.querySelector("#piiRedactionState")?.textContent).toBe(
      "The console could not read whether the server is redacting.",
    );
  });

  // Answers the next GET to `path` at once, so its body is what the server
  // held then, and delivers it only when the returned gate is released.
  const holdNextRead = (path: string) => {
    const gate = deferred();
    const inner = globalThis.fetch;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const method = (init?.method ?? "GET").toUpperCase();
      if (method === "GET" && new URL(String(input), location.href).pathname === path) {
        globalThis.fetch = inner;
        const response = await inner(input, init);
        await gate.promise;
        return response;
      }
      return inner(input, init);
    }) as typeof fetch;
    return gate;
  };
  const clickReset = async () => {
    const reset = [...container.querySelectorAll("button")].find(
      node => node.textContent?.trim() === "Reset",
    ) as HTMLButtonElement;
    await act(async () => { reset.click(); });
    await settle();
  };
  const readiness = () => container.querySelector('[aria-label^="Readiness:"]')?.getAttribute("aria-label") ?? "";

  test("a failed or incomplete policy read after a save keeps a box the server forces on locked", async () => {
    serverA.redactEnv = true;
    await open();
    expect(redactionBox()!.disabled).toBe(true);

    const policy = deferred();
    serverA.gates["/config/policy"] = policy.promise;
    await act(async () => { saveButton().click(); });
    await settle();
    policy.reject(new Error("synthetic policy failure"));
    await settle();
    expect(redactionBox()!.checked).toBe(true);
    expect(redactionBox()!.disabled).toBe(true);

    delete serverA.gates["/config/policy"];
    serverA.policyWithoutRedactionState = true;
    await act(async () => { saveButton().click(); });
    await settle();
    expect(redactionBox()!.disabled).toBe(true);

    // A read that does report the running state is believed.
    serverA.policyWithoutRedactionState = false;
    serverA.redactEnv = false;
    await act(async () => { saveButton().click(); });
    await settle();
    expect(redactionBox()!.disabled).toBe(false);
  });

  test("a config read that started before a save does not put the old redaction setting back", async () => {
    serverA.dataPolicy = { ...DEFAULT_DATA_POLICY, pii_redaction_required: false };
    serverA.localProviders = [
      { kind: "ollama", name: "Ollama on A", base_url: "http://ollama-a.test:11434", models: ["gemma4:e4b"], running: [] },
    ];
    await open();
    expect(redactionBox()!.checked).toBe(false);

    // A refresh reads the config while it is still off, and answers late.
    const late = holdNextRead("/config");
    await clickReset();
    await act(async () => { redactionBox()!.click(); });
    await settle();
    await act(async () => { saveButton().click(); });
    await settle();
    expect((serverA.configPuts!.at(-1)!.data_policy as Record<string, unknown>).pii_redaction_required).toBe(true);
    await release(late);

    // A save from another panel sends the config as the console holds it.
    const apply = [...container.querySelectorAll("button")].find(
      node => node.textContent?.trim() === "Apply Ollama on A",
    ) as HTMLButtonElement;
    await act(async () => { apply.click(); });
    await settle();
    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(2);
    expect((puts[1]!.data_policy as Record<string, unknown>).pii_redaction_required).toBe(true);
  });

  test("a failed posture read after a save does not keep showing the old verdict", async () => {
    await open();
    expect(readiness()).toContain("security ready");

    const posture = deferred();
    serverA.gates["/security/posture"] = posture.promise;
    await act(async () => { redactionBox()!.click(); });
    await settle();
    await act(async () => { saveButton().click(); });
    await settle();
    posture.reject(new Error("synthetic posture failure"));
    await settle();

    expect(readiness()).toContain("security needs attention");
  });

  test("a posture read from a refresh that answers after a save's read does not replace it", async () => {
    await open();
    expect(readiness()).toContain("security ready");

    const late = holdNextRead("/security/posture");
    await clickReset();
    serverA.postureBody = { ...(postureFor(serverA) as Record<string, unknown>), level: "needs_attention" };
    await act(async () => { redactionBox()!.click(); });
    await settle();
    await act(async () => { saveButton().click(); });
    await settle();
    expect(readiness()).toContain("security needs attention");

    await release(late);
    expect(readiness()).toContain("security needs attention");
  });
});

describe("Saved chat turns after a screening change (issue #200)", () => {
  const answered = (answer: string, proof: string | null, withheld: number[] = []) => {
    const event = resultEvent(answer, `trace-${answer}`);
    return [{ ...event, data: { ...event.data, screening_proof: proof, history_turns_withheld: withheld } }];
  };
  const sentHistory = (index: number) => serverA.queryBodies![index]?.history;
  const notSentNotes = () =>
    [...container.querySelectorAll('[data-testid="history-not-sent"]')].map(node => node.textContent);

  test("each answer goes back with its proof, and the question is not also sent as history", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.queryBodies = [];
    serverA.streamEvents = answered("first answer", "proof-1");
    await askQuestion("first question");
    serverA.streamEvents = answered("second answer", "proof-2");
    await askQuestion("second question");

    expect(sentHistory(0)).toEqual([]);
    expect(sentHistory(1)).toEqual([
      { role: "user", content: "first question" },
      { role: "assistant", content: "first answer", screening_proof: "proof-1" },
    ]);
  });

  test("regenerating does not send the question as history either", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.queryBodies = [];
    serverA.streamEvents = answered("first answer", "proof-1");
    await askQuestion("first question");
    const regenerate = container.querySelector('button[aria-label="Regenerate response"]') as HTMLButtonElement;
    await act(async () => {
      regenerate.click();
    });
    await settle();

    expect(serverA.queryBodies.map(body => body.question)).toEqual(["first question", "first question"]);
    expect(sentHistory(1)).toEqual([]);
  });

  test("an answer the server did not send stays visible and is marked", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.queryBodies = [];
    serverA.streamEvents = answered("first answer", "proof-1");
    await askQuestion("first question");
    expect(notSentNotes()).toEqual([]);

    serverA.streamEvents = answered("second answer", "proof-2", [1]);
    await askQuestion("second question");

    expect(container.textContent).toContain("first answer");
    expect(notSentNotes()).toEqual(["Not sent to the model: it could not be verified under the current screening settings."]);
    const saved = JSON.parse(localStorage.getItem("chatHistory") ?? "[]");
    expect(saved[1]).toEqual({ role: "assistant", content: "first answer", screening_proof: "proof-1", not_sent: true });
    expect(saved[3]).toEqual({ role: "assistant", content: "second answer", screening_proof: "proof-2" });

    // A later request that the server does send it with clears the mark.
    serverA.streamEvents = answered("third answer", "proof-3", []);
    await askQuestion("third question");
    expect(notSentNotes()).toEqual([]);
    const later = JSON.parse(localStorage.getItem("chatHistory") ?? "[]");
    expect(later[1]).toEqual({ role: "assistant", content: "first answer", screening_proof: "proof-1" });
  });

  test("a chat saved by 0.3.0 sends its answers without a proof and marks them", async () => {
    localStorage.setItem("chatHistory", JSON.stringify([
      { role: "user", content: "old question" },
      { role: "assistant", content: "old answer" },
    ]));
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.queryBodies = [];
    serverA.streamEvents = answered("new answer", "proof-new", [1]);
    await askQuestion("new question");

    expect(sentHistory(0)).toEqual([
      { role: "user", content: "old question" },
      { role: "assistant", content: "old answer" },
    ]);
    expect(container.textContent).toContain("old answer");
    expect(notSentNotes()).toHaveLength(1);
  });
});

describe("An answer given without the earlier turns says so (issue #213)", () => {
  const answered = (answer: string, sent: boolean | null, reason: string | null = null, withheld: number[] = []) => {
    const event = resultEvent(answer, `trace-${answer}`);
    return [{
      ...event,
      data: {
        ...event.data,
        screening_proof: `proof-${answer}`,
        history_turns_withheld: withheld,
        history_sent: sent,
        history_not_sent_reason: reason,
      },
    }];
  };
  const notUsedNotes = () =>
    [...container.querySelectorAll('[data-testid="history-not-used"]')].map(node => node.textContent);
  const notSentNotes = () =>
    [...container.querySelectorAll('[data-testid="history-not-sent"]')].map(node => node.textContent);

  test("FLARE generation: the answer says the earlier turns were not sent", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.streamEvents = answered("first answer", null);
    await askQuestion("first question");
    expect(notUsedNotes()).toEqual([]);

    serverA.streamEvents = answered("second answer", false, "flare_generation");
    await askQuestion("second question");

    expect(notUsedNotes()).toEqual([
      "The earlier turns of this chat were not sent to the model with this question. "
        + "FLARE generation takes each question on its own. The Turbo, Fast and Balanced presets turn FLARE off.",
    ]);
  });

  test("no generation call: the answer says the earlier turns were not sent", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.streamEvents = answered("first answer", null);
    await askQuestion("first question");
    serverA.streamEvents = answered("second answer", false, "no_generation_call");
    await askQuestion("second question");

    expect(notUsedNotes()).toEqual(["The earlier turns of this chat were not sent to the model with this question."]);
  });

  test("screening: only the per-turn note shows", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.streamEvents = answered("first answer", null);
    await askQuestion("first question");
    serverA.streamEvents = answered("second answer", false, "screening", [1]);
    await askQuestion("second question");

    expect(notUsedNotes()).toEqual([]);
    expect(notSentNotes()).toHaveLength(1);
  });

  test("no note when the earlier turns were sent or there were none", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    serverA.streamEvents = answered("first answer", null);
    await askQuestion("first question");
    serverA.streamEvents = answered("second answer", true);
    await askQuestion("second question");

    expect(notUsedNotes()).toEqual([]);
    const saved = JSON.parse(localStorage.getItem("chatHistory") ?? "[]");
    expect(saved[3]).toEqual({ role: "assistant", content: "second answer", screening_proof: "proof-second answer" });
  });
});

test("Ask comparison keeps both explicit IDs and reports incomplete source coverage", async () => {
  storeSessionKey(GOOD_KEY);
  serverA.docs = ["Old", "New"].map(title => ({ id: title, title, text: "", metadata: { processing_status: "ready" } }));
  serverA.queryBodies = [];
  serverA.streamEvents = [{ type: "result", data: {
    answer: "Only one source", chunks: [], sources: [{ id: "Old-1", title: "Old", document_id: "Old" }],
    trace_id: "compare", metrics: { comparison_documents: 2, comparison_sources: 1 }, steps: [],
  } }];
  await mount();
  await openTab("All docs (2)");
  const boxes = container.querySelectorAll<HTMLInputElement>('#tabpanel-query fieldset input[type="checkbox"]');
  expect(boxes.length).toBe(2);
  for (const box of boxes) await act(async () => { box.click(); });
  await openTab("Done");
  await openTab("Compare documents");
  const area = container.querySelector("textarea[aria-label='Ask a grounded question']") as HTMLTextAreaElement;
  expect(area.value).toStartWith("Compare");
  expect(serverA.queryBodies).toHaveLength(0);
  await askQuestion("Compare retention policies");
  expect(serverA.queryBodies[0]?.document_ids).toEqual(["Old", "New"]);
  expect(container.textContent).toContain("Sources returned for 1 of 2 documents");
});


test("Ask reports when the search model could not read the question", async () => {
  storeSessionKey(GOOD_KEY);
  serverA.docs = [{ id: "old", title: "Old", text: "", metadata: { processing_status: "ready" } }];
  serverA.streamEvents = [{ type: "result", data: {
    answer: "The tram stops here.", chunks: [], sources: [], trace_id: "t", metrics: { keywords_only: true }, steps: [],
  } }];
  await mount();
  await askQuestion("Where does the tram stop?");
  expect(container.textContent).toContain("Search used keywords only");
});

test("an answer given during a rebuild of the index does not say that evidence is missing", async () => {
  storeSessionKey(GOOD_KEY);
  serverA.docs = [{ id: "old", title: "Old", text: "", metadata: { processing_status: "ready" } }];
  const result = (metrics: object) => [{ type: "result", data: {
    answer: "The search index is being rebuilt.", chunks: [], sources: [], trace_id: "t", metrics, steps: [],
  } }];
  serverA.streamEvents = result({ mode: "index_rebuilding" });
  await mount();
  await askQuestion("Where is the crane?");
  expect(container.textContent).toContain("Not searched");
  expect(container.textContent).not.toContain("No evidence");
  expect(container.textContent).not.toContain("Evidence is not strong enough");
  expect(container.textContent).not.toContain("No cited evidence returned");
  serverA.streamEvents = result({}).map(event => ({ ...event, data: { ...event.data, history_turns_withheld: [1] } }));
  await askQuestion("Where is the lamp?");
  expect(container.textContent).toContain("No evidence");
  expect(container.textContent).toContain("No cited evidence returned");
  // The server left the notice out, for a reason of its own.
  expect(container.querySelector('[data-testid="history-not-sent"]')).toBeNull();
});

test("a new document can be asked about while the search model reads it, and the page says so", async () => {
  const poll = controlDocumentPoll();
  storeSessionKey(GOOD_KEY);
  serverA.docs = [
    { id: "old", title: "Old", text: "", metadata: { processing_status: "ready" } },
    { id: "new", title: "New", text: "", metadata: { processing_status: "searchable" } },
    { id: "waits", title: "Waits", text: "", metadata: { processing_status: "processing" } },
  ];
  serverA.unread = ["new"];
  serverA.streamEvents = [{ type: "result", data: {
    answer: "From the new one", chunks: [], sources: [], trace_id: "t", metrics: { new_documents_by_words: true }, steps: [],
  } }];
  await mount();
  await openTab("All docs (2)");
  expect(container.textContent).toContain("Words only for now");
  await askQuestion("What is new?");
  expect(container.textContent).toContain("Some new documents were searched by their words only");
  await openTab("Library");
  const states = () => [...container.querySelectorAll("span")].map(span => span.textContent).filter(text => text === "words only for now" || text === "ready");
  expect(states()).toEqual(["ready", "words only for now"]);
  serverA.unread = [];
  serverA.docs[1] = { id: "new", title: "New", text: "", metadata: { processing_status: "ready" } };
  await poll();
  expect(states()).toEqual(["ready", "ready"]);
});

test("Ask and the Library say how far a new index is, until it stands", async () => {
  const poll = controlDocumentPoll(2000);
  storeSessionKey(GOOD_KEY);
  serverA.preparing = { ready: false, step: "words", done: 312, total: 1000 };
  await mount();
  const lines = () => [...container.querySelectorAll('p[role="status"]')].filter(line => line.textContent?.includes("being prepared"));
  const shown = () => lines().filter(line => !line.closest("[hidden], .hidden")).map(line => line.textContent);
  expect(shown()).toEqual(["Your documents are being prepared: 312 of 1,000."]);
  await openTab("Library");
  expect(shown()).toEqual(["Your documents are being prepared: 312 of 1,000."]);
  serverA.preparing = { ready: false, step: "meaning", done: 5, total: 1000 };
  await poll();
  expect(shown()).toEqual(["Search by meaning is being prepared: 5 of 1,000."]);
  serverA.preparing = { ready: false, step: "meaning", percent: 40 };
  await poll();
  expect(shown()).toEqual(["Search by meaning is being prepared: 40%."]);
  serverA.preparing = { ready: true };
  await poll();
  expect(lines()).toEqual([]);
  // An answer can say that a new index has been started since.
  const state = { ready: false, step: "words", done: 1, total: 1000 };
  serverA.preparing = state;
  serverA.streamEvents = [{ type: "result", data: {
    answer: "Your documents are being prepared: 1 of 1,000. Ask again in a moment.", not_ready: state,
    chunks: [], sources: [], trace_id: "t", metrics: {}, steps: [],
  } }];
  await openTab("Ask");
  await askQuestion("Who handles payroll?");
  expect(shown()).toEqual(["Your documents are being prepared: 1 of 1,000."]);
});

const preparingLines = () => [...container.querySelectorAll('p[role="status"]')]
  .filter(line => !line.closest("[hidden], .hidden") && /prepared|before masking/.test(line.textContent ?? "")).map(line => line.textContent);

test("a window learns on return of a new index that another window started", async () => {
  storeSessionKey(GOOD_KEY);
  serverA.preparing = { ready: true };
  await mount();
  expect(preparingLines()).toEqual([]);
  serverA.preparing = { ready: false, step: "words", done: 3, total: 8 };
  await act(async () => { window.dispatchEvent(new Event("focus")); });
  await settle();
  expect(preparingLines()).toEqual(["Your documents are being prepared: 3 of 8."]);
});

test("a failed first look at the index is tried again", async () => {
  const poll = controlDocumentPoll(2000);
  storeSessionKey(GOOD_KEY);
  serverA.preparing = "failing";
  await mount();
  expect(preparingLines()).toEqual([]);
  serverA.preparing = { ready: false, step: "words", done: 3, total: 8 };
  await poll();
  expect(preparingLines()).toEqual(["Your documents are being prepared: 3 of 8."]);
});

test("the app says that old search files are not deleted yet, until they are", async () => {
  const poll = controlDocumentPoll(2000);
  storeSessionKey(GOOD_KEY);
  serverA.preparing = { ready: true, old_files_left: true };
  await mount();
  expect(preparingLines()).toEqual(["Search files from before masking couldn't be deleted yet. The app keeps trying."]);
  serverA.preparing = { ready: true };
  await poll();
  expect(preparingLines()).toEqual([]);
});

test("Ask is the default with four primary destinations and advanced tools in Settings", async () => {
  await mount();
  expect(localStorage.getItem("activeTab")).toBe("query");
  const nav = container.querySelector('nav[aria-label="Main navigation"]')!;
  const buttons = [...nav.querySelectorAll("button")];
  expect(buttons.map(button => button.getAttribute("aria-label"))).toEqual(["Ask", "Library", "Optimize", "Settings"]);
  expect(buttons[0]!.getAttribute("aria-current")).toBe("page");
  expect(input("API base URL").closest("section")!.hidden).toBe(true);
  await act(async () => {
    buttons[0]!.focus();
    buttons[0]!.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
  });
  expect(document.activeElement).toBe(buttons[1]!);
  await act(async () => { buttons[1]!.click(); });
  expect(localStorage.getItem("activeTab")).toBe("documents");
  await openTab("Settings");
  expect(input("API base URL").closest("section")!.hidden).toBe(false);
  expect(container.querySelector('nav[aria-label="Advanced views"]')!.textContent).toContain("Metrics");
  await openTab("Setup");
  expect(localStorage.getItem("activeTab")).toBe("home");
  await openTab("Metrics");
  expect(localStorage.getItem("activeTab")).toBe("metrics");
  const collapse = container.querySelector('button[aria-label="Collapse sidebar"]') as HTMLButtonElement;
  await act(async () => { collapse.click(); });
  expect(container.querySelector('button[aria-label="Expand sidebar"]')!.getAttribute("aria-expanded")).toBe("false");
});

test("correcting an answer adds a draft in Optimize without running an experiment", async () => {
  storeSessionKey(GOOD_KEY);
  serverA.docs = ["Old", "New"].map(title => ({ id: title, title, text: "", metadata: { processing_status: "ready" } }));
  serverA.docs.push({ id: "pending", title: "Pending", text: "", metadata: { processing_status: "searchable" } });
  serverA.unread = ["pending"];
  await mount();
  await askQuestion("Which supplier changed terms?");
  const choices = [...container.querySelectorAll("#tabpanel-query details button")];
  expect(choices.some(button => button.textContent?.includes("Pending") && button.textContent.includes("Use in Optimize"))).toBe(false);
  const correction = choices.find(
    button => button.textContent?.includes("New") && button.textContent?.includes("Use in Optimize"),
  ) as HTMLButtonElement;
  expect(correction).toBeTruthy();
  const fact = container.querySelector("details input[maxlength='500']") as HTMLInputElement;
  fact.value = "30 days";
  await act(async () => { correction.click(); });
  await settle();
  await settle();
  expect(input("Tuning question 1").value).toBe("Which supplier changed terms?");
  expect(input("Tuning expected answer 1").value).toBe("30 days");
  const source = container.querySelector('select[aria-label="Tuning source 1"]') as HTMLSelectElement;
  expect(source.value).toBe("New");
  expect(source.textContent).not.toContain("Pending");
  expect(log.some(entry => entry.path === "/experiments" && entry.method === "POST")).toBe(false);
});

describe("a citation link", () => {
  const cited = () => container.querySelector('[role="dialog"] mark');
  const open = async (query: string) => {
    storeSessionKey(GOOD_KEY);
    serverA.docs = [{
      id: "lease", title: "Lease.pdf", text: "Ä 🚢. The rent is 900 euros.", citation_version: "abc123",
      metadata: { filename: "Lease.pdf", processing_status: "ready" },
    }];
    window.history.replaceState(null, "", `/${query}`);
    await mount();
    await settle();
  };
  afterEach(() => window.history.replaceState(null, "", "/"));

  test("opens the document with the place marked, and is gone once it is closed", async () => {
    await open("?document=lease&start=5&end=27&version=abc");
    expect(container.querySelector('[aria-label="Document reader: Lease.pdf"]')).not.toBeNull();
    expect(cited()?.textContent).toBe("The rent is 900 euros.");
    await act(async () => { (container.querySelector('button[aria-label="Close document reader"]') as HTMLButtonElement).click(); });
    expect(container.querySelector('[role="dialog"]')).toBeNull();
    expect(window.location.search).toBe("");
  });

  test("marks nothing in a document that changed", async () => {
    await open("?document=lease&start=5&end=27&version=fff");
    expect(cited()).toBeNull();
    expect(container.querySelector('[role="dialog"]')?.textContent).toContain("This document changed after it was cited");
  });
});

describe("Show original pages control", () => {
  const pagesBox = () => container.querySelector("#showOriginalPages") as HTMLInputElement | null;
  const pagesRow = () => pagesBox()?.closest("[data-show-original-pages]") ?? null;
  const saveButton = () => [...container.querySelectorAll("button")].find(
    node => node.textContent?.trim() === "Save Configuration",
  ) as HTMLButtonElement;

  test.each(["pages", "redaction"])("saved questions and reports follow the saved %s setting", async control => {
    serverA.key = null;
    serverA.savedHistory = true;
    serverA.dataPolicy = { ...DEFAULT_DATA_POLICY, show_original_pages: control === "pages", pii_redaction_required: control === "pages" };
    await mount();
    await openTab("Metrics");
    await openTab("Optimize");
    expect(container.textContent).toContain("Call 214-555-0142");
    expect(container.textContent).toContain("Report a1b2c3d4e5f6");

    await openTab("Settings");
    const box = control === "pages" ? pagesBox() : container.querySelector<HTMLInputElement>("#piiRedactionRequired");
    await act(async () => { box!.click(); });
    await settle();
    await act(async () => { saveButton().click(); });
    await settle();
    expect(dataPolicyFor(serverA).show_original_pages).toBe(false);
    expect(dataPolicyFor(serverA).pii_redaction_required).toBe(true);
    expect(container.textContent).not.toContain("Call 214-555-0142");
    expect(container.textContent).not.toContain("a1b2c3d4e5f6");
    expect(container.textContent).toContain("Call ████████████");
    expect(container.textContent).toContain("Report b2c3d4e5f6a1");
  });

  test("local server starts checked with redaction on, saves False on Save Configuration, and hides page buttons when off", async () => {
    serverA.key = null;
    serverA.docs = [{
      id: "pdf-1",
      title: "Clinic.pdf",
      text: "The clinic opens weekdays at eight.",
      metadata: { filename: "Clinic.pdf", content_type: "application/pdf", processing_status: "ready" },
    }];
    serverA.streamEvents = [{
      type: "result",
      data: {
        answer: "Opens at eight [1].",
        chunks: [],
        sources: [{
          id: "c1",
          document_id: "pdf-1",
          title: "Clinic.pdf",
          snippet_preview: "The clinic opens weekdays at eight.",
          citation_number: 1,
          start_char: 0,
          end_char: 16,
        }],
        trace_id: "trace-pdf",
        metrics: {},
        steps: [],
      },
    }];
    await mount();
    // With pages on by default, both citation preview and Library reader offer page controls.
    await openTab("Ask");
    await askQuestion("When does it open?");
    const citationOnBtn = container.querySelector('button[aria-label^="Citation 1"]') as HTMLButtonElement;
    await act(async () => { citationOnBtn.click(); });
    await settle();
    expect(container.textContent).toContain("Show original PDF page");
    const closePreview = container.querySelector('button[aria-label="Close document preview"]') as HTMLButtonElement;
    await act(async () => { closePreview.click(); });
    await settle();

    await openTab("Library");
    const openReaderOn = container.querySelector('button[aria-label="Preview Clinic.pdf"]') as HTMLButtonElement;
    expect(openReaderOn).not.toBeNull();
    await act(async () => { openReaderOn.click(); });
    await settle();
    expect(container.querySelector('[role="dialog"][aria-label="Document reader: Clinic.pdf"]')).not.toBeNull();
    expect(container.querySelector('input[aria-label="Find PDF pages"]')).not.toBeNull();
    const closeReaderOn = container.querySelector('button[aria-label="Close document reader"]') as HTMLButtonElement;
    await act(async () => { closeReaderOn.click(); });
    await settle();

    // Uncheck and save in Settings.
    await openTab("Settings");
    const box = pagesBox();
    expect(box).not.toBeNull();
    expect(container.querySelector('label[for="showOriginalPages"]')?.textContent).toBe("Show original pages");
    expect(box!.checked).toBe(true);
    expect(box!.disabled).toBe(false);
    expect(pagesRow()?.textContent).toContain("Shows the PDF page an answer came from. Personal details are not hidden on it.");
    expect(pagesRow()?.textContent).not.toContain("other people can read from this server");

    await act(async () => { box!.click(); });
    await settle();
    expect(pagesBox()!.checked).toBe(false);
    expect(pagesRow()?.textContent).toContain("Off once saved.");
    expect(serverA.configPuts ?? []).toEqual([]);

    await act(async () => { saveButton().click(); });
    await settle();
    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(1);
    expect((puts[0]!.data_policy as Record<string, unknown>).show_original_pages).toBe(false);
    expect(pagesBox()!.checked).toBe(false);

    // With pages off, neither citation preview nor Library reader offers page buttons.
    await openTab("Ask");
    const citationOffBtn = container.querySelector('button[aria-label^="Citation 1"]') as HTMLButtonElement;
    await act(async () => { citationOffBtn.click(); });
    await settle();
    expect(container.querySelector('[role="dialog"][aria-label="Source preview: Clinic.pdf"]')).not.toBeNull();
    expect(container.textContent).not.toContain("Show original PDF page");

    await openTab("Library");
    const openReaderOff = container.querySelector('button[aria-label="Preview Clinic.pdf"]') as HTMLButtonElement;
    expect(openReaderOff).not.toBeNull();
    await act(async () => { openReaderOff.click(); });
    await settle();
    expect(container.querySelector('[role="dialog"][aria-label="Document reader: Clinic.pdf"]')).not.toBeNull();
    expect(container.querySelector('input[aria-label="Find PDF pages"]')).toBeNull();
    expect(container.textContent).not.toContain("Find pages");
  });

  test("unticking and ticking again saves nothing, so a setting nobody chose stays that way", async () => {
    serverA.key = null;
    await mount();
    await openTab("Settings");
    await act(async () => { pagesBox()!.click(); });
    await settle();
    expect(pagesBox()!.checked).toBe(false);
    await act(async () => { pagesBox()!.click(); });
    await settle();
    expect(pagesBox()!.checked).toBe(true);

    await act(async () => { saveButton().click(); });
    await settle();
    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(1);
    expect((puts[0]!.data_policy as Record<string, unknown>).show_original_pages).toBeNull();
  });

  test("page buttons go away when the server starts asking for a key", async () => {
    serverA.key = null;
    serverA.docs = [{
      id: "pdf-1",
      title: "Clinic.pdf",
      text: "The clinic opens weekdays at eight.",
      metadata: { filename: "Clinic.pdf", content_type: "application/pdf", processing_status: "ready" },
    }];
    await mount();
    await openTab("Library");
    const openReader = async () => {
      const open = container.querySelector('button[aria-label="Preview Clinic.pdf"]') as HTMLButtonElement;
      await act(async () => { open.click(); });
      await settle();
    };
    await openReader();
    expect(container.querySelector('input[aria-label="Find PDF pages"]')).not.toBeNull();
    const close = container.querySelector('button[aria-label="Close document reader"]') as HTMLButtonElement;
    await act(async () => { close.click(); });
    await settle();

    // No key in the console: the setting and the security report both answer 401 now.
    serverA.key = GOOD_KEY;
    await openTab("Settings");
    const reset = [...container.querySelectorAll("button")].find(
      node => node.textContent?.trim() === "Reset",
    ) as HTMLButtonElement;
    await act(async () => { reset.click(); });
    await settle();

    await openTab("Library");
    await openReader();
    expect(container.querySelector('[role="dialog"][aria-label="Document reader: Clinic.pdf"]')).not.toBeNull();
    expect(container.querySelector('input[aria-label="Find PDF pages"]')).toBeNull();
  });

  test("API-key server starts unchecked with extra warning, and checking + saving turns it on", async () => {
    storeSessionKey(GOOD_KEY);
    await mount();
    await openTab("Settings");

    const box = pagesBox();
    expect(box).not.toBeNull();
    expect(box!.checked).toBe(false);
    expect(box!.disabled).toBe(false);
    expect(pagesRow()?.textContent).toContain("Off until you turn it on, because other people can read from this server.");

    await act(async () => { box!.click(); });
    await settle();
    expect(pagesBox()!.checked).toBe(true);
    expect(pagesRow()?.textContent).toContain("On once saved.");

    await act(async () => { saveButton().click(); });
    await settle();
    const puts = serverA.configPuts ?? [];
    expect(puts.length).toBe(1);
    expect((puts[0]!.data_policy as Record<string, unknown>).show_original_pages).toBe(true);
    expect(pagesBox()!.checked).toBe(true);
  });

  test("AUTORAG_PII_REDACT locks the Show original pages checkbox off and explains why", async () => {
    storeSessionKey(GOOD_KEY);
    serverA.dataPolicy = { ...DEFAULT_DATA_POLICY, show_original_pages: true };
    serverA.redactEnv = true;
    await mount();
    await openTab("Settings");

    const box = pagesBox();
    expect(box).not.toBeNull();
    expect(box!.checked).toBe(false);
    expect(box!.disabled).toBe(true);
    expect(pagesRow()?.textContent).toContain("AUTORAG_PII_REDACT");
  });
});
