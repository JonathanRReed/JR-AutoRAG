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
const { App } = await import("./App");

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

const deferred = () => {
  let resolve!: () => void;
  const promise = new Promise<void>(res => {
    resolve = res;
  });
  return { promise, resolve };
};

const realFetch = globalThis.fetch;
let uploadGate: Promise<void> | null = null;
let textIngestGate: Promise<void> | null = null;
let docs: Array<{ id: string; title: string; text: string; metadata: Record<string, string> }> = [];
let box: HTMLElement;
let root: ReturnType<typeof createRoot> | null = null;

const fakeFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = new URL(String(input), location.href);
  const method = (init?.method ?? "GET").toUpperCase();
  const path = url.pathname;

  if (path === "/healthz") return json(200, { status: "ok" });
  if (path === "/security/posture") {
    return json(200, {
      level: "local_only",
      summary: "synthetic",
      settings: { auth_enabled: false, api_keys_configured: false, exposed_mode: false, rate_limit_enabled: true },
      checks: [],
      recommendations: [],
    });
  }
  if (path === "/config") {
    return json(200, {
      profile: "Default",
      deployment_profile: "local",
      provider: { name: "Synthetic" },
      provider_profiles: [],
      retrieval: {},
      ingest: {},
      backends: {},
      fallbacks: {},
    });
  }
  if (path === "/config/policy") {
    return json(200, {
      deployment_profile: "local_only",
      data_policy: {},
      guardrails: {},
      backends: {},
      fallbacks: {},
    });
  }
  if (path === "/onboarding") {
    return json(200, {
      flow: { steps: [], current_step: 0, progress: 0, is_complete: false },
      demo_mode: false,
      demo_seeded: false,
      document_count: docs.length,
      demo_document_count: 0,
      sample_documents: [],
      example_queries: [],
    });
  }
  if (path === "/documents" && method === "GET") return json(200, docs);
  if (path === "/documents/upload" && method === "POST") {
    const file = (init?.body as FormData).get("file") as File;
    if (uploadGate) await uploadGate;
    const id = `up-${file.name}`;
    docs = [...docs, { id, title: file.name, text: "", metadata: { processing_status: "ready" } }];
    return json(200, { document_id: id, title: file.name, chunk_count: 1 });
  }
  if (path === "/documents/text" && method === "POST") {
    const body = JSON.parse(String(init?.body ?? "{}")) as { title?: string; text?: string };
    if (textIngestGate) await textIngestGate;
    const id = `txt-${docs.length + 1}`;
    docs = [...docs, { id, title: body.title || "Untitled", text: body.text || "", metadata: { processing_status: "ready" } }];
    return json(200, { document_id: id, title: body.title || "Untitled", chunk_count: 1 });
  }
  if (["/providers/local", "/monitoring/traces", "/experiments", "/evaluation/runs"].includes(path)) return json(200, []);
  if (path === "/monitoring/cache") return json(200, {});
  return json(404, { detail: "Not modeled" });
}) as typeof fetch;

const settle = async () => {
  for (let i = 0; i < 8; i += 1) {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0));
    });
  }
};

const mountLibrary = async () => {
  localStorage.setItem("activeTab", "documents");
  box = document.createElement("div");
  document.body.appendChild(box);
  root = createRoot(box);
  await act(async () => {
    root!.render(createElement(ToastProvider, null, createElement(App)));
  });
  await settle();
};

const setField = async (selector: string, value: string) => {
  const el = box.querySelector(selector) as HTMLInputElement | HTMLTextAreaElement;
  const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")!.set!;
  await act(async () => {
    setter.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await settle();
};

const titleInput = () => box.querySelector("#ingestTitle") as HTMLInputElement;
const textInput = () => box.querySelector("#ingestText") as HTMLTextAreaElement;

const clickButton = async (label: string) => {
  const button = [...box.querySelectorAll("button")].find(
    node => node.getAttribute("aria-label") === label || node.textContent?.trim() === label,
  ) as HTMLButtonElement | undefined;
  if (!button) throw new Error(`Button not found: ${label}`);
  await act(async () => {
    button.click();
  });
  await settle();
};

const uploadFile = async (name: string) => {
  const input = box.querySelector("#document-upload-input") as HTMLInputElement;
  const file = new File(["hello"], name, { type: "text/plain" });
  Object.defineProperty(input, "files", { configurable: true, value: [file] });
  await act(async () => {
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await settle();
};

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  docs = [];
  uploadGate = null;
  textIngestGate = null;
  globalThis.fetch = fakeFetch;
});

afterEach(async () => {
  if (root) {
    await act(async () => root!.unmount());
    root = null;
  }
  box?.remove();
  globalThis.fetch = realFetch;
  performance.clearMarks();
  performance.clearMeasures();
});

afterAll(async () => {
  await GlobalRegistrator.unregister();
});

describe("T12-V1 / T12-V2: Quick Text Ingest fields", () => {
  test("T12-V1: a finished file upload leaves Quick Text title and text alone", async () => {
    await mountLibrary();
    const gate = deferred();
    uploadGate = gate.promise;

    await uploadFile("notes.txt");
    await setField("#ingestTitle", "Draft title");
    await setField("#ingestText", "Draft body typed during upload");

    gate.resolve();
    await settle();

    expect(titleInput().value).toBe("Draft title");
    expect(textInput().value).toBe("Draft body typed during upload");
  });

  test("T12-V2: a finished text ingest keeps newer edits and clears untouched fields", async () => {
    await mountLibrary();

    // Case 1: user edits title and text while ingest is in flight -> both kept
    const gate = deferred();
    textIngestGate = gate.promise;
    await setField("#ingestTitle", "First title");
    await setField("#ingestText", "First note");
    await clickButton("Ingest Text");

    await setField("#ingestTitle", "Second title");
    await setField("#ingestText", "Second note");

    gate.resolve();
    await settle();

    expect(titleInput().value).toBe("Second title");
    expect(textInput().value).toBe("Second note");

    // Case 2: user leaves title and text untouched -> both cleared
    textIngestGate = null;
    await clickButton("Ingest Text");

    expect(titleInput().value).toBe("");
    expect(textInput().value).toBe("");
  });
});
