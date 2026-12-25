import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";

// Only register when this file runs on its own; App.connection.test.tsx
// registers and unregisters its own window.
const ownsDom = !GlobalRegistrator.isRegistered;
if (ownsDom) GlobalRegistrator.register({ url: "http://localhost:3000/" });
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const { act, createElement } = await import("react");
// Same as App.connection.test.tsx: load the renderer without optional profiling.
const { createRoot } = await (async () => {
  const timeStamp = console.timeStamp;
  try {
    console.timeStamp = undefined as unknown as typeof console.timeStamp;
    return await import("react-dom/client");
  } finally {
    console.timeStamp = timeStamp;
  }
})();
const { ProviderCarousel } = await import("./ProviderCarousel");
const { SavedProviderKeys } = await import("./SavedProviderKeys");
const { ProviderConfig } = await import("./ProviderConfig");
type AppConfig = import("@/types").AppConfig;

const API = "http://api.test";
const realFetch = globalThis.fetch;
const realConfirm = window.confirm;
let container: HTMLElement;
let root: ReturnType<typeof createRoot> | null = null;
let requests: { method: string; path: string; key: string | null }[];
let respond: (method: string, path: string) => Response | Promise<Response>;

const settle = async () => {
  for (let i = 0; i < 4; i += 1) await act(async () => { await new Promise(resolve => setTimeout(resolve, 0)); });
};
const render = async (element: ReturnType<typeof createElement>) => {
  await act(async () => { root!.render(element); });
  await settle();
};
const button = (name: string) => [...container.querySelectorAll("button")].find(
  node => node.textContent?.trim() === name || node.getAttribute("aria-label") === name,
) as HTMLButtonElement;
const click = async (name: string) => {
  await act(async () => { button(name).click(); });
  await settle();
};

beforeEach(() => {
  requests = [];
  respond = () => Response.json({});
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const method = init?.method ?? "GET";
    const path = String(input).replace(API, "");
    requests.push({ method, path, key: new Headers(init?.headers).get("X-API-Key") });
    return respond(method, path);
  }) as typeof fetch;
  container = document.createElement("div");
  document.body.replaceChildren(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root!.unmount());
  root = null;
  globalThis.fetch = realFetch;
  window.confirm = realConfirm;
});

afterAll(async () => {
  if (ownsDom) await GlobalRegistrator.unregister();
});

describe("a provider card", () => {
  const config = {
    provider: { name: "OpenAI", base_url: "https://api.openai.com/v1", api_key: "sk-typed-for-openai" },
  } as unknown as AppConfig;
  const saved: AppConfig[] = [];
  const card = () => createElement(ProviderCarousel, {
    config,
    isSavingConfig: false,
    handleSaveConfig: () => {},
    persistConfig: async (next: AppConfig) => { saved.push(next); throw new Error("refused"); },
    localProviders: [],
    localProvidersStatus: "ready",
    refreshLocalProviders: () => {},
    localSelections: {},
    setLocalSelection: () => {},
    applyLocalProvider: () => {},
    apiBaseUrl: API,
    isConnected: true,
  });

  test("sends no key that was typed for another provider", async () => {
    saved.length = 0;
    await render(card());
    await click("Ollama Cloud");
    await click("Apply Ollama Cloud");
    expect(saved.length).toBe(1);
    expect(saved[0]!.provider?.base_url).toBe("https://ollama.com");
    expect(saved[0]!.provider?.api_key).toBe("");
    expect(JSON.stringify(saved[0])).not.toContain("sk-typed-for-openai");
  });

  test("OpenRouter does the same", async () => {
    saved.length = 0;
    respond = (_, path) => path.endsWith("/status")
      ? Response.json({ available: true, default_model: "a/b" })
      : Response.json([{ id: "a/b", name: "A B" }]);
    await render(card());
    await click("OpenRouter");
    const trigger = container.querySelector('[aria-label="OpenRouter model for all roles"]') as HTMLElement;
    await act(async () => {
      trigger.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, button: 0, pointerType: "mouse" }));
      trigger.click();
    });
    await settle();
    const option = document.querySelector('[role="option"]') as HTMLElement;
    await act(async () => {
      option.dispatchEvent(new PointerEvent("pointerup", { bubbles: true, button: 0, pointerType: "mouse" }));
      option.click();
    });
    await settle();
    await click("Apply OpenRouter");
    expect(saved.length).toBe(1);
    expect(saved[0]!.provider?.base_url).toBe("https://openrouter.ai/api/v1");
    expect(saved[0]!.provider?.api_key).toBe("");
  });
});

describe("saved keys", () => {
  const openai = { name: "OPENAI_API_KEY", used_by: ["OpenAI"], saved: true, from_environment: false };
  const fromServer = { name: "GOOGLE_API_KEY", used_by: ["Google"], saved: false, from_environment: true };
  const list = (saving = false) =>
    createElement(SavedProviderKeys, { apiBaseUrl: API, apiKey: "admin-key", isConnected: true, saving });

  test("removes one after asking, and says who will stop working", async () => {
    let asked = "";
    respond = method => Response.json(method === "DELETE" ? [fromServer] : [openai, fromServer]);
    await render(list());
    expect(container.textContent).toContain("OPENAI_API_KEY");
    expect(button("Remove saved key GOOGLE_API_KEY")).toBeUndefined();
    expect(container.textContent).toContain("Set as an environment variable on the server.");

    window.confirm = question => { asked = question ?? ""; return false; };
    await click("Remove saved key OPENAI_API_KEY");
    expect(asked).toContain("OpenAI will stop working");
    expect(requests.filter(request => request.method === "DELETE")).toEqual([]);

    window.confirm = () => true;
    await click("Remove saved key OPENAI_API_KEY");
    expect(requests.at(-1)).toEqual({ method: "DELETE", path: "/config/provider-keys/OPENAI_API_KEY", key: "admin-key" });
    expect(container.textContent).not.toContain("OPENAI_API_KEY");
  });

  test("the settings page forgets its own copy, so the next save cannot bring the key back", async () => {
    const old = { name: "OpenAI", base_url: "https://api.openai.com/v1", api_key: "sk-from-an-old-file" };
    let page = {
      provider: old,
      provider_profiles: [
        { name: "work", provider: old },
        { name: "home", provider: { name: "House", base_url: "https://models.example.org/v1", api_key: "sk-house" } },
      ],
    } as unknown as AppConfig;
    let failed = false;
    respond = (method, path) => {
      if (!path.endsWith("/provider-keys") && method !== "DELETE") return Response.json([]);
      if (method === "DELETE" && failed) return Response.json({ detail: "locked" }, { status: 500 });
      return Response.json(method === "DELETE" ? [] : [openai]);
    };
    window.confirm = () => true;
    const settings = () => createElement(ProviderConfig, {
      config: page,
      setConfig: (update: unknown) => { page = (typeof update === "function" ? update(page) : update) as AppConfig; },
      apiBaseUrl: API,
      apiKey: "admin-key",
      isConnected: true,
      isSavingConfig: false,
      modelOptions: [],
      selectedProfile: "work",
      newProfileName: "",
    } as unknown as Parameters<typeof ProviderConfig>[0]);
    await render(settings());

    failed = true;
    await click("Remove saved key OPENAI_API_KEY");
    expect(page.provider?.api_key).toBe("sk-from-an-old-file");

    failed = false;
    await click("Remove saved key OPENAI_API_KEY");
    expect(JSON.stringify(page)).not.toContain("sk-from-an-old-file");
    expect(page.provider_profiles[1]!.provider.api_key).toBe("sk-house");
  });

  test("keeps the key in the list and says so when removing failed", async () => {
    respond = method => method === "DELETE"
      ? Response.json({ detail: "The key could not be removed: locked" }, { status: 500 })
      : Response.json([openai]);
    window.confirm = () => true;
    await render(list());
    await click("Remove saved key OPENAI_API_KEY");
    expect(container.querySelector('[role="alert"]')?.textContent).toBe("The key could not be removed: locked");
    expect(container.textContent).toContain("OPENAI_API_KEY");
  });

  test("shows nothing when there are none, and looks again after a save", async () => {
    let keys: unknown[] = [];
    respond = () => Response.json(keys);
    await render(list());
    expect(container.textContent).toBe("");
    keys = [openai];
    await render(list(true));
    await render(list(false));
    expect(container.textContent).toContain("OPENAI_API_KEY");
  });
});
