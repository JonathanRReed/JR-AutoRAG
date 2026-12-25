import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, expect, test } from "bun:test";
import type { EvalRunSummary } from "@/types";

const ownsDom = !GlobalRegistrator.isRegistered;
if (ownsDom) GlobalRegistrator.register({ url: "http://localhost:3000/" });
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
const { QualityCockpit } = await import("./QualityCockpit");

const realFetch = globalThis.fetch;
let container: HTMLElement | null = null;
let root: ReturnType<typeof createRoot> | null = null;

const settle = async () => {
  for (let i = 0; i < 6; i += 1) {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0));
    });
  }
};

const makeRun = (overrides: Partial<EvalRunSummary> = {}): EvalRunSummary => ({
  run_id: "run-1",
  golden_set_name: "notice",
  timestamp: "2026-12-24T12:00:00Z",
  retrieval_metrics: { recall_at_k: 1, mrr: 1, ndcg: 1, citation_coverage: 1 },
  answer_metrics: { faithfulness: 0.9, completeness: 1, refusal_accuracy: 1, coherence: 0.9 },
  duration_ms: 100,
  report_sha256: "abcdef1234567890",
  audit: {
    golden_set: {
      name: "notice",
      case_count: 4,
      source_label_count: 4,
      answered_count: 3,
      fingerprint: "golden123456",
    },
  },
  ...overrides,
});

const renderCockpit = async (runs: EvalRunSummary[]) => {
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const body = url.endsWith("/evaluation/runs")
      ? runs
      : url.endsWith("/experiments")
        ? []
        : { document_count: 1, low_confidence_documents: 0, recommendations: [] };
    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }) as typeof fetch;

  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  await act(async () => {
    root!.render(createElement(QualityCockpit, {
      documents: [],
      buildUrl: (path: string) => `http://localhost:8000${path}`,
      buildHeaders: (extra?: HeadersInit) => new Headers(extra),
      onPresetPromoted: () => {},
    }));
  });
  await settle();
  return container;
};

afterEach(async () => {
  await act(async () => root?.unmount());
  root = null;
  container?.remove();
  container = null;
  globalThis.fetch = realFetch;
});

afterAll(async () => {
  if (ownsDom) await GlobalRegistrator.unregister();
});

test("latest-run card shows x of y questions answered for any partly answered run", async () => {
  const host = await renderCockpit([makeRun()]);
  expect(host.textContent).toContain("3 of 4 questions answered");
  expect(host.textContent).toContain("90%");
});

test("latest-run card shows 0 of y questions answered and Unscored when none were answered", async () => {
  const host = await renderCockpit([
    makeRun({
      audit: {
        golden_set: {
          name: "notice",
          case_count: 4,
          source_label_count: 4,
          answered_count: 0,
          fingerprint: "golden123456",
        },
      },
    }),
  ]);
  expect(host.textContent).toContain("0 of 4 questions answered");
  expect(host.textContent).toContain("Unscored");
});

test("latest-run card omits the partial-answer note when every question was answered", async () => {
  const host = await renderCockpit([
    makeRun({
      audit: {
        golden_set: {
          name: "notice",
          case_count: 4,
          source_label_count: 4,
          answered_count: 4,
          fingerprint: "golden123456",
        },
      },
    }),
  ]);
  expect(host.textContent).not.toContain("questions answered");
});
