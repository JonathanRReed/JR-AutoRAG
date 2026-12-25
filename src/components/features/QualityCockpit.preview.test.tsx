import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";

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

let container: HTMLElement;
let root: ReturnType<typeof createRoot> | null = null;

beforeEach(() => {
    document.body.innerHTML = "";
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(async () => {
    if (root) {
        await act(async () => root!.unmount());
        root = null;
    }
    container?.remove();
});

afterAll(async () => {
    if (ownsDom) await GlobalRegistrator.unregister();
});

test("QualityCockpit preview shows preview.warnings and the PDF's real page_count", async () => {
    const originalFetch = globalThis.fetch;
    const warning = "Pages 2-5 of 5 could not be fully read, so answers may miss what is on them.";

    globalThis.fetch = (async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/documents/doc-1/preview")) {
            return new Response(
                JSON.stringify({
                    document_id: "doc-1",
                    title: "harbour-report.pdf",
                    parser_provider: "native",
                    parser_engine: "pypdf",
                    confidence: 0.19,
                    used_ocr: false,
                    page_count: 5,
                    block_count: 1,
                    warnings: [warning],
                    blocks: [{ type: "text", text: "Cover text", page: 1, confidence: 0.95, metadata: {} }],
                    pages: [],
                }),
                { status: 200, headers: { "Content-Type": "application/json" } },
            );
        }
        if (url.includes("/config/recommendations")) {
            return new Response(
                JSON.stringify({
                    deployment_profile: "local_only",
                    document_count: 1,
                    parser_counts: { native: 1 },
                    low_confidence_documents: 1,
                    processing_errors: 0,
                    active_features: {},
                    recommendations: [],
                }),
                { status: 200, headers: { "Content-Type": "application/json" } },
            );
        }
        return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    }) as unknown as typeof fetch;

    try {
        await act(async () => {
            root!.render(
                createElement(QualityCockpit, {
                    documents: [
                        {
                            id: "doc-1",
                            title: "harbour-report.pdf",
                            text: "Cover text",
                            metadata: { pages_total: "5", pages_unread: "2-5" },
                        },
                    ],
                    buildUrl: (path: string) => `http://127.0.0.1:8000${path}`,
                    buildHeaders: () => new Headers(),
                    onPresetPromoted: () => {},
                }),
            );
        });
        for (let i = 0; i < 4; i += 1) {
            await act(async () => {
                await new Promise(resolve => setTimeout(resolve, 0));
            });
        }

        const previewBtn = [...container.querySelectorAll("button")].find(
            btn => btn.textContent?.trim() === "Preview",
        );
        expect(previewBtn).toBeDefined();
        await act(async () => {
            previewBtn!.click();
        });
        for (let i = 0; i < 4; i += 1) {
            await act(async () => {
                await new Promise(resolve => setTimeout(resolve, 0));
            });
        }

        expect(container.textContent).toContain(warning);
        const pagesCard = [...container.querySelectorAll("div")].find(div => div.children.length === 2 && div.firstElementChild?.textContent === "Pages");
        expect(pagesCard?.lastElementChild?.textContent).toBe("5");
    } finally {
        globalThis.fetch = originalFetch;
    }
});
