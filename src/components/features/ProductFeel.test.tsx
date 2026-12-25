import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";

const ownsDom = !GlobalRegistrator.isRegistered;
if (ownsDom) GlobalRegistrator.register({ url: "http://localhost:3000/" });
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const { act, createElement, useRef, useState } = await import("react");
const { createRoot } = await (async () => {
    const timeStamp = console.timeStamp;
    try {
        console.timeStamp = undefined as unknown as typeof console.timeStamp;
        return await import("react-dom/client");
    } finally {
        console.timeStamp = timeStamp;
    }
})();

const { ChatInterface, WhyAnswerPanel } = await import("./ChatInterface");
const { CommandPalette } = await import("./CommandPalette");
const { IngestPanel } = await import("./IngestPanel");
const { TraceLog } = await import("./TraceLog");
const { WatchedFoldersCard } = await import("./WatchedFoldersCard");
const { DocumentReaderDrawer } = await import("./DocumentReaderDrawer");
const { ShortcutsModal } = await import("./ShortcutsModal");
const { AdvancedRAGSettings } = await import("./AdvancedRAGSettings");
const { ErrorBoundary } = await import("@/components/ErrorBoundary");
const { ToastProvider } = await import("@/components/ui/toast");

let container: HTMLElement;
let root: ReturnType<typeof createRoot> | null = null;

const render = async (element: ReturnType<typeof createElement>) => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    await act(async () => {
        root!.render(createElement(ToastProvider, null, element));
    });
};

const settle = async () => {
    for (let i = 0; i < 4; i += 1) {
        await act(async () => {
            await new Promise(resolve => setTimeout(resolve, 0));
        });
    }
};

beforeEach(() => {
    document.body.innerHTML = "";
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

describe("Product feel & trust-first citation inspection", () => {
    test("clicking citation [1] resolves by document_id, highlights exact span, and closes on Escape", async () => {
        const docs = [
            {
                id: "doc-old",
                title: "Security Handbook",
                text: "Older draft policy without the retention clause.",
                metadata: {},
            },
            {
                id: "doc-current",
                title: "Security Handbook",
                text: "Prefix text. Records must be retained for seven years. Suffix text.",
                metadata: {},
            },
        ];

        const queryResult = {
            answer: "Records are kept for seven years [1].",
            chunks: [],
            sources: [
                {
                    id: "chunk-99",
                    document_id: "doc-current",
                    title: "Security Handbook",
                    snippet_preview: "Records must be retained for seven years.",
                    citation_number: 1,
                    score: 0.94,
                    start_char: 13,
                    end_char: 54,
                },
            ],
            trace_id: "trace-span",
            metrics: { duration_ms: 85 },
            steps: [],
        };

        await render(createElement(ChatInterface, {
            question: "",
            setQuestion: () => {},
            isQuerying: false,
            handleAsk: () => {},
            queryResult,
            documents: docs,
            selectedDocumentIds: [],
            setSelectedDocumentIds: () => {},
            history: [
                { role: "user", content: "What is the retention rule?" },
                { role: "assistant", content: queryResult.answer },
            ],
        }));

        // The Markdown reader is loaded with the first answer.
        for (let i = 0; i < 50 && !container.querySelector('button[aria-label^="Citation 1"]'); i += 1) await settle();
        const citationButton = container.querySelector('button[aria-label^="Citation 1"]') as HTMLButtonElement;
        expect(citationButton).not.toBeNull();

        await act(async () => {
            citationButton.click();
        });
        await settle();

        const dialog = container.querySelector('[role="dialog"]');
        expect(dialog).not.toBeNull();
        expect(dialog!.textContent).toContain("Prefix text.");
        expect(dialog!.textContent).not.toContain("Older draft policy");

        const mark = container.querySelector('[data-testid="verified-citation-span"]');
        expect(mark?.textContent).toBe("Records must be retained for seven years.");

        await act(async () => {
            window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
        });
        await settle();

        expect(container.querySelector('[role="dialog"]')).toBeNull();
    });

    test("Copy button shows an inline Copied decal instead of a corner toast", async () => {
        const originalClipboard = navigator.clipboard;
        let copiedText = "";
        Object.defineProperty(navigator, "clipboard", {
            configurable: true,
            value: {
                writeText: async (text: string) => {
                    copiedText = text;
                },
            },
        });

        try {
            await render(createElement(ChatInterface, {
                question: "",
                setQuestion: () => {},
                isQuerying: false,
                handleAsk: () => {},
                queryResult: null,
                documents: [],
                selectedDocumentIds: [],
                setSelectedDocumentIds: () => {},
                history: [
                    { role: "user", content: "Hello" },
                    { role: "assistant", content: "Verified answer body." },
                ],
            }));

            const copyBtn = container.querySelector('button[aria-label="Copy message to clipboard"]') as HTMLButtonElement;
            expect(copyBtn).not.toBeNull();

            await act(async () => {
                copyBtn.click();
            });
            await settle();

            expect(copiedText).toBe("Verified answer body.");
            expect(copyBtn.textContent).toContain("Copied");
            expect(container.querySelector('button[aria-label="Dismiss notification"]')).toBeNull();
        } finally {
            Object.defineProperty(navigator, "clipboard", {
                configurable: true,
                value: originalClipboard,
            });
        }
    });

    test("IngestPanel surfaces unsupported formats and >25 MB files inline instead of dropping them silently", async () => {
        const uploads: string[] = [];

        function Harness() {
            const fileRef = useRef<HTMLInputElement>(null);
            return createElement(IngestPanel, {
                ingestTitle: "Test",
                setIngestTitle: () => {},
                ingestText: "",
                setIngestText: () => {},
                isIngesting: false,
                handleIngest: () => {},
                ingestSync: true,
                setIngestSync: () => {},
                documents: [],
                handleDeleteDocument: () => {},
                handleDeleteAllDocuments: () => {},
                isUploadingFile: false,
                startUploadBatch: () => ({
                    isCurrent: () => true,
                    upload: async (file: File) => {
                        uploads.push(file.name);
                        return { document_id: "d1", title: file.name, chunk_count: 1 };
                    },
                    waitUntilReady: async () => {},
                }),
                fileInputRef: fileRef,
                formatDateTime: () => "",
                langextractProfileOverride: "__global__",
                setLangextractProfileOverride: () => {},
                langextractPromptOverride: "",
                setLangextractPromptOverride: () => {},
                ocrPolicy: "auto",
                setOcrPolicy: () => {},
            });
        }

        await render(createElement(Harness));

        const badExt = new File(["binary"], "payload.exe", { type: "application/octet-stream" });
        const huge = new File(["x"], "archive.pdf", { type: "application/pdf" });
        Object.defineProperty(huge, "size", { value: 26 * 1024 * 1024 });

        const fileInput = container.querySelector('input[aria-label="Upload documents"]') as HTMLInputElement;
        Object.defineProperty(fileInput, "files", { configurable: true, value: [badExt, huge] });

        await act(async () => {
            fileInput.dispatchEvent(new Event("change", { bubbles: true }));
        });
        await settle();

        expect(uploads).toEqual([]);
        const alert = container.querySelector('[role="alert"]');
        expect(alert?.textContent).toContain("payload.exe");
        expect(alert?.textContent).toContain("archive.pdf");
        expect(alert?.textContent).toContain("25 MB");
    });

    test("IngestPanel accepts xlsx, pptx, eml, html, and htm files", async () => {
        const uploads: string[] = [];

        function Harness() {
            const fileRef = useRef<HTMLInputElement>(null);
            return createElement(IngestPanel, {
                ingestTitle: "Test",
                setIngestTitle: () => {},
                ingestText: "",
                setIngestText: () => {},
                isIngesting: false,
                handleIngest: () => {},
                ingestSync: true,
                setIngestSync: () => {},
                documents: [],
                handleDeleteDocument: () => {},
                handleDeleteAllDocuments: () => {},
                isUploadingFile: false,
                startUploadBatch: () => ({
                    isCurrent: () => true,
                    upload: async (file: File) => {
                        uploads.push(file.name);
                        return { document_id: "d1", title: file.name, chunk_count: 1 };
                    },
                    waitUntilReady: async () => {},
                }),
                fileInputRef: fileRef,
                formatDateTime: () => "",
                langextractProfileOverride: "__global__",
                setLangextractProfileOverride: () => {},
                langextractPromptOverride: "",
                setLangextractPromptOverride: () => {},
                ocrPolicy: "auto",
                setOcrPolicy: () => {},
            });
        }

        await render(createElement(Harness));

        const fileInput = container.querySelector('input[aria-label="Upload documents"]') as HTMLInputElement;
        for (const ext of [".xlsx", ".pptx", ".eml", ".html", ".htm"]) {
            expect(fileInput.accept).toContain(ext);
        }

        const accepted = [
            new File(["a"], "sheet.xlsx", { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" }),
            new File(["b"], "deck.pptx", { type: "application/vnd.openxmlformats-officedocument.presentationml.presentation" }),
            new File(["c"], "mail.eml", { type: "message/rfc822" }),
            new File(["d"], "page.html", { type: "text/html" }),
            new File(["e"], "notes.htm", { type: "text/html" }),
        ];
        Object.defineProperty(fileInput, "files", { configurable: true, value: accepted });

        await act(async () => {
            fileInput.dispatchEvent(new Event("change", { bubbles: true }));
        });
        await settle();

        expect(uploads).toEqual(["sheet.xlsx", "deck.pptx", "mail.eml", "page.html", "notes.htm"]);
        expect(container.querySelector('[role="alert"]')).toBeNull();
    });

    test("TraceLog links aria-controls to expanded details and repeats zero-match search with Clear filters", async () => {
        await render(createElement(TraceLog, {
            isEvaluating: false,
            handleEvaluation: () => {},
            evaluationSummary: "",
            formatNumber: (v) => String(v ?? 0),
            traces: [
                {
                    id: "t-42",
                    prompt: "Where are keys rotated?",
                    answer: "Keys rotate every 90 days.",
                    metrics: { coverage: 0.85, duration_ms: 140, tokens: 120 },
                    steps: [{ name: "retrieval", duration_ms: 40, details: {}, status: "completed" }],
                },
            ],
        }));

        const moreBtn = [...container.querySelectorAll("button")].find(b => b.getAttribute("aria-controls") === "trace-details-t-42") as HTMLButtonElement;
        expect(moreBtn).toBeDefined();

        await act(async () => {
            moreBtn.click();
        });
        await settle();

        expect(container.querySelector("#trace-details-t-42")?.textContent).toContain("Keys rotate every 90 days.");

        const search = container.querySelector("#trace-search") as HTMLInputElement;
        await act(async () => {
            const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
            setter?.call(search, "nonexistent-needle");
            search.dispatchEvent(new Event("input", { bubbles: true }));
        });
        await settle();

        expect(container.textContent).toContain('No traces matched "nonexistent-needle".');
        const clearBtn = [...container.querySelectorAll("button")].find(b => b.textContent?.trim() === "Clear filters") as HTMLButtonElement;
        expect(clearBtn).toBeDefined();

        await act(async () => {
            clearBtn.click();
        });
        await settle();

        expect(container.textContent).toContain("Where are keys rotated?");
    });

    test("ErrorBoundary isolates region failures without crashing sibling content", async () => {
        const originalError = console.error;
        console.error = () => {};
        function Crasher(): React.ReactElement {
            throw new Error("boom");
        }

        try {
            await render(createElement("div", null,
                createElement("p", { "data-testid": "healthy-sibling" }, "Still running"),
                createElement(ErrorBoundary, { region: "Metrics", children: createElement(Crasher) }),
            ));

            expect(container.querySelector('[data-testid="healthy-sibling"]')?.textContent).toBe("Still running");
            const alert = container.querySelector('[role="alert"]');
            expect(alert?.textContent).toContain("Metrics could not render");
            expect(alert?.textContent).toContain("Retry section");
        } finally {
            console.error = originalError;
        }
    });

    test("ConflictCallout renders zero DOM nodes on clean answers and compares conflicting claims side by side with source jump", async () => {
        const docs = [
            {
                id: "doc-a",
                title: "2024 Retention Memo",
                text: "Retention window is five years for tax records.",
                metadata: {},
                trust_level: "verified" as const,
            },
            {
                id: "doc-b",
                title: "2026 Compliance Handbook",
                text: "Retention window is seven years for all tax records.",
                metadata: {},
                trust_level: "unverified" as const,
            },
        ];

        const cleanResult = {
            answer: "Records are kept for seven years [1].",
            chunks: [],
            sources: [
                {
                    id: "chunk-1",
                    document_id: "doc-b",
                    title: "2026 Compliance Handbook",
                    snippet_preview: "Retention window is seven years.",
                    citation_number: 1,
                    score: 0.92,
                },
            ],
            trace_id: "trace-clean",
            metrics: { duration_ms: 90 },
            steps: [],
        };

        await render(createElement(ChatInterface, {
            question: "",
            setQuestion: () => {},
            isQuerying: false,
            handleAsk: () => {},
            queryResult: cleanResult,
            documents: docs,
            selectedDocumentIds: [],
            setSelectedDocumentIds: () => {},
            history: [
                { role: "user", content: "What is the retention rule?" },
                { role: "assistant", content: cleanResult.answer },
            ],
        }));

        expect(container.querySelector('[data-testid="conflict-callout"]')).toBeNull();

        await act(async () => root!.unmount());
        root = null;
        container.remove();

        const conflictingResult = {
            ...cleanResult,
            trace_id: "trace-conflict",
            conflicts: [
                {
                    claim_a: "Tax records are kept for 5 years.",
                    claim_b: "Tax records are kept for 7 years.",
                    doc_id_a: "doc-a",
                    doc_id_b: "doc-b",
                    title_a: "2024 Retention Memo",
                    title_b: "2026 Compliance Handbook",
                    trust_level_a: "verified" as const,
                    trust_level_b: "unverified" as const,
                    conflict_type: "numeric_mismatch",
                },
                {
                    claim_a: "Quarterly audit starts in March.",
                    claim_b: "Quarterly audit starts in April.",
                    doc_id_a: "doc-a",
                    doc_id_b: "doc-b",
                    title_a: "2024 Retention Memo",
                    title_b: "2026 Compliance Handbook",
                    conflict_type: "date_mismatch",
                },
            ],
        };

        await render(createElement(ChatInterface, {
            question: "",
            setQuestion: () => {},
            isQuerying: false,
            handleAsk: () => {},
            queryResult: conflictingResult,
            documents: docs,
            selectedDocumentIds: [],
            setSelectedDocumentIds: () => {},
            history: [
                { role: "user", content: "What is the retention rule?" },
                { role: "assistant", content: conflictingResult.answer },
            ],
        }));

        const callout = container.querySelector('[data-testid="conflict-callout"]');
        expect(callout).not.toBeNull();
        expect(callout!.textContent).toContain("Different number");
        expect(callout!.textContent).toContain("Tax records are kept for 5 years.");
        expect(callout!.textContent).toContain("Tax records are kept for 7 years.");
        expect(callout!.textContent).toContain("Show 1 more disagreement");

        const inspectBtn = [...callout!.querySelectorAll("button")].find(b => b.textContent?.trim() === "Inspect Source A") as HTMLButtonElement;
        expect(inspectBtn).toBeDefined();

        await act(async () => {
            inspectBtn.click();
        });
        await settle();

        const dialog = container.querySelector('[role="dialog"]');
        expect(dialog).not.toBeNull();
        expect(dialog!.textContent).toContain("2024 Retention Memo");
        expect(dialog!.textContent).toContain("Retention window is five years for tax records.");
    });

    test("Claim verification breakdown auto-expands when any claim is unverified and jumps to linked source", async () => {
        const docs = [
            {
                id: "doc-policy",
                title: "Retention Policy",
                text: "All payroll records are retained for seven years.",
                metadata: {},
            },
        ];

        const queryResult = {
            answer: "Payroll records are kept for seven years [1]. Bonus drafts expire in 30 days.",
            chunks: [],
            sources: [
                {
                    id: "chunk-1",
                    document_id: "doc-policy",
                    title: "Retention Policy",
                    snippet_preview: "All payroll records are retained for seven years.",
                    citation_number: 1,
                    score: 0.91,
                },
            ],
            trace_id: "trace-claims",
            metrics: { duration_ms: 110 },
            steps: [],
            claim_verifications: [
                {
                    claim: "Payroll records are kept for seven years.",
                    status: "supported" as const,
                    cited_source_ids: ["1"],
                    cited_doc_ids: ["doc-policy"],
                },
                {
                    claim: "Bonus drafts expire in 30 days.",
                    status: "unsupported" as const,
                    cited_source_ids: [],
                },
            ],
        };

        await render(createElement(ChatInterface, {
            question: "",
            setQuestion: () => {},
            isQuerying: false,
            handleAsk: () => {},
            queryResult,
            documents: docs,
            selectedDocumentIds: [],
            setSelectedDocumentIds: () => {},
            history: [
                { role: "user", content: "Explain retention." },
                { role: "assistant", content: queryResult.answer },
            ],
        }));

        const breakdown = container.querySelector('[data-testid="claim-verification-breakdown"]');
        expect(breakdown).not.toBeNull();
        expect(breakdown!.textContent).toContain("Claim check · 1/2 supported");
        // Auto-expanded because one claim is unsupported
        expect(breakdown!.textContent).toContain("Bonus drafts expire in 30 days.");

        const inspectBtn = [...breakdown!.querySelectorAll("button")].find(b => b.textContent?.trim() === "Inspect") as HTMLButtonElement;
        expect(inspectBtn).toBeDefined();

        await act(async () => {
            inspectBtn.click();
        });
        await settle();

        const dialog = container.querySelector('[role="dialog"]');
        expect(dialog).not.toBeNull();
        expect(dialog!.textContent).toContain("Retention Policy");
    });

    test("SourceDetailPanel loads remote span and expands surrounding context via onFetchDocumentSpan", async () => {
        const spanCalls: Array<{ docId: string; startChar: number; endChar: number; contextChars: number }> = [];
        const onFetchDocumentSpan = async (
            docId: string,
            startChar: number,
            endChar: number,
            contextChars: number,
        ) => {
            spanCalls.push({ docId, startChar, endChar, contextChars });
            return {
                document_id: docId,
                title: "Long Policy Manual",
                start_char: startChar,
                end_char: endChar,
                window_start: contextChars >= 1200 ? 0 : 100,
                window_end: contextChars >= 1200 ? 4000 : 1000,
                before: contextChars >= 1200 ? "Expanded opening paragraph before the rule. " : "Short prefix. ",
                text: "Encryption keys rotate every 90 days.",
                after: contextChars >= 1200 ? " Expanded closing audit clause." : " Short suffix.",
                total_length: 4000,
                trust_level: "verified" as const,
            };
        };

        const queryResult = {
            answer: "Encryption keys rotate every 90 days [1].",
            chunks: [],
            sources: [
                {
                    id: "chunk-long",
                    document_id: "doc-long",
                    title: "Long Policy Manual",
                    snippet_preview: "Encryption keys rotate every 90 days.",
                    citation_number: 1,
                    score: 0.95,
                    start_char: 500,
                    end_char: 537,
                },
            ],
            trace_id: "trace-span-remote",
            metrics: { duration_ms: 95 },
            steps: [],
        };

        await render(createElement(ChatInterface, {
            question: "",
            setQuestion: () => {},
            isQuerying: false,
            handleAsk: () => {},
            queryResult,
            documents: [],
            selectedDocumentIds: [],
            setSelectedDocumentIds: () => {},
            onFetchDocumentSpan,
            history: [
                { role: "user", content: "How often do keys rotate?" },
                { role: "assistant", content: queryResult.answer },
            ],
        }));

        const citationBtn = container.querySelector('button[aria-label^="Citation 1"]') as HTMLButtonElement;
        await act(async () => {
            citationBtn.click();
        });
        await settle();

        expect(spanCalls).toEqual([{ docId: "doc-long", startChar: 500, endChar: 537, contextChars: 400 }]);
        expect(container.querySelector('[data-testid="verified-citation-span"]')?.textContent).toBe("Encryption keys rotate every 90 days.");
        expect(container.textContent).toContain("Chars 500-537");

        const expandBtn = [...container.querySelectorAll("button")].find(b => b.textContent?.trim() === "Show more surrounding context") as HTMLButtonElement;
        expect(expandBtn).toBeDefined();

        await act(async () => {
            expandBtn.click();
        });
        await settle();

        expect(spanCalls).toEqual([
            { docId: "doc-long", startChar: 500, endChar: 537, contextChars: 400 },
            { docId: "doc-long", startChar: 500, endChar: 537, contextChars: 1200 },
        ]);
        expect(container.textContent).toContain("Expanded opening paragraph before the rule.");
    });

    test("CommandPalette mounts zero DOM nodes when closed, supports arrow wrap + Enter execution, and restores focus on Escape", async () => {
        const selectedTabs: string[] = [];

        function PaletteHarness() {
            const [open, setOpen] = useState(false);
            return createElement("div", null,
                createElement("button", {
                    type: "button",
                    id: "palette-trigger",
                    onClick: () => setOpen(true),
                }, "Open palette"),
                createElement(CommandPalette, {
                    open,
                    onClose: () => setOpen(false),
                    activeTab: "home",
                    onSelectTab: (tab) => selectedTabs.push(tab),
                    onNewChat: () => {},
                    onFocusComposer: () => {},
                    isDarkMode: false,
                    onToggleTheme: () => {},
                    onScanWatchers: () => {},
                    onExportInstallReport: () => {},
                    activePreset: "balanced",
                    onSelectPreset: () => {},
                    documents: [
                        { id: "doc-1", title: "Incident Runbook", text: "", metadata: {}, chunk_count: 4 },
                    ],
                    onOpenDocument: () => {},
                }),
            );
        }

        await render(createElement(PaletteHarness));
        expect(container.querySelector('[role="dialog"]')).toBeNull();

        const trigger = container.querySelector("#palette-trigger") as HTMLButtonElement;
        trigger.focus();
        expect(document.activeElement).toBe(trigger);

        await act(async () => {
            trigger.click();
        });
        await settle();

        const dialog = container.querySelector('[role="dialog"]') as HTMLElement;
        expect(dialog).not.toBeNull();

        const input = container.querySelector('[role="combobox"]') as HTMLInputElement;
        expect(input).not.toBeNull();

        // Escape closes and restores focus to trigger
        await act(async () => {
            input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
        });
        await settle();

        expect(container.querySelector('[role="dialog"]')).toBeNull();
        expect(document.activeElement).toBe(trigger);

        // Re-open, filter with typo-tolerant query ("qery" -> "Query"), ArrowDown + Enter
        await act(async () => {
            trigger.click();
        });
        await settle();

        const reopenedInput = container.querySelector('[role="combobox"]') as HTMLInputElement;
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        await act(async () => {
            setter?.call(reopenedInput, "qery");
            reopenedInput.dispatchEvent(new Event("input", { bubbles: true }));
        });
        await settle();

        const firstOption = container.querySelector('[role="option"][aria-selected="true"]');
        expect(firstOption?.textContent).toContain("Ask");

        await act(async () => {
            reopenedInput.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
        });
        await settle();

        expect(selectedTabs).toEqual(["query"]);
        expect(container.querySelector('[role="dialog"]')).toBeNull();
    });

    test("WatchedFoldersCard stays open while typing, renders backend dead-letter & unavailable root schemas, patches settings, and never locks out on WatchDirNotFoundError 404", async () => {
        const originalFetch = globalThis.fetch;
        const patchBodies: unknown[] = [];

        const initialStatus = {
            enabled: true,
            running: true,
            healthy: false,
            watch_dirs: ["/docs/active", "/docs/missing"],
            interval_seconds: 5,
            recursive: true,
            tracked_files: 4,
            pending_stable_files: 0,
            dead_letter_count: 1,
            dead_letter_files: [
                {
                    root: "/docs/active",
                    relative_path: "broken/scan.pdf",
                    last_error: "PDF parser failed",
                    attempts: 3,
                    last_failed_at: "2026-12-11T10:00:00Z",
                },
            ],
            roots: [
                { path: "/docs/active", status: "ok", tracked_files: 4, last_warning: null },
                { path: "/docs/missing", status: "unavailable", tracked_files: 0, last_warning: "Directory no longer exists on disk." },
            ],
        };

        globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
            const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
            const method = (init?.method ?? "GET").toUpperCase();

            if (url.endsWith("/monitoring/watchers") && method === "GET") {
                return new Response(JSON.stringify(initialStatus), {
                    status: 200,
                    headers: { "Content-Type": "application/json" },
                });
            }
            if (url.includes("/monitoring/watchers/dirs") && method === "DELETE") {
                return new Response(
                    JSON.stringify({ detail: "Watch directory is not configured: /docs/missing" }),
                    { status: 404, headers: { "Content-Type": "application/json" } },
                );
            }
            if (url.endsWith("/monitoring/watchers/config") && method === "PATCH") {
                const body = JSON.parse(String(init?.body ?? "{}"));
                patchBodies.push(body);
                return new Response(
                    JSON.stringify({
                        ...initialStatus,
                        ...body,
                    }),
                    { status: 200, headers: { "Content-Type": "application/json" } },
                );
            }
            if (url.endsWith("/monitoring/watchers/scan") && method === "POST") {
                return new Response(
                    JSON.stringify({ enabled: false, message: "Folder watcher is not enabled." }),
                    { status: 200, headers: { "Content-Type": "application/json" } },
                );
            }
            return new Response("{}", { status: 404 });
        }) as unknown as typeof fetch;

        try {
            function WatcherHarness() {
                const [tick, setTick] = useState(0);
                return createElement("div", null,
                    createElement("button", {
                        type: "button",
                        id: "sse-tick-btn",
                        onClick: () => setTick(t => t + 1),
                    }, "SSE tick"),
                    createElement(WatchedFoldersCard, {
                        baseUrl: "http://127.0.0.1:8000",
                        compact: true,
                        streamWatchers: {
                            ...initialStatus,
                            tracked_files: initialStatus.tracked_files + tick,
                        },
                        streamMode: "live",
                    }),
                );
            }

            await render(createElement(WatcherHarness));
            await settle();

            // Panel opens and renders unavailable root warning
            const input = container.querySelector('input[aria-label="Local folder path"]') as HTMLInputElement;
            expect(input).not.toBeNull();
            expect(container.textContent).toContain("Directory no longer exists on disk.");
            expect(container.textContent).toContain("unavailable");

            // Typing and receiving SSE ticks must NOT close the compact disclosure
            const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
            await act(async () => {
                setter?.call(input, "/docs/new");
                input.dispatchEvent(new Event("input", { bubbles: true }));
            });
            await act(async () => {
                (container.querySelector("#sse-tick-btn") as HTMLButtonElement).click();
            });
            await settle();

            const stillOpenInput = container.querySelector('input[aria-label="Local folder path"]') as HTMLInputElement;
            expect(stillOpenInput).not.toBeNull();
            expect(stillOpenInput.value).toBe("/docs/new");

            // Expand dead-letter list and confirm {root, relative_path, last_error, attempts} rendering
            const deadLetterToggle = [...container.querySelectorAll("button")].find(b =>
                b.textContent?.includes("1 file failed to index"),
            ) as HTMLButtonElement;
            await act(async () => {
                deadLetterToggle.click();
            });
            await settle();

            expect(container.textContent).toContain("/docs/active/broken/scan.pdf");
            expect(container.textContent).toContain("PDF parser failed");
            expect(container.textContent).toContain("3 attempts");

            // Non-lockout 404 on DELETE (WatchDirNotFoundError detail) keeps input enabled
            const removeBtn = container.querySelector('button[aria-label="Remove watched folder /docs/missing"]') as HTMLButtonElement;
            await act(async () => {
                removeBtn.click();
            });
            await settle();

            expect(container.textContent).toContain("Watch directory is not configured: /docs/missing");
            expect((container.querySelector('input[aria-label="Local folder path"]') as HTMLInputElement).disabled).toBe(false);

            // Scan with enabled: false shows info toast message instead of "Watcher scan started"
            const scanBtn = [...container.querySelectorAll("button")].find(b => b.textContent?.trim() === "Scan now") as HTMLButtonElement;
            await act(async () => {
                scanBtn.click();
            });
            await settle();
            expect(container.textContent).toContain("Folder watcher is not enabled.");
            expect(container.textContent).not.toContain("Watcher scan started");

            // Open Watcher settings disclosure, update switches + interval, and PATCH /monitoring/watchers/config
            const settingsToggle = [...container.querySelectorAll("button")].find(b =>
                b.textContent?.includes("Watcher settings"),
            ) as HTMLButtonElement;
            await act(async () => {
                settingsToggle.click();
            });
            await settle();

            const recursiveSwitch = container.querySelector("#watcher-recursive") as HTMLButtonElement;
            const intervalInput = container.querySelector("#watcher-interval") as HTMLInputElement;
            await act(async () => {
                recursiveSwitch.click();
                setter?.call(intervalInput, "12");
                intervalInput.dispatchEvent(new Event("input", { bubbles: true }));
            });
            await settle();

            expect(container.textContent).toContain("its document stays in the Library");

            const saveSettingsBtn = [...container.querySelectorAll("button")].find(b =>
                b.textContent?.trim() === "Save settings",
            ) as HTMLButtonElement;
            await act(async () => {
                saveSettingsBtn.click();
            });
            await settle();

            expect(patchBodies).toEqual([
                { recursive: false, interval_seconds: 12 },
            ]);
            expect(container.textContent).toContain("Saved");
        } finally {
            globalThis.fetch = originalFetch;
        }
    });

    test("DocumentReaderDrawer mounts zero DOM when closed, renders text immediately, enriches metadata, and asks about the document", async () => {
        const originalFetch = globalThis.fetch;
        const askedDocs: string[] = [];

        globalThis.fetch = (async () =>
            new Response(
                JSON.stringify({
                    document_id: "doc-read",
                    title: "Architecture Spec",
                    parser_provider: "pypdf",
                    parser_engine: "pypdf-4",
                    confidence: 0.96,
                    used_ocr: true,
                    page_count: 4,
                    block_count: 18,
                    warnings: [],
                    blocks: [],
                    pages: [],
                }),
                { status: 200, headers: { "Content-Type": "application/json" } },
            )) as unknown as typeof fetch;

        const doc = {
            id: "doc-read",
            title: "Architecture Spec",
            text: "All index writes stay local on disk.",
            metadata: { source: "upload" },
            trust_level: "unverified" as const,
            chunk_count: 6,
        };

        try {
            function ReaderHarness() {
                const [activeDoc, setActiveDoc] = useState<typeof doc | null>(null);
                return createElement("div", null,
                    createElement("button", {
                        type: "button",
                        id: "open-reader-btn",
                        onClick: () => setActiveDoc(doc),
                    }, "Preview"),
                    createElement(DocumentReaderDrawer, {
                        document: activeDoc,
                        baseUrl: "http://127.0.0.1:8000",
                        onClose: () => setActiveDoc(null),
                        onAskAboutDocument: d => {
                            askedDocs.push(d.id);
                            setActiveDoc(null);
                        },
                    }),
                );
            }

            await render(createElement(ReaderHarness));
            expect(container.querySelector('[role="dialog"]')).toBeNull();

            const trigger = container.querySelector("#open-reader-btn") as HTMLButtonElement;
            trigger.focus();
            await act(async () => {
                trigger.click();
            });
            await settle();

            const dialog = container.querySelector('[role="dialog"]') as HTMLElement;
            expect(dialog).not.toBeNull();
            expect(dialog.textContent).toContain("All index writes stay local on disk.");
            expect(dialog.textContent).toContain("pypdf");
            expect(dialog.textContent).toContain("4 pages");
            expect(dialog.textContent).toContain("96% confidence");
            expect(dialog.textContent).toContain("OCR");

            const askBtn = [...dialog.querySelectorAll("button")].find(b =>
                b.textContent?.includes("Ask about this document"),
            ) as HTMLButtonElement;
            expect(askBtn).toBeDefined();
            await act(async () => {
                askBtn.click();
            });
            await settle();

            expect(askedDocs).toEqual(["doc-read"]);
            expect(container.querySelector('[role="dialog"]')).toBeNull();
        } finally {
            globalThis.fetch = originalFetch;
        }
    });

    test("DocumentReaderDrawer shows read_notes as plain text under What was not read, capped at five with Show all, and hides section when none", async () => {
        const originalFetch = globalThis.fetch;
        globalThis.fetch = (async () =>
            new Response(
                JSON.stringify({
                    document_id: "doc-notes",
                    title: "Quarterly Sheet",
                    parser_provider: "native",
                    parser_engine: "openpyxl",
                    confidence: 0.95,
                    used_ocr: false,
                    page_count: 1,
                    block_count: 2,
                    warnings: [],
                    blocks: [],
                    pages: [],
                }),
                { status: 200, headers: { "Content-Type": "application/json" } },
            )) as unknown as typeof fetch;

        const notes = [
            "Sheet HiddenTab is hidden",
            "Attachment not read: <img src=x onerror=alert(1)>",
            "Note 3",
            "Note 4",
            "Note 5",
            "Note 6",
            "Note 7",
        ];

        const docWithNotes = {
            id: "doc-notes",
            title: "Quarterly Sheet",
            text: "Sheet: Summary\nRevenue | 100",
            metadata: { source: "upload", read_notes: JSON.stringify(notes) },
            trust_level: "unverified" as const,
            chunk_count: 1,
        };
        const docWithoutNotes = {
            id: "doc-plain",
            title: "Plain File",
            text: "Plain body text.",
            metadata: { source: "upload", read_notes: "[]" },
            trust_level: "unverified" as const,
            chunk_count: 1,
        };

        try {
            function NotesHarness() {
                const [activeDoc, setActiveDoc] = useState(docWithoutNotes);
                return createElement("div", null,
                    createElement("button", {
                        type: "button",
                        id: "switch-to-notes-doc",
                        onClick: () => setActiveDoc(docWithNotes),
                    }, "Switch"),
                    createElement(DocumentReaderDrawer, {
                        document: activeDoc,
                        baseUrl: "http://127.0.0.1:8000",
                        onClose: () => {},
                        onAskAboutDocument: () => {},
                    }),
                );
            }

            await render(createElement(NotesHarness));
            await settle();
            expect(container.textContent).not.toContain("What was not read");

            const switchBtn = container.querySelector("#switch-to-notes-doc") as HTMLButtonElement;
            await act(async () => {
                switchBtn.click();
            });
            await settle();

            const section = container.querySelector('section[aria-label="What was not read"]') as HTMLElement;
            expect(section).not.toBeNull();
            expect(section.textContent).toContain("What was not read");
            expect(section.querySelectorAll("li").length).toBe(5);
            expect(section.querySelector("img")).toBeNull();
            expect(section.textContent).toContain("Attachment not read: <img src=x onerror=alert(1)>");
            expect(section.textContent).not.toContain("Note 6");

            const showAllBtn = [...section.querySelectorAll("button")].find(b =>
                b.textContent?.trim() === "Show all",
            ) as HTMLButtonElement;
            expect(showAllBtn).toBeDefined();

            await act(async () => {
                showAllBtn.click();
            });
            await settle();

            expect(section.querySelectorAll("li").length).toBe(7);
            expect(section.textContent).toContain("Note 6");
            expect(section.textContent).toContain("Note 7");
        } finally {
            globalThis.fetch = originalFetch;
        }
    });

    test("Copy with citations exports formatted Markdown with sources and inline Copied decal while raw Copy stays unchanged", async () => {
        const originalClipboard = navigator.clipboard;
        const copiedValues: string[] = [];
        Object.defineProperty(navigator, "clipboard", {
            configurable: true,
            value: {
                writeText: async (text: string) => {
                    copiedValues.push(text);
                },
            },
        });

        try {
            const queryResult = {
                answer: "Keys rotate every 90 days [1].",
                chunks: [],
                sources: [
                    {
                        id: "c1",
                        document_id: "doc-1",
                        title: "Security Handbook",
                        snippet_preview: "Rotate signing keys every 90 days.",
                        citation_number: 1,
                        trust_level: "verified" as const,
                    },
                ],
                trace_id: "trace-copy-md",
                metrics: {},
                steps: [],
            };

            await render(createElement(ChatInterface, {
                question: "",
                setQuestion: () => {},
                isQuerying: false,
                handleAsk: () => {},
                queryResult,
                documents: [],
                selectedDocumentIds: [],
                setSelectedDocumentIds: () => {},
                history: [
                    { role: "user", content: "When do keys rotate?" },
                    { role: "assistant", content: queryResult.answer },
                ],
            }));

            const mdCopyBtn = container.querySelector('button[aria-label="Copy with citations"]') as HTMLButtonElement;
            expect(mdCopyBtn).not.toBeNull();

            await act(async () => {
                mdCopyBtn.click();
            });
            await settle();

            expect(copiedValues[0]).toBe(
                'Keys rotate every 90 days [1].\n\n---\n\n### Sources\n[1] **Security Handbook** (verified): "Rotate signing keys every 90 days."',
            );
            expect(mdCopyBtn.textContent).toContain("Copied");
            expect(container.querySelector('button[aria-label="Dismiss notification"]')).toBeNull();

            const rawCopyBtn = container.querySelector('button[aria-label="Copy message to clipboard"]') as HTMLButtonElement;
            await act(async () => {
                rawCopyBtn.click();
            });
            await settle();
            expect(copiedValues[1]).toBe("Keys rotate every 90 days [1].");
        } finally {
            Object.defineProperty(navigator, "clipboard", {
                configurable: true,
                value: originalClipboard,
            });
        }
    });

    test("ShortcutsModal mounts zero DOM when closed, shows active shortcuts, and restores focus on Escape", async () => {
        function ShortcutsHarness() {
            const [open, setOpen] = useState(false);
            return createElement("div", null,
                createElement("button", {
                    type: "button",
                    id: "shortcuts-trigger",
                    onClick: () => setOpen(true),
                }, "Shortcuts"),
                createElement(ShortcutsModal, {
                    open,
                    onClose: () => setOpen(false),
                }),
            );
        }

        await render(createElement(ShortcutsHarness));
        expect(container.querySelector('[role="dialog"]')).toBeNull();

        const trigger = container.querySelector("#shortcuts-trigger") as HTMLButtonElement;
        trigger.focus();

        await act(async () => {
            trigger.click();
        });
        await settle();

        const dialog = container.querySelector('[role="dialog"]') as HTMLElement;
        expect(dialog).not.toBeNull();
        expect(dialog.textContent).toContain("Cmd/Ctrl+J");
        expect(dialog.textContent).toContain("Cmd/Ctrl+K");
        expect(dialog.textContent).toContain("SendEnter");
        expect(dialog.textContent).toContain("New lineShift+Enter");
        expect(dialog.textContent).toContain("?");

        await act(async () => {
            window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
        });
        await settle();

        expect(container.querySelector('[role="dialog"]')).toBeNull();
        expect(document.activeElement).toBe(trigger);
    });

    test("AdvancedRAGSettings surfaces the 4 Pass 2 frontier controls and shows non-default summary pills", async () => {
        const baseRetrieval = {
            hybrid: true,
            dense_k: 10,
            sparse_k: 20,
            rerank_pool: 20,
            top_n: 5,
            compression: false,
            target_tokens: 1600,
            raptor: false,
            graph: false,
            coverage_target: 0.7,
            max_context_tokens: 4096,
            chunking_strategy: "fixed" as const,
            embedding_model: "google/embeddinggemma-2",
            reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
            use_reranking: true,
            chunk_size: 400,
            chunk_overlap: 50,
            planner_mode: "smart" as const,
            preset_id: "balanced",
            fusion_mode: "cc_dbsf" as const,
            bq_hybrid_shortlist: true,
            datamark_unverified_evidence: true,
            corpus_poisoning_guard: "dedupe_cluster" as const,
        };

        await render(createElement(AdvancedRAGSettings, {
            retrieval: baseRetrieval,
            backends: {},
            fallbacks: {},
            updateBackend: () => {},
            updateRetrieval: () => {},
            onSave: () => true,
            isSaving: false,
            modelStatus: { embedding: "installed", reranker: "installed" },
            isCheckingModels: false,
            modelActionMessage: "",
            onRefreshModelStatus: () => {},
            onDownloadEmbedding: () => {},
            onDownloadReranker: () => {},
            onDeleteEmbedding: () => {},
            onDeleteReranker: () => {},
            isDownloadingEmbedding: false,
            isDownloadingReranker: false,
        }));

        // Collapsed summary pills surface non-default frontier controls
        expect(container.textContent).toContain("Fusion CC/DBSF");
        expect(container.textContent).toContain("Datamark on");
        expect(container.textContent).toContain("Poison guard dedupe");
        expect(container.textContent).toContain("BQ shortlist");

        const expandBtn = [...container.querySelectorAll("button")].find(b =>
            b.textContent?.includes("Edit settings"),
        ) as HTMLButtonElement;
        await act(async () => {
            expandBtn.click();
        });
        await settle();

        expect(container.textContent).toContain("Ranking and evidence guards");
        expect(container.querySelector("#fusionMode")).not.toBeNull();
        expect(container.querySelector("#datamarkUnverified")).not.toBeNull();
        expect(container.querySelector("#corpusPoisoningGuard")).not.toBeNull();
        expect(container.querySelector("#bqHybridShortlist")).not.toBeNull();
    });

    test("Settings say in plain words what each search model still needs", async () => {
        await render(createElement(AdvancedRAGSettings, {
            retrieval: undefined,
            backends: {},
            fallbacks: {},
            updateBackend: () => {},
            updateRetrieval: () => {},
            onSave: () => true,
            isSaving: false,
            modelStatus: {
                embedding: "needs_extra",
                reranker: "missing",
                embedding_message: "Install them with: bun run api:sync:ml.",
                reranker_message: "The download is 74 MB.",
            },
            isCheckingModels: false,
            modelActionMessage: "",
            onRefreshModelStatus: () => {},
            onDownloadEmbedding: () => {},
            onDownloadReranker: () => {},
            onDeleteEmbedding: () => {},
            onDeleteReranker: () => {},
            isDownloadingEmbedding: false,
            isDownloadingReranker: false,
        }));
        expect(container.textContent).toContain("Embedding model: needs the optional PyTorch packages");
        expect(container.textContent).toContain("Reranker: not downloaded");

        const open = [...container.querySelectorAll("button")].find(b => b.textContent?.includes("Edit settings"));
        await act(async () => open?.click());
        await settle();

        expect(container.textContent).toContain("Embedding model: Install them with: bun run api:sync:ml.");
        expect(container.textContent).toContain("Reranker: The download is 74 MB.");
        expect(container.textContent).not.toContain("needs_extra");
    });
});

describe("Search optimizer", () => {
    const documents = ["old", "new"].map(id => ({ id, title: id + ".pdf", text: "", metadata: {} }));
    const base = {
        id: "run-1", config: { name: "search" }, created_at: "2026-01-01", status: "completed",
        metrics: [], config_snapshot: { dense_enabled: true }, traces: [],
    };
    const measured = {
        ...base, eligible: true, finalist: 1,
        trials: [
            { ranking: { fusion_mode: "rrf" as const, dense_weight: 0.6, sparse_weight: 0.4 },
              tuning_ranks: [3, null], validation_ranks: [1, 3], duration_ms: 5 },
            { ranking: { fusion_mode: "cc_dbsf" as const, dense_weight: 0.75, sparse_weight: 0.25 },
              tuning_ranks: [2, 3], validation_ranks: [1, 2], duration_ms: 5 },
        ],
    };

    test("legacy advice never offers a change", async () => {
        const { SearchOptimizer } = await import("./SearchOptimizer");
        await render(createElement(SearchOptimizer, {
            documents, runs: [{ ...base, winning_preset: "ultra_accurate" }], busy: false,
            run: () => {}, apply: () => {},
        }));
        expect(container.textContent).toContain("No measured ranking");
        expect(container.textContent).not.toContain("Apply ranking");
        expect(container.querySelector<HTMLButtonElement>('button[type="submit"]')!.disabled).toBe(true);
    });

    for (const promoted of [false, true]) {
        test(promoted ? "undo targets the applied run" : "shows measured ranks before changing settings", async () => {
            const { SearchOptimizer } = await import("./SearchOptimizer");
            const actions: string[] = [];
            await render(createElement(SearchOptimizer, {
                documents, runs: [{ ...measured, promoted_at: promoted ? "2026-01-02" : null }], busy: false,
                run: () => {}, apply: (id, action) => actions.push(id + "/" + action),
            }));
            expect(container.textContent).toContain("Miss");
            expect(container.textContent).toContain("DBSF");
            expect(actions).toHaveLength(0);
            const button = [...container.querySelectorAll("button")].find(b =>
                b.textContent?.trim() === (promoted ? "Undo ranking change" : "Apply ranking"));
            await act(async () => { button!.click(); });
            expect(actions).toEqual([promoted ? "run-1/rollback" : "run-1/promote"]);
        });
    }
});

test("PDF preview stays opt-in, shows the unredacted-page line when shown, and falls back to text when unavailable", async () => {
    const { OriginalPage } = await import("./OriginalPage");
    let calls = 0;
    await render(createElement(OriginalPage, {
        id: "doc", start: 1, end: 12,
        read: async (id, start, end) => {
            expect([id, start, end]).toEqual(["doc", 1, 12]);
            calls++;
            return calls === 1 ? null : { page_number: 3, image_base64: "YWJj" };
        },
    }));
    expect(calls).toBe(0);
    expect(container.textContent).not.toContain("Personal details are not hidden on this page.");
    await act(async () => container.querySelector("button")!.click());
    expect(container.textContent).toContain("unavailable");
    expect(container.textContent).not.toContain("Personal details are not hidden on this page.");
    await act(async () => container.querySelector("button")!.click());
    expect(container.querySelector("img")?.alt).toContain("page 3");
    expect(container.textContent).toContain("Personal details are not hidden on this page.");
});

test("PageSearch shows the unredacted-page line beside each shown page", async () => {
    const { PageSearch } = await import("./PageSearch");
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
        new Response(
            JSON.stringify({
                first: 1,
                last: 2,
                total: 2,
                visual: false,
                pages: [
                    { page_number: 1, image_base64: "YWJj" },
                    { page_number: 2, image_base64: "ZGVm" },
                ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
        )) as unknown as typeof fetch;
    try {
        await render(createElement(PageSearch, { id: "doc-1", baseUrl: "http://127.0.0.1:8000", apiKey: "" }));
        const input = container.querySelector('input[aria-label="Find PDF pages"]') as HTMLInputElement;
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        await act(async () => {
            setter?.call(input, "clinic");
            input.dispatchEvent(new Event("input", { bubbles: true }));
        });
        await act(async () => {
            container.querySelector('button[type="submit"]')!.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        });
        await settle();
        const details = [...container.querySelectorAll("details")];
        expect(details).toHaveLength(2);
        for (const item of details) {
            expect(item.textContent).toContain("Personal details are not hidden on this page.");
        }
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test("PDF page buttons are not offered when original pages are off", async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () => new Response("{}", { status: 404 })) as unknown as typeof fetch;
    const pdfDoc = {
        id: "pdf-1",
        title: "Report.pdf",
        text: "The clinic opens weekdays at eight.",
        metadata: { filename: "Report.pdf", content_type: "application/pdf" },
    };
    try {
        // DocumentReaderDrawer hides PageSearch when showOriginalPages is false.
        await render(createElement(DocumentReaderDrawer, {
            document: pdfDoc,
            baseUrl: "http://127.0.0.1:8000",
            showOriginalPages: false,
            onClose: () => {},
            onAskAboutDocument: () => {},
        }));
        await settle();
        expect(container.querySelector('input[aria-label="Find PDF pages"]')).toBeNull();
        expect(container.textContent).not.toContain("Find pages");

        await act(async () => root!.unmount());
        root = null;
        container.remove();

        // ChatInterface hides "Show original PDF page" when onReadPage is omitted.
        const queryResult = {
            answer: "Opens at eight [1].",
            chunks: [],
            sources: [
                {
                    id: "c1",
                    document_id: "pdf-1",
                    title: "Report.pdf",
                    snippet_preview: "The clinic opens weekdays at eight.",
                    citation_number: 1,
                    start_char: 0,
                    end_char: 16,
                },
            ],
            trace_id: "t-no-pages",
            metrics: {},
            steps: [],
        };
        await render(createElement(ChatInterface, {
            question: "",
            setQuestion: () => {},
            isQuerying: false,
            handleAsk: () => {},
            queryResult,
            documents: [pdfDoc],
            selectedDocumentIds: [],
            setSelectedDocumentIds: () => {},
            history: [
                { role: "user", content: "When does it open?" },
                { role: "assistant", content: queryResult.answer },
            ],
        }));
        const citationBtn = container.querySelector('button[aria-label^="Citation 1"]') as HTMLButtonElement;
        await act(async () => { citationBtn.click(); });
        await settle();
        expect(container.querySelector('[role="dialog"]')).not.toBeNull();
        expect(container.textContent).not.toContain("Show original PDF page");
    } finally {
        globalThis.fetch = originalFetch;
    }
});

describe("Keyword search only", () => {
    const panel = async (grounding: Record<string, unknown> | undefined, sources: unknown[] = [{ id: "a", title: "Leave Policy" }]) => {
        await render(createElement(WhyAnswerPanel, {
            queryResult: { answer: "Text", chunks: [], sources, trace_id: "t", metrics: {}, steps: [], grounding } as never,
            sources: sources as never,
            queryMode: "grounded",
            isQuerying: false,
        }));
        return container.textContent ?? "";
    };

    test("a search without the embedding model that finds nothing is not called No evidence", async () => {
        for (const sources of [[], [{ id: "a", title: "Leave Policy" }]]) {
            const text = await panel({ grounded: false, search_mode: "keywords_only", no_evidence_response: sources.length ? undefined : {} }, sources);
            expect(text).toContain("Keyword search only");
            expect(text).toContain("The answer may still be in your documents");
            expect(text).not.toContain("No evidence");
            await act(async () => root!.unmount());
            root = null;
        }
    });

    test("an answer found that way says so, and other answers don't", async () => {
        const found = await panel({ grounded: true, search_mode: "keywords_only" });
        expect(found).toContain("Keyword search only");
        expect(found).not.toContain("may still be in your documents");
        await act(async () => root!.unmount());
        root = null;
        expect(await panel(undefined)).not.toContain("Keyword search only");
    });

    test("with the embedding model, finding nothing is still No evidence", async () => {
        expect(await panel({ grounded: false, no_evidence_response: {} }, [])).toContain("No evidence");
    });
});
