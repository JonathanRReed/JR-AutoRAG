import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, FileText, Loader2, MessageSquare, ShieldCheck, X } from "lucide-react";

import { OriginalPage, type ReadPage } from "./OriginalPage";
import { PageSearch } from "./PageSearch";
import { Button } from "@/components/ui/button";
import { TrustLabel } from "@/components/features/TrustLabel";
import { buildApiUrl } from "@/lib/api-url";
import { splitAtPlace, type CitedPlace } from "@/lib/cited-place";
import { isRequestTimeoutError } from "@/lib/request-owner";
import { useRequestOwner } from "@/lib/use-request-owner";
import type { DocumentOut, DocumentPreview } from "@/types";

export interface DocumentReaderDrawerProps {
    document: DocumentOut | null;
    baseUrl: string;
    apiKey?: string;
    onClose: () => void;
    onAskAboutDocument: (doc: DocumentOut) => void;
    onToggleTrust?: (doc: DocumentOut) => void;
    isTrustPending?: boolean;
    trustNotice?: string | null;
    showOriginalPages?: boolean;
    /** Where a citation link points to. */
    citedPlace?: CitedPlace | null;
    readPage?: ReadPage;
}

const FOCUSABLE_SELECTOR =
    'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

const MAX_COLLAPSED_READ_NOTES = 5;

function parseReadNotes(raw: string | undefined): string[] {
    if (!raw) return [];
    try {
        const parsed: unknown = JSON.parse(raw);
        if (!Array.isArray(parsed)) return [];
        return parsed.filter((item): item is string => typeof item === "string" && item.trim().length > 0);
    } catch {
        return [];
    }
}

export function DocumentReaderDrawer({
    document: doc,
    baseUrl,
    apiKey = "",
    onClose,
    onAskAboutDocument,
    onToggleTrust,
    isTrustPending = false,
    trustNotice = null,
    showOriginalPages = false,
    citedPlace = null,
    readPage,
}: DocumentReaderDrawerProps) {
    const requests = useRequestOwner(baseUrl, apiKey);
    const [preview, setPreview] = useState<DocumentPreview | null>(null);
    const [isLoadingPreview, setIsLoadingPreview] = useState(false);
    const [showAllNotes, setShowAllNotes] = useState(false);
    const [previewNotice, setPreviewNotice] = useState<string | null>(null);

    const dialogRef = useRef<HTMLDivElement>(null);
    const closeBtnRef = useRef<HTMLButtonElement>(null);
    const previousFocusRef = useRef<HTMLElement | null>(null);
    const skipRestoreFocusRef = useRef(false);

    const isOpen = doc !== null;
    const docId = doc?.id ?? null;
    // The preview is loaded again when the document changes, and when the server starts or stops masking what it shows of it.
    const shownVersion = useMemo(
        () => (doc ? JSON.stringify([doc.content_sha256, doc.citation_version, doc.title, doc.text, doc.metadata]) : ""),
        [doc],
    );

    const cited = useMemo(
        () => (doc && citedPlace ? splitAtPlace(doc.text, doc.citation_version, citedPlace) : null),
        [doc?.text, doc?.citation_version, citedPlace],
    );
    const citedRef = useRef<HTMLElement>(null);
    useEffect(() => citedRef.current?.scrollIntoView({ block: "center" }), [cited]);

    // Capture trigger focus on open and restore it on close/unmount unless handing focus to Query composer.
    useEffect(() => {
        if (!isOpen) return;
        skipRestoreFocusRef.current = false;
        previousFocusRef.current = document.activeElement as HTMLElement | null;
        closeBtnRef.current?.focus();
        return () => {
            const target = previousFocusRef.current;
            previousFocusRef.current = null;
            const shouldSkip = skipRestoreFocusRef.current;
            skipRestoreFocusRef.current = false;
            if (!shouldSkip && target && typeof target.focus === "function") {
                target.focus();
            }
        };
    }, [isOpen]);

    // Fetch enriched extraction metadata in the background while immediate text is already visible.
    useEffect(() => {
        setShowAllNotes(false);
        if (!docId || !baseUrl) {
            setPreview(null);
            setIsLoadingPreview(false);
            setPreviewNotice(null);
            return;
        }

        const operation = requests.start(`doc-reader-preview-${docId}`, {
            timeoutMs: 10_000,
            timeoutMessage: "Parser details took too long to load, so this page stopped waiting. The server may still be working on them.",
        });
        setPreview(null);
        setPreviewNotice(null);
        setIsLoadingPreview(true);

        const headers: Record<string, string> = {};
        const trimmedKey = apiKey.trim();
        if (trimmedKey) headers["X-API-Key"] = trimmedKey;

        void (async () => {
            try {
                const res = await operation.fetch(
                    buildApiUrl(baseUrl, `/documents/${encodeURIComponent(docId)}/preview`),
                    { headers: Object.keys(headers).length ? headers : undefined },
                );
                if (!operation.current() || !res.ok) return;
                const data = await operation.json<DocumentPreview>(res);
                if (!operation.current()) return;
                setPreview(data);
            } catch (caught) {
                if (operation.current() && isRequestTimeoutError(caught)) {
                    setPreviewNotice(caught.message);
                }
                // Metadata enrichment is optional; the document body is already rendered.
            } finally {
                if (operation.current()) setIsLoadingPreview(false);
                operation.finish();
            }
        })();

        return () => {
            operation.abort();
        };
    }, [docId, shownVersion, baseUrl, apiKey, requests]);

    // Capture-phase Escape close and Tab focus trap.
    useEffect(() => {
        if (!isOpen) return;

        const handleKeyDown = (event: KeyboardEvent) => {
            if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                event.stopImmediatePropagation();
                onClose();
                return;
            }
            if (event.key === "Tab" && dialogRef.current) {
                const focusables = [...dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)];
                if (focusables.length === 0) return;
                const first = focusables[0]!;
                const last = focusables[focusables.length - 1]!;
                const active = document.activeElement as HTMLElement | null;
                if (event.shiftKey) {
                    if (!active || active === first || !dialogRef.current.contains(active)) {
                        event.preventDefault();
                        last.focus();
                    }
                } else if (!active || active === last || !dialogRef.current.contains(active)) {
                    event.preventDefault();
                    first.focus();
                }
            }
        };

        window.addEventListener("keydown", handleKeyDown, true);
        return () => window.removeEventListener("keydown", handleKeyDown, true);
    }, [isOpen, onClose]);

    if (!doc) return null;

    const handleAskClick = () => {
        skipRestoreFocusRef.current = true;
        onAskAboutDocument(doc);
    };

    const confidencePercent =
        preview && typeof preview.confidence === "number" && Number.isFinite(preview.confidence)
            ? `${Math.round(preview.confidence * 100)}% confidence`
            : null;
    const readNotes = parseReadNotes(doc.metadata?.read_notes);
    const visibleReadNotes = showAllNotes ? readNotes : readNotes.slice(0, MAX_COLLAPSED_READ_NOTES);

    const isPdf = /\.pdf$/i.test(doc.metadata?.filename || doc.title) || doc.metadata?.content_type === "application/pdf";

    return (
        <div
            className="fixed inset-0 z-[90] flex justify-end bg-foreground/25 backdrop-blur-[1px]"
            onMouseDown={(event) => {
                if (event.target === event.currentTarget) {
                    onClose();
                }
            }}
        >
            <div
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-label={`Document reader: ${doc.title}`}
                className="drawer-surface flex h-full w-full max-w-2xl flex-col border-l border-border bg-card shadow-xl"
            >
                <div className="flex items-start justify-between gap-3 border-b border-border/70 px-5 py-4">
                    <div className="min-w-0 flex-1 space-y-1.5">
                        <div className="flex items-center gap-2 text-xs text-muted-foreground">
                            <FileText className="size-3.5 shrink-0 text-primary" aria-hidden="true" />
                            <span className="truncate font-mono">{doc.metadata?.source || "text"}</span>
                            {doc.trust_level && <TrustLabel level={doc.trust_level} />}
                        </div>
                        <h2 className="break-words font-editorial text-xl font-medium leading-snug text-foreground">
                            {doc.title}
                        </h2>
                        <div className="flex flex-wrap items-center gap-1.5 pt-0.5 text-[11px] text-muted-foreground">
                            <span className="rounded-full border border-border/60 bg-muted/50 px-2 py-0.5 font-mono tabular-nums">
                                {doc.chunk_count == null && doc.metadata?.processing_status === "processing"
                                    ? "still being read"
                                    : `${doc.chunk_count ?? 0} ${doc.chunk_count === 1 ? "chunk" : "chunks"}`}
                            </span>
                            {isLoadingPreview && !preview && (
                                <span className="inline-flex items-center gap-1 rounded-full border border-border/60 bg-muted/40 px-2 py-0.5">
                                    <Loader2 className="size-3 animate-spin" aria-hidden="true" />
                                    Loading parser details
                                </span>
                            )}
                            {previewNotice && !preview && (
                                <span role="status" className="text-xs text-muted-foreground">
                                    {previewNotice}
                                </span>
                            )}
                            {preview && (
                                <>
                                    <span className="rounded-full border border-border/60 bg-muted/50 px-2 py-0.5 font-mono">
                                        {preview.parser_provider}
                                    </span>
                                    {preview.page_count > 0 && (
                                        <span className="rounded-full border border-border/60 bg-muted/50 px-2 py-0.5 font-mono tabular-nums">
                                            {preview.page_count} {preview.page_count === 1 ? "page" : "pages"}
                                        </span>
                                    )}
                                    {preview.block_count > 0 && (
                                        <span className="rounded-full border border-border/60 bg-muted/50 px-2 py-0.5 font-mono tabular-nums">
                                            {preview.block_count} {preview.block_count === 1 ? "block" : "blocks"}
                                        </span>
                                    )}
                                    {confidencePercent && (
                                        <span className="rounded-full border border-border/60 bg-muted/50 px-2 py-0.5 font-mono tabular-nums">
                                            {confidencePercent}
                                        </span>
                                    )}
                                    {preview.used_ocr && (
                                        <span className="rounded-full bg-primary/10 px-2 py-0.5 font-mono font-medium text-primary">
                                            OCR
                                        </span>
                                    )}
                                </>
                            )}
                        </div>
                    </div>

                    <Button
                        ref={closeBtnRef}
                        type="button"
                        variant="ghost"
                        size="icon"
                        onClick={onClose}
                        aria-label="Close document reader"
                        className="h-8 w-8 shrink-0 text-muted-foreground hover:text-foreground"
                    >
                        <X className="size-4" aria-hidden="true" />
                    </Button>
                </div>

                {trustNotice && (
                    <div
                        role="status"
                        data-testid="reader-trust-notice"
                        className="border-b border-destructive/30 bg-destructive/5 px-5 py-2.5 text-xs text-destructive"
                    >
                        {trustNotice}
                    </div>
                )}

                {preview && preview.warnings.length > 0 && (
                    <div className="border-b border-warning/30 bg-warning/5 px-5 py-2.5 text-xs text-warning">
                        <div className="flex items-start gap-2">
                            <AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                            <span>{preview.warnings.join(" ")}</span>
                        </div>
                    </div>
                )}

                {readNotes.length > 0 && (
                    <section
                        aria-label="What was not read"
                        className="border-b border-border/70 bg-muted/20 px-5 py-3 text-xs text-muted-foreground"
                    >
                        <div className="font-medium text-foreground">What was not read</div>
                        <ul className="mt-1.5 list-disc space-y-1 pl-4">
                            {visibleReadNotes.map((note, idx) => (
                                <li key={idx} className="break-words">{note}</li>
                            ))}
                        </ul>
                        {readNotes.length > MAX_COLLAPSED_READ_NOTES && !showAllNotes && (
                            <button
                                type="button"
                                onClick={() => setShowAllNotes(true)}
                                className="mt-2 text-xs font-medium text-primary underline-offset-2 hover:underline"
                            >
                                Show all
                            </button>
                        )}
                    </section>
                )}

                <div className="flex-1 overflow-y-auto px-6 py-5">
                    {citedPlace && !cited && (
                        <p role="status" className="mb-4 text-sm text-warning">
                            This document changed after it was cited, so the cited place is not marked.
                        </p>
                    )}
                    {showOriginalPages && isPdf && cited && citedPlace && readPage &&
                        <OriginalPage id={doc.id} start={citedPlace.start} end={citedPlace.end} read={readPage} />}
                    {showOriginalPages && isPdf && <PageSearch key={doc.id} id={doc.id} baseUrl={baseUrl} apiKey={apiKey} />}
                    {doc.text ? (
                        <article className="mx-auto max-w-[68ch] whitespace-pre-wrap break-words font-editorial text-[15px] leading-[1.75] text-foreground/95">
                            {cited ? <>{cited[0]}<mark ref={citedRef} className="rounded-sm bg-primary/20 text-inherit">{cited[1]}</mark>{cited[2]}</> : doc.text}
                        </article>
                    ) : (
                        <p className="text-sm text-muted-foreground">
                            No stored text is available for this document.
                        </p>
                    )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border/70 bg-muted/20 px-5 py-3.5">
                    <div className="flex items-center gap-2">
                        {doc.trust_level && onToggleTrust && (
                            <Button
                                type="button"
                                variant="outline"
                                size="sm"
                                disabled={isTrustPending}
                                aria-busy={isTrustPending}
                                onClick={() => onToggleTrust(doc)}
                                className="gap-1.5 text-xs"
                            >
                                <ShieldCheck className="size-3.5" aria-hidden="true" />
                                {isTrustPending
                                    ? "Updating..."
                                    : doc.trust_level === "verified"
                                        ? "Mark unverified"
                                        : "Mark verified"}
                            </Button>
                        )}
                    </div>
                    <Button
                        type="button"
                        size="sm"
                        onClick={handleAskClick}
                        className="gap-1.5"
                    >
                        <MessageSquare className="size-3.5" aria-hidden="true" />
                        Ask about this document
                    </Button>
                </div>
            </div>
        </div>
    );
}
