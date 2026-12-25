import { useEffect, useId, useRef, useState } from "react";
import { ChevronRight, EyeOff, Info, Loader2, ShieldAlert, ShieldCheck } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { TrustLabel } from "./TrustLabel";
import type { TrustUpdateResult } from "@/lib/document-trust";
import type { ScreenedSource, TrustLevel } from "@/types";

export { TrustLabel };

export type SetDocumentTrust = (
    documentId: string,
    trustLevel: TrustLevel,
    contentSha256?: string | null,
) => Promise<TrustUpdateResult>;

const REASONS: Record<string, string> = {
    assistant_directed_text: "Contains text addressed to the assistant.",
    legacy_filtered_text: "An earlier version removed phrases from this document that cannot be checked now.",
    unresolved_source: "Could not be matched to a stored document, so it could not be checked.",
};

/** Plain-language sentence for a screening reason code. */
export function describeScreeningReason(reason: string): string {
    return REASONS[reason] ?? `Held back by source screening (${reason.replace(/_/g, " ")}).`;
}

const plural = (count: number, one: string, many: string) => (count === 1 ? one : many);

/**
 * Matched document text behind a disclosure. The text is not in the DOM until
 * the user opens it, and it is rendered as plain text (never markdown or HTML)
 * because whoever wrote the document controls it.
 */
function MatchedText({ spans, title }: { spans: string[]; title: string }) {
    const [open, setOpen] = useState(false);
    const panelId = useId();
    if (spans.length === 0) return null;
    return (
        <div className="min-w-0">
            <button
                type="button"
                aria-expanded={open}
                aria-controls={panelId}
                onClick={() => setOpen(value => !value)}
                className="inline-flex items-center gap-1 rounded text-xs font-medium text-foreground/80 hover:text-foreground"
            >
                <ChevronRight className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-90")} aria-hidden="true" />
                {open ? "Hide matched text" : `Show matched text (${spans.length})`}
                <span className="sr-only"> from {title}</span>
            </button>
            {open && (
                <div id={panelId} className="mt-2 space-y-2" data-testid="matched-text">
                    <p className="text-[11px] text-muted-foreground">Text from the document, shown as written.</p>
                    {spans.map((span, idx) => (
                        <blockquote
                            key={idx}
                            className="whitespace-pre-wrap break-words border-l-2 border-border bg-muted/40 py-1.5 pl-3 pr-2 font-serif text-xs leading-relaxed text-foreground/90"
                        >
                            {span}
                        </blockquote>
                    ))}
                </div>
            )}
        </div>
    );
}

type ActionState =
    | { phase: "idle" }
    | { phase: "confirm" }
    | { phase: "saving" }
    | { phase: "done" }
    | { phase: "error"; status: number | null; message: string };

function MarkVerified({
    source,
    onSetTrust,
    onReviewDocument,
}: {
    source: ScreenedSource;
    onSetTrust: SetDocumentTrust;
    onReviewDocument?: (documentId: string) => void;
}) {
    const [state, setState] = useState<ActionState>({ phase: "idle" });
    const triggerRef = useRef<HTMLButtonElement>(null);
    const cancelRef = useRef<HTMLButtonElement>(null);
    const statusRef = useRef<HTMLParagraphElement>(null);
    const returnFocus = useRef(false);

    useEffect(() => {
        if (state.phase === "confirm") cancelRef.current?.focus();
        if (state.phase === "done") statusRef.current?.focus();
        if (state.phase === "idle" && returnFocus.current) {
            returnFocus.current = false;
            triggerRef.current?.focus();
        }
    }, [state.phase]);

    const confirm = async () => {
        setState({ phase: "saving" });
        const result = await onSetTrust(source.document_id, "verified", source.content_sha256);
        setState(result.ok ? { phase: "done" } : { phase: "error", status: result.status, message: result.message });
    };

    if (state.phase === "done") {
        return (
            <p ref={statusRef} tabIndex={-1} role="status" className="flex items-start gap-1.5 text-xs text-foreground outline-none">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" aria-hidden="true" />
                Marked verified. Ask again to include it, since this answer was written without it.
            </p>
        );
    }

    if (state.phase === "error" && state.status === 409 && onReviewDocument) {
        return (
            <div className="space-y-1.5">
                <p role="status" className="text-xs text-destructive">{state.message}</p>
                <Button
                    size="sm"
                    variant="outline"
                    className="h-7 px-2.5 text-xs"
                    onClick={() => onReviewDocument(source.document_id)}
                >
                    Review updated document
                    <span className="sr-only">: {source.title}</span>
                </Button>
            </div>
        );
    }

    if (state.phase === "confirm" || state.phase === "saving") {
        const saving = state.phase === "saving";
        return (
            <div className="space-y-2 rounded-md border border-border/70 bg-card p-2.5" role="group" aria-label={`Confirm marking ${source.title} verified`}>
                <p className="text-xs text-foreground">
                    Mark this document verified? It will be used in answers, including the matched text.
                </p>
                <div className="flex flex-wrap gap-2">
                    <Button size="sm" variant="secondary" onClick={confirm} disabled={saving} aria-busy={saving}>
                        {saving && <Loader2 className="animate-spin" aria-hidden="true" />}
                        {saving ? "Marking verified" : "Mark verified"}
                    </Button>
                    <Button
                        ref={cancelRef}
                        size="sm"
                        variant="ghost"
                        disabled={saving}
                        onClick={() => {
                            returnFocus.current = true;
                            setState({ phase: "idle" });
                        }}
                    >
                        Cancel
                    </Button>
                </div>
            </div>
        );
    }

    return (
        <div className="space-y-1.5">
            <Button
                ref={triggerRef}
                size="sm"
                variant="outline"
                className="h-7 px-2.5 text-xs"
                onClick={() => setState({ phase: "confirm" })}
            >
                <ShieldCheck aria-hidden="true" />
                Mark verified
                <span className="sr-only">: {source.title}</span>
            </Button>
            {state.phase === "error" && (
                <p role="status" className="text-xs text-destructive">{state.message}</p>
            )}
        </div>
    );
}

/** Documents kept out of the answer by source screening, each with its reason. */
export function WithheldSourcesNotice({
    sources,
    onSetTrust,
    onReviewDocument,
    actionNote,
}: {
    sources: ScreenedSource[];
    onSetTrust?: SetDocumentTrust;
    onReviewDocument?: (documentId: string) => void;
    /** Why "Mark verified" is not offered, when it is not. */
    actionNote?: string;
}) {
    const titleId = useId();
    if (sources.length === 0) return null;
    const count = sources.length;
    return (
        <Alert variant="warning" role="region" aria-labelledby={titleId} data-testid="withheld-sources">
            <ShieldAlert aria-hidden="true" />
            <AlertTitle id={titleId}>
                {count} {plural(count, "source was", "sources were")} left out of this answer
            </AlertTitle>
            <AlertDescription>
                <p>Screening kept {plural(count, "this document", "these documents")} away from the model, so the answer was written without {plural(count, "it", "them")}.</p>
                <ul className="mt-3 space-y-3">
                    {sources.map(source => (
                        <li key={source.document_id} className="min-w-0 space-y-2 border-t border-border/50 pt-3 first:border-t-0 first:pt-0">
                            <div className="min-w-0">
                                <p className="break-words font-medium text-foreground">{source.title}</p>
                                <p className="text-xs">{describeScreeningReason(source.reason)}</p>
                            </div>
                            <MatchedText spans={source.matched_spans ?? []} title={source.title} />
                            {onSetTrust && source.reason !== "unresolved_source" && (
                                <MarkVerified source={source} onSetTrust={onSetTrust} onReviewDocument={onReviewDocument} />
                            )}
                        </li>
                    ))}
                </ul>
                {!onSetTrust && actionNote && (
                    <p className="mt-3 text-xs" data-testid="trust-action-note">{actionNote}</p>
                )}
            </AlertDescription>
        </Alert>
    );
}

/** Documents screening flagged that were still used. Quieter than withheld. */
export function FlaggedSourcesNote({ sources }: { sources: ScreenedSource[] }) {
    if (sources.length === 0) return null;
    const count = sources.length;
    const allDirected = sources.every(source => source.reason === "assistant_directed_text");
    return (
        <section aria-label="Flagged sources" data-testid="flagged-sources" className="rounded-lg border border-border/60 px-4 py-3 text-xs text-muted-foreground">
            <p className="flex items-start gap-2">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>
                    {allDirected
                        ? `${count} ${plural(count, "source contains", "sources contain")} text addressed to the assistant and ${plural(count, "was", "were")} still used.`
                        : `${count} flagged ${plural(count, "source was", "sources were")} still used.`}
                </span>
            </p>
            <ul className="mt-2 space-y-2 pl-5">
                {sources.map(source => (
                    <li key={source.document_id} className="min-w-0 space-y-1.5">
                        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
                            <span className="min-w-0 break-words text-foreground/90">{source.title}</span>
                            <TrustLabel level={source.trust_level} />
                        </div>
                        {!allDirected && <p>{describeScreeningReason(source.reason)}</p>}
                        <p>
                            {source.trust_level === "verified"
                                ? "Kept because it is marked verified."
                                : "Kept because screening is set to flag instead of withhold."}
                        </p>
                        <MatchedText spans={source.matched_spans ?? []} title={source.title} />
                    </li>
                ))}
            </ul>
        </section>
    );
}

export function RedactionNote() {
    return (
        <p data-testid="redaction-note" className="flex items-center gap-2 text-xs text-muted-foreground">
            <EyeOff className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            Personal data in this answer was redacted by the data policy.
        </p>
    );
}
