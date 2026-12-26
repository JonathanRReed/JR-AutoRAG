import { useState } from "react";
import { FileText } from "lucide-react";
import type { DocumentOut } from "@/types";

const statusOf = (doc: DocumentOut) => doc.processing_status || doc.metadata?.processing_status;

export function isReady(doc: DocumentOut) {
    const status = statusOf(doc);
    return !status || status === "ready";
}

export function isSearchable(doc: DocumentOut) {
    return isReady(doc) || isUnread(doc);
}

/** Search finds it by its words only, until the search model has read it. */
export function isUnread(doc: DocumentOut) {
    return statusOf(doc) === "searchable";
}

export const comparisonPrompt = "Compare the selected documents. Where do they agree or disagree? Cite each document and flag any gaps.";

export function DocumentScope({ documents, selected, onChange, disabled, missingSelectionCount = 0 }: {
    documents: DocumentOut[];
    selected: string[];
    onChange: (ids: string[]) => void;
    disabled: boolean;
    missingSelectionCount?: number;
}) {
    const [search, setSearch] = useState("");
    const ready = documents.filter(isSearchable);
    const filter = search.trim().toLowerCase();
    const matches = documents.filter(doc =>
        (isSearchable(doc) || selected.includes(doc.id)) && doc.title.toLowerCase().includes(filter)
    );
    const atLimit = selected.length >= 100; // MAX_DOCUMENT_IDS in schemas/query.py
    const showUseAll = selected.length > 0 || missingSelectionCount > 0;
    const summaryLabel = selected.length
        ? `${selected.length} selected`
        : missingSelectionCount > 0
            ? "No documents selected"
            : `All documents (${ready.length})`;
    return (
        <fieldset disabled={disabled} className="min-w-0 space-y-2" aria-label="Search scope">
            <div className="flex items-center justify-between gap-2 text-xs">
                <span aria-live="polite">{summaryLabel}</span>
                {showUseAll && (
                    <button type="button" onClick={() => onChange([])} className="font-medium text-primary hover:underline">Use all documents</button>
                )}
            </div>
            {atLimit && <p className="text-xs">Select up to 100 documents or use all documents.</p>}
            {(ready.length > 4 || search) && (
                <input type="search" aria-label="Filter documents by title" placeholder="Find a document"
                    value={search} onChange={event => setSearch(event.target.value)}
                    className="w-full rounded-md border bg-background px-3 py-1.5 text-sm" />
            )}
            <div className="max-h-40 divide-y divide-border/60 overflow-y-auto rounded-lg border bg-background">
                {matches.map(doc => (
                    <label key={doc.id} className="flex cursor-pointer items-center gap-2.5 px-3 py-2 text-sm hover:bg-muted has-checked:bg-accent">
                        <input type="checkbox" disabled={atLimit && !selected.includes(doc.id)} checked={selected.includes(doc.id)} className="size-4 shrink-0 accent-primary"
                            onChange={event => onChange(event.target.checked ? [...selected, doc.id] : selected.filter(id => id !== doc.id))} />
                        <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                        <span className="truncate" title={doc.title}>{doc.title}</span>
                        {isUnread(doc) && <span className="ml-auto shrink-0 text-xs text-muted-foreground">Words only for now</span>}
                        {!isSearchable(doc) && <span className="shrink-0 text-xs">Unavailable</span>}
                    </label>
                ))}
                {!matches.length && <p className="p-3 text-sm text-muted-foreground">{ready.length ? "No matching documents" : "No indexed documents"}</p>}
            </div>
        </fieldset>
    );
}
