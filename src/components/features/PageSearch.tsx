import { useState } from "react";
import { Button } from "@/components/ui/button";
import { buildApiUrl } from "@/lib/api-url";
import { useRequestOwner } from "@/lib/use-request-owner";
import type { PageResult } from "./OriginalPage";

type Results = { first: number; last: number; total: number; visual: boolean; pages: PageResult[] };

export function PageSearch({ id, baseUrl, apiKey }: { id: string; baseUrl: string; apiKey: string }) {
    const owner = useRequestOwner(baseUrl, apiKey);
    const [question, setQuestion] = useState("");
    const [result, setResult] = useState<Results | null>(null);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState("");
    const search = async (first: number) => {
        if (!question.trim() || busy) return;
        const operation = owner.start("pdf-search");
        setBusy(true);
        setError("");
        setResult(null);
        try {
            const headers = new Headers({ "Content-Type": "application/json" });
            if (apiKey.trim()) headers.set("X-API-Key", apiKey.trim());
            const response = await operation.fetch(buildApiUrl(baseUrl, `/documents/${encodeURIComponent(id)}/page-search`), {
                method: "POST", headers, body: JSON.stringify({ question, first_page: first }),
            });
            const data = await operation.json<Results & { detail?: string }>(response);
            if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Page search unavailable.");
            if (operation.current()) setResult(data);
        } catch (failure) {
            if (operation.current()) setError(failure instanceof Error ? failure.message : "Page search unavailable.");
        } finally {
            if (operation.current()) setBusy(false);
            operation.finish();
        }
    };
    return (
        <div className="mb-5 space-y-3">
            <form className="flex gap-2" onSubmit={e => { e.preventDefault(); void search(1); }}>
                <input type="search" className="min-w-0 flex-1 rounded-md border bg-background px-3 text-sm" aria-label="Find PDF pages"
                    placeholder="Find text, tables or figures" disabled={busy} maxLength={500} value={question}
                    onChange={e => { setQuestion(e.target.value); setResult(null); setError(""); }} />
                <Button type="submit" disabled={busy || !question.trim()}>{busy ? "Searching…" : "Find pages"}</Button>
            </form>
            {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
            {result && <>
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <p role="status">Pages {result.first} to {result.last} of {result.total} · {result.visual ? "Text and image search" : "Text search"}</p>
                    {result.first > 1 && <Button size="sm" variant="outline" onClick={() => void search(Math.max(1, result.first - 12))}>Previous pages</Button>}
                    {result.last < result.total && <Button size="sm" variant="outline" onClick={() => void search(result.last + 1)}>Next pages</Button>}
                </div>
                {result.pages.length === 0 && <p className="text-sm">No matches on these pages.</p>}
                {result.pages.map((page, i) => <details key={page.page_number} open={i === 0} className="rounded-lg border p-2">
                    <summary className="cursor-pointer text-sm">Page {page.page_number}</summary>
                    <p className="mt-1 text-xs text-muted-foreground">Personal details are not hidden on this page.</p>
                    <img className="mt-2 w-full" alt={`Original PDF page ${page.page_number}`} src={`data:image/png;base64,${page.image_base64}`} />
                </details>)}
            </>}
        </div>
    );
}
