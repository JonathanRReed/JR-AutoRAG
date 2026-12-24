import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";

export type PageResult = { page_number: number; image_base64: string };
export type ReadPage = (id: string, start: number, end: number, signal: AbortSignal) => Promise<PageResult | null>;

export function OriginalPage({ id, start, end, read }: { id: string; start: number; end: number; read: ReadPage }) {
    const [page, setPage] = useState<PageResult | null>();
    const [loading, setLoading] = useState(false);
    const [zoom, setZoom] = useState(false);
    const controller = useRef<AbortController | null>(null);
    useEffect(() => () => controller.current?.abort(), []);

    const load = async () => {
        controller.current = new AbortController();
        setLoading(true);
        try {
            setPage(await read(id, start, end, controller.current.signal));
        } catch {
            setPage(null);
        } finally {
            setLoading(false);
        }
    };
    return (
        <div className="mb-4 space-y-2 font-sans">
            {page ? (
                <figure>
                    <figcaption className="flex items-center justify-between text-xs">
                        PDF page {page.page_number}
                        <Button size="sm" variant="ghost" aria-pressed={zoom} onClick={() => setZoom(v => !v)}>
                            {zoom ? "Fit page" : "Zoom in"}
                        </Button>
                    </figcaption>
                    <p className="mb-1 text-xs text-muted-foreground">
                        Personal details are not hidden on this page.
                    </p>
                    <div className="max-h-[60vh] overflow-auto rounded border" tabIndex={0}>
                        <img className={zoom ? "max-w-none" : "w-full"} alt={`Highlighted passage on page ${page.page_number}`}
                            src={`data:image/png;base64,${page.image_base64}`} />
                    </div>
                </figure>
            ) : (
                <Button variant="outline" size="sm" disabled={loading} onClick={load}>
                    {loading ? "Finding passage…" : "Show original PDF page"}
                </Button>
            )}
            {page === null && <p role="status" className="text-xs text-muted-foreground">
                Original page unavailable. The passage preview remains below.
            </p>}
        </div>
    );
}
