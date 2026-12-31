import { Loader2 } from "lucide-react";

/** How far the search index is that is being made: first the words of all documents, then their meaning. */
export type Preparing = { ready: boolean; step?: "words" | "meaning"; done?: number; total?: number; old_files_left?: boolean };

export function PreparingLine({ preparing }: { preparing: Preparing | null }) {
  if (preparing?.old_files_left) {
    return <p role="status" className="text-sm text-foreground">Search files from before masking couldn&apos;t be deleted yet. The app keeps trying.</p>;
  }
  if (!preparing || preparing.ready || preparing.done === undefined || preparing.total === undefined) return null;
  const what = preparing.step === "meaning" ? "Search by meaning is" : "Your documents are";
  return (
    <p role="status" className="flex items-center gap-2 text-sm text-foreground">
      <Loader2 className="size-3.5 shrink-0 animate-spin text-muted-foreground" aria-hidden="true" />
      <span className="tabular-nums">{what} being prepared: {preparing.done.toLocaleString("en-US")} of {preparing.total.toLocaleString("en-US")}.</span>
    </p>
  );
}
