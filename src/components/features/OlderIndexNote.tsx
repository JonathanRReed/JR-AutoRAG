import { useEffect, useMemo, useState } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { buildApiUrl } from "@/lib/api-url";

const about = (seconds: number | null) => {
  if (seconds === null) return "It can take several minutes with a large library.";
  if (seconds < 60) return "It takes less than a minute.";
  const minutes = Math.ceil(seconds / 60);
  return `It takes about ${minutes} ${minutes === 1 ? "minute" : "minutes"}.`;
};

/** Offers one rebuild when an older version made the search index. Nothing starts by itself. */
export function OlderIndexNote({ baseUrl, apiKey, onRebuilt }: { baseUrl: string; apiKey: string; onRebuilt?: () => void }) {
  const [seconds, setSeconds] = useState<number | null>(null);
  const [state, setState] = useState<"hidden" | "offered" | "working" | "done">("hidden");
  const [problem, setProblem] = useState("");
  const headers = useMemo(() => new Headers(apiKey.trim() ? { "X-API-Key": apiKey.trim() } : undefined), [apiKey]);
  const dismissedKey = `jr-autorag:older-index-dismissed:${baseUrl}`;

  useEffect(() => {
    if (localStorage.getItem(dismissedKey)) return;
    const ended = new AbortController();
    fetch(buildApiUrl(baseUrl, "/api/cache/older-index"), { headers, signal: ended.signal })
      .then(answer => (answer.ok ? answer.json() : null))
      .then((found: { older?: boolean; rebuild_seconds?: number | null } | null) => {
        if (ended.signal.aborted || found?.older !== true) return;
        setSeconds(found.rebuild_seconds ?? null);
        setState("offered");
      })
      .catch(() => {}); // An older API has no such route.
    return () => ended.abort();
  }, [baseUrl, headers, dismissedKey]);

  const dismiss = () => {
    localStorage.setItem(dismissedKey, "1");
    setState("hidden");
  };

  const rebuild = async () => {
    setState("working");
    setProblem("");
    const answer = await fetch(buildApiUrl(baseUrl, "/api/cache/rebuild"), { method: "POST", headers }).catch(() => null);
    if (answer?.ok) {
      setState("done");
      onRebuilt?.();
      return;
    }
    setProblem(answer ? (await answer.text()).slice(0, 300) || `The app answered with error ${answer.status}.` : "The app did not answer.");
    setState("offered");
  };

  if (state === "hidden") return null;
  return (
    <section aria-label="Search index from an older version" className="flex items-start gap-3 rounded-lg border border-border bg-muted/40 p-4 text-sm">
      <div className="min-w-0 flex-1 space-y-3">
        {state === "done" ? (
          <p role="status">Your library is rebuilt.</p>
        ) : (
          <>
            <p>
              <span className="font-medium">Your library was indexed by an older version.</span>{" "}
              Rebuild it for better search. Your files stay. {about(seconds)} Until it is done, questions can&apos;t be answered from the library.
            </p>
            {problem && <p role="alert" className="break-words text-destructive">Not rebuilt: {problem}</p>}
            <Button size="sm" onClick={() => void rebuild()} disabled={state === "working"}>
              {state === "working" ? "Rebuilding…" : "Rebuild the library"}
            </Button>
          </>
        )}
      </div>
      {state !== "working" && (
        <Button variant="ghost" size="icon-sm" aria-label="Dismiss the note about the older index" onClick={dismiss}>
          <X aria-hidden="true" />
        </Button>
      )}
    </section>
  );
}
