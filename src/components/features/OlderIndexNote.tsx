import { useEffect, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { buildApiUrl } from "@/lib/api-url";

const about = (seconds: number | null) => {
  if (seconds === null) return "It can take several minutes with a large library.";
  if (seconds < 60) return "It takes less than a minute.";
  const minutes = Math.ceil(seconds / 60);
  return `It takes about ${minutes} ${minutes === 1 ? "minute" : "minutes"}.`;
};

/** A request that fails sooner was refused or ended in an error the browser hides. No rebuild is running then. */
const REFUSED_WITHIN_MS = 3_000;

/** Offers one rebuild when an older version made the search index. Nothing starts by itself. */
export function OlderIndexNote({ baseUrl, apiKey, onRebuilt }: { baseUrl: string; apiKey: string; onRebuilt?: () => void }) {
  const [seconds, setSeconds] = useState<number | null>(null);
  const [state, setState] = useState<"hidden" | "offered" | "working" | "done" | "unsure">("hidden");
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

  const outcome = useRef<HTMLParagraphElement>(null);
  const over = state === "done" || state === "unsure";
  // If the keyboard was on the button, its place is gone now. If someone is typing elsewhere, it stays there.
  useEffect(() => {
    if (over && document.activeElement === document.body) outcome.current?.focus({ preventScroll: true });
  }, [over]);

  const rebuild = async () => {
    if (state === "working") return;
    setState("working");
    setProblem("");
    const started = Date.now();
    const answer = await fetch(buildApiUrl(baseUrl, "/api/cache/rebuild"), { method: "POST", headers }).catch(() => null);
    if (answer?.ok) {
      setState("done");
      onRebuilt?.();
      return;
    }
    if (!answer && Date.now() - started < REFUSED_WITHIN_MS) {
      setProblem("The app gave no answer. Check that it is still running, or look into its log.");
      setState("offered");
      return;
    }
    // The request ended, the work may not have. A second press would do all of it again.
    if (!answer || answer.status === 504) {
      setState("unsure");
      return;
    }
    setProblem((await answer.text()).slice(0, 300) || `The app answered with error ${answer.status}.`);
    setState("offered");
  };

  if (state === "hidden") return null;
  return (
    <section aria-label="Search index from an older version" className="flex items-start gap-3 rounded-lg border border-border bg-muted/40 p-4 text-sm">
      <div className="min-w-0 flex-1 space-y-3">
        <p role="status" ref={outcome} tabIndex={-1} className={over ? "outline-none" : "sr-only"}>
          {state === "working" && "Rebuilding your library."}
          {state === "done" && "Your library is rebuilt."}
          {state === "unsure" && "The app did not answer in time. Your library may still be being rebuilt, and questions find it again when that is done. Reload this page later: if a rebuild is still needed, this note comes back."}
        </p>
        {!over && (
          <>
            <p>
              <span className="font-medium">Your library was indexed by an older version.</span>{" "}
              Rebuild it for better search. Your files stay. {about(seconds)} Until it is done, questions can&apos;t be answered from the library.
            </p>
            {problem && <p role="alert" className="break-words text-destructive">Not rebuilt: {problem}</p>}
            <Button size="sm" onClick={() => void rebuild()} aria-disabled={state === "working"} className="aria-disabled:opacity-50">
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
