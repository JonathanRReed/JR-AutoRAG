import { useEffect, useMemo, useState } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { buildApiUrl } from "@/lib/api-url";
import type { UploadStatus } from "@/types";

/** Files that never arrived because the app stopped while it was reading them. Shown until their owner has seen it. */
export function CutOffUploads({ baseUrl, apiKey, documentCount }: { baseUrl: string; apiKey: string; documentCount: number }) {
  const [files, setFiles] = useState<UploadStatus[]>([]);
  const headers = useMemo(() => new Headers(apiKey.trim() ? { "X-API-Key": apiKey.trim() } : undefined), [apiKey]);

  // Again when the Library changes: a file that was sent again is no longer in the list.
  useEffect(() => {
    const ended = new AbortController();
    fetch(buildApiUrl(baseUrl, "/documents/reading"), { headers, signal: ended.signal })
      .then(answer => (answer.ok ? answer.json() : []))
      .then((found: unknown) => {
        if (!ended.signal.aborted) setFiles(Array.isArray(found) ? found.filter(file => file.status === "failed") : []);
      })
      .catch(() => {}); // An older API has no such list.
    return () => ended.abort();
  }, [baseUrl, headers, documentCount]);

  const dismiss = async (file: UploadStatus) => {
    setFiles(shown => shown.filter(other => other !== file));
    const answer = await fetch(buildApiUrl(baseUrl, `/documents/reading/${encodeURIComponent(file.upload_id)}`), {
      method: "DELETE",
      headers,
    }).catch(() => null);
    if (!answer?.ok && answer?.status !== 404) setFiles(shown => [...shown, file]);
  };

  if (!files.length) return null;
  return (
    <ul aria-label="Files that did not arrive" className="space-y-2 rounded-lg border border-warning/50 bg-warning/10 p-3 text-sm">
      {files.map(file => (
        <li key={file.upload_id} className="flex items-start gap-2">
          <p className="min-w-0 flex-1 break-words">
            <span className="font-medium">{file.title}</span>: {file.error}
          </p>
          <Button variant="ghost" size="icon-sm" aria-label={`Dismiss the note about ${file.title}`} onClick={() => void dismiss(file)}>
            <X aria-hidden="true" />
          </Button>
        </li>
      ))}
    </ul>
  );
}
