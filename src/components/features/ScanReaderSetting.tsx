import { useEffect, useState } from "react";
import { Label } from "@/components/ui/label";
import { buildApiUrl } from "@/lib/api-url";
import type { OCRPolicy } from "@/types";

type Reader = "tesseract" | "darkline";

/** Lets Darkline read scanned pages instead of Tesseract. Its models are fetched by a command, never by the app. */
export function ScanReaderSetting({ reader, policy, apiBaseUrl, apiKey, onChange }: {
  reader: Reader;
  policy: OCRPolicy;
  apiBaseUrl: string;
  apiKey: string;
  onChange: (value: Reader) => void;
}) {
  const [installed, setInstalled] = useState<boolean | null>(null);
  useEffect(() => {
    const ended = new AbortController();
    const headers = new Headers(apiKey?.trim() ? { "X-API-Key": apiKey.trim() } : undefined);
    fetch(buildApiUrl(apiBaseUrl, "/config/scan-reader"), { headers, signal: ended.signal })
      .then(answer => (answer.ok ? answer.json() : null))
      .then((found: { installed?: boolean } | null) => ended.signal.aborted || setInstalled(found?.installed ?? null))
      .catch(() => {});
    return () => ended.abort();
  }, [apiBaseUrl, apiKey]);

  return (
    <div className="flex items-start justify-between gap-4 rounded-lg border border-border/70 bg-muted/15 p-4">
      <div className="space-y-1">
        <Label htmlFor="scanReader" className="text-sm font-medium text-foreground">Read scanned pages with Darkline</Label>
        <p id="scanReaderHelp" className="max-w-2xl text-xs leading-relaxed text-muted-foreground">
          It reads clean scans and small print better than Tesseract, but not old or faded pages. It can take two to three times as long on a small computer, and about 1.3 GB of memory while it reads. Tesseract still takes the pages that Darkline can&apos;t read.
          {policy === "off" && <> Reading of scanned pages is switched off now, so this has no effect.</>}
          {policy === "vision_model" && <> A vision model reads scanned pages now, so this has no effect.</>}
          {installed === false && <> Its models are not on this computer yet, so Tesseract reads every page. To get them (46 MB), run <code className="font-mono">bun run pdf:sync --scans</code>.</>}
        </p>
      </div>
      <input
        id="scanReader"
        type="checkbox"
        checked={reader === "darkline"}
        onChange={event => onChange(event.target.checked ? "darkline" : "tesseract")}
        aria-describedby="scanReaderHelp"
        className="mt-0.5 h-4 w-4 shrink-0 accent-primary"
      />
    </div>
  );
}
