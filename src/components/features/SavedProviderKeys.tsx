import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { buildApiUrl } from "@/lib/api-url";
import { useRequestOwner } from "@/lib/use-request-owner";

type SavedKey = { name: string; used_by: string[]; saved: boolean; from_environment: boolean };

/** The provider keys this server holds, by name, and the one way to remove them. */
export function SavedProviderKeys({ apiBaseUrl, apiKey, isConnected, saving, onRemoved }: {
  apiBaseUrl: string;
  apiKey: string;
  isConnected: boolean;
  /** A save may add a key, so the list is read again when it ends. */
  saving: boolean;
  /** The page may still hold a copy that came from an older config.json. */
  onRemoved?: (providers: string[]) => void;
}) {
  const requests = useRequestOwner(apiBaseUrl, apiKey);
  const [keys, setKeys] = useState<SavedKey[]>([]);
  const [removing, setRemoving] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const send = async (path: string, method: "GET" | "DELETE", removed?: SavedKey) => {
    const operation = requests.start("provider-keys");
    try {
      const response = await operation.fetch(buildApiUrl(apiBaseUrl, path), {
        method,
        headers: apiKey.trim() ? { "X-API-Key": apiKey.trim() } : undefined,
      });
      const body = await operation.json<SavedKey[] | { detail?: string }>(response);
      if (Array.isArray(body)) {
        setKeys(body);
        if (removed) onRemoved?.(removed.used_by);
      } else if (method === "DELETE") setError(body.detail ?? "The key could not be removed.");
    } catch {
      if (operation.current() && method === "DELETE") setError("The API did not answer, so the key may still be saved.");
    } finally {
      operation.finish();
    }
  };

  useEffect(() => {
    if (isConnected && !saving) void send("/config/provider-keys", "GET");
  }, [apiBaseUrl, apiKey, isConnected, saving]);

  const remove = async (key: SavedKey) => {
    const users = key.used_by.length > 0 ? ` ${key.used_by.join(" and ")} will stop working until you enter a new one.` : "";
    if (!window.confirm(`Remove the saved key ${key.name}?${users}`)) return;
    setError(null);
    setRemoving(key.name);
    await send(`/config/provider-keys/${encodeURIComponent(key.name)}`, "DELETE", key);
    setRemoving(null);
  };

  if (keys.length === 0 && !error) return null;
  return (
    <section aria-label="Saved keys" className="max-w-md space-y-2 text-xs">
      <p className="font-medium text-foreground">Saved keys</p>
      <ul className="space-y-2">
        {keys.map(key => (
          <li key={key.name} className="flex items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="truncate text-foreground">{key.used_by.join(", ") || "Not used by a saved provider"}</p>
              <p className="truncate font-mono text-muted-foreground" title={key.name}>{key.name}</p>
              {key.from_environment && (
                <p className="text-muted-foreground">Set as an environment variable on the server. Remove it there.</p>
              )}
            </div>
            {key.saved && (
              <Button
                size="sm"
                variant="outline"
                aria-label={`Remove saved key ${key.name}`}
                disabled={removing !== null}
                onClick={() => void remove(key)}
              >
                {removing === key.name ? "Removing..." : "Remove"}
              </Button>
            )}
          </li>
        ))}
      </ul>
      {error && <p role="alert" className="text-destructive">{error}</p>}
    </section>
  );
}
