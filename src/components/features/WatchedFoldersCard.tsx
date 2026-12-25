import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
    AlertTriangle,
    Check,
    ChevronDown,
    FolderPlus,
    FolderSync,
    Loader2,
    RefreshCw,
    RotateCcw,
    SlidersHorizontal,
    Trash2,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useToast } from "@/components/ui/toast";
import { buildApiUrl } from "@/lib/api-url";
import { isRequestTimeoutError } from "@/lib/request-owner";
import { useRequestOwner } from "@/lib/use-request-owner";
import type { StreamMode } from "@/lib/use-monitoring-stream";
import type {
    WatcherConfigUpdatePayload,
    WatcherDeadLetterFile,
    WatcherRootSummary,
    WatcherStatusPayload,
} from "@/types";

interface WatchedFoldersCardProps {
    baseUrl: string;
    apiKey?: string;
    streamWatchers?: WatcherStatusPayload | null;
    streamMode?: StreamMode;
    onCorpusChanged?: () => void;
    compact?: boolean;
}

interface NormalizedDeadLetter {
    displayPath: string;
    root?: string;
    error?: string;
    attempts?: number;
    failedAt?: string;
}

function normalizeDeadLetter(entry: string | WatcherDeadLetterFile): NormalizedDeadLetter {
    if (typeof entry === "string") {
        return { displayPath: entry };
    }
    const root = entry.root?.trim();
    const rel = entry.relative_path?.trim();
    let displayPath = entry.path?.trim() || "";
    if (!displayPath) {
        if (root && rel) {
            displayPath = `${root.replace(/\/+$/, "")}/${rel.replace(/^\/+/, "")}`;
        } else {
            displayPath = rel || root || "Unknown file";
        }
    }
    return {
        displayPath,
        root,
        error: entry.last_error || entry.error || entry.reason,
        attempts: entry.attempts,
        failedAt: entry.last_failed_at || entry.failed_at,
    };
}

function normalizeRoots(payload: WatcherStatusPayload | null): WatcherRootSummary[] {
    if (!payload) return [];
    if (Array.isArray(payload.roots) && payload.roots.length > 0) {
        return payload.roots.map(root => ({
            ...root,
            path: root.path || root.directory || "",
            status: root.status ?? (root.active || root.enabled || payload.running ? "ok" : "pending"),
            tracked_files: root.tracked_files ?? root.file_count,
        }));
    }
    if (Array.isArray(payload.watch_dirs) && payload.watch_dirs.length > 0) {
        return payload.watch_dirs.map(dir => ({
            path: dir,
            status: payload.running ? "ok" : "pending",
            active: payload.running,
            enabled: payload.enabled,
        }));
    }
    return [];
}

function isGenericNotFound(status: number, detail: string | null | undefined): boolean {
    if (status === 405) return true;
    if (status !== 404) return false;
    const normalized = (detail ?? "").trim().toLowerCase();
    return !normalized || normalized === "not found";
}

function ToggleSwitch({
    id,
    checked,
    disabled,
    label,
    description,
    onToggle,
}: {
    id: string;
    checked: boolean;
    disabled?: boolean;
    label: string;
    description: string;
    onToggle: (next: boolean) => void;
}) {
    return (
        <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-0.5">
                <Label htmlFor={id} className="text-xs font-medium text-foreground">
                    {label}
                </Label>
                <p className="text-[11px] leading-relaxed text-muted-foreground">{description}</p>
            </div>
            <button
                id={id}
                type="button"
                role="switch"
                aria-checked={checked}
                disabled={disabled}
                onClick={() => onToggle(!checked)}
                className={`relative mt-0.5 inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                    checked
                        ? "border-primary bg-primary!"
                        : "border-border bg-muted"
                }`}
            >
                <span className="sr-only">{label}</span>
                <span
                    aria-hidden="true"
                    className={`pointer-events-none block h-3.5 w-3.5 rounded-full bg-card shadow-xs transition-transform ${
                        checked ? "translate-x-4" : "translate-x-0.5"
                    }`}
                />
            </button>
        </div>
    );
}

export function WatchedFoldersCard({
    baseUrl,
    apiKey = "",
    streamWatchers,
    streamMode = "offline",
    onCorpusChanged,
    compact = false,
}: WatchedFoldersCardProps) {
    const { toast } = useToast();
    const requests = useRequestOwner(baseUrl, apiKey);

    const [status, setStatus] = useState<WatcherStatusPayload | null>(streamWatchers ?? null);
    const [folderPath, setFolderPath] = useState("");
    const [isLoading, setIsLoading] = useState(false);
    const [isAdding, setIsAdding] = useState(false);
    const [isScanning, setIsScanning] = useState(false);
    const [isRetryingFailed, setIsRetryingFailed] = useState(false);
    const [removingPath, setRemovingPath] = useState<string | null>(null);
    const [routesUnsupported, setRoutesUnsupported] = useState(false);
    const [endpointMissing, setEndpointMissing] = useState(false);
    const [actionError, setErrorMessage] = useState<string | null>(null);
    // Kept apart: it ends when the list arrives, and never hides what an action said.
    const [loadError, setLoadError] = useState<string | null>(null);
    const errorMessage = actionError ?? loadError;
    const [showDeadLetters, setShowDeadLetters] = useState(false);

    // Explicit compact disclosure state so typing or SSE ticks never slam the panel shut.
    const initialHasActivity = Boolean(
        streamWatchers &&
        ((streamWatchers.roots?.length ?? 0) > 0 ||
            (streamWatchers.watch_dirs?.length ?? 0) > 0 ||
            (streamWatchers.dead_letter_count ?? 0) > 0),
    );
    const [isOpen, setIsOpen] = useState<boolean>(initialHasActivity);
    const userToggledRef = useRef(false);

    // Collapsible watcher settings state (default collapsed, synced only when !settingsDirty).
    const [showSettings, setShowSettings] = useState(false);
    const [recursiveDraft, setRecursiveDraft] = useState<boolean>(streamWatchers?.recursive ?? true);
    const [intervalDraft, setIntervalDraft] = useState<string>(
        String(streamWatchers?.interval_seconds ?? 5),
    );
    const [deleteMissingDraft, setDeleteMissingDraft] = useState<boolean>(
        streamWatchers?.delete_missing ?? false,
    );
    const [settingsDirty, setSettingsDirty] = useState(false);
    const [isSavingSettings, setIsSavingSettings] = useState(false);
    const [settingsSaved, setSettingsSaved] = useState(false);
    const [settingsError, setSettingsError] = useState<string | null>(null);
    const [configUnsupported, setConfigUnsupported] = useState(false);
    const savedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    useEffect(() => () => {
        if (savedTimerRef.current) clearTimeout(savedTimerRef.current);
    }, []);

    useEffect(() => {
        if (streamWatchers) {
            setStatus(streamWatchers);
            setEndpointMissing(false);
        }
    }, [streamWatchers]);

    // The list can also come back with a scan, or after a folder is added or removed.
    useEffect(() => setLoadError(null), [status]);

    // Sync watcher settings drafts from server status only when the user has no unsaved edits.
    useEffect(() => {
        if (!status || settingsDirty) return;
        if (typeof status.recursive === "boolean") {
            setRecursiveDraft(status.recursive);
        }
        if (typeof status.interval_seconds === "number" && Number.isFinite(status.interval_seconds)) {
            setIntervalDraft(String(status.interval_seconds));
        }
        if (typeof status.delete_missing === "boolean") {
            setDeleteMissingDraft(status.delete_missing);
        }
    }, [status, settingsDirty]);

    const authHeaders = useCallback(
        (extra?: Record<string, string>) => {
            const headers: Record<string, string> = { ...(extra ?? {}) };
            const trimmed = apiKey.trim();
            if (trimmed) headers["X-API-Key"] = trimmed;
            return headers;
        },
        [apiKey],
    );

    const loadWatchers = useCallback(async () => {
        const operation = requests.start("watchers-get", {
            timeoutMs: 6000,
            timeoutMessage: "Loading watched folders took too long, so this page stopped waiting. The server may still be working on it.",
        });
        setIsLoading(true);
        try {
            const headers = authHeaders();
            const res = await operation.fetch(buildApiUrl(baseUrl, "/monitoring/watchers"), {
                headers: Object.keys(headers).length ? headers : undefined,
            });
            if (!operation.current()) return;
            if (res.status === 404 || res.status === 405) {
                setEndpointMissing(true);
                return;
            }
            if (!res.ok) {
                return;
            }
            const data = await operation.json<WatcherStatusPayload>(res);
            if (!operation.current()) return;
            setStatus(data);
            setEndpointMissing(false);
        } catch (caught) {
            if (operation.current() && isRequestTimeoutError(caught)) {
                setLoadError(caught.message);
            }
            // Optional endpoint on older APIs.
        } finally {
            if (operation.current()) setIsLoading(false);
            operation.finish();
        }
    }, [requests, baseUrl, authHeaders]);

    useEffect(() => {
        if (!streamWatchers) {
            void loadWatchers();
        }
    }, [baseUrl, apiKey]);

    const roots = useMemo(() => normalizeRoots(status), [status]);
    const deadLetters = useMemo(
        () => (status?.dead_letter_files ?? []).map(normalizeDeadLetter),
        [status?.dead_letter_files],
    );
    const deadLetterCount = status?.dead_letter_count ?? deadLetters.length;

    // Auto-open once if watched folders or failures load before the user manually toggles the panel.
    useEffect(() => {
        if (!userToggledRef.current && (roots.length > 0 || deadLetterCount > 0)) {
            setIsOpen(true);
        }
    }, [roots.length, deadLetterCount]);

    const parsedInterval = Number(intervalDraft);
    const intervalValidationError = useMemo(() => {
        if (!intervalDraft.trim()) {
            return "Enter a scan interval between 0.1 and 3600 seconds.";
        }
        if (!Number.isFinite(parsedInterval) || parsedInterval < 0.1 || parsedInterval > 3600) {
            return "Scan interval must be between 0.1 and 3600 seconds.";
        }
        return null;
    }, [intervalDraft, parsedInterval]);

    const handleAddFolder = async (event: React.FormEvent) => {
        event.preventDefault();
        const trimmed = folderPath.trim();
        if (!trimmed || isAdding || routesUnsupported) return;

        const operation = requests.start("watchers-add", {
            timeoutMs: 10000,
            timeoutMessage: "Adding the folder took too long, so this page stopped waiting. The server may still be working on it.",
        });
        setIsAdding(true);
        setErrorMessage(null);

        try {
            const res = await operation.fetch(buildApiUrl(baseUrl, "/monitoring/watchers/dirs"), {
                method: "POST",
                headers: authHeaders({ "Content-Type": "application/json" }),
                body: JSON.stringify({ path: trimmed }),
            });
            if (!operation.current()) return;

            if (!res.ok) {
                const detail = await res.json().then((d: { detail?: string }) => d.detail).catch(() => null);
                if (isGenericNotFound(res.status, detail)) {
                    setRoutesUnsupported(true);
                    setErrorMessage("This API version sets watched folders in server config, so folders cannot be added here.");
                    return;
                }
                setErrorMessage(detail || `Could not add folder (HTTP ${res.status}).`);
                return;
            }

            const updated = await operation.json<WatcherStatusPayload>(res);
            if (!operation.current()) return;
            setStatus(updated);
            setFolderPath("");
            toast({ title: "Folder added", description: trimmed, variant: "success" });
            onCorpusChanged?.();
        } catch (caught) {
            if (!operation.current()) return;
            if (isRequestTimeoutError(caught)) {
                setErrorMessage(caught.message);
                void loadWatchers();
            } else {
                setErrorMessage("Could not reach the watcher endpoint. Check the API connection and try again.");
            }
        } finally {
            if (operation.current()) setIsAdding(false);
            operation.finish();
        }
    };

    const handleRemoveFolder = async (targetPath: string) => {
        if (removingPath || routesUnsupported) return;

        const previous = status;
        setRemovingPath(targetPath);
        setErrorMessage(null);

        // Optimistic removal with rollback on failure.
        setStatus(prev => {
            if (!prev) return prev;
            return {
                ...prev,
                watch_dirs: prev.watch_dirs.filter(dir => dir !== targetPath),
                roots: prev.roots?.filter(root => root.path !== targetPath),
            };
        });

        const operation = requests.start(`watchers-remove-${targetPath}`, {
            timeoutMs: 10000,
            timeoutMessage: "Removing the folder took too long, so this page stopped waiting. The server may still be working on it.",
        });

        try {
            const res = await operation.fetch(
                buildApiUrl(baseUrl, `/monitoring/watchers/dirs?path=${encodeURIComponent(targetPath)}`),
                {
                    method: "DELETE",
                    headers: authHeaders(),
                },
            );
            if (!operation.current()) return;

            if (!res.ok) {
                setStatus(previous);
                const detail = await res.json().then((d: { detail?: string }) => d.detail).catch(() => null);
                if (isGenericNotFound(res.status, detail)) {
                    setRoutesUnsupported(true);
                    setErrorMessage("This API version sets watched folders in server config, so folders cannot be removed here.");
                    return;
                }
                setErrorMessage(detail || `Could not remove folder (HTTP ${res.status}).`);
                return;
            }

            const updated = await operation.json<WatcherStatusPayload>(res);
            if (!operation.current()) return;
            setStatus(updated);
            toast({ title: "Folder removed", description: targetPath, variant: "info" });
        } catch (caught) {
            if (!operation.current()) return;
            setStatus(previous);
            if (isRequestTimeoutError(caught)) {
                setErrorMessage(caught.message);
                void loadWatchers();
            } else {
                setErrorMessage("Could not reach the watcher endpoint. Folder list restored.");
            }
        } finally {
            if (operation.current()) setRemovingPath(null);
            operation.finish();
        }
    };

    const handleScan = async (retryFailed = false) => {
        if (isScanning || isRetryingFailed) return;
        const operation = requests.start(retryFailed ? "watchers-retry" : "watchers-scan", {
            timeoutMs: 15000,
            timeoutMessage: retryFailed
                ? "Retrying failed files took too long, so this page stopped waiting. The server may still be working on it."
                : "The folder scan took too long, so this page stopped waiting. The server may still be scanning in the background.",
        });

        if (retryFailed) {
            setIsRetryingFailed(true);
        } else {
            setIsScanning(true);
        }
        setErrorMessage(null);

        try {
            const path = retryFailed ? "/monitoring/watchers/scan?retry_failed=true" : "/monitoring/watchers/scan";
            const res = await operation.fetch(buildApiUrl(baseUrl, path), {
                method: "POST",
                headers: authHeaders(),
            });
            if (!operation.current()) return;

            if (!res.ok) {
                const detail = await res.json().then((d: { detail?: string }) => d.detail).catch(() => null);
                setErrorMessage(detail || `Watcher scan returned HTTP ${res.status}.`);
                return;
            }

            const data = await operation
                .json<Partial<WatcherStatusPayload> & { message?: string }>(res)
                .catch(() => null);
            if (!operation.current()) return;

            if (data && data.enabled === false) {
                toast({
                    title: "Watcher not active",
                    description: data.message || "Add a watched folder before running a scan.",
                    variant: "info",
                });
                return;
            }

            if (data && typeof data === "object" && "watch_dirs" in data) {
                setStatus(data as WatcherStatusPayload);
            } else {
                void loadWatchers();
            }
            toast({
                title: retryFailed ? "Retrying failed files" : "Watcher scan started",
                description: retryFailed
                    ? "Re-running files from the dead-letter queue."
                    : "Checking watched folders for new or updated files.",
                variant: "success",
            });
            onCorpusChanged?.();
        } catch (caught) {
            if (!operation.current()) return;
            if (isRequestTimeoutError(caught)) {
                setErrorMessage(caught.message);
                void loadWatchers();
            } else {
                setErrorMessage("Could not reach the watcher scan endpoint.");
            }
        } finally {
            if (operation.current()) {
                setIsScanning(false);
                setIsRetryingFailed(false);
            }
            operation.finish();
        }
    };

    const handleSaveSettings = async (event: React.FormEvent) => {
        event.preventDefault();
        if (isSavingSettings || configUnsupported || intervalValidationError) return;

        const payload: WatcherConfigUpdatePayload = {
            recursive: recursiveDraft,
            interval_seconds: parsedInterval,
            delete_missing: deleteMissingDraft,
        };

        const operation = requests.start("watchers-config-patch", {
            timeoutMs: 10000,
            timeoutMessage: "Saving watcher settings took too long, so this page stopped waiting. The server may still be applying the changes.",
        });
        setIsSavingSettings(true);
        setSettingsError(null);
        setSettingsSaved(false);

        try {
            const res = await operation.fetch(buildApiUrl(baseUrl, "/monitoring/watchers/config"), {
                method: "PATCH",
                headers: authHeaders({ "Content-Type": "application/json" }),
                body: JSON.stringify(payload),
            });
            if (!operation.current()) return;

            if (res.status === 404 || res.status === 405) {
                setConfigUnsupported(true);
                setSettingsError("This API version sets watcher options in server config, so they cannot be changed here.");
                return;
            }

            if (!res.ok) {
                const detail = await res.json().then((d: { detail?: string }) => d.detail).catch(() => null);
                setSettingsError(detail || `Could not save watcher settings (HTTP ${res.status}).`);
                return;
            }

            const updated = await operation.json<WatcherStatusPayload>(res);
            if (!operation.current()) return;
            setStatus(updated);
            setSettingsDirty(false);
            setSettingsSaved(true);
            if (savedTimerRef.current) clearTimeout(savedTimerRef.current);
            savedTimerRef.current = setTimeout(() => setSettingsSaved(false), 1800);
        } catch (caught) {
            if (!operation.current()) return;
            if (isRequestTimeoutError(caught)) {
                setSettingsError(caught.message);
                void loadWatchers();
            } else {
                setSettingsError("Could not reach the watcher settings endpoint.");
            }
        } finally {
            if (operation.current()) setIsSavingSettings(false);
            operation.finish();
        }
    };

    if (endpointMissing && !status) {
        return null;
    }

    const bodyContent = (
        <div className="space-y-4">
            <form onSubmit={handleAddFolder} className="flex flex-col gap-2 sm:flex-row">
                <Input
                    value={folderPath}
                    onChange={e => setFolderPath(e.target.value)}
                    placeholder="/path/to/local/folder"
                    aria-label="Local folder path"
                    disabled={isAdding || routesUnsupported}
                    className="h-9 flex-1 font-mono text-xs"
                />
                <Button
                    type="submit"
                    size="sm"
                    variant="outline"
                    disabled={!folderPath.trim() || isAdding || routesUnsupported}
                    className="h-9 shrink-0 gap-1.5"
                >
                    {isAdding ? (
                        <Loader2 className="size-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                        <FolderPlus className="size-3.5" aria-hidden="true" />
                    )}
                    Add folder
                </Button>
            </form>

            {errorMessage && (
                <p role="alert" className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">
                    {errorMessage}
                </p>
            )}

            {roots.length === 0 ? (
                <p className="rounded-md bg-muted/35 px-3 py-2.5 text-xs leading-relaxed text-muted-foreground">
                    {isLoading
                        ? "Checking watched folders..."
                        : "No local folders are watched yet. Add a folder path above to index new and changed files automatically."}
                </p>
            ) : (
                <ul className="space-y-2" aria-label="Watched folders">
                    {roots.map(root => {
                        const tracked = root.tracked_files ?? root.file_count;
                        const rootStatus = root.status ?? (root.active || root.enabled || status?.running ? "ok" : "pending");
                        const isUnavailable = rootStatus === "unavailable";
                        const isOk = rootStatus === "ok" || rootStatus === "ready";
                        const isRemoving = removingPath === root.path;
                        return (
                            <li
                                key={root.path}
                                className={`flex items-start justify-between gap-3 rounded-lg border px-3 py-2 text-xs ${
                                    isUnavailable
                                        ? "border-warning/45 bg-warning/5"
                                        : "border-border/70 bg-background"
                                }`}
                            >
                                <div className="flex min-w-0 flex-1 items-start gap-2.5">
                                    <span
                                        className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${
                                            isUnavailable
                                                ? "bg-destructive"
                                                : isOk
                                                    ? "bg-primary"
                                                    : "bg-muted-foreground/40"
                                        }`}
                                        aria-hidden="true"
                                    />
                                    <div className="min-w-0 flex-1">
                                        <div className="flex flex-wrap items-center gap-2">
                                            <span className="truncate font-mono text-foreground" title={root.path}>
                                                {root.path}
                                            </span>
                                            {isUnavailable && (
                                                <span className="rounded-full bg-destructive/10 px-2 py-0.5 font-mono text-[10px] font-medium text-destructive">
                                                    unavailable
                                                </span>
                                            )}
                                            {rootStatus === "pending" && (
                                                <span className="rounded-full bg-muted px-2 py-0.5 font-mono text-[10px] font-medium text-muted-foreground">
                                                    pending
                                                </span>
                                            )}
                                        </div>
                                        <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-muted-foreground">
                                            {typeof tracked === "number" && (
                                                <span className="tabular-nums">{tracked} tracked</span>
                                            )}
                                            {typeof root.pending_stable_files === "number" && root.pending_stable_files > 0 && (
                                                <span className="tabular-nums text-warning">
                                                    {root.pending_stable_files} settling
                                                </span>
                                            )}
                                        </div>
                                        {root.last_warning && (
                                            <p className="mt-1 flex items-start gap-1.5 text-[11px] leading-relaxed text-warning">
                                                <AlertTriangle className="mt-0.5 size-3 shrink-0" aria-hidden="true" />
                                                <span>{root.last_warning}</span>
                                            </p>
                                        )}
                                    </div>
                                </div>
                                {!routesUnsupported && (
                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="icon"
                                        disabled={isRemoving}
                                        onClick={() => void handleRemoveFolder(root.path)}
                                        aria-label={`Remove watched folder ${root.path}`}
                                        className="h-7 w-7 shrink-0 text-muted-foreground hover:text-destructive"
                                    >
                                        {isRemoving ? (
                                            <Loader2 className="size-3.5 animate-spin" aria-hidden="true" />
                                        ) : (
                                            <Trash2 className="size-3.5" aria-hidden="true" />
                                        )}
                                    </Button>
                                )}
                            </li>
                        );
                    })}
                </ul>
            )}

            {deadLetterCount > 0 && (
                <div className="rounded-lg border border-warning/40 bg-warning/5 p-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                        <button
                            type="button"
                            onClick={() => setShowDeadLetters(v => !v)}
                            aria-expanded={showDeadLetters}
                            className="flex items-center gap-2 text-left font-medium text-foreground"
                        >
                            <AlertTriangle className="size-3.5 shrink-0 text-warning" aria-hidden="true" />
                            <span>
                                {deadLetterCount} {deadLetterCount === 1 ? "file failed to index" : "files failed to index"}
                            </span>
                            <ChevronDown
                                className={`size-3.5 text-muted-foreground transition-transform duration-150 ${showDeadLetters ? "rotate-180" : ""}`}
                                aria-hidden="true"
                            />
                        </button>
                        <Button
                            type="button"
                            variant="outline"
                            size="sm"
                            disabled={isRetryingFailed}
                            onClick={() => void handleScan(true)}
                            className="h-7 gap-1.5 px-2.5 text-xs"
                        >
                            <RotateCcw className={`size-3 ${isRetryingFailed ? "animate-spin" : ""}`} aria-hidden="true" />
                            {isRetryingFailed ? "Retrying..." : "Retry failed"}
                        </Button>
                    </div>
                    {showDeadLetters && deadLetters.length > 0 && (
                        <ul className="mt-2.5 space-y-1.5 border-t border-warning/25 pt-2.5">
                            {deadLetters.map((item, idx) => (
                                <li key={`${item.displayPath}-${idx}`} className="rounded bg-card/80 px-2.5 py-1.5">
                                    <div className="flex flex-wrap items-center justify-between gap-2">
                                        <span className="min-w-0 truncate font-mono text-foreground" title={item.displayPath}>
                                            {item.displayPath}
                                        </span>
                                        {typeof item.attempts === "number" && item.attempts > 0 && (
                                            <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">
                                                {item.attempts} {item.attempts === 1 ? "attempt" : "attempts"}
                                            </span>
                                        )}
                                    </div>
                                    {item.error && (
                                        <span className="mt-0.5 block text-muted-foreground">
                                            {item.error}
                                        </span>
                                    )}
                                </li>
                            ))}
                        </ul>
                    )}
                </div>
            )}

            {/* Collapsible watcher settings disclosure (default collapsed) */}
            <div className="rounded-lg border border-border/60 bg-muted/15">
                <button
                    type="button"
                    onClick={() => setShowSettings(v => !v)}
                    aria-expanded={showSettings}
                    className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left text-xs font-medium text-foreground hover:bg-muted/30"
                >
                    <span className="inline-flex items-center gap-1.5">
                        <SlidersHorizontal className="size-3.5 text-muted-foreground" aria-hidden="true" />
                        Watcher settings
                    </span>
                    <ChevronDown
                        className={`size-3.5 text-muted-foreground transition-transform duration-150 ${showSettings ? "rotate-180" : ""}`}
                        aria-hidden="true"
                    />
                </button>
                {showSettings && (
                    <form
                        noValidate
                        onSubmit={handleSaveSettings}
                        className="space-y-3.5 border-t border-border/50 px-3 py-3 text-xs"
                    >
                        <ToggleSwitch
                            id="watcher-recursive"
                            checked={recursiveDraft}
                            disabled={configUnsupported || isSavingSettings}
                            label="Include subfolders"
                            description="Watch nested folders inside each watched path."
                            onToggle={next => {
                                setRecursiveDraft(next);
                                setSettingsDirty(true);
                                setSettingsSaved(false);
                            }}
                        />

                        <div className="space-y-1.5">
                            <Label htmlFor="watcher-interval" className="text-xs font-medium text-foreground">
                                Scan interval (seconds)
                            </Label>
                            <Input
                                id="watcher-interval"
                                type="number"
                                step="any"
                                min="0.1"
                                max="3600"
                                value={intervalDraft}
                                disabled={configUnsupported || isSavingSettings}
                                onChange={e => {
                                    setIntervalDraft(e.target.value);
                                    setSettingsDirty(true);
                                    setSettingsSaved(false);
                                }}
                                aria-invalid={Boolean(intervalValidationError)}
                                aria-describedby="watcher-interval-help"
                                className="h-8 max-w-[140px] font-mono text-xs"
                            />
                            <p
                                id="watcher-interval-help"
                                role={intervalValidationError ? "alert" : undefined}
                                className={
                                    intervalValidationError
                                        ? "text-[11px] text-destructive"
                                        : "text-[11px] text-muted-foreground"
                                }
                            >
                                {intervalValidationError ?? "Between 0.1 and 3600 seconds."}
                            </p>
                        </div>

                        <div className="space-y-2">
                            <ToggleSwitch
                                id="watcher-delete-missing"
                                checked={deleteMissingDraft}
                                disabled={configUnsupported || isSavingSettings}
                                label="Remove deleted files from the index"
                                description="Keep the corpus in sync when files leave a watched folder."
                                onToggle={next => {
                                    setDeleteMissingDraft(next);
                                    setSettingsDirty(true);
                                    setSettingsSaved(false);
                                }}
                            />
                            {deleteMissingDraft && (
                                <p className="rounded-md border border-warning/35 bg-warning/10 px-2.5 py-2 text-[11px] leading-relaxed text-warning">
                                    Deleting a file from disk will also delete its indexed document and clear cached answers.
                                </p>
                            )}
                        </div>

                        {settingsError && (
                            <p role="alert" className="rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-[11px] text-destructive">
                                {settingsError}
                            </p>
                        )}

                        <div className="flex flex-wrap items-center gap-2 pt-0.5">
                            <Button
                                type="submit"
                                size="sm"
                                variant="outline"
                                disabled={configUnsupported || isSavingSettings || Boolean(intervalValidationError)}
                                className="h-7 gap-1.5 px-2.5 text-xs"
                            >
                                {isSavingSettings && <Loader2 className="size-3 animate-spin" aria-hidden="true" />}
                                {isSavingSettings ? "Saving..." : "Save settings"}
                            </Button>
                            {settingsSaved && (
                                <span
                                    role="status"
                                    className="inline-flex items-center gap-1 text-xs font-medium text-primary"
                                >
                                    <Check className="size-3.5" aria-hidden="true" />
                                    Saved
                                </span>
                            )}
                        </div>
                    </form>
                )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <span className="font-mono tabular-nums">
                    {status ? `${status.tracked_files} tracked` : "Watcher status"}
                    {status?.pending_stable_files ? ` · ${status.pending_stable_files} settling` : ""}
                </span>
                <span className="inline-flex items-center gap-1.5">
                    {streamMode === "live" && (
                        <>
                            <span className="live-dot" aria-hidden="true" />
                            <span>Live</span>
                        </>
                    )}
                    {status?.last_scan_at && (
                        <span className="font-mono">
                            Last scan {new Date(status.last_scan_at).toLocaleTimeString()}
                        </span>
                    )}
                </span>
            </div>
        </div>
    );

    if (compact) {
        return (
            <div className="rounded-lg border border-border/70 bg-card">
                <div className="flex items-center justify-between gap-2 px-4 py-3">
                    <button
                        type="button"
                        onClick={() => {
                            userToggledRef.current = true;
                            setIsOpen(v => !v);
                        }}
                        aria-expanded={isOpen}
                        className="flex min-w-0 flex-1 items-center gap-2 text-left"
                    >
                        <FolderSync className="size-4 shrink-0 text-primary" aria-hidden="true" />
                        <span className="truncate font-editorial text-lg font-medium text-foreground">
                            Watched folders
                        </span>
                        <span className="rounded-full bg-muted px-2 py-0.5 font-mono text-xs tabular-nums text-muted-foreground">
                            {roots.length}
                        </span>
                        {deadLetterCount > 0 && (
                            <span className="rounded-full bg-warning/15 px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-warning">
                                {deadLetterCount} failed
                            </span>
                        )}
                        <ChevronDown
                            className={`ml-auto size-4 shrink-0 text-muted-foreground transition-transform duration-150 ${isOpen ? "rotate-180" : ""}`}
                            aria-hidden="true"
                        />
                    </button>
                    <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={isScanning}
                        onClick={() => void handleScan(false)}
                        className="h-7 shrink-0 gap-1.5 px-2.5 text-xs"
                    >
                        <RefreshCw className={`size-3 ${isScanning ? "animate-spin" : ""}`} aria-hidden="true" />
                        {isScanning ? "Scanning..." : "Scan now"}
                    </Button>
                </div>
                {isOpen && (
                    <div className="border-t border-border/60 px-4 py-4">
                        {bodyContent}
                    </div>
                )}
            </div>
        );
    }

    return (
        <Card className="overflow-hidden border-border/70">
            <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                        <CardTitle className="flex items-center gap-2">
                            <FolderSync className="size-4 text-primary" aria-hidden="true" />
                            <span className="font-editorial text-lg font-medium">Watched folders</span>
                        </CardTitle>
                        <CardDescription className="mt-1">
                            Point JR AutoRAG at local directories to keep your corpus synced when files change.
                        </CardDescription>
                    </div>
                    <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={isScanning}
                        onClick={() => void handleScan(false)}
                        className="h-8 gap-1.5 text-xs"
                    >
                        <RefreshCw className={`size-3.5 ${isScanning ? "animate-spin" : ""}`} aria-hidden="true" />
                        {isScanning ? "Scanning..." : "Scan now"}
                    </Button>
                </div>
            </CardHeader>
            <CardContent className="pt-0">{bodyContent}</CardContent>
        </Card>
    );
}
