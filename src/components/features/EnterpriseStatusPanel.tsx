import { isRequestTimeoutError } from "@/lib/request-owner";
import { useRequestOwner } from "@/lib/use-request-owner";
import { useState, useEffect } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { useToast } from "@/components/ui/toast";
import {
    Activity,
    CheckCircle2,
    Clock,
    Download,
    FileText,
    Loader2,
    Shield,
    AlertCircle,
    GitGraph,
    Layers,
    Database,
    Play,
    FolderSearch,
    RefreshCw,
    HeartPulse,
} from "lucide-react";
import { buildApiUrl } from "@/lib/api-url";
import { useMonitoringStream, type StreamMode } from "@/lib/use-monitoring-stream";
import type { MonitoringSnapshot } from "@/types";

type ArtifactStage = "not_built" | "building" | "ready" | "failed";

interface ArtifactState {
    status: ArtifactStage;
    progress?: number;
    passages_done?: number;
    passages_total?: number;
    summaries_done?: number;
    summaries_total?: number;
    remaining_seconds?: number | null;
    item_count?: number;
    error?: string;
    corpus_version?: string;
    started_at?: number;
    completed_at?: number;
}

interface ArtifactStatus {
    graph_rag: ArtifactState;
    raptor: ArtifactState;
}

interface ArtifactStatusPayload {
    graph_rag?: ArtifactState;
    raptor?: ArtifactState;
    graph_rag_status?: ArtifactStage;
    raptor_status?: ArtifactStage;
    graph_build_progress?: number;
    raptor_build_progress?: number;
    graph_version?: string;
    raptor_version?: string;
    corpus_version?: string;
}

interface WatcherItem {
    id?: string;
    path?: string;
    directory?: string;
    status?: string;
    active?: boolean;
    enabled?: boolean;
    file_count?: number;
    tracked_files?: number;
    last_scan?: string | null;
    last_scan_at?: string | null;
}

interface CorpusHealthPayload {
    overall_status?: string;
    status?: string;
    summary?: string;
    stats?: {
        document_count?: number;
        chunk_count?: number;
        avg_chunk_size?: number;
        embedding_status?: string;
        index_status?: string;
        duplicate_chunks?: number;
        failed_count?: number;
    };
}

function normalizeCorpusHealth(payload: CorpusHealthPayload | null | undefined): CorpusHealthPayload | null {
    if (!payload) return null;
    const status = payload.overall_status ?? payload.status;
    return {
        ...payload,
        overall_status: status,
    };
}

interface EnterpriseStatusProps {
    baseUrl: string;
    apiKey?: string;
    monitoringSnapshot?: MonitoringSnapshot | null;
    streamMode?: StreamMode;
    streamEnabled?: boolean;
}

function StatusBadge({ status }: { status: string }) {
    const defaultConfig = { bg: "bg-muted", text: "text-muted-foreground", icon: Clock };
    const configs: Record<string, { bg: string; text: string; icon: typeof CheckCircle2 }> = {
        ready: { bg: "bg-primary/10", text: "text-primary", icon: CheckCircle2 },
        ok: { bg: "bg-primary/10", text: "text-primary", icon: CheckCircle2 },
        healthy: { bg: "bg-primary/10", text: "text-primary", icon: CheckCircle2 },
        building: { bg: "bg-secondary/15", text: "text-foreground", icon: Loader2 },
        pending: defaultConfig,
        not_built: defaultConfig,
        warning: { bg: "bg-warning/15", text: "text-warning", icon: AlertCircle },
        unavailable: { bg: "bg-destructive/10", text: "text-destructive", icon: AlertCircle },
        failed: { bg: "bg-destructive/10", text: "text-destructive", icon: AlertCircle },
        critical: { bg: "bg-destructive/10", text: "text-destructive", icon: AlertCircle },
    };
    const config = configs[status] ?? defaultConfig;
    const Icon = config.icon;
    const isSpinning = status === "building";
    const label = status.replace(/_/g, " ");

    return (
        <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${config.bg} ${config.text}`}>
            <Icon className={`h-3 w-3 ${isSpinning ? "animate-spin" : ""}`} aria-hidden="true" />
            {label}
        </span>
    );
}

export function EnterpriseStatusPanel({
    baseUrl,
    apiKey = "",
    monitoringSnapshot,
    streamMode,
    streamEnabled = true,
}: EnterpriseStatusProps) {
    const { toast } = useToast();
    const requests = useRequestOwner(baseUrl, apiKey);
    const hasExternalStream = streamMode !== undefined;
    const internalStream = useMonitoringStream(baseUrl, apiKey, !hasExternalStream && streamEnabled);
    const activeSnapshot = hasExternalStream ? (monitoringSnapshot ?? null) : internalStream.snapshot;
    const activeStreamMode: StreamMode = hasExternalStream ? streamMode : internalStream.mode;
    const [artifactStatus, setArtifactStatus] = useState<ArtifactStatus>({
        graph_rag: { status: "not_built" },
        raptor: { status: "not_built" },
    });
    const [isDownloading, setIsDownloading] = useState(false);
    const [isPolling, setIsPolling] = useState(false);
    const [lastTraceTime, setLastTraceTime] = useState<string | null>(null);
    const [corpusVersion, setCorpusVersion] = useState<string>("n/a");
    const [corpusHealth, setCorpusHealth] = useState<CorpusHealthPayload | null>(null);
    const [watchers, setWatchers] = useState<WatcherItem[] | null>(null);
    const [isScanningWatchers, setIsScanningWatchers] = useState(false);

    const isBuilding = artifactStatus.graph_rag.status === "building" || artifactStatus.raptor.status === "building";
    const activeProgresses = [
        artifactStatus.graph_rag.status === "building" ? artifactStatus.graph_rag.progress : undefined,
        artifactStatus.raptor.status === "building" ? artifactStatus.raptor.progress : undefined,
    ].filter((value): value is number => typeof value === "number");
    const graph = artifactStatus.graph_rag;
    const buildingGraph = graph.status === "building";
    const activeProgress = buildingGraph ? graph.progress ?? null : activeProgresses[0] ?? null;

    const normalizeState = (
        state: ArtifactState | undefined,
        fallbackStatus: ArtifactStage | undefined,
        fallbackProgress: number | undefined,
        fallbackVersion: string | undefined,
    ): ArtifactState => ({
        status: state?.status ?? fallbackStatus ?? "not_built",
        progress: state?.progress ?? fallbackProgress,
        item_count: state?.item_count,
        passages_done: state?.passages_done,
        passages_total: state?.passages_total,
        summaries_done: state?.summaries_done,
        summaries_total: state?.summaries_total,
        remaining_seconds: state?.remaining_seconds,
        error: state?.error,
        corpus_version: state?.corpus_version ?? fallbackVersion,
        started_at: state?.started_at,
        completed_at: state?.completed_at,
    });

    const buildAuthHeaders = () => {
        const headers: Record<string, string> = {};
        const trimmedApiKey = apiKey.trim();
        if (trimmedApiKey) {
            headers["X-API-Key"] = trimmedApiKey;
        }
        return headers;
    };

    const fetchStatus = async () => {
        const operation = requests.start("artifacts-status", { timeoutMs: 5000 });
        const headers = buildAuthHeaders();

        try {
            const res = await operation.fetch(buildApiUrl(baseUrl, "/api/artifacts/status"), {
                headers: Object.keys(headers).length ? headers : undefined,
            });
            if (res.ok) {
                const data = await operation.json<ArtifactStatusPayload>(res);
                if (!operation.current()) return;
                const graph = normalizeState(
                    data.graph_rag,
                    data.graph_rag_status,
                    data.graph_build_progress,
                    data.graph_version,
                );
                const raptor = normalizeState(
                    data.raptor,
                    data.raptor_status,
                    data.raptor_build_progress,
                    data.raptor_version,
                );
                setArtifactStatus({ graph_rag: graph, raptor });
                setCorpusVersion(data.corpus_version || graph.corpus_version || raptor.corpus_version || "n/a");

                if (graph.status === "building" || raptor.status === "building") {
                    if (!isPolling) setIsPolling(true);
                } else if (isPolling) {
                    setIsPolling(false);
                }
            }
        } catch {
            // A status read can fail while the index is being rebuilt.
        } finally {
            operation.finish();
        }
    };

    const fetchCorpusAndWatchers = async () => {
        const operation = requests.start("watchers-health", { timeoutMs: 5000 });
        const headers = buildAuthHeaders();
        const requestInit = Object.keys(headers).length ? { headers } : undefined;

        try {
            const [healthResult, watcherResult] = await Promise.allSettled([
                operation.fetch(buildApiUrl(baseUrl, "/api/metrics/corpus/health"), requestInit),
                operation.fetch(buildApiUrl(baseUrl, "/monitoring/watchers"), requestInit),
            ]);
            if (!operation.current()) return;

            if (healthResult.status === "fulfilled" && healthResult.value.ok) {
                const data = await operation.json<CorpusHealthPayload>(healthResult.value).catch(() => null);
                if (operation.current() && data) setCorpusHealth(normalizeCorpusHealth(data));
            } else if (healthResult.status === "fulfilled" || !isRequestTimeoutError(healthResult.reason)) {
                setCorpusHealth(null);
            }

            if (watcherResult.status === "fulfilled" && watcherResult.value.ok) {
                const raw = await operation.json<WatcherItem[] | { watchers?: WatcherItem[]; roots?: WatcherItem[] }>(watcherResult.value).catch(() => null);
                if (operation.current() && raw) {
                    const list = Array.isArray(raw)
                        ? raw
                        : Array.isArray(raw.roots)
                            ? raw.roots
                            : Array.isArray(raw.watchers)
                                ? raw.watchers
                                : [];
                    setWatchers(list);
                }
            } else if (watcherResult.status === "fulfilled" || !isRequestTimeoutError(watcherResult.reason)) {
                setWatchers(null);
            }
        } catch {
            // Optional monitoring endpoints may not exist on older APIs.
        } finally {
            operation.finish();
        }
    };

    const triggerWatcherScan = async () => {
        const operation = requests.start("watcher-scan", {
            timeoutMs: 10000,
            timeoutMessage: "The folder scan took too long, so this page stopped waiting. The server may still be scanning in the background.",
        });
        setIsScanningWatchers(true);
        const headers = buildAuthHeaders();
        try {
            const res = await operation.fetch(buildApiUrl(baseUrl, "/monitoring/watchers/scan"), {
                method: "POST",
                headers: Object.keys(headers).length ? headers : undefined,
            });
            if (!operation.current()) return;
            if (res.ok) {
                const data = await operation.json<{ enabled?: boolean; message?: string }>(res).catch(() => null);
                if (!operation.current()) return;
                if (data && data.enabled === false) {
                    toast({
                        title: "Watcher not active",
                        description: data.message || "Add a watched folder before running a scan.",
                        variant: "info",
                    });
                    return;
                }
                toast({ title: "Watcher scan started", description: "Checking watched folders for new or updated files.", variant: "success" });
                void fetchCorpusAndWatchers();
            } else {
                toast({ title: "Scan unavailable", description: `Watcher scan returned HTTP ${res.status}.`, variant: "info" });
            }
        } catch (caught) {
            if (!operation.current()) return;
            if (isRequestTimeoutError(caught)) {
                toast({ title: "Scan took too long", description: caught.message, variant: "info" });
                void fetchCorpusAndWatchers();
            } else {
                toast({ title: "Scan failed", description: "Could not reach the watcher endpoint.", variant: "error" });
            }
        } finally {
            if (operation.current()) setIsScanningWatchers(false);
            operation.finish();
        }
    };

    const downloadTrace = async () => {
        const operation = requests.start();
        setIsDownloading(true);
        toast({
            title: "Exporting traces",
            description: "Preparing trace bundle download.",
        });

        const headers = buildAuthHeaders();
        try {
            const res = await operation.fetch(buildApiUrl(baseUrl, "/api/traces/download"), {
                headers: Object.keys(headers).length ? headers : undefined,
            });
            if (res.ok) {
                const blob = await operation.blob(res);
                if (!operation.current()) return;
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = `trace_bundle_${new Date().toISOString().slice(0, 10)}.json`;
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                window.URL.revokeObjectURL(url);
                setLastTraceTime(new Date().toLocaleTimeString());
                toast({
                    title: "Export complete",
                    description: "Trace bundle downloaded.",
                    variant: "success",
                });
            } else {
                throw new Error("Download failed");
            }
        } catch {
            if (!operation.current()) return;
            toast({
                variant: "error",
                title: "Export failed",
                description: "Could not download traces from the API.",
            });
        } finally {
            if (operation.current()) setIsDownloading(false);
            operation.finish();
        }
    };

    const stopGraph = async () => {
        const operation = requests.start("stop-graph", { timeoutMs: 5000 });
        try {
            const response = await operation.fetch(buildApiUrl(baseUrl, "/api/artifacts/stop"), {
                method: "POST", headers: buildAuthHeaders(),
            });
            if (!response.ok) throw new Error();
            if (operation.current()) void fetchStatus();
        } catch {
            if (operation.current()) toast({ title: "Could not stop the graph build", variant: "error" });
        } finally {
            operation.finish();
        }
    };

    const handleBuild = async (type?: string) => {
        const operation = requests.start();
        toast({
            title: "Build started",
            description: `Building ${type || "index"} in the background.`,
        });

        const headers: Record<string, string> = { "Content-Type": "application/json", ...buildAuthHeaders() };
        try {
            const path = "/api/artifacts/build?force=true" + (type === "RAPTOR" ? "&hierarchy_only=true" : "");
            const res = await operation.fetch(buildApiUrl(baseUrl, path), {
                method: "POST",
                headers,
                body: JSON.stringify({}),
            });

            if (res.ok) {
                const data = await operation.json<{ status?: string; message?: string }>(res);
                if (!operation.current()) return;
                if (data.status === "error") {
                    throw new Error(data.message || "Build failed to start");
                }
                setIsPolling(true);
                void fetchStatus();
            } else {
                const errorData = await operation.json<{ detail?: string }>(res).catch(() => ({ detail: undefined }));
                throw new Error(errorData.detail || "API responded with error");
            }
        } catch (error) {
            if (!operation.current()) return;
            console.error("Failed to trigger build:", error);
            toast({
                variant: "error",
                title: "Build request failed",
                description: error instanceof Error ? error.message : "Could not reach the API.",
            });
        } finally {
            operation.finish();
        }
    };

    // Sync live SSE snapshots directly into panel state.
    useEffect(() => {
        if (!activeSnapshot) return;
        if (activeSnapshot.artifacts) {
            const data = activeSnapshot.artifacts as ArtifactStatusPayload;
            const graph = normalizeState(
                data.graph_rag,
                data.graph_rag_status,
                data.graph_build_progress,
                data.graph_version,
            );
            const raptor = normalizeState(
                data.raptor,
                data.raptor_status,
                data.raptor_build_progress,
                data.raptor_version,
            );
            setArtifactStatus({ graph_rag: graph, raptor });
            setCorpusVersion(data.corpus_version || graph.corpus_version || raptor.corpus_version || "n/a");
            setIsPolling(graph.status === "building" || raptor.status === "building");
        }
        if (activeSnapshot.corpus_health) {
            setCorpusHealth(normalizeCorpusHealth(activeSnapshot.corpus_health));
        }
        if (activeSnapshot.watchers) {
            const w = activeSnapshot.watchers;
            const list: WatcherItem[] = Array.isArray(w.roots) && w.roots.length > 0
                ? w.roots
                : (w.watch_dirs ?? []).map(path => ({
                    path,
                    status: w.running ? "ready" : "not_built",
                    active: w.running,
                    enabled: w.enabled,
                }));
            setWatchers(list);
        }
    }, [activeSnapshot]);

    useEffect(() => {
        void fetchStatus();
        void fetchCorpusAndWatchers();
        // When SSE is genuinely live, snapshots push updates directly so polling is skipped.
        if (activeStreamMode === "live") {
            return;
        }
        const interval = setInterval(() => {
            void fetchStatus();
        }, isPolling ? 2000 : 10000);

        return () => clearInterval(interval);
    }, [baseUrl, isPolling, apiKey, activeStreamMode]);

    const streamIndicator =
        activeStreamMode === "live"
            ? { label: "Live", pillClass: "border-primary/25 bg-primary/10 text-primary", dotClass: "live-dot" }
            : activeStreamMode === "polling"
                ? { label: "Polling", pillClass: "border-border/70 bg-muted/50 text-muted-foreground", dotClass: "h-1.5 w-1.5 rounded-full bg-muted-foreground/70" }
                : { label: "Offline", pillClass: "border-border/70 bg-muted/40 text-muted-foreground", dotClass: "h-1.5 w-1.5 rounded-full bg-muted-foreground/40" };

    return (
        <Card className="overflow-hidden border-border/70">
            <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                        <CardTitle className="flex items-center gap-2">
                            <Shield className="size-4 text-primary" aria-hidden="true" />
                            <span className="font-editorial text-lg font-medium">Index Builds &amp; Trace Export</span>
                        </CardTitle>
                        <CardDescription className="mt-1">
                            Manage secondary retrieval indexes, check corpus health, and export trace bundles.
                        </CardDescription>
                    </div>
                    <div className="flex items-center gap-2">
                        <span className="rounded-full border border-border/70 bg-background px-2.5 py-1 font-mono text-xs text-muted-foreground">
                            v{corpusVersion}
                        </span>
                        <span
                            data-testid="telemetry-mode"
                            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${streamIndicator.pillClass}`}
                        >
                            <span className={streamIndicator.dotClass} aria-hidden="true" />
                            {streamIndicator.label}
                        </span>
                    </div>
                </div>
            </CardHeader>
            <CardContent className="space-y-5 pt-5">
                <div className="grid gap-4 md:grid-cols-2">
                    <div className="rounded-lg border border-border/70 bg-muted/15 p-4">
                        <div className="mb-3 flex items-center justify-between">
                            <div className="flex items-center gap-2">
                                <Database className="h-4 w-4 text-primary" aria-hidden="true" />
                                <span className="text-sm font-medium text-foreground">Secondary indexes</span>
                            </div>
                        </div>

                        <div className="space-y-2.5">
                            <div className="flex items-center justify-between rounded-md border border-border/60 bg-card px-3 py-2">
                                <div className="flex items-center gap-2">
                                    <GitGraph className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                                    <span className="text-xs font-medium text-foreground">GraphRAG</span>
                                </div>
                                <div className="flex items-center gap-2">
                                    <StatusBadge status={artifactStatus.graph_rag.status} />
                                    {buildingGraph && (
                                        <Button variant="ghost" size="sm" onClick={stopGraph}>Stop</Button>
                                    )}
                                    {(graph.status === "not_built" || graph.status === "failed") && (
                                        <Button
                                            variant="ghost"
                                            size="icon"
                                            onClick={() => handleBuild("GraphRAG")}
                                            disabled={isBuilding}
                                            className="h-7 w-7 hover:bg-accent hover:text-primary"
                                            title="Build knowledge graph"
                                            aria-label="Build knowledge graph"
                                        >
                                            {isBuilding ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5 fill-current" />}
                                        </Button>
                                    )}
                                </div>
                            </div>

                            <div className="flex items-center justify-between rounded-md border border-border/60 bg-card px-3 py-2">
                                <div className="flex items-center gap-2">
                                    <Layers className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                                    <span className="text-xs font-medium text-foreground">RAPTOR</span>
                                </div>
                                <div className="flex items-center gap-2">
                                    <StatusBadge status={artifactStatus.raptor.status} />
                                    {artifactStatus.raptor.status === "not_built" && (
                                        <Button
                                            variant="ghost"
                                            size="icon"
                                            onClick={() => handleBuild("RAPTOR")}
                                            disabled={isBuilding}
                                            className="h-7 w-7 hover:bg-accent hover:text-primary"
                                            title="Build RAPTOR index"
                                            aria-label="Build RAPTOR index"
                                        >
                                            {isBuilding ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5 fill-current" />}
                                        </Button>
                                    )}
                                </div>
                            </div>
                        </div>

                        {graph.status === "failed" && (
                            <p className="text-xs" role="alert">The graph is incomplete. Try again.</p>
                        )}
                        {isBuilding && (
                            <div className="mt-3 space-y-1.5" role="status" aria-atomic="true">
                                <div className="flex justify-between text-xs text-muted-foreground">
                                    <span className="flex items-center gap-1.5">
                                        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                                        {buildingGraph && graph.passages_total
                                            ? `${graph.passages_done ?? 0} of ${graph.passages_total} passages`
                                            : "Building index..."}
                                        {buildingGraph && graph.summaries_total
                                            ? ` · ${graph.summaries_done ?? 0} of ${graph.summaries_total} summaries`
                                            : null}
                                        {buildingGraph && graph.remaining_seconds != null && graph.remaining_seconds > 0
                                            ? ` · about ${Math.ceil(graph.remaining_seconds / 60)} min left`
                                            : null}
                                    </span>
                                    {activeProgress !== null && (
                                        <span className="font-mono tabular-nums">{Math.floor(activeProgress)}%</span>
                                    )}
                                </div>
                                {activeProgress !== null && (
                                    <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                                        <div
                                            className="h-full rounded-full bg-primary transition-[width] duration-200 ease-[var(--ease-out)]"
                                            style={{ width: `${activeProgress}%` }}
                                        />
                                    </div>
                                )}
                            </div>
                        )}
                    </div>

                    <div className="flex flex-col justify-between rounded-lg border border-border/70 bg-muted/15 p-4">
                        <div>
                            <div className="mb-2 flex items-center gap-2">
                                <FileText className="h-4 w-4 text-primary" aria-hidden="true" />
                                <span className="text-sm font-medium text-foreground">Trace export</span>
                            </div>
                            <p className="text-xs leading-relaxed text-muted-foreground">
                                Download recent query traces, retrieval steps, and timings as a single JSON file for review.
                            </p>
                        </div>

                        <div className="mt-4 space-y-2.5">
                            <Button
                                onClick={downloadTrace}
                                disabled={isDownloading}
                                variant="outline"
                                size="sm"
                                className="w-full justify-center gap-2"
                            >
                                {isDownloading ? (
                                    <>
                                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                        Preparing bundle...
                                    </>
                                ) : (
                                    <>
                                        <Download className="h-3.5 w-3.5" />
                                        Download trace bundle
                                    </>
                                )}
                            </Button>
                            <div className="flex items-center justify-between text-xs text-muted-foreground">
                                <span className="inline-flex items-center gap-1.5">
                                    <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                                    Cache keys track corpus version
                                </span>
                                {lastTraceTime && <span className="font-mono">Exported {lastTraceTime}</span>}
                            </div>
                        </div>
                    </div>
                </div>

                {(corpusHealth || watchers !== null) && (
                    <div className="grid gap-4 md:grid-cols-2">
                        {corpusHealth && (
                            <div className="rounded-lg border border-border/70 bg-muted/15 p-4">
                                <div className="mb-3 flex items-center justify-between gap-2">
                                    <div className="flex items-center gap-2">
                                        <HeartPulse className="h-4 w-4 text-primary" aria-hidden="true" />
                                        <span className="text-sm font-medium text-foreground">Corpus health</span>
                                    </div>
                                    {corpusHealth.overall_status && (
                                        <StatusBadge status={corpusHealth.overall_status} />
                                    )}
                                </div>
                                <div className="grid grid-cols-3 gap-2 text-xs">
                                    <div className="rounded-md border border-border/60 bg-card p-2.5">
                                        <div className="text-muted-foreground">Documents</div>
                                        <div className="mt-1 font-mono text-sm font-medium tabular-nums text-foreground">
                                            {corpusHealth.stats?.document_count ?? 0}
                                        </div>
                                    </div>
                                    <div className="rounded-md border border-border/60 bg-card p-2.5">
                                        <div className="text-muted-foreground">Chunks</div>
                                        <div className="mt-1 font-mono text-sm font-medium tabular-nums text-foreground">
                                            {corpusHealth.stats?.chunk_count ?? 0}
                                        </div>
                                    </div>
                                    <div className="rounded-md border border-border/60 bg-card p-2.5">
                                        <div className="text-muted-foreground">Index</div>
                                        <div className="mt-1 font-mono text-sm font-medium capitalize text-foreground">
                                            {corpusHealth.stats?.index_status ?? "unknown"}
                                        </div>
                                    </div>
                                </div>
                                {corpusHealth.summary && (
                                    <p className="mt-2.5 text-xs text-muted-foreground">{corpusHealth.summary}</p>
                                )}
                            </div>
                        )}

                        {watchers !== null && (
                            <div className="rounded-lg border border-border/70 bg-muted/15 p-4">
                                <div className="mb-3 flex items-center justify-between gap-2">
                                    <div className="flex items-center gap-2">
                                        <FolderSearch className="h-4 w-4 text-primary" aria-hidden="true" />
                                        <span className="text-sm font-medium text-foreground">Live watchers</span>
                                    </div>
                                    <Button
                                        type="button"
                                        variant="outline"
                                        size="sm"
                                        onClick={() => void triggerWatcherScan()}
                                        disabled={isScanningWatchers}
                                        className="h-7 px-2.5 text-xs"
                                    >
                                        <RefreshCw className={`h-3 w-3 ${isScanningWatchers ? "animate-spin" : ""}`} data-icon="inline-start" />
                                        {isScanningWatchers ? "Scanning..." : "Scan now"}
                                    </Button>
                                </div>
                                {watchers.length === 0 ? (
                                    <p className="text-xs leading-relaxed text-muted-foreground">
                                        No folders are currently watched. Add a local folder in the Documents tab to ingest files automatically.
                                    </p>
                                ) : (
                                    <ul className="space-y-2 text-xs">
                                        {watchers.slice(0, 4).map((watcher, idx) => {
                                            const tracked = watcher.tracked_files ?? watcher.file_count;
                                            return (
                                                <li key={watcher.id ?? watcher.path ?? idx} className="flex items-center justify-between gap-2 rounded-md border border-border/60 bg-card px-2.5 py-2">
                                                    <div className="min-w-0 flex-1">
                                                        <span className="block truncate font-mono text-foreground">{watcher.path ?? watcher.directory ?? `Watcher ${idx + 1}`}</span>
                                                        {typeof tracked === "number" && (
                                                            <span className="font-mono text-[11px] tabular-nums text-muted-foreground">{tracked} tracked</span>
                                                        )}
                                                    </div>
                                                    <StatusBadge status={watcher.status ?? (watcher.active || watcher.enabled ? "ready" : "not_built")} />
                                                </li>
                                            );
                                        })}
                                    </ul>
                                )}
                            </div>
                        )}
                    </div>
                )}
            </CardContent>
        </Card>
    );
}
