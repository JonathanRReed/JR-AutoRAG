import { useMemo } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { InlineHint } from "@/components/ui/shared";
import { Activity, Database, Gauge, TrendingUp, Zap, Clock, Layers } from "lucide-react";
import { StatCard, GaugeRing, DurationBar } from "./LiveMetricsChart";
import type { StreamMode } from "@/lib/use-monitoring-stream";
import type { CacheStats } from "@/types";

interface MetricsDashboardProps {
    traces: Array<{
        id: string;
        prompt: string;
        metrics: Record<string, number | string>;
    }>;
    cacheStats?: CacheStats;
    onClearCache?: () => void;
    isClearingCache?: boolean;
    streamMode?: StreamMode;
}

const getMetricNumber = (value: number | string | undefined) =>
    typeof value === "number" && Number.isFinite(value) ? value : 0;

export function MetricsDashboard({
    traces,
    cacheStats,
    onClearCache,
    isClearingCache,
    streamMode = "offline",
}: MetricsDashboardProps) {
    const totalQueries = traces.length;
    const avgLatency = totalQueries > 0
        ? traces.reduce((sum, t) => sum + getMetricNumber(t.metrics.duration_ms as number | string), 0) / totalQueries
        : 0;
    const avgCoverage = totalQueries > 0
        ? traces.reduce((sum, t) => sum + getMetricNumber(t.metrics.coverage as number | string), 0) / totalQueries
        : 0;

    const embeddingHits = cacheStats?.embeddings?.hits || 0;
    const embeddingMisses = cacheStats?.embeddings?.misses || 0;
    const embeddingTotal = embeddingHits + embeddingMisses;
    const embeddingHitRate = embeddingTotal > 0 ? (embeddingHits / embeddingTotal) * 100 : 0;

    const queryHits = cacheStats?.queries?.hits || 0;
    const queryMisses = cacheStats?.queries?.misses || 0;
    const queryTotal = queryHits + queryMisses;
    const queryHitRate = queryTotal > 0 ? (queryHits / queryTotal) * 100 : 0;

    const recentQueries = traces.slice(-10);
    const latencySparkline = useMemo(() =>
        recentQueries.map(t => getMetricNumber(t.metrics.duration_ms as number | string)),
        [recentQueries]
    );

    const displayQueries = traces.slice(-5).reverse();

    return (
        <Card className="overflow-hidden border-border/70">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Activity className="size-4 text-primary" aria-hidden="true" />
                    <span className="flex items-center gap-2 font-editorial text-lg font-medium">
                        System Metrics
                        {streamMode === "live" && (
                            <span className="live-indicator" title="Live telemetry stream" aria-label="Live telemetry">
                                <span className="live-dot" aria-hidden="true" />
                            </span>
                        )}
                    </span>
                </CardTitle>
                <CardDescription>
                    Query latency, context coverage, and local cache hit rates across recent runs.
                </CardDescription>
                <div className="mt-2 flex flex-wrap gap-1.5">
                    <InlineHint label="Coverage" detail="Share of the answer supported by retrieved passages." />
                    <InlineHint label="Latency" detail="End-to-end query time from planning through generation." />
                    <InlineHint label="Cache health" detail="Embedding and query cache hit rates." />
                </div>
            </CardHeader>
            <CardContent className="space-y-6 p-6">
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                    <StatCard
                        title="Total Queries"
                        value={totalQueries}
                        subtitle="Recorded traces"
                        icon={<Zap className="h-4 w-4" />}
                        sparklineData={latencySparkline.slice(-6)}
                    />
                    <StatCard
                        title="Average Latency"
                        value={`${avgLatency.toFixed(0)}ms`}
                        subtitle={totalQueries === 0 ? "No queries yet" : avgLatency < 500 ? "Fast" : avgLatency < 1500 ? "Typical" : "Slow"}
                        icon={<Clock className="h-4 w-4" />}
                        sparklineData={latencySparkline}
                    />
                    <StatCard
                        title="Average Coverage"
                        value={`${(avgCoverage * 100).toFixed(0)}%`}
                        subtitle="Context match"
                        gauge={avgCoverage * 100}
                        icon={<TrendingUp className="h-4 w-4" />}
                    />
                    <StatCard
                        title="Cache Hit Rate"
                        value={`${embeddingHitRate.toFixed(0)}%`}
                        subtitle={`${embeddingHits} hits / ${embeddingTotal} lookups`}
                        gauge={embeddingHitRate}
                        icon={<Database className="h-4 w-4" />}
                    />
                </div>

                {displayQueries.length > 0 && (
                    <div className="space-y-3">
                        <div className="flex items-center justify-between">
                            <h4 className="flex items-center gap-2 text-sm font-medium text-foreground">
                                <Gauge className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                                Recent Query Timings
                            </h4>
                            <span className="font-mono text-xs text-muted-foreground">
                                Last {displayQueries.length}
                            </span>
                        </div>
                        <div className="space-y-3 rounded-lg bg-muted/35 p-4">
                            {displayQueries.map((trace) => (
                                <DurationBar
                                    key={trace.id}
                                    label={trace.prompt.slice(0, 50) + (trace.prompt.length > 50 ? "..." : "")}
                                    value={getMetricNumber(trace.metrics.duration_ms as number | string)}
                                    max={2000}
                                />
                            ))}
                        </div>
                    </div>
                )}

                {cacheStats && (
                    <div className="space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-3">
                            <h4 className="flex items-center gap-2 text-sm font-medium text-foreground">
                                <Layers className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                                Cache Controls
                            </h4>
                            {onClearCache && (
                                <Button
                                    variant="outline"
                                    size="sm"
                                    onClick={onClearCache}
                                    disabled={isClearingCache}
                                    className="text-xs"
                                >
                                    {isClearingCache ? "Clearing..." : "Clear Cache"}
                                </Button>
                            )}
                        </div>
                        <div className="grid gap-4 sm:grid-cols-2">
                            <div className="rounded-lg border border-border bg-card p-4">
                                <div className="flex items-start justify-between">
                                    <div>
                                        <h5 className="text-xs font-medium text-muted-foreground">Embedding cache</h5>
                                        <div className="mt-2 flex items-baseline gap-2">
                                            <span className="stat-value font-mono text-2xl font-medium">{cacheStats.embeddings?.size || 0}</span>
                                            <span className="text-xs text-muted-foreground">entries</span>
                                        </div>
                                        <p className="mt-1 font-mono text-xs tabular-nums text-muted-foreground">
                                            {embeddingHitRate.toFixed(1)}% hit rate
                                        </p>
                                    </div>
                                    <GaugeRing value={embeddingHitRate} size={44} />
                                </div>
                            </div>
                            <div className="rounded-lg border border-border bg-card p-4">
                                <div className="flex items-start justify-between">
                                    <div>
                                        <h5 className="text-xs font-medium text-muted-foreground">Query cache</h5>
                                        <div className="mt-2 flex items-baseline gap-2">
                                            <span className="stat-value font-mono text-2xl font-medium">{cacheStats.queries?.size || 0}</span>
                                            <span className="text-xs text-muted-foreground">entries</span>
                                        </div>
                                        <p className="mt-1 font-mono text-xs tabular-nums text-muted-foreground">
                                            {queryHitRate.toFixed(1)}% hit rate
                                        </p>
                                    </div>
                                    <GaugeRing value={queryHitRate} size={44} />
                                </div>
                            </div>
                        </div>
                    </div>
                )}

                {totalQueries === 0 && (
                    <div className="flex flex-col items-center justify-center rounded-lg bg-muted/35 p-10 text-center">
                        <div className="flex h-12 w-12 items-center justify-center rounded-full bg-muted">
                            <Activity className="h-6 w-6 text-muted-foreground" aria-hidden="true" />
                        </div>
                        <h3 className="mt-4 font-medium text-foreground">No metrics yet</h3>
                        <p className="mt-1 max-w-sm text-sm text-muted-foreground">
                            Ask a question in the Query tab to record latency, coverage, and cache readings here.
                        </p>
                    </div>
                )}
            </CardContent>
        </Card>
    );
}
