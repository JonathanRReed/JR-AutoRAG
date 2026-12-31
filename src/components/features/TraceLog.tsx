import { useState, useMemo } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { InlineHint } from "@/components/ui/shared";
import {
    Activity,
    ClipboardList,
    Inbox,
    Sparkles,
    Search,
    ChevronDown,
    ChevronUp,
    CheckCircle2,
    Clock,
    Filter,
    FileText,
} from "lucide-react";
import { GaugeRing } from "./LiveMetricsChart";
import type { TraceOut, PipelineStep } from "@/types";

interface TraceLogProps {
    isEvaluating: boolean;
    handleEvaluation: () => void;
    evaluationSummary: string;
    traces: TraceOut[];
    formatNumber: (value?: number) => string;
}

/** The answer review scores itself without a measurement, so its number is left out. */
function shownDetails(step: PipelineStep): Array<[string, unknown]> {
    return Object.entries(step.details ?? {})
        .filter(([key]) => !(step.name === "reflection" && key === "confidence"))
        .slice(0, 4);
}

function MiniTimeline({ steps }: { steps: PipelineStep[] }) {
    if (!steps || steps.length === 0) return null;

    const totalDuration = steps.reduce((sum, s) => sum + (s.duration_ms || 0), 0);

    return (
        <div className="flex items-center gap-1">
            {steps.map((step, idx) => {
                const width = totalDuration > 0
                    ? Math.max((step.duration_ms / totalDuration) * 100, 8)
                    : 100 / steps.length;
                const isComplete = step.status === "completed";
                const isSkipped = step.status === "skipped";

                return (
                    <div
                        key={idx}
                        className={`h-1.5 rounded-full transition-[width] duration-200 ease-[var(--ease-out)] ${isComplete ? "bg-primary" : isSkipped ? "bg-muted" : "bg-secondary"
                            }`}
                        style={{ width: `${width}%`, minWidth: 8 }}
                        title={`${step.name}: ${step.duration_ms?.toFixed(0) || 0}ms`}
                    />
                );
            })}
        </div>
    );
}

function TraceCard({ trace, formatNumber }: { trace: TraceOut; formatNumber: (value?: number) => string }) {
    const [expanded, setExpanded] = useState(false);
    const coverage = typeof trace.metrics.coverage === "number" ? trace.metrics.coverage : 0;
    const tokens = typeof trace.metrics.tokens === "number" ? trace.metrics.tokens : 0;
    const duration = typeof trace.metrics.duration_ms === "number" ? trace.metrics.duration_ms : 0;

    const coverageColor = coverage > 0.7
        ? "text-primary"
        : coverage > 0.4
            ? "text-foreground"
            : "text-destructive";

    const qualityLabel = coverage > 0.7 ? "High" : coverage > 0.4 ? "Medium" : "Low";

    return (
        <div className="rounded-lg border border-border bg-card p-4 transition-colors hover:border-border">
            <div className="flex items-start justify-between gap-4">
                <div className="min-w-0 flex-1">
                    <p className="truncate font-medium text-foreground">{trace.prompt}</p>
                    <p className="mt-1 line-clamp-2 text-sm text-muted-foreground">
                        {trace.answer.slice(0, 160)}{trace.answer.length > 160 ? "..." : ""}
                    </p>
                </div>
                <button
                    type="button"
                    onClick={() => setExpanded(!expanded)}
                    aria-expanded={expanded}
                    aria-controls={`trace-details-${trace.id}`}
                    className="flex shrink-0 items-center gap-1 rounded-md border border-border/70 px-2.5 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted/60 hover:text-foreground"
                >
                    {expanded ? (
                        <>
                            Less <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                        </>
                    ) : (
                        <>
                            More <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                        </>
                    )}
                </button>
            </div>

            {trace.steps && trace.steps.length > 0 && (
                <div className="mt-3">
                    <MiniTimeline steps={trace.steps} />
                </div>
            )}

            <div className="mt-3 flex flex-wrap items-center gap-2.5">
                <div className="flex items-center gap-2">
                    <GaugeRing value={coverage * 100} size={30} strokeWidth={3} showValue={false} />
                    <div className="text-xs">
                        <span className={`font-mono font-semibold tabular-nums ${coverageColor}`}>
                            {(coverage * 100).toFixed(0)}%
                        </span>
                        <span className="ml-1 text-muted-foreground">coverage</span>
                    </div>
                </div>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-muted px-2.5 py-0.5 font-mono text-xs tabular-nums text-muted-foreground">
                    <FileText className="h-3 w-3" aria-hidden="true" />
                    {formatNumber(tokens)} tokens
                </span>
                {duration > 0 && (
                    <span className="inline-flex items-center gap-1.5 rounded-full bg-muted px-2.5 py-0.5 font-mono text-xs tabular-nums text-muted-foreground">
                        <Clock className="h-3 w-3" aria-hidden="true" />
                        {duration.toFixed(0)}ms
                    </span>
                )}
                <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${coverage > 0.7 ? "bg-primary/10 text-primary" :
                    coverage > 0.4 ? "bg-secondary/15 text-foreground" :
                        "bg-destructive/10 text-destructive"
                    }`}>
                    {qualityLabel} quality
                </span>
            </div>

            {expanded && (
                <div
                    id={`trace-details-${trace.id}`}
                    className="fade-in mt-4 space-y-4 border-t border-border/60 pt-4"
                >
                    <div>
                        <p className="text-xs font-medium text-muted-foreground">Full answer</p>
                        <p className="mt-2 whitespace-pre-wrap text-sm leading-relaxed text-foreground">
                            {trace.answer}
                        </p>
                    </div>

                    {trace.steps && trace.steps.length > 0 && (
                        <div>
                            <p className="text-xs font-medium text-muted-foreground">
                                Pipeline steps ({trace.steps.length})
                            </p>
                            <div className="mt-2 space-y-2">
                                {trace.steps.map((step, idx) => (
                                    <div
                                        key={idx}
                                        className={`step-card ${step.status === "error" ? "failed" : step.status} rounded-md border border-border/60 bg-card/60 p-3`}
                                    >
                                        <div className="flex items-center justify-between gap-2">
                                            <div className="flex items-center gap-2">
                                                {["completed", "passed", "repaired"].includes(step.status) ? (
                                                    <CheckCircle2 className="h-4 w-4 text-primary" aria-hidden="true" />
                                                ) : step.status === "failed" ? (
                                                    <Activity className="h-4 w-4 text-destructive" aria-hidden="true" />
                                                ) : (
                                                    <Activity className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                                                )}
                                                <span className="text-sm font-medium capitalize text-foreground">
                                                    {step.name.replace(/_/g, " ")}
                                                </span>
                                            </div>
                                            <span className="font-mono text-xs tabular-nums text-muted-foreground">
                                                {step.duration_ms < 1 ? "<1ms" : `${step.duration_ms.toFixed(0)}ms`}
                                            </span>
                                        </div>
                                        {shownDetails(step).length > 0 && (
                                            <div className="mt-2 border-t border-border/40 pt-2">
                                                <div className="flex flex-wrap gap-1.5">
                                                    {shownDetails(step).map(([key, value]) => (
                                                        <span key={key} className="inline-flex items-center gap-1 rounded bg-muted/60 px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                                                            <span className="font-medium text-foreground/80">{key}:</span>
                                                            <span>{typeof value === "number" ? value.toFixed(2) : String(value).slice(0, 24)}</span>
                                                        </span>
                                                    ))}
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}

export function TraceLog({
    isEvaluating,
    handleEvaluation,
    evaluationSummary,
    traces,
    formatNumber,
}: TraceLogProps) {
    const [searchQuery, setSearchQuery] = useState("");
    const [filterStatus, setFilterStatus] = useState<"all" | "high" | "medium" | "low">("all");

    const filteredTraces = useMemo(() => {
        let result = [...traces].reverse();

        if (searchQuery.trim()) {
            const q = searchQuery.toLowerCase();
            result = result.filter(t =>
                t.prompt.toLowerCase().includes(q) ||
                t.answer.toLowerCase().includes(q)
            );
        }

        if (filterStatus !== "all") {
            result = result.filter(t => {
                const coverage = typeof t.metrics.coverage === "number" ? t.metrics.coverage : 0;
                if (filterStatus === "high") return coverage > 0.7;
                if (filterStatus === "medium") return coverage > 0.4 && coverage <= 0.7;
                return coverage <= 0.4;
            });
        }

        return result;
    }, [traces, searchQuery, filterStatus]);

    const hasActiveFilter = Boolean(searchQuery.trim()) || filterStatus !== "all";

    return (
        <Card className="overflow-hidden border-border/70">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <ClipboardList className="size-4 text-primary" aria-hidden="true" />
                    <span className="font-editorial text-lg font-medium">Evaluation &amp; Traces</span>
                </CardTitle>
                <CardDescription>
                    Run quick smoke checks and inspect step-by-step timings for every query.
                </CardDescription>
                <div className="mt-2 flex flex-wrap gap-1.5">
                    <InlineHint label="Smoke test" detail="Run sample questions to verify models and retrieval." />
                    <InlineHint label="Per-stage timings" detail="Expand any trace to inspect each pipeline step." />
                </div>
            </CardHeader>
            <CardContent className="space-y-6 p-6">
                <div className="rounded-lg bg-muted/35 p-4">
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                        <div>
                            <h4 className="font-medium text-foreground">Quick Evaluation</h4>
                            <p className="text-sm text-muted-foreground">
                                Run a short check across sample questions to verify the current setup.
                            </p>
                        </div>
                        <Button
                            disabled={isEvaluating}
                            onClick={handleEvaluation}
                            variant="secondary"
                        >
                            {isEvaluating ? (
                                <>
                                    <span className="mr-2 inline-block h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent" />
                                    Running...
                                </>
                            ) : (
                                <>
                                    <Sparkles className="h-4 w-4" data-icon="inline-start" />
                                    Run Evaluation
                                </>
                            )}
                        </Button>
                    </div>

                    {evaluationSummary && (
                        <div className="mt-4 rounded-lg border border-border/60 bg-muted/25 p-3">
                            <p className="text-sm font-medium text-foreground">{evaluationSummary}</p>
                        </div>
                    )}
                </div>

                <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                    <div className="relative flex-1">
                        <Search className="absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
                        <input
                            type="text"
                            id="trace-search"
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            placeholder="Search prompts or answers..."
                            aria-label="Search traces"
                            className="h-9 w-full rounded-md border border-border/80 bg-card pr-4 pl-9 text-sm text-foreground placeholder:text-muted-foreground focus:outline-none"
                        />
                    </div>
                    <div className="flex items-center gap-2">
                        <Filter className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                        <Select value={filterStatus} onValueChange={(value) => setFilterStatus(value as typeof filterStatus)}>
                            <SelectTrigger id="quality-filter" aria-label="Filter by quality" className="h-9 w-[170px] bg-card text-sm">
                                <SelectValue placeholder="All Quality" />
                            </SelectTrigger>
                            <SelectContent>
                                <SelectItem value="all">All Quality</SelectItem>
                                <SelectItem value="high">High (&gt;70%)</SelectItem>
                                <SelectItem value="medium">Medium (40-70%)</SelectItem>
                                <SelectItem value="low">Low (&lt;40%)</SelectItem>
                            </SelectContent>
                        </Select>
                    </div>
                </div>

                <div className="space-y-3">
                    <div className="flex items-center justify-between">
                        <h4 className="font-medium text-foreground">
                            Recent Traces
                            <span className="ml-2 rounded-full bg-muted px-2 py-0.5 font-mono text-xs tabular-nums text-muted-foreground">
                                {filteredTraces.length}
                            </span>
                        </h4>
                        {hasActiveFilter && (
                            <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                className="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
                                onClick={() => {
                                    setSearchQuery("");
                                    setFilterStatus("all");
                                }}
                            >
                                Clear filters
                            </Button>
                        )}
                    </div>

                    {filteredTraces.length === 0 ? (
                        <div className="rounded-lg bg-muted/35 p-8 text-center">
                            <Inbox className="mx-auto h-9 w-9 text-muted-foreground" aria-hidden="true" />
                            <p className="mt-3 font-medium text-foreground">
                                {traces.length === 0 ? "No traces yet" : "No matching traces"}
                            </p>
                            <p className="mt-1 text-sm text-muted-foreground">
                                {traces.length === 0
                                    ? "Run a query to capture your first trace."
                                    : searchQuery.trim()
                                        ? `No traces matched "${searchQuery.trim()}".`
                                        : "No traces matched the selected quality filter."
                                }
                            </p>
                            {traces.length === 0 ? (
                                <div className="mt-4">
                                    <Button variant="secondary" size="sm" onClick={handleEvaluation}>
                                        <Sparkles className="h-4 w-4" data-icon="inline-start" />
                                        Run quick evaluation
                                    </Button>
                                </div>
                            ) : (
                                <div className="mt-4">
                                    <Button
                                        type="button"
                                        variant="outline"
                                        size="sm"
                                        onClick={() => {
                                            setSearchQuery("");
                                            setFilterStatus("all");
                                        }}
                                    >
                                        Clear filters
                                    </Button>
                                </div>
                            )}
                        </div>
                    ) : (
                        <div className="max-h-[600px] space-y-3 overflow-y-auto pr-1">
                            {filteredTraces.map(trace => (
                                <TraceCard
                                    key={trace.id}
                                    trace={trace}
                                    formatNumber={formatNumber}
                                />
                            ))}
                        </div>
                    )}
                </div>
            </CardContent>
        </Card>
    );
}
