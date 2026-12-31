import { useMemo } from "react";
import { AlertTriangle, Shield, ShieldAlert, ShieldCheck, ShieldQuestion, ShieldX, Info } from "lucide-react";

interface ConfidenceIndicatorProps {
    /** Confidence score from 0 to 1 */
    confidence: number;
    factors?: {
        retrieval?: number;
        generation?: number;
        citation?: number;
        evidence?: number;
        coverage?: number;
    };
    /** Whether the answer passed hallucination check. null: the check did not run. */
    hallucinationPass?: boolean | null;
    /** Whether evidence contract was satisfied. null: the check did not run. */
    evidenceContractPass?: boolean | null;
    /** Checks that lowered the score, from the API's `capped_by` */
    cappedBy?: string[];
    /** False when nobody measured how often this model is right. Then there is a word and no percentage. */
    measured?: boolean;
    /** Why the score was set, present when no model produced the answer */
    reason?: string;
    abstained?: boolean;
    abstentionReason?: string;
    compact?: boolean;
}

type ConfidenceLevel = "high" | "medium" | "low" | "abstained" | "no_generator" | "unknown";

const CONFIDENCE_LEVELS: Record<ConfidenceLevel, {
    label: string;
    color: string;
    bgColor: string;
    borderColor: string;
    barColor: string;
    Icon: typeof Shield;
}> = {
    high: {
        label: "High Confidence",
        color: "text-primary",
        bgColor: "bg-primary/10",
        borderColor: "border-primary/25",
        barColor: "bg-primary",
        Icon: ShieldCheck,
    },
    medium: {
        label: "Medium Confidence",
        color: "text-muted-foreground",
        bgColor: "bg-muted",
        borderColor: "border-border/80",
        barColor: "bg-secondary",
        Icon: Shield,
    },
    low: {
        label: "Low Confidence",
        color: "text-destructive",
        bgColor: "bg-destructive/10",
        borderColor: "border-destructive/30",
        barColor: "bg-destructive",
        Icon: ShieldAlert,
    },
    abstained: {
        label: "Insufficient Evidence",
        color: "text-primary",
        bgColor: "bg-primary/10",
        borderColor: "border-primary/25",
        barColor: "bg-primary",
        Icon: ShieldX,
    },
    no_generator: {
        label: "No Model Answer",
        color: "text-destructive",
        bgColor: "bg-destructive/10",
        borderColor: "border-destructive/30",
        barColor: "bg-destructive",
        Icon: ShieldX,
    },
    unknown: {
        label: "Unknown",
        color: "text-muted-foreground",
        bgColor: "bg-muted",
        borderColor: "border-border/70",
        barColor: "bg-muted-foreground",
        Icon: ShieldQuestion,
    },
};

const CAP_NAMES: Record<string, string> = {
    hallucination_check: "the hallucination check",
    evidence_contract: "the evidence contract",
    hallucination_check_error: "a hallucination check that failed to run",
};

function joinNames(names: string[]): string {
    if (names.length <= 1) return names[0] ?? "";
    return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** One plain sentence naming what lowered the score, or null when nothing did. */
export function describeCaps(cappedBy: string[] | undefined): string | null {
    const caps = cappedBy ?? [];
    if (caps.length === 0) return null;
    const checks = caps.filter(cap => cap !== "no_generator").map(cap => CAP_NAMES[cap] ?? cap.replace(/_/g, " "));
    if (caps.includes("no_generator")) {
        return "Set to 0% because no model produced this answer.";
    }
    return `Lowered by ${joinNames(checks)}.`;
}

/** A percentage says how often answers like this are right, so it needs a measurement. 0 means that no model answered. */
export function hasPercentage(confidence: number, measured: boolean | undefined): boolean {
    return measured !== false || confidence === 0;
}

function getConfidenceLevel(score: number): ConfidenceLevel {
    if (score >= 0.8) return "high";
    if (score >= 0.5) return "medium";
    if (score > 0) return "low";
    return "unknown";
}

export function ConfidenceIndicator({
    confidence,
    factors,
    hallucinationPass,
    evidenceContractPass,
    abstained = false,
    abstentionReason,
    compact = false,
    cappedBy,
    measured,
    reason,
}: ConfidenceIndicatorProps) {
    const noGenerator = Boolean(cappedBy?.includes("no_generator")) || (confidence === 0 && Boolean(reason));
    const level = useMemo<ConfidenceLevel>(() => {
        if (abstained) return "abstained";
        if (noGenerator) return "no_generator";
        return getConfidenceLevel(confidence);
    }, [confidence, abstained, noGenerator]);
    const capLine = describeCaps(cappedBy);
    const config = CONFIDENCE_LEVELS[level];
    const Icon = config.Icon;
    const percentage = Math.round(confidence * 100);
    const shown = hasPercentage(confidence, measured) ? `${percentage}%` : null;

    if (compact) {
        return (
            <div
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium tabular-nums ${config.bgColor} ${config.color}`}
                title={abstained ? `${config.label}: ${abstentionReason || "Insufficient evidence"}` : [config.label, shown].filter(Boolean).join(": ")}
            >
                <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{abstained ? "Abstained" : shown ?? config.label}</span>
            </div>
        );
    }

    return (
        <div className={`rounded-xl border ${config.borderColor} bg-card p-4 shadow-xs transition-colors`}>
            <div className="mb-3 flex items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                    <div className={`rounded-lg p-1.5 ${config.bgColor}`}>
                        <Icon className={`h-4 w-4 ${config.color}`} aria-hidden="true" />
                    </div>
                    <span className="text-sm font-medium text-foreground">
                        {config.label}
                    </span>
                </div>
                <span className={`font-mono text-lg font-semibold tabular-nums tracking-tight ${config.color}`}>
                    {abstained ? "N/A" : shown}
                </span>
            </div>

            {(capLine || reason) && (
                <div className="-mt-1 mb-3 space-y-1 text-xs leading-relaxed text-muted-foreground" data-testid="confidence-caps">
                    {capLine && <p>{capLine}</p>}
                    {reason && <p className="text-foreground/85">{reason}</p>}
                </div>
            )}

            {abstained && abstentionReason && (
                <div className="mb-4 flex items-start gap-2 rounded-lg border border-primary/20 bg-primary/5 p-3">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
                    <p className="text-xs leading-relaxed text-primary">
                        {abstentionReason}
                    </p>
                </div>
            )}

            {!abstained && shown && (
                <div className="mb-4 h-1.5 overflow-hidden rounded-full bg-muted">
                    <div
                        className={`h-full rounded-full transition-[width] duration-200 ease-[var(--ease-out)] ${config.barColor}`}
                        style={{ width: `${percentage}%` }}
                    />
                </div>
            )}

            {(typeof hallucinationPass === "boolean" || typeof evidenceContractPass === "boolean" || abstained) && (
                <div className="mb-4 flex flex-wrap gap-2">
                    {typeof hallucinationPass === "boolean" && (
                        <div
                            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium ${hallucinationPass
                                ? "border-primary/20 bg-primary/5 text-primary"
                                : "border-destructive/25 bg-destructive/5 text-destructive"
                                }`}
                        >
                            {hallucinationPass ? <ShieldCheck className="h-3 w-3" aria-hidden="true" /> : <ShieldAlert className="h-3 w-3" aria-hidden="true" />}
                            Hallucination Check
                            <span className="sr-only">{hallucinationPass ? "passed" : "failed"}</span>
                        </div>
                    )}
                    {typeof evidenceContractPass === "boolean" && (
                        <div
                            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium ${evidenceContractPass
                                ? "border-primary/20 bg-primary/5 text-primary"
                                : "border-destructive/25 bg-destructive/5 text-destructive"
                                }`}
                        >
                            {evidenceContractPass ? <ShieldCheck className="h-3 w-3" aria-hidden="true" /> : <ShieldAlert className="h-3 w-3" aria-hidden="true" />}
                            Evidence Contract
                            <span className="sr-only">{evidenceContractPass ? "passed" : "failed"}</span>
                        </div>
                    )}
                    {abstained && (
                        <div className="inline-flex items-center gap-1.5 rounded-md border border-primary/20 bg-primary/5 px-2.5 py-1 text-[11px] font-medium text-primary">
                            <ShieldX className="h-3 w-3" aria-hidden="true" />
                            Abstained
                        </div>
                    )}
                </div>
            )}

            {factors && Object.keys(factors).length > 0 && (
                <div className="space-y-2 border-t border-border/60 pt-3">
                    <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                        <Info className="h-3.5 w-3.5 opacity-70" aria-hidden="true" />
                        <span>{abstained ? "Evidence quality" : "Confidence factors"}</span>
                    </div>
                    <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
                        {[
                            ["Retrieval", factors.retrieval],
                            ["Generation", factors.generation],
                            ["Citations", factors.citation],
                            ["Evidence", factors.evidence],
                            ["Coverage", factors.coverage],
                        ].map(([label, value]) => {
                            const clampedValue = value !== undefined ? Math.max(0, Math.min(1, Number(value))) : undefined;
                            return (
                                clampedValue !== undefined && (
                                    <div key={String(label)} className="group flex items-center justify-between">
                                        <span className="text-muted-foreground transition-colors group-hover:text-foreground">{label}</span>
                                        <div className="flex items-center gap-2">
                                            <div className="h-1 w-12 overflow-hidden rounded-full bg-muted">
                                                <div
                                                    className={`h-full rounded-full transition-[width] duration-200 ease-[var(--ease-out)] ${clampedValue > 0.7 ? "bg-primary/80" : clampedValue > 0.4 ? "bg-secondary" : "bg-destructive/80"}`}
                                                    style={{ width: `${clampedValue * 100}%` }}
                                                />
                                            </div>
                                            <span className="font-mono font-medium tabular-nums text-foreground/85">{Math.round(clampedValue * 100)}%</span>
                                        </div>
                                    </div>
                                )
                            );
                        })}
                    </div>
                </div>
            )}
        </div>
    );
}

export default ConfidenceIndicator;
