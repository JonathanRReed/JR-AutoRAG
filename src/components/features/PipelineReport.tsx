export type PipelineSettings = {
    budget: "fast" | "balanced" | "accurate";
    embedding_models?: string[];
    generator_models?: string[];
};
export type PipelineReportData = {
    mode: string;
    recommendation: string | null;
    reason: string;
    candidates: Array<{
        name: string;
        settings: Record<string, unknown>;
        tuning_mrr: number;
        validation_mrr: number | null;
        duration_ms: number;
        answer_score: number | null;
        validation_answer_score?: number | null;
    }>;
};

export function PipelineReport({ report }: { report: PipelineReportData }) {
    return (
        <section aria-label="Pipeline comparison" className="space-y-3">
            <h4 role="status" className="font-medium">{report.recommendation || "Keep current settings"}</h4>
            <p className="text-sm text-muted-foreground">{report.reason}</p>
            <p className="text-xs font-medium">Mean reciprocal rank · {report.mode.replaceAll("_", " ")}</p>
            {report.candidates.map((trial, i) => (
                <details key={i} className="border-t pt-3 text-sm">
                    <summary className="cursor-pointer">
                        {trial.name}
                        <span className="ml-2 text-xs text-muted-foreground">{(trial.duration_ms / 1000).toFixed(2)} s total</span>
                        {([["Tuning", trial.tuning_mrr], ["Validation", trial.validation_mrr], ["Facts (tuning)", trial.answer_score], ["Facts (validation)", trial.validation_answer_score]] as const)
                            .map(([label, score]) => typeof score === "number" && (
                                <span key={label} className="mt-2 flex items-center gap-3 text-xs">
                                    <span className="w-24">{label}</span>
                                    <span className="h-2 flex-1 overflow-hidden rounded bg-muted">
                                        <span className={`block h-full rounded ${label === "Validation" ? "bg-primary" : "bg-muted-foreground"}`}
                                            style={{ width: `${100 * score}%` }} />
                                    </span>
                                    <span className="w-10 text-right tabular-nums">{score.toFixed(3)}</span>
                                </span>
                            ))}
                    </summary>
                    <dl className="mt-2 rounded-lg bg-muted p-3 text-xs">
                        {Object.entries(trial.settings).map(([name, value]) => (
                            <div key={name} className="flex justify-between gap-3 py-1">
                                <dt>{name.replaceAll("_", " ")}</dt><dd className="break-all">{String(value)}</dd>
                            </div>
                        ))}
                    </dl>
                </details>
            ))}
        </section>
    );
}
