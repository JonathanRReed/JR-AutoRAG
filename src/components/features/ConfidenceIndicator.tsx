import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";
import type { AnswerSupport, QueryResponse } from "@/types";

const PROBLEM = "border-destructive/30 bg-destructive/10 text-destructive";
const NEUTRAL = "border-border/80 bg-muted text-muted-foreground";

const SUPPORT: Record<AnswerSupport, { label: string; tone: string; Icon: typeof ShieldCheck }> = {
    supported: { label: "Supported by its sources", tone: "border-primary/25 bg-primary/10 text-primary", Icon: ShieldCheck },
    partly_supported: { label: "Partly supported", tone: NEUTRAL, Icon: ShieldAlert },
    not_supported: { label: "Not supported by its sources", tone: PROBLEM, Icon: ShieldAlert },
    not_checked: { label: "Not checked", tone: NEUTRAL, Icon: ShieldQuestion },
};

/** What the check after the answer found, in words, or null for an answer saved before there were words. */
export function supportLabel(confidence: QueryResponse["confidence"]): string | null {
    return (confidence?.support && SUPPORT[confidence.support]?.label) ?? null;
}

export function ConfidenceIndicator({ confidence }: { confidence: QueryResponse["confidence"] }) {
    const found = confidence?.support && SUPPORT[confidence.support];
    if (!found) return null;
    const { label, tone, Icon } = found;
    return (
        <div data-testid="answer-support" data-support={confidence.support} className="flex items-start gap-2.5 rounded-xl border border-border/70 bg-card p-3.5">
            <span className={`rounded-lg border p-1.5 ${tone}`}>
                <Icon className="h-4 w-4" aria-hidden="true" />
            </span>
            <div className="min-w-0 space-y-0.5">
                <p className="text-sm font-medium text-foreground">{label}</p>
                {confidence.reason && <p className="text-xs leading-relaxed text-muted-foreground">{confidence.reason}</p>}
            </div>
        </div>
    );
}

export default ConfidenceIndicator;
