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

const LEGACY_NOT_SUPPORTED = "This answer is from an earlier version and failed its source check. Check the sources before you rely on it.";
const LEGACY_NOT_CHECKED = "This answer is from an earlier version, before support was recorded in words.";

/** Resolve support and reason, including for chats saved by earlier versions without `confidence.support`. */
export function resolveSupport(
    confidence: QueryResponse["confidence"],
): { support: AnswerSupport; reason?: string } | null {
    if (!confidence) return null;
    if (confidence.support && SUPPORT[confidence.support]) {
        return { support: confidence.support, reason: confidence.reason };
    }
    if (confidence.hallucination_pass === false) {
        return {
            support: "not_supported",
            reason: confidence.reason ? `${confidence.reason} This answer is from an earlier version.` : LEGACY_NOT_SUPPORTED,
        };
    }
    return {
        support: "not_checked",
        reason: confidence.reason ? `${confidence.reason} This answer is from an earlier version.` : LEGACY_NOT_CHECKED,
    };
}

/** What the check after the answer found, in words, or null when no confidence block exists. */
export function supportLabel(confidence: QueryResponse["confidence"]): string | null {
    const resolved = resolveSupport(confidence);
    return resolved ? SUPPORT[resolved.support].label : null;
}

export function ConfidenceIndicator({ confidence }: { confidence: QueryResponse["confidence"] }) {
    const resolved = resolveSupport(confidence);
    if (!resolved) return null;
    const { label, tone, Icon } = SUPPORT[resolved.support];
    return (
        <div data-testid="answer-support" data-support={resolved.support} className="flex items-start gap-2.5 rounded-xl border border-border/70 bg-card p-3.5">
            <span className={`rounded-lg border p-1.5 ${tone}`}>
                <Icon className="h-4 w-4" aria-hidden="true" />
            </span>
            <div className="min-w-0 space-y-0.5">
                <p className="text-sm font-medium text-foreground">{label}</p>
                {resolved.reason && <p className="text-xs leading-relaxed text-muted-foreground">{resolved.reason}</p>}
            </div>
        </div>
    );
}

export default ConfidenceIndicator;
