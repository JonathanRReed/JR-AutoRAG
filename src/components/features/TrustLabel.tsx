import { Shield, ShieldCheck } from "lucide-react";
import { cn } from "@/lib/utils";
import type { TrustLevel } from "@/types";

/** Small neutral label. Unverified is the normal state, so it reads as information rather than a warning. */
export function TrustLabel({ level, className }: { level: TrustLevel; className?: string }) {
    const verified = level === "verified";
    const Icon = verified ? ShieldCheck : Shield;
    return (
        <span
            data-trust={level}
            className={cn(
                "inline-flex shrink-0 items-center gap-1 text-[11px] font-medium",
                verified ? "text-foreground/80" : "text-muted-foreground",
                className,
            )}
        >
            <Icon className={cn("h-3 w-3", verified ? "text-primary" : "text-muted-foreground/80")} aria-hidden="true" />
            {verified ? "Verified" : "Unverified"}
        </span>
    );
}
