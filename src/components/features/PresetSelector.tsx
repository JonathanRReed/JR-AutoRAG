import { useMemo } from "react";
import { Zap, Rocket, Scale, Search, Target, Info } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { PresetLevel } from "@/types";
import { PRESET_DEFINITIONS } from "@/types";

interface PresetSelectorProps {
    value: PresetLevel;
    onChange: (preset: PresetLevel) => void;
    disabled?: boolean;
    compact?: boolean;
}

const PRESET_ICONS: Record<PresetLevel, typeof Zap> = {
    turbo: Zap,
    fast: Rocket,
    balanced: Scale,
    thorough: Search,
    ultra_accurate: Target,
};

const PRESET_COLORS: Record<PresetLevel, string> = {
    turbo: "text-muted-foreground",
    fast: "text-muted-foreground",
    balanced: "text-primary",
    thorough: "text-foreground",
    ultra_accurate: "text-primary",
};

export function PresetSelector({ value, onChange, disabled, compact }: PresetSelectorProps) {
    const presets = useMemo(() => PRESET_DEFINITIONS, []);

    if (compact) {
        return (
            <div className="flex items-center gap-1 rounded-lg border border-border/70 bg-muted/40 p-0.5" role="group" aria-label="Retrieval preset">
                {presets.map((preset) => {
                    const Icon = PRESET_ICONS[preset.level];
                    const isActive = value === preset.level;
                    return (
                        <Button
                            key={preset.level}
                            type="button"
                            variant={isActive ? "default" : "ghost"}
                            size="sm"
                            onClick={() => onChange(preset.level)}
                            disabled={disabled}
                            aria-pressed={isActive}
                            className={`h-7 px-2 text-xs ${isActive ? "" : "text-muted-foreground hover:bg-muted hover:text-foreground"}`}
                            title={`${preset.name}: ${preset.description}`}
                        >
                            <Icon className={`h-3.5 w-3.5 ${isActive ? "" : PRESET_COLORS[preset.level]}`} aria-hidden="true" />
                            {isActive && <span className="ml-1">{preset.name}</span>}
                        </Button>
                    );
                })}
            </div>
        );
    }

    return (
        <div className="flex flex-col gap-3">
            <div className="flex items-center gap-2 text-sm text-muted-foreground">
                <Info className="h-4 w-4" aria-hidden="true" />
                <span>Trade speed for retrieval depth</span>
            </div>
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                {presets.map((preset) => {
                    const Icon = PRESET_ICONS[preset.level];
                    const isActive = value === preset.level;
                    return (
                        <button
                            key={preset.level}
                            type="button"
                            onClick={() => onChange(preset.level)}
                            disabled={disabled}
                            aria-pressed={isActive}
                            className={`
                                relative flex flex-col items-center gap-1.5 rounded-lg border p-3.5 transition-[color,background-color,border-color,transform] duration-150 ease-[var(--ease-out)] active:scale-[0.97]
                                ${isActive
                                    ? "border-primary bg-primary/10! shadow-xs"
                                    : "border-border bg-card hover:border-primary/40 hover:bg-muted/40"
                                }
                                ${disabled ? "cursor-not-allowed opacity-50" : "cursor-pointer"}
                            `}
                        >
                            <Icon className={`h-4 w-4 ${isActive ? "text-primary" : PRESET_COLORS[preset.level]}`} aria-hidden="true" />
                            <span className={`text-xs font-medium ${isActive ? "text-primary" : "text-foreground"}`}>
                                {preset.name}
                            </span>
                            <span className="text-center text-[11px] leading-tight text-muted-foreground">
                                {preset.description}
                            </span>
                            {isActive && (
                                <span className="absolute -top-1 -right-1 h-2.5 w-2.5 rounded-full border-2 border-background bg-primary" aria-hidden="true" />
                            )}
                        </button>
                    );
                })}
            </div>
            <div className="flex flex-wrap gap-1.5">
                {presets.find(p => p.level === value)?.features.map((feature) => (
                    <span
                        key={feature}
                        className="rounded-full border border-border/60 bg-muted/60 px-2.5 py-0.5 text-xs text-muted-foreground"
                    >
                        {feature}
                    </span>
                ))}
            </div>
        </div>
    );
}

export default PresetSelector;
