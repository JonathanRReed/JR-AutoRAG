import { useEffect, useRef } from "react";
import { Keyboard, X } from "lucide-react";

import { Button } from "@/components/ui/button";

export interface ShortcutsModalProps {
    open: boolean;
    onClose: () => void;
}

const FOCUSABLE_SELECTOR =
    'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

const SHORTCUTS: ReadonlyArray<{ keys: string; description: string }> = [
    { keys: "Cmd/Ctrl+J", description: "Open the command palette" },
    { keys: "Cmd/Ctrl+K", description: "Jump to Query and focus the question box" },
    { keys: "Enter / Shift+Enter", description: "Send a question or add a new line" },
    { keys: "D / Cmd+Shift+D", description: "Switch between dark and light theme" },
    { keys: "Left/Right", description: "Move across top navigation tabs when focused" },
    { keys: "Esc", description: "Close the open drawer, preview, or dialog" },
    { keys: "?", description: "Show this keyboard shortcuts list" },
];

export function ShortcutsModal({ open, onClose }: ShortcutsModalProps) {
    const dialogRef = useRef<HTMLDivElement>(null);
    const closeBtnRef = useRef<HTMLButtonElement>(null);
    const previousFocusRef = useRef<HTMLElement | null>(null);

    useEffect(() => {
        if (!open) return;
        previousFocusRef.current = document.activeElement as HTMLElement | null;
        closeBtnRef.current?.focus();
        return () => {
            const target = previousFocusRef.current;
            previousFocusRef.current = null;
            if (target && typeof target.focus === "function") {
                target.focus();
            }
        };
    }, [open]);

    useEffect(() => {
        if (!open) return;

        const handleKeyDown = (event: KeyboardEvent) => {
            if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                event.stopImmediatePropagation();
                onClose();
                return;
            }
            if (event.key === "Tab" && dialogRef.current) {
                const focusables = [...dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)];
                if (focusables.length === 0) return;
                const first = focusables[0]!;
                const last = focusables[focusables.length - 1]!;
                const active = document.activeElement as HTMLElement | null;
                if (event.shiftKey) {
                    if (!active || active === first || !dialogRef.current.contains(active)) {
                        event.preventDefault();
                        last.focus();
                    }
                } else if (!active || active === last || !dialogRef.current.contains(active)) {
                    event.preventDefault();
                    first.focus();
                }
            }
        };

        window.addEventListener("keydown", handleKeyDown, true);
        return () => window.removeEventListener("keydown", handleKeyDown, true);
    }, [open, onClose]);

    if (!open) return null;

    return (
        <div
            className="fixed inset-0 z-[100] flex items-center justify-center bg-foreground/25 px-4 backdrop-blur-[1px]"
            onMouseDown={(event) => {
                if (event.target === event.currentTarget) {
                    onClose();
                }
            }}
        >
            <div
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-label="Keyboard shortcuts"
                className="w-full max-w-md overflow-hidden rounded-xl border border-border bg-card shadow-lg"
            >
                <div className="flex items-center justify-between gap-3 border-b border-border/70 px-4 py-3.5">
                    <div className="flex items-center gap-2">
                        <Keyboard className="size-4 text-primary" aria-hidden="true" />
                        <h2 className="font-editorial text-lg font-medium text-foreground">Keyboard shortcuts</h2>
                    </div>
                    <Button
                        ref={closeBtnRef}
                        type="button"
                        variant="ghost"
                        size="icon"
                        onClick={onClose}
                        aria-label="Close keyboard shortcuts"
                        className="h-8 w-8 text-muted-foreground hover:text-foreground"
                    >
                        <X className="size-4" aria-hidden="true" />
                    </Button>
                </div>

                <ul className="divide-y divide-border/50 px-4 py-2">
                    {SHORTCUTS.map(item => (
                        <li key={item.keys} className="flex items-center justify-between gap-4 py-2.5 text-xs">
                            <span className="text-foreground/90">{item.description}</span>
                            <kbd className="shrink-0 rounded border border-border/70 bg-muted px-2 py-0.5 font-mono text-[11px] text-foreground">
                                {item.keys}
                            </kbd>
                        </li>
                    ))}
                </ul>

                <div className="flex items-center justify-between border-t border-border/70 bg-muted/25 px-4 py-2 text-[11px] text-muted-foreground">
                    <span>Single-key shortcuts pause while typing or inside a dialog.</span>
                    <kbd className="rounded border border-border/70 bg-card px-1.5 py-0.5 font-mono">Esc</kbd>
                </div>
            </div>
        </div>
    );
}
