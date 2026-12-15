import { useEffect, useRef } from "react";
import { Keyboard, X } from "lucide-react";

import { Button } from "@/components/ui/button";

export interface ShortcutsModalProps {
    open: boolean;
    onClose: () => void;
}

const FOCUSABLE_SELECTOR =
    'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

const shortcutGroups = [
    { title: "Questions", entries: [
        ["Focus the composer", "Cmd/Ctrl+K"], ["Send", "Enter"], ["New line", "Shift+Enter"],
    ] },
    { title: "Workspace", entries: [
        ["Find a file or command", "Cmd/Ctrl+J"], ["Move between views", "↑ ↓ ← →"],
        ["First or last view", "Home / End"], ["Change theme", "D"], ["Close a panel", "Esc"], ["Show shortcuts", "?"],
    ] },
] as const;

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
                className="max-h-[85dvh] w-full max-w-md overflow-y-auto rounded-2xl border bg-card shadow-xl"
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

                {shortcutGroups.map(group => (
                    <section key={group.title} className="px-5 py-3">
                        <h3 className="mb-2 text-xs font-medium text-muted-foreground">{group.title}</h3>
                        <dl className="divide-y divide-border/60">
                            {group.entries.map(([action, keys]) => (
                                <div key={action} className="flex items-center justify-between gap-2 py-2 text-sm">
                                    <dt>{action}</dt>
                                    <dd><kbd className="whitespace-nowrap rounded-md border bg-muted px-2 py-1 font-mono text-xs">{keys}</kbd></dd>
                                </div>
                            ))}
                        </dl>
                    </section>
                ))}
            </div>
        </div>
    );
}
