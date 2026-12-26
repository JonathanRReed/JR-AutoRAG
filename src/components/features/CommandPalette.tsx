import { useEffect, useMemo, useRef, useState } from "react";
import {
    Download,
    FileText,
    FolderSync,
    Keyboard,
    Moon,
    PlusCircle,
    Search,
    Sliders,
    Sun,
    X,
} from "lucide-react";

import { countOf } from "@/lib/utils";
import { PRESET_DEFINITIONS, type DocumentOut, type PresetLevel } from "@/types";

import { destinations, tools, type WorkspaceView } from "./WorkspaceNav";

export type CommandTabId = WorkspaceView;

export interface CommandPaletteProps {
    open: boolean;
    onClose: () => void;
    activeTab: CommandTabId;
    onSelectTab: (tab: CommandTabId) => void;
    onNewChat: () => void;
    onFocusComposer: () => void;
    isDarkMode: boolean;
    onToggleTheme: () => void;
    onScanWatchers: () => void;
    onExportInstallReport: () => void;
    activePreset: PresetLevel;
    onSelectPreset: (preset: PresetLevel) => void;
    documents: DocumentOut[];
    onOpenDocument: (doc: DocumentOut) => void;
    onOpenShortcuts?: () => void;
}

type CommandGroup = "Navigate" | "Actions" | "Presets" | "Documents";

interface PaletteItem {
    id: string;
    group: CommandGroup;
    label: string;
    detail?: string;
    keywords?: string;
    badge?: string;
    icon: React.ReactNode;
    onSelect: () => void;
}

/**
 * Typo-tolerant subsequence scoring:
 * - Exact substring gets highest rank
 * - Ordered subsequence (e.g. "qery" -> "query", "ultr" -> "ultra accurate") scores next
 * - 1-char edit tolerance for short queries when subsequence fails
 */
function scoreMatch(query: string, candidate: string): number {
    const q = query.trim().toLowerCase();
    if (!q) return 1;
    const text = candidate.toLowerCase();

    const exactIdx = text.indexOf(q);
    if (exactIdx !== -1) {
        return exactIdx === 0 ? 120 : 90 - Math.min(exactIdx, 40);
    }

    // Ordered subsequence match
    let qi = 0;
    let gaps = 0;
    let lastMatch = -1;
    for (let ti = 0; ti < text.length && qi < q.length; ti++) {
        if (text[ti] === q[qi]) {
            if (lastMatch !== -1 && ti - lastMatch > 1) {
                gaps += ti - lastMatch - 1;
            }
            lastMatch = ti;
            qi += 1;
        }
    }
    if (qi === q.length) {
        return Math.max(25, 70 - gaps * 2);
    }

    // Typo tolerance: allow 1 skipped/mismatched character for queries >= 3 chars
    if (q.length >= 3) {
        for (let skip = 0; skip < q.length; skip++) {
            const reduced = q.slice(0, skip) + q.slice(skip + 1);
            let rqi = 0;
            for (let ti = 0; ti < text.length && rqi < reduced.length; ti++) {
                if (text[ti] === reduced[rqi]) rqi += 1;
            }
            if (rqi === reduced.length) {
                return 15;
            }
        }
    }

    return 0;
}

export function CommandPalette({
    open,
    onClose,
    activeTab,
    onSelectTab,
    onNewChat,
    onFocusComposer,
    isDarkMode,
    onToggleTheme,
    onScanWatchers,
    onExportInstallReport,
    activePreset,
    onSelectPreset,
    documents,
    onOpenDocument,
    onOpenShortcuts,
}: CommandPaletteProps) {
    const [query, setQuery] = useState("");
    const [activeIndex, setActiveIndex] = useState(0);
    const dialogRef = useRef<HTMLDivElement>(null);
    const inputRef = useRef<HTMLInputElement>(null);
    const previousFocusRef = useRef<HTMLElement | null>(null);
    const skipRestoreFocusRef = useRef(false);

    // Capture focus target on open and restore it on close or unmount unless a selected action owns focus.
    useEffect(() => {
        if (!open) return;
        skipRestoreFocusRef.current = false;
        previousFocusRef.current = document.activeElement as HTMLElement | null;
        setQuery("");
        setActiveIndex(0);
        inputRef.current?.focus();
        return () => {
            const target = previousFocusRef.current;
            previousFocusRef.current = null;
            const shouldSkip = skipRestoreFocusRef.current;
            skipRestoreFocusRef.current = false;
            if (!shouldSkip && target && typeof target.focus === "function") {
                target.focus();
            }
        };
    }, [open]);

    // Handle Escape in capture phase so the palette always closes before underlying drawers.
    useEffect(() => {
        if (!open) return;
        const onCaptureKeyDown = (event: KeyboardEvent) => {
            if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                event.stopImmediatePropagation();
                onClose();
            }
        };
        window.addEventListener("keydown", onCaptureKeyDown, true);
        return () => window.removeEventListener("keydown", onCaptureKeyDown, true);
    }, [open, onClose]);

    const allItems = useMemo<PaletteItem[]>(() => {
        const navItems: PaletteItem[] = [...destinations, ...tools].map(({ id, label, icon: Icon, keywords }) => ({
            id: `nav-${id}`, group: "Navigate", label, keywords,
            icon: <Icon className="size-4" aria-hidden />,
            badge: activeTab === id ? "Current" : undefined,
            onSelect: () => onSelectTab(id),
        }));

        const actionItems: PaletteItem[] = [
            {
                id: "act-new-chat",
                group: "Actions",
                label: "New chat",
                detail: "Start a fresh conversation",
                icon: <PlusCircle className="size-4" aria-hidden="true" />,
                onSelect: onNewChat,
            },
            {
                id: "act-focus-composer",
                group: "Actions",
                label: "Write a question",
                keywords: "compose write ask",
                badge: "Cmd+K",
                icon: <Search className="size-4" aria-hidden="true" />,
                onSelect: onFocusComposer,
            },
            {
                id: "act-toggle-theme",
                group: "Actions",
                label: isDarkMode ? "Switch to light theme" : "Switch to dark theme",
                detail: "Toggle dark and light appearance",
                keywords: "dark light mode theme appearance",
                badge: "D",
                icon: isDarkMode ? <Sun className="size-4" aria-hidden="true" /> : <Moon className="size-4" aria-hidden="true" />,
                onSelect: onToggleTheme,
            },
            {
                id: "act-scan-watchers",
                group: "Actions",
                label: "Scan watched folders now",
                detail: "Check configured folders for file changes",
                icon: <FolderSync className="size-4" aria-hidden="true" />,
                onSelect: onScanWatchers,
            },
            {
                id: "act-export-install",
                group: "Actions",
                label: "Export install report",
                detail: "Download local readiness and security JSON",
                icon: <Download className="size-4" aria-hidden="true" />,
                onSelect: onExportInstallReport,
            },
            ...(onOpenShortcuts
                ? [
                    {
                        id: "act-shortcuts",
                        group: "Actions" as const,
                        label: "Keyboard shortcuts",
                        detail: "View active keyboard shortcuts",
                        keywords: "keys help cheatsheet ?",
                        badge: "?",
                        icon: <Keyboard className="size-4" aria-hidden="true" />,
                        onSelect: onOpenShortcuts,
                    },
                ]
                : []),
        ];

        const presetItems: PaletteItem[] = PRESET_DEFINITIONS.map(preset => ({
            id: `preset-${preset.level}`,
            group: "Presets",
            label: `${preset.name} preset`,
            detail: preset.description,
            keywords: `${preset.level} ${preset.features.join(" ")}`,
            badge: activePreset === preset.level ? "Active" : undefined,
            icon: <Sliders className="size-4" aria-hidden="true" />,
            onSelect: () => onSelectPreset(preset.level),
        }));

        const docItems: PaletteItem[] = documents.map(doc => ({
            id: `doc-${doc.id}`,
            group: "Documents",
            label: doc.title,
            detail: doc.chunk_count ? countOf(doc.chunk_count, "chunk") : undefined,
            keywords: `${doc.id} ${doc.metadata?.source ?? ""}`,
            badge: doc.trust_level,
            icon: <FileText className="size-4" aria-hidden="true" />,
            onSelect: () => onOpenDocument(doc),
        }));

        return [...navItems, ...actionItems, ...presetItems, ...docItems];
    }, [
        activeTab,
        onSelectTab,
        onNewChat,
        onFocusComposer,
        isDarkMode,
        onToggleTheme,
        onScanWatchers,
        onExportInstallReport,
        onOpenShortcuts,
        activePreset,
        onSelectPreset,
        documents,
        onOpenDocument,
    ]);

    const filteredItems = useMemo(() => {
        if (!query.trim()) {
            // Keep default view focused: all nav/actions/presets plus up to 6 recent docs
            return allItems.filter(item => item.group !== "Documents").concat(
                allItems.filter(item => item.group === "Documents").slice(0, 6),
            );
        }

        const scored = allItems
            .map(item => ({
                item,
                score: scoreMatch(
                    query,
                    `${item.label} ${item.detail ?? ""} ${item.keywords ?? ""} ${item.group}`,
                ),
            }))
            .filter(entry => entry.score > 0)
            .sort((a, b) => b.score - a.score)
            .map(entry => entry.item);

        // Score all documents first so doc #51+ stays searchable, then cap rendered doc rows at 50.
        let docCount = 0;
        return scored.filter(item => {
            if (item.group !== "Documents") return true;
            docCount += 1;
            return docCount <= 50;
        });
    }, [allItems, query]);

    useEffect(() => {
        setActiveIndex(0);
    }, [query]);

    const grouped = useMemo(() => {
        const order: CommandGroup[] = ["Navigate", "Actions", "Presets", "Documents"];
        const result: Array<{ group: CommandGroup; items: Array<{ item: PaletteItem; flatIndex: number }> }> = [];
        let cursor = 0;

        for (const group of order) {
            const matching = filteredItems.filter(i => i.group === group);
            if (matching.length > 0) {
                result.push({
                    group,
                    items: matching.map(item => ({ item, flatIndex: cursor++ })),
                });
            }
        }
        return result;
    }, [filteredItems]);

    const orderedFlat = useMemo(
        () => grouped.flatMap(g => g.items.map(entry => entry.item)),
        [grouped],
    );

    const activeItem = orderedFlat[activeIndex];

    useEffect(() => {
        if (!open || !activeItem) return;
        const el = document.getElementById(`cmd-option-${activeItem.id}`);
        if (el && typeof el.scrollIntoView === "function") {
            el.scrollIntoView({ block: "nearest" });
        }
    }, [open, activeIndex, activeItem]);

    const executeItem = (item: PaletteItem) => {
        skipRestoreFocusRef.current = true;
        onClose();
        item.onSelect();
    };

    const handleKeyDown = (event: React.KeyboardEvent) => {
        if (event.key === "Escape") {
            event.preventDefault();
            event.stopPropagation();
            onClose();
            return;
        }
        if (event.key === "Tab" && dialogRef.current) {
            const focusables = [
                ...dialogRef.current.querySelectorAll<HTMLElement>(
                    'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])',
                ),
            ];
            if (focusables.length > 0) {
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
            return;
        }
        if (event.key === "ArrowDown") {
            event.preventDefault();
            if (orderedFlat.length > 0) {
                setActiveIndex(prev => (prev + 1) % orderedFlat.length);
            }
            return;
        }
        if (event.key === "ArrowUp") {
            event.preventDefault();
            if (orderedFlat.length > 0) {
                setActiveIndex(prev => (prev - 1 + orderedFlat.length) % orderedFlat.length);
            }
            return;
        }
        if (event.key === "Enter") {
            event.preventDefault();
            if (activeItem) {
                executeItem(activeItem);
            }
        }
    };

    if (!open) return null;

    return (
        <div
            className="fixed inset-0 z-[100] flex items-start justify-center bg-black/40 px-3 pt-[10dvh] backdrop-blur-sm"
            onMouseDown={e => {
                if (e.target === e.currentTarget) {
                    onClose();
                }
            }}
        >
            <div
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-label="Command palette"
                className="w-full max-w-xl overflow-hidden rounded-2xl border bg-card shadow-2xl"
                onKeyDown={handleKeyDown}
            >
                <div className="flex items-center gap-2.5 border-b border-border/70 px-3.5 py-2.5">
                    <Search className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                    <input
                        ref={inputRef}
                        type="text"
                        role="combobox"
                        aria-expanded="true"
                        aria-autocomplete="list"
                        aria-controls="command-palette-listbox"
                        aria-activedescendant={activeItem ? `cmd-option-${activeItem.id}` : undefined}
                        aria-label="Jump to tab, action, preset, or document"
                        value={query}
                        onChange={e => setQuery(e.target.value)}
                        placeholder="Find a document or command"
                        className="h-10 min-w-0 flex-1 bg-transparent text-sm text-foreground placeholder:text-muted-foreground focus-visible:outline-none"
                    />
                    {query && (
                        <button
                            type="button"
                            onClick={() => {
                                setQuery("");
                                inputRef.current?.focus();
                            }}
                            aria-label="Clear search"
                            className="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
                        >
                            <X className="size-3.5" aria-hidden="true" />
                        </button>
                    )}
                    <button type="button" aria-label="Close command palette" onClick={onClose} className="rounded-md px-2 py-1 text-xs hover:bg-muted">Close</button>
                </div>

                <div
                    id="command-palette-listbox"
                    role="listbox"
                    aria-label="Commands"
                    className="max-h-[min(55dvh,460px)] overflow-y-auto p-2"
                >
                    {orderedFlat.length === 0 ? (
                        <div className="px-4 py-8 text-center">
                            <p className="text-sm text-foreground">
                                No commands or documents matched &ldquo;{query.trim()}&rdquo;.
                            </p>
                            <button
                                type="button"
                                onClick={() => {
                                    setQuery("");
                                    inputRef.current?.focus();
                                }}
                                className="mt-2 text-xs font-medium text-primary hover:underline"
                            >
                                Clear query
                            </button>
                        </div>
                    ) : (
                        grouped.map(section => (
                            <div key={section.group} className="mb-2 last:mb-0">
                                <div className="px-3 pb-1 pt-2 text-xs font-medium text-muted-foreground">
                                    {section.group}
                                </div>
                                <div className="space-y-0.5">
                                    {section.items.map(({ item, flatIndex }) => {
                                        const isActive = flatIndex === activeIndex;
                                        return (
                                            <button
                                                key={item.id}
                                                id={`cmd-option-${item.id}`}
                                                type="button"
                                                role="option"
                                                aria-selected={isActive}
                                                onMouseEnter={() => setActiveIndex(flatIndex)}
                                                onClick={() => executeItem(item)}
                                                className={`flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-left text-sm ${
                                                    isActive
                                                        ? "bg-accent text-accent-foreground"
                                                        : "text-foreground hover:bg-muted/60"
                                                }`}
                                            >
                                                <div className="flex min-w-0 items-center gap-2.5">
                                                    <span className={isActive ? "text-primary" : "text-muted-foreground"}>
                                                        {item.icon}
                                                    </span>
                                                    <div className="min-w-0">
                                                        <div className="truncate font-medium">{item.label}</div>
                                                        {item.detail && (
                                                            <div className="truncate text-xs text-muted-foreground">
                                                                {item.detail}
                                                            </div>
                                                        )}
                                                    </div>
                                                </div>
                                                {item.badge && (
                                                    <span className="shrink-0 rounded-full border border-border/60 bg-muted/60 px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                                                        {item.badge}
                                                    </span>
                                                )}
                                            </button>
                                        );
                                    })}
                                </div>
                            </div>
                        ))
                    )}
                </div>

                <div className="flex items-center justify-between border-t border-border/70 bg-muted/25 px-3.5 py-2 text-[11px] text-muted-foreground">
                    <span>↑ ↓ Navigate　↵ Select</span>
                    <span className="font-mono">Cmd/Ctrl+J</span>
                </div>
            </div>
        </div>
    );
}
