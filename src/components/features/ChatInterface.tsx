import React, { useMemo, useState, useEffect, useRef, useCallback } from "react";
import {
    Activity,
    AlertTriangle,
    ArrowDown,
    Box,
    Brain,
    Check,
    CheckCircle2,
    ChevronDown,
    Database,
    FileSearch,
    GitMerge,
    Loader2,
    MessageSquare,
    Scale,
    Search,
    Sparkles,
    Target,
    FileText,
    Network,
    PanelLeftClose,
    PanelLeftOpen,
    PanelRightClose,
    PanelRightOpen,
    HelpCircle,
    UploadCloud,
    ShieldCheck,
    PlusCircle,
    Trash2,
    XCircle,
    History,
    Copy,
    RefreshCw,
    ArrowRight,
    SlidersHorizontal,
    X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import { Progress as ProgressIndicator } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { PresetSelector } from "./PresetSelector";
import { ConfidenceIndicator } from "./ConfidenceIndicator";
import { QueryModeToggle } from "./QueryModeToggle";
import { FlaggedSourcesNote, RedactionNote, TrustLabel, WithheldSourcesNotice, type SetDocumentTrust } from "./SourceScreening";
import { formatSourceScore } from "@/lib/utils";
import type {
    ClaimVerification,
    ConflictPair,
    DocumentOut,
    DocumentSpanResponse,
    ProviderConfig,
    QueryResponse,
    ChatSession,
    ChatTurn,
    HistoryNotSentReason,
    PresetLevel,
    QueryMode,
    TrustLevel,
} from "@/types";

interface ProgressData {
    stage: string;
    message: string;
    detail?: string;
    progress?: number;
    elapsed_ms?: number;
    estimated_remaining_ms?: number;
}

type CitationSource = {
    id: string;
    document_id?: string;
    chunk_id?: string;
    title: string;
    snippet_preview?: string;
    citation_number?: number;
    score?: number;
    trust_level?: TrustLevel;
    start_char?: number;
    end_char?: number;
};

interface SelectedSourcePreview {
    doc: DocumentOut;
    startChar?: number;
    endChar?: number;
    snippet?: string;
}

interface ChatInterfaceProps {
    question: string;
    setQuestion: (value: string) => void;
    isQuerying: boolean;
    handleAsk: (overrideQuestion?: string, isRegenerate?: boolean) => void;
    queryResult: QueryResponse | null;
    documents: DocumentOut[];
    selectedDocumentIds: string[];
    setSelectedDocumentIds: React.Dispatch<React.SetStateAction<string[]>>;
    providerConfig?: ProviderConfig;
    baseUrl?: string;
    apiKey?: string;
    activeStage?: string | null;
    progress?: ProgressData | null;
    history?: ChatTurn[];
    onNewChat?: () => void;
    onCancel?: () => void;
    savedSessions?: ChatSession[];
    onLoadSession?: (session: ChatSession) => void;
    onDeleteSession?: (id: string) => void;
    onClearHistory?: () => void;
    scrollRef?: React.RefObject<HTMLDivElement | null>;
    composerRef?: React.RefObject<HTMLTextAreaElement | null>;
    currentSessionId?: string | null;
    preset?: PresetLevel;
    onPresetChange?: (preset: PresetLevel) => void;
    queryMode?: QueryMode;
    onQueryModeChange?: (mode: QueryMode) => void;
    onSetDocumentTrust?: SetDocumentTrust;
    trustActionNote?: string;
    lastQueryError?: string | null;
    lastFailedQuestion?: string | null;
    onFetchDocumentSpan?: (
        documentId: string,
        startChar: number,
        endChar: number,
        contextChars: number,
    ) => Promise<DocumentSpanResponse | null>;
    onOpenTab?: (tab: "documents" | "config") => void;
}

const INTERRUPTED_MARKER = "*[Generation interrupted due to error]*";

const MessageContent = ({
    content,
    sources = [],
    onCitationClick,
}: {
    content: string;
    sources?: CitationSource[];
    onCitationClick?: (id: string, trigger?: HTMLElement | null) => void;
}) => {
    const sourceByNumber = useMemo(() => {
        const map = new Map<string, CitationSource>();
        sources.forEach((source, idx) => {
            map.set(String(source.citation_number ?? idx + 1), source);
        });
        return map;
    }, [sources]);

    const TextWithCitations = ({ text }: { text: string }) => {
        const parts = text.split(/(\[\d+\])/g);
        return (
            <>
                {parts.map((part, i) => {
                    const match = part.match(/^\[(\d+)\]$/);
                    if (match && match[1]) {
                        const id = match[1];
                        const source = sourceByNumber.get(id);
                        const pill = (
                            <button
                                type="button"
                                onClick={(e) => onCitationClick?.(id, e.currentTarget)}
                                className="mx-0.5 inline-flex h-[1.15rem] min-w-[1.15rem] -translate-y-0.5 items-center justify-center rounded-full border border-primary/20 bg-primary/10! px-1 font-mono text-[10px] font-semibold tabular-nums text-primary transition-[color,background-color,border-color,transform] duration-150 ease-[var(--ease-out)] hover:border-primary hover:bg-primary! hover:text-primary-foreground active:scale-95"
                                aria-label={`Citation ${id}${source ? `: ${source.title}` : ""} - inspect source`}
                            >
                                {id}
                            </button>
                        );

                        if (!source) {
                            return <React.Fragment key={i}>{pill}</React.Fragment>;
                        }

                        return (
                            <Tooltip key={i}>
                                <TooltipTrigger asChild>{pill}</TooltipTrigger>
                                <TooltipContent side="top" className="max-w-[280px] p-3">
                                    <div className="space-y-1.5">
                                        <div className="flex items-center justify-between gap-2">
                                            <span className="truncate font-editorial text-xs font-semibold text-foreground">
                                                {source.title}
                                            </span>
                                            {source.trust_level && <TrustLabel level={source.trust_level} />}
                                        </div>
                                        {source.snippet_preview && (
                                            <p className="line-clamp-2 text-xs leading-relaxed text-muted-foreground">
                                                {source.snippet_preview}
                                            </p>
                                        )}
                                        <p className="text-[11px] font-medium text-primary">Click to inspect passage</p>
                                    </div>
                                </TooltipContent>
                            </Tooltip>
                        );
                    }
                    return <span key={i}>{part}</span>;
                })}
            </>
        );
    };

    const processNode = (node: unknown): React.ReactNode => {
        if (typeof node === "string") {
            return <TextWithCitations text={node} />;
        }
        if (Array.isArray(node)) {
            return node.map((child, i) => <React.Fragment key={i}>{processNode(child)}</React.Fragment>);
        }
        if (React.isValidElement<{ children?: React.ReactNode }>(node) && node.props.children) {
            return React.cloneElement(node, {
                ...node.props,
                children: processNode(node.props.children),
            });
        }
        return node as React.ReactNode;
    };

    return (
        <div className="prose prose-sm dark:prose-invert max-w-[68ch] text-[15px] leading-[1.68] text-foreground">
            <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                    h1: ({ children }) => <h1 className="mb-3 mt-4 font-editorial text-xl font-medium tracking-tight text-foreground first:mt-0">{processNode(children)}</h1>,
                    h2: ({ children }) => <h2 className="mb-2.5 mt-4 font-editorial text-lg font-medium tracking-tight text-foreground first:mt-0">{processNode(children)}</h2>,
                    h3: ({ children }) => <h3 className="mb-2 mt-3 font-editorial text-base font-medium tracking-tight text-foreground first:mt-0">{processNode(children)}</h3>,
                    p: ({ children }) => <p className="mb-3.5 last:mb-0">{processNode(children)}</p>,
                    li: ({ children }) => <li className="leading-[1.65]">{processNode(children)}</li>,
                    blockquote: ({ children }) => (
                        <blockquote className="my-3 border-l-2 border-primary/35 bg-muted/25 py-1.5 pl-4 font-editorial italic">
                            {processNode(children)}
                        </blockquote>
                    ),
                    a: ({ node: _node, children, ...props }) => (
                        <a {...props} className="text-primary underline-offset-4 hover:underline" target="_blank" rel="noopener noreferrer">
                            {children}
                        </a>
                    ),
                    code: ({ node: _node, ...props }) => (
                        <code {...props} className="rounded border border-border/50 bg-muted px-1.5 py-0.5 font-mono text-xs font-medium" />
                    ),
                    pre: ({ node: _node, ...props }) => (
                        <pre {...props} className="my-3 overflow-x-auto rounded-lg border border-border/60 bg-muted/50 p-3 font-mono text-xs" />
                    ),
                    table: ({ children }) => (
                        <div className="my-4 overflow-x-auto rounded-lg border border-border/60">
                            <table className="w-full border-collapse text-left text-xs">
                                {children}
                            </table>
                        </div>
                    ),
                    th: ({ children }) => <th className="border-b border-border/60 bg-muted/40 p-2 font-medium">{children}</th>,
                    td: ({ children }) => <td className="border-b border-border/50 p-2">{children}</td>,
                    ul: ({ children }) => <ul className="mb-3.5 list-disc space-y-1.5 pl-5">{children}</ul>,
                    ol: ({ children }) => <ol className="mb-3.5 list-decimal space-y-1.5 pl-5">{children}</ol>,
                }}
            >
                {content}
            </ReactMarkdown>
        </div>
    );
};

function formatAnswerWithCitations(content: string, sources: CitationSource[]): string {
    const lines = sources.map((source, idx) => {
        const num = source.citation_number ?? idx + 1;
        const trustPart = source.trust_level ? ` (${source.trust_level})` : "";
        const snippet = (source.snippet_preview ?? "").replace(/\s+/g, " ").trim();
        return snippet
            ? `[${num}] **${source.title}**${trustPart}: "${snippet}"`
            : `[${num}] **${source.title}**${trustPart}`;
    });
    return `${content}\n\n---\n\n### Sources\n${lines.join("\n")}`;
}

const HistoryItem = ({
    role,
    content,
    sources,
    notSent,
    historyNotSent,
    onCitationClick,
    onRegenerate,
    onRetryInterrupted,
}: {
    role: string;
    content: string;
    sources?: CitationSource[];
    notSent?: boolean;
    historyNotSent?: HistoryNotSentReason;
    onCitationClick?: (id: string, trigger?: HTMLElement | null) => void;
    onRegenerate?: () => void;
    onRetryInterrupted?: () => void;
}) => {
    const [copied, setCopied] = useState(false);
    const [copiedWithCitations, setCopiedWithCitations] = useState(false);
    const copyTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const copyCitationsTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const isAssistant = role === "assistant";
    const isInterrupted = isAssistant && content.includes(INTERRUPTED_MARKER);
    const hasCitationSources = Boolean(sources && sources.length > 0);

    useEffect(() => () => {
        if (copyTimeoutRef.current) clearTimeout(copyTimeoutRef.current);
        if (copyCitationsTimeoutRef.current) clearTimeout(copyCitationsTimeoutRef.current);
    }, []);

    const handleCopy = async () => {
        try {
            await navigator.clipboard.writeText(content);
            setCopied(true);
            if (copyTimeoutRef.current) clearTimeout(copyTimeoutRef.current);
            copyTimeoutRef.current = setTimeout(() => setCopied(false), 1500);
        } catch (err) {
            console.error("Failed to copy", err);
        }
    };

    const handleCopyWithCitations = async () => {
        if (!sources || sources.length === 0) return;
        try {
            await navigator.clipboard.writeText(formatAnswerWithCitations(content, sources));
            setCopiedWithCitations(true);
            if (copyCitationsTimeoutRef.current) clearTimeout(copyCitationsTimeoutRef.current);
            copyCitationsTimeoutRef.current = setTimeout(() => setCopiedWithCitations(false), 1500);
        } catch (err) {
            console.error("Failed to copy with citations", err);
        }
    };

    return (
        <div className={`group mb-6 flex w-full ${isAssistant ? "justify-start" : "justify-end"}`}>
            <div className={`flex max-w-[92%] flex-col gap-1.5 sm:max-w-[85%] ${isAssistant ? "items-start" : "items-end"}`}>
                <div className="flex items-center gap-1.5 px-1">
                    {isAssistant ? (
                        <>
                            <span className="h-1.5 w-1.5 rounded-full bg-primary" aria-hidden="true" />
                            <span className="font-editorial text-xs font-medium tracking-tight text-foreground/85">AutoRAG</span>
                        </>
                    ) : (
                        <span className="text-xs font-medium text-muted-foreground">You</span>
                    )}
                </div>

                <div className="min-w-0 flex w-full flex-col gap-1.5">
                    <div className={`relative rounded-xl border px-4 py-3.5 transition-colors ${isAssistant
                        ? "rounded-tl-sm border-border/70 bg-card"
                        : "rounded-tr-sm border-border/60 bg-muted/45"
                        }`}>
                        <MessageContent content={content} sources={sources} onCitationClick={onCitationClick} />

                        {isAssistant && (
                            <div className="mt-3 flex flex-wrap items-center gap-1 border-t border-border/40 pt-2">
                                <Button
                                    type="button"
                                    variant="ghost"
                                    size="sm"
                                    className="h-7 gap-1.5 px-2 text-xs text-muted-foreground hover:bg-muted/70 hover:text-foreground"
                                    onClick={handleCopy}
                                    title="Copy to clipboard"
                                    aria-label={copied ? "Copied message to clipboard" : "Copy message to clipboard"}
                                >
                                    {copied ? (
                                        <>
                                            <Check className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
                                            <span className="text-primary">Copied</span>
                                        </>
                                    ) : (
                                        <>
                                            <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                                            <span>Copy</span>
                                        </>
                                    )}
                                </Button>
                                {hasCitationSources && (
                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="sm"
                                        className="h-7 gap-1.5 px-2 text-xs text-muted-foreground hover:bg-muted/70 hover:text-foreground"
                                        onClick={handleCopyWithCitations}
                                        title="Copy answer and cited sources as Markdown"
                                        aria-label={copiedWithCitations ? "Copied answer with citations" : "Copy with citations"}
                                    >
                                        {copiedWithCitations ? (
                                            <>
                                                <Check className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
                                                <span className="text-primary">Copied</span>
                                            </>
                                        ) : (
                                            <>
                                                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                                                <span>Copy with citations</span>
                                            </>
                                        )}
                                    </Button>
                                )}
                                {onRegenerate && (
                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="sm"
                                        className="h-7 gap-1.5 px-2 text-xs text-muted-foreground hover:bg-muted/70 hover:text-foreground"
                                        onClick={onRegenerate}
                                        title="Regenerate response"
                                        aria-label="Regenerate response"
                                    >
                                        <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                                        <span>Regenerate</span>
                                    </Button>
                                )}
                                {isInterrupted && onRetryInterrupted && (
                                    <Button
                                        type="button"
                                        variant="outline"
                                        size="sm"
                                        className="h-7 gap-1.5 px-2.5 text-xs"
                                        onClick={onRetryInterrupted}
                                    >
                                        <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                                        Retry
                                    </Button>
                                )}
                            </div>
                        )}
                    </div>
                    {isAssistant && notSent && (
                        <p className="px-1 text-xs text-muted-foreground" data-testid="history-not-sent">
                            Not sent to the model: it could not be verified under the current screening settings.
                        </p>
                    )}
                    {isAssistant && historyNotSent && historyNotSent !== "screening" && (
                        <p className="px-1 text-xs text-muted-foreground" data-testid="history-not-used">
                            {historyNotSent === "flare_generation"
                                ? "The earlier turns of this chat were not sent to the model with this question. FLARE generation takes each question on its own. The Turbo, Fast and Balanced presets turn FLARE off."
                                : "The earlier turns of this chat were not sent to the model with this question."}
                        </p>
                    )}
                </div>
            </div>
        </div>
    );
};

const CONTEXT_STEPS = [400, 1200, 3000] as const;

function formatConflictType(raw: string): string {
    const normalized = raw.trim().toLowerCase();
    if (normalized.includes("num") || normalized.includes("amount") || normalized.includes("value")) {
        return "Different number";
    }
    if (normalized.includes("polar") || normalized.includes("negat") || normalized.includes("opposite") || normalized.includes("contradict")) {
        return "Opposite claim";
    }
    if (normalized.includes("date") || normalized.includes("time") || normalized.includes("temporal")) {
        return "Different date";
    }
    return raw.replace(/_/g, " ");
}

function ConflictCallout({
    conflicts,
    stepHasConflicts,
    stepConflictCount,
    answerKey,
    onInspectSource,
}: {
    conflicts: ConflictPair[];
    stepHasConflicts: boolean;
    stepConflictCount: number;
    answerKey?: string;
    onInspectSource: (target: { docId?: string; chunkId?: string; title?: string }, trigger?: HTMLElement | null) => void;
}) {
    const [showAll, setShowAll] = useState(false);

    useEffect(() => {
        setShowAll(false);
    }, [answerKey, conflicts.length, stepConflictCount]);

    if (conflicts.length === 0 && !stepHasConflicts && stepConflictCount <= 0) {
        return null;
    }

    const total = conflicts.length > 0 ? conflicts.length : Math.max(1, stepConflictCount);
    const visible = showAll ? conflicts : conflicts.slice(0, 1);
    const hiddenCount = Math.max(0, conflicts.length - visible.length);

    return (
        <section
            data-testid="conflict-callout"
            aria-label="Source disagreements"
            className="rounded-lg border border-warning/40 bg-warning/5 p-4 text-sm"
        >
            <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                    <Scale className="size-4 shrink-0 text-warning" aria-hidden="true" />
                    <h4 className="font-editorial text-base font-medium text-foreground">
                        {total === 1 ? "Sources disagree on a detail" : `${total} source disagreements found`}
                    </h4>
                </div>
                <span className="rounded-full border border-warning/35 bg-card px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-warning">
                    {total} {total === 1 ? "conflict" : "conflicts"}
                </span>
            </div>

            {conflicts.length === 0 ? (
                <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                    {stepConflictCount > 0
                        ? `The conflict check flagged ${stepConflictCount} disagreement${stepConflictCount === 1 ? "" : "s"} across the retrieved passages. Compare the cited sources before relying on a single figure or rule.`
                        : "The conflict check flagged a disagreement across the retrieved passages. Compare the cited sources before relying on a single figure or rule."}
                </p>
            ) : (
                <div className="mt-3 space-y-3">
                    {visible.map((pair, idx) => (
                        <div key={idx} className="space-y-2.5 rounded-lg border border-warning/30 bg-card/85 p-3">
                            <div className="flex items-center justify-between gap-2">
                                <span className="inline-flex items-center rounded-full bg-warning/15 px-2.5 py-0.5 text-[11px] font-medium text-warning">
                                    {formatConflictType(pair.conflict_type)}
                                </span>
                                {conflicts.length > 1 && (
                                    <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
                                        {idx + 1} of {conflicts.length}
                                    </span>
                                )}
                            </div>

                            <div className="grid gap-3 sm:grid-cols-2">
                                <div className="flex min-w-0 flex-col justify-between gap-2 rounded-md border border-border/70 bg-background/80 p-3">
                                    <div className="min-w-0 space-y-1.5">
                                        <div className="flex min-w-0 items-center justify-between gap-1.5">
                                            <span className="min-w-0 truncate text-[11px] font-medium text-muted-foreground" title={pair.title_a}>
                                                Source A{pair.title_a ? ` · ${pair.title_a}` : ""}
                                            </span>
                                            {pair.trust_level_a && <TrustLabel level={pair.trust_level_a} />}
                                        </div>
                                        <p className="text-xs leading-relaxed text-foreground">{pair.claim_a}</p>
                                    </div>
                                    {(pair.doc_id_a || pair.chunk_id_a || pair.title_a) && (
                                        <div>
                                            <button
                                                type="button"
                                                onClick={e =>
                                                    onInspectSource(
                                                        { docId: pair.doc_id_a, chunkId: pair.chunk_id_a, title: pair.title_a },
                                                        e.currentTarget,
                                                    )
                                                }
                                                className="text-xs font-medium text-primary hover:underline"
                                            >
                                                Inspect Source A
                                            </button>
                                        </div>
                                    )}
                                </div>

                                <div className="flex min-w-0 flex-col justify-between gap-2 rounded-md border border-border/70 bg-background/80 p-3">
                                    <div className="min-w-0 space-y-1.5">
                                        <div className="flex min-w-0 items-center justify-between gap-1.5">
                                            <span className="min-w-0 truncate text-[11px] font-medium text-muted-foreground" title={pair.title_b}>
                                                Source B{pair.title_b ? ` · ${pair.title_b}` : ""}
                                            </span>
                                            {pair.trust_level_b && <TrustLabel level={pair.trust_level_b} />}
                                        </div>
                                        <p className="text-xs leading-relaxed text-foreground">{pair.claim_b}</p>
                                    </div>
                                    {(pair.doc_id_b || pair.chunk_id_b || pair.title_b) && (
                                        <div>
                                            <button
                                                type="button"
                                                onClick={e =>
                                                    onInspectSource(
                                                        { docId: pair.doc_id_b, chunkId: pair.chunk_id_b, title: pair.title_b },
                                                        e.currentTarget,
                                                    )
                                                }
                                                className="text-xs font-medium text-primary hover:underline"
                                            >
                                                Inspect Source B
                                            </button>
                                        </div>
                                    )}
                                </div>
                            </div>
                        </div>
                    ))}

                    {conflicts.length > 1 && (
                        <button
                            type="button"
                            onClick={() => setShowAll(v => !v)}
                            className="text-xs font-medium text-primary hover:underline"
                        >
                            {showAll
                                ? "Show fewer disagreements"
                                : `Show ${hiddenCount} more ${hiddenCount === 1 ? "disagreement" : "disagreements"}`}
                        </button>
                    )}
                </div>
            )}
        </section>
    );
}

function SourceDetailPanel({
    preview,
    onClose,
    onFetchDocumentSpan,
}: {
    preview: SelectedSourcePreview;
    onClose: () => void;
    onFetchDocumentSpan?: (
        documentId: string,
        startChar: number,
        endChar: number,
        contextChars: number,
    ) => Promise<DocumentSpanResponse | null>;
}) {
    const closeBtnRef = useRef<HTMLButtonElement>(null);
    const markRef = useRef<HTMLElement>(null);
    const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const expandReqIdRef = useRef(0);
    const mountedRef = useRef(true);

    const [contextStepIndex, setContextStepIndex] = useState(0);
    const [remoteSpan, setRemoteSpan] = useState<DocumentSpanResponse | null>(null);
    const [isLoadingSpan, setIsLoadingSpan] = useState(false);
    const [spanError, setSpanError] = useState<string | null>(null);
    const [copiedExcerpt, setCopiedExcerpt] = useState(false);

    useEffect(() => {
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
            expandReqIdRef.current += 1;
        };
    }, []);

    const { doc, startChar, endChar, snippet } = preview;
    const localText = doc.text ?? "";
    const hasSpanCoords =
        typeof startChar === "number" &&
        typeof endChar === "number" &&
        startChar >= 0 &&
        endChar > startChar;
    const hasLocalValidSpan = hasSpanCoords && endChar <= localText.length;
    const needsRemoteSpan = Boolean(
        onFetchDocumentSpan &&
        hasSpanCoords &&
        (!localText || endChar > localText.length),
    );
    const isLongLocalDoc = hasLocalValidSpan && localText.length > 2400;

    useEffect(() => {
        closeBtnRef.current?.focus();
    }, [doc.id]);

    useEffect(() => {
        expandReqIdRef.current += 1;
        setContextStepIndex(0);
        setRemoteSpan(null);
        setSpanError(null);
        setCopiedExcerpt(false);
        setIsLoadingSpan(false);
    }, [doc.id, startChar, endChar]);

    useEffect(() => () => {
        if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    }, []);

    // Fetch initial span window only when local document text does not already cover the span.
    useEffect(() => {
        if (!needsRemoteSpan || !onFetchDocumentSpan || !hasSpanCoords) return;
        let cancelled = false;
        setIsLoadingSpan(true);
        setSpanError(null);
        void onFetchDocumentSpan(doc.id, startChar, endChar, CONTEXT_STEPS[0])
            .then(result => {
                if (cancelled) return;
                if (result) {
                    setRemoteSpan(result);
                } else {
                    setSpanError("Could not load surrounding passage from the API.");
                }
            })
            .catch(() => {
                if (!cancelled) setSpanError("Could not load surrounding passage from the API.");
            })
            .finally(() => {
                if (!cancelled) setIsLoadingSpan(false);
            });
        return () => {
            cancelled = true;
        };
    }, [doc.id, startChar, endChar, needsRemoteSpan, onFetchDocumentSpan, hasSpanCoords]);

    useEffect(() => {
        if (markRef.current && typeof markRef.current.scrollIntoView === "function") {
            markRef.current.scrollIntoView({ behavior: "smooth", block: "center" });
        }
    }, [doc.id, startChar, endChar, remoteSpan?.window_start]);

    useEffect(() => {
        const handleKey = (e: KeyboardEvent) => {
            if (e.key === "Escape") {
                if (typeof document !== "undefined" && document.querySelector('[aria-modal="true"]')) {
                    return;
                }
                e.preventDefault();
                e.stopPropagation();
                e.stopImmediatePropagation();
                onClose();
            }
        };
        window.addEventListener("keydown", handleKey, true);
        return () => window.removeEventListener("keydown", handleKey, true);
    }, [onClose]);

    const contextChars = CONTEXT_STEPS[Math.min(contextStepIndex, CONTEXT_STEPS.length - 1)] ?? 3000;

    const handleExpandContext = async () => {
        const nextIndex = Math.min(contextStepIndex + 1, CONTEXT_STEPS.length - 1);
        const nextChars = CONTEXT_STEPS[nextIndex] ?? 3000;
        setContextStepIndex(nextIndex);

        if (onFetchDocumentSpan && hasSpanCoords && (needsRemoteSpan || isLongLocalDoc)) {
            const reqId = ++expandReqIdRef.current;
            setIsLoadingSpan(true);
            setSpanError(null);
            try {
                const fetched = await onFetchDocumentSpan(doc.id, startChar, endChar, nextChars);
                if (!mountedRef.current || reqId !== expandReqIdRef.current) return;
                if (fetched) {
                    setRemoteSpan(fetched);
                } else {
                    setSpanError("Could not expand surrounding context.");
                }
            } catch {
                if (!mountedRef.current || reqId !== expandReqIdRef.current) return;
                setSpanError("Could not expand surrounding context.");
            } finally {
                if (mountedRef.current && reqId === expandReqIdRef.current) {
                    setIsLoadingSpan(false);
                }
            }
        }
    };

    const excerptText = remoteSpan
        ? remoteSpan.text
        : hasLocalValidSpan
            ? localText.slice(startChar, endChar)
            : snippet || localText.slice(0, 600);

    const handleCopyExcerpt = async () => {
        if (!excerptText) return;
        try {
            await navigator.clipboard.writeText(excerptText);
            setCopiedExcerpt(true);
            if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
            copyTimerRef.current = setTimeout(() => setCopiedExcerpt(false), 1500);
        } catch {
            // Clipboard may be unavailable.
        }
    };

    // Determine rendered before / highlight / after slices
    let beforeSlice = "";
    let highlightSlice = "";
    let afterSlice = "";
    let canExpandMore = false;
    let hasPrefixEllipsis = false;
    let hasSuffixEllipsis = false;

    if (remoteSpan) {
        beforeSlice = remoteSpan.before;
        highlightSlice = remoteSpan.text;
        afterSlice = remoteSpan.after;
        hasPrefixEllipsis = remoteSpan.window_start > 0;
        hasSuffixEllipsis = remoteSpan.window_end < remoteSpan.total_length;
        canExpandMore = (hasPrefixEllipsis || hasSuffixEllipsis) && contextStepIndex < CONTEXT_STEPS.length - 1;
    } else if (hasLocalValidSpan) {
        if (isLongLocalDoc) {
            const winStart = Math.max(0, startChar - contextChars);
            const winEnd = Math.min(localText.length, endChar + contextChars);
            beforeSlice = localText.slice(winStart, startChar);
            highlightSlice = localText.slice(startChar, endChar);
            afterSlice = localText.slice(endChar, winEnd);
            hasPrefixEllipsis = winStart > 0;
            hasSuffixEllipsis = winEnd < localText.length;
            canExpandMore = (hasPrefixEllipsis || hasSuffixEllipsis) && contextStepIndex < CONTEXT_STEPS.length - 1;
        } else {
            beforeSlice = localText.slice(0, startChar);
            highlightSlice = localText.slice(startChar, endChar);
            afterSlice = localText.slice(endChar);
        }
    }

    const displayTrust = remoteSpan?.trust_level ?? doc.trust_level;

    return (
        <div
            role="dialog"
            aria-label={`Source preview: ${doc.title}`}
            className="absolute inset-0 z-30 flex flex-col bg-card transition-[opacity,transform] duration-150 ease-[var(--ease-out)]"
        >
            <div className="flex items-start justify-between gap-2 border-b border-border/70 px-4 py-3">
                <div className="min-w-0 flex-1">
                    <h3 className="truncate font-editorial text-base font-medium text-foreground">{doc.title}</h3>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                        {displayTrust && <TrustLabel level={displayTrust} />}
                        {hasSpanCoords && (
                            <span className="font-mono text-[11px] tabular-nums text-primary">
                                Chars {startChar}-{endChar}
                            </span>
                        )}
                    </div>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                    <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        disabled={!excerptText}
                        onClick={() => void handleCopyExcerpt()}
                        aria-label={copiedExcerpt ? "Copied excerpt" : "Copy excerpt"}
                        className="h-8 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground"
                    >
                        {copiedExcerpt ? (
                            <>
                                <Check className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
                                <span className="text-primary">Copied</span>
                            </>
                        ) : (
                            <>
                                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                                <span>Copy excerpt</span>
                            </>
                        )}
                    </Button>
                    <Button
                        ref={closeBtnRef}
                        type="button"
                        variant="ghost"
                        size="icon"
                        onClick={onClose}
                        aria-label="Close document preview"
                        className="h-8 w-8 shrink-0"
                    >
                        <X className="h-4 w-4" aria-hidden="true" />
                    </Button>
                </div>
            </div>
            <div className="flex-1 overflow-y-auto p-5 font-editorial">
                {isLoadingSpan && !remoteSpan && !hasLocalValidSpan ? (
                    <div className="space-y-2.5 font-sans">
                        <Skeleton className="h-3.5 w-11/12" />
                        <Skeleton className="h-3.5 w-5/6" />
                        <Skeleton className="h-3.5 w-3/4" />
                    </div>
                ) : remoteSpan || hasLocalValidSpan ? (
                    <div className="space-y-4">
                        <p className="whitespace-pre-wrap text-[15px] leading-[1.72] text-foreground/90">
                            {hasPrefixEllipsis && <span className="text-muted-foreground">... </span>}
                            {beforeSlice}
                            <mark
                                ref={markRef}
                                data-testid="verified-citation-span"
                                className="rounded-xs bg-primary/15 px-0.5 text-foreground ring-1 ring-primary/30"
                            >
                                {highlightSlice}
                            </mark>
                            {afterSlice}
                            {hasSuffixEllipsis && <span className="text-muted-foreground"> ...</span>}
                        </p>
                        {canExpandMore && (
                            <div className="font-sans">
                                <Button
                                    type="button"
                                    variant="outline"
                                    size="sm"
                                    disabled={isLoadingSpan}
                                    onClick={() => void handleExpandContext()}
                                    className="h-8 text-xs"
                                >
                                    {isLoadingSpan ? (
                                        <>
                                            <Loader2 className="h-3.5 w-3.5 animate-spin" data-icon="inline-start" />
                                            Loading context...
                                        </>
                                    ) : (
                                        "Show more surrounding context"
                                    )}
                                </Button>
                            </div>
                        )}
                    </div>
                ) : (
                    <p className="whitespace-pre-wrap text-[15px] leading-[1.72] text-foreground/90">
                        {localText || snippet || "No passage text available."}
                    </p>
                )}
                {spanError && (
                    <p className="mt-3 font-sans text-xs text-muted-foreground">{spanError}</p>
                )}
            </div>
        </div>
    );
}

function SourcesList({
    sources,
    highlightedSourceId,
    onSourceClick,
}: {
    sources: CitationSource[];
    highlightedSourceId?: string | null;
    onSourceClick?: (s: CitationSource, trigger?: HTMLElement | null) => void;
}) {
    const [showAll, setShowAll] = useState(false);
    const displaySources = showAll ? sources : sources.slice(0, 3);

    return (
        <div className="min-w-0 space-y-3">
            <div className="flex min-w-0 items-center justify-between gap-3">
                <h4 className="truncate text-sm font-medium text-foreground">
                    Sources ({sources.length})
                </h4>
                {sources.length > 3 && (
                    <button
                        type="button"
                        onClick={() => setShowAll(!showAll)}
                        className="whitespace-nowrap text-xs font-medium text-primary hover:text-foreground"
                    >
                        {showAll ? "Show less" : `Show all ${sources.length}`}
                    </button>
                )}
            </div>
            <div className="grid min-w-0 gap-2">
                {displaySources.map((source, idx) => (
                    <button
                        type="button"
                        key={`${source.id}-${idx}`}
                        id={`source-${source.citation_number ?? idx + 1}`}
                        onClick={(e) => onSourceClick?.(source, e.currentTarget)}
                        aria-label={`Source ${source.citation_number ?? idx + 1}: ${source.title}${source.trust_level ? `, ${source.trust_level}` : ""}`}
                        className={`group flex min-w-0 cursor-pointer gap-3 rounded-lg border p-3 text-left transition-[color,background-color,border-color,transform] duration-150 ease-[var(--ease-out)] active:scale-[0.99] ${highlightedSourceId === String(source.citation_number ?? idx + 1)
                            ? "border-primary bg-primary/10! ring-1 ring-primary/40"
                            : "border-border/70 bg-card hover:border-primary/40 hover:bg-muted/35"
                            }`}
                    >
                        <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-muted font-mono text-xs font-semibold tabular-nums text-foreground">
                            {source.citation_number ?? idx + 1}
                        </span>
                        <div className="min-w-0 flex-1">
                            <div className="flex min-w-0 items-center gap-2">
                                <span className="min-w-0 truncate font-medium text-foreground">{source.title}</span>
                                {typeof source.score === "number" && (() => {
                                    const label = formatSourceScore(source.score);
                                    return (
                                        <span
                                            className="shrink-0 rounded-full bg-primary/10 px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-primary"
                                            title={label.isPercent ? "Relevance" : "Retrieval score. Higher is closer. Not a percentage."}
                                        >
                                            {label.text}
                                        </span>
                                    );
                                })()}
                            </div>
                            <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-muted-foreground">
                                {source.snippet_preview ?? "No snippet available."}
                            </p>
                            {source.trust_level && <TrustLabel level={source.trust_level} className="mt-1.5" />}
                        </div>
                    </button>
                ))}
            </div>
        </div>
    );
}

function formatStageLabel(value?: string | null) {
    if (!value) {
        return "Ready";
    }
    return value
        .split("_")
        .filter(Boolean)
        .map(part => `${part.charAt(0).toUpperCase()}${part.slice(1)}`)
        .join(" ");
}

function WhyAnswerPanel({
    queryResult,
    sources,
    queryMode,
    isQuerying,
    activeStage,
    progress,
    onInspectClaimSource,
}: {
    queryResult: QueryResponse | null;
    sources: CitationSource[];
    queryMode: QueryMode;
    isQuerying: boolean;
    activeStage?: string | null;
    progress?: ProgressData | null;
    onInspectClaimSource?: (claim: ClaimVerification, trigger?: HTMLElement | null) => void;
}) {
    const [copiedTrace, setCopiedTrace] = useState(false);
    const traceCopyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    const claimVerifications = queryResult?.claim_verifications ?? [];
    const supportedClaimCount = claimVerifications.filter(c => c.status === "supported").length;
    const hasUnverifiedClaims = claimVerifications.length > 0 && supportedClaimCount < claimVerifications.length;
    const [claimsExpanded, setClaimsExpanded] = useState(hasUnverifiedClaims);

    useEffect(() => {
        setClaimsExpanded(hasUnverifiedClaims);
    }, [queryResult?.trace_id, hasUnverifiedClaims]);

    useEffect(() => () => {
        if (traceCopyTimerRef.current) clearTimeout(traceCopyTimerRef.current);
    }, []);

    const handleCopyTraceId = async () => {
        if (!queryResult?.trace_id) return;
        try {
            await navigator.clipboard.writeText(queryResult.trace_id);
            setCopiedTrace(true);
            if (traceCopyTimerRef.current) clearTimeout(traceCopyTimerRef.current);
            traceCopyTimerRef.current = setTimeout(() => setCopiedTrace(false), 1500);
        } catch {
            // Clipboard may be unavailable.
        }
    };

    const steps = queryResult?.steps ?? [];
    const routingStep = steps.find(step => step.name === "routing");
    const retrievalStep = steps.find(step => step.name === "retrieval");
    const evidenceStep = steps.find(step => step.name === "evidence_contract");
    const citationStep = steps.find(step => step.name === "citation_verification");
    const confidence = queryResult?.confidence?.overall;
    const confidencePercent = typeof confidence === "number" ? Math.round(confidence * 100) : null;
    const grounding = queryResult?.grounding;
    const noEvidence = Boolean(grounding?.no_evidence_response || (!isQuerying && queryResult && sources.length === 0));

    const routingDetails = routingStep?.details ?? {};
    const retrievalDetails = retrievalStep?.details ?? {};
    const strategyBadges = [
        typeof retrievalDetails.dense_enabled === "boolean" ? `Dense ${retrievalDetails.dense_enabled ? "on" : "off"}` : null,
        typeof routingDetails.use_graph === "boolean" ? `GraphRAG ${routingDetails.use_graph ? "on" : "off"}` : null,
        typeof routingDetails.use_raptor === "boolean" ? `RAPTOR ${routingDetails.use_raptor ? "on" : "off"}` : null,
        typeof routingDetails.rerank_enabled === "boolean" ? `Rerank ${routingDetails.rerank_enabled ? "on" : "off"}` : null,
    ].filter(Boolean) as string[];

    const totalChunks = typeof retrievalDetails.total_chunks === "number" ? retrievalDetails.total_chunks : queryResult?.chunks?.length ?? 0;
    const uniqueSources = typeof retrievalDetails.unique_sources === "number" ? retrievalDetails.unique_sources : sources.length;
    const hasKnownProgress = typeof progress?.progress === "number" && progress.progress > 0;
    const progressValue = hasKnownProgress ? Math.round((progress?.progress ?? 0) * 100) : null;

    return (
        <div className="flex flex-col gap-3 rounded-lg border border-border/70 bg-card p-4">
            <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                    <p className="text-sm font-medium text-foreground">Why this answer</p>
                    <div className="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-muted-foreground">
                        <span className="truncate">
                            Trace {queryResult?.trace_id || "pending"} ({queryMode === "grounded" ? "grounded" : "open"})
                        </span>
                        {queryResult?.trace_id && (
                            <button
                                type="button"
                                onClick={() => void handleCopyTraceId()}
                                aria-label={copiedTrace ? "Copied trace ID" : "Copy trace ID"}
                                className="inline-flex items-center gap-1 rounded px-1 py-0.5 font-sans text-[11px] font-medium text-muted-foreground hover:bg-muted hover:text-foreground"
                            >
                                {copiedTrace ? (
                                    <>
                                        <Check className="size-3 text-primary" aria-hidden="true" />
                                        <span className="text-primary">Copied</span>
                                    </>
                                ) : (
                                    <Copy className="size-3" aria-hidden="true" />
                                )}
                            </button>
                        )}
                    </div>
                </div>
                <Badge variant={noEvidence ? "destructive" : confidencePercent !== null && confidencePercent < 50 ? "secondary" : "outline"} className="font-mono tabular-nums">
                    {noEvidence ? "No evidence" : confidencePercent !== null ? `${confidencePercent}%` : isQuerying ? "Streaming" : "Ready"}
                </Badge>
            </div>

            {isQuerying && (
                <div className="flex flex-col gap-2">
                    <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
                        <span>{formatStageLabel(activeStage || progress?.stage)}</span>
                        {progressValue !== null && <span className="font-mono tabular-nums">{progressValue}%</span>}
                    </div>
                    {progressValue !== null && <ProgressIndicator value={progressValue} />}
                    {progress?.detail && (
                        <p className="text-xs text-muted-foreground">{progress.detail}</p>
                    )}
                </div>
            )}

            {!isQuerying && noEvidence && (
                <Alert variant="warning">
                    <AlertTriangle data-icon="inline-start" />
                    <AlertTitle>Evidence is not strong enough</AlertTitle>
                    <AlertDescription>
                        Grounded mode did not find a reliable source set. Add documents, broaden the scope, or switch to Open mode.
                    </AlertDescription>
                </Alert>
            )}

            <Separator />

            <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="rounded-md bg-muted/45 p-2">
                    <p className="text-muted-foreground">Chunks</p>
                    <p className="mt-0.5 font-mono text-sm tabular-nums text-foreground">{totalChunks}</p>
                </div>
                <div className="rounded-md bg-muted/45 p-2">
                    <p className="text-muted-foreground">Sources</p>
                    <p className="mt-0.5 font-mono text-sm tabular-nums text-foreground">{uniqueSources}</p>
                </div>
                <div className="rounded-md bg-muted/45 p-2">
                    <p className="text-muted-foreground">Checks</p>
                    <p className="mt-0.5 font-mono text-sm tabular-nums text-foreground">
                        {[evidenceStep, citationStep].filter(Boolean).length}/2
                    </p>
                </div>
            </div>

            {!isQuerying && claimVerifications.length > 0 && (
                <div data-testid="claim-verification-breakdown" className="rounded-md border border-border/60 bg-muted/25">
                    <button
                        type="button"
                        onClick={() => setClaimsExpanded(v => !v)}
                        aria-expanded={claimsExpanded}
                        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs font-medium text-foreground hover:bg-muted/40"
                    >
                        <span className="inline-flex items-center gap-1.5">
                            {hasUnverifiedClaims ? (
                                <AlertTriangle className="size-3.5 text-warning" aria-hidden="true" />
                            ) : (
                                <CheckCircle2 className="size-3.5 text-primary" aria-hidden="true" />
                            )}
                            <span>
                                Claim check · {supportedClaimCount}/{claimVerifications.length} supported
                            </span>
                        </span>
                        <ChevronDown
                            className={`size-3.5 text-muted-foreground transition-transform duration-150 ${claimsExpanded ? "rotate-180" : ""}`}
                            aria-hidden="true"
                        />
                    </button>
                    {claimsExpanded && (
                        <ul className="space-y-1.5 border-t border-border/50 p-2.5 text-xs">
                            {claimVerifications.map((item, idx) => {
                                const hasTarget = Boolean(
                                    (item.cited_source_ids && item.cited_source_ids.length > 0) ||
                                    (item.cited_doc_ids && item.cited_doc_ids.length > 0),
                                );
                                return (
                                    <li
                                        key={idx}
                                        className="flex items-start gap-2 rounded-md bg-card px-2.5 py-2"
                                    >
                                        {item.status === "supported" ? (
                                            <CheckCircle2 className="mt-0.5 size-3.5 shrink-0 text-primary" aria-label="Supported" />
                                        ) : item.status === "invalid_citation" ? (
                                            <XCircle className="mt-0.5 size-3.5 shrink-0 text-destructive" aria-label="Invalid citation" />
                                        ) : (
                                            <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-warning" aria-label="Unsupported" />
                                        )}
                                        <div className="min-w-0 flex-1">
                                            <div className="flex flex-wrap items-center gap-1.5">
                                                <p className="leading-relaxed text-foreground">{item.claim}</p>
                                            </div>
                                            <div className="mt-1 flex flex-wrap items-center gap-2">
                                                {item.status === "invalid_citation" && (
                                                    <span className="rounded-full bg-destructive/10 px-2 py-0.5 text-[10px] font-medium text-destructive">
                                                        Invalid citation
                                                    </span>
                                                )}
                                                {item.status === "unsupported" && (
                                                    <span className="rounded-full bg-warning/15 px-2 py-0.5 text-[10px] font-medium text-warning">
                                                        Unsupported
                                                    </span>
                                                )}
                                                {hasTarget && onInspectClaimSource && (
                                                    <button
                                                        type="button"
                                                        onClick={e => onInspectClaimSource(item, e.currentTarget)}
                                                        className="text-[11px] font-medium text-primary hover:underline"
                                                    >
                                                        Inspect
                                                    </button>
                                                )}
                                            </div>
                                        </div>
                                    </li>
                                );
                            })}
                        </ul>
                    )}
                </div>
            )}

            <div className="flex flex-wrap gap-1.5">
                {(strategyBadges.length ? strategyBadges : ["Hybrid retrieval", "Citation verification"]).map(item => (
                    <Badge key={item} variant="muted">{item}</Badge>
                ))}
            </div>
        </div>
    );
}

export function ChatInterface({
    question,
    setQuestion,
    isQuerying,
    handleAsk,
    queryResult,
    documents,
    selectedDocumentIds,
    setSelectedDocumentIds,
    providerConfig,
    activeStage,
    progress,
    history = [],
    onNewChat,
    onCancel,
    savedSessions = [],
    onLoadSession,
    onDeleteSession,
    onClearHistory,
    scrollRef,
    composerRef,
    currentSessionId,
    preset = "balanced",
    onPresetChange,
    queryMode = "grounded",
    onQueryModeChange,
    onSetDocumentTrust,
    trustActionNote,
    lastQueryError,
    lastFailedQuestion,
    onFetchDocumentSpan,
    onOpenTab,
}: ChatInterfaceProps) {
    const internalTextareaRef = useRef<HTMLTextAreaElement>(null);
    const textareaRef = composerRef ?? internalTextareaRef;
    const lastCitationTriggerRef = useRef<HTMLElement | null>(null);
    const streamContainerRef = useRef<HTMLDivElement>(null);
    const isPinnedToBottomRef = useRef(true);

    const [highlightedSourceId, setHighlightedSourceId] = useState<string | null>(null);
    const [selectedSourcePreview, setSelectedSourcePreview] = useState<SelectedSourcePreview | null>(null);
    const [showScopeTray, setShowScopeTray] = useState(false);
    const [showJumpToLatest, setShowJumpToLatest] = useState(false);
    const [isCompactViewport, setIsCompactViewport] = useState(() => (typeof window === "undefined" ? false : window.innerWidth < 1024));
    const [showHistory, setShowHistory] = useState(() => (typeof window === "undefined" ? true : window.innerWidth >= 1024));
    const [showSources, setShowSources] = useState(() => (typeof window === "undefined" ? true : window.innerWidth >= 1280));

    const prevTraceRef = useRef<string | null>(null);

    useEffect(() => {
        const answerKey = queryResult
            ? (queryResult.trace_id || (queryResult.answer ? `ans:${queryResult.answer.length > 0 ? "1" : "0"}` : null))
            : null;
        if (!answerKey) {
            prevTraceRef.current = null;
            return;
        }
        if (answerKey !== prevTraceRef.current) {
            prevTraceRef.current = answerKey;
            const wideEnoughForSources = typeof window === "undefined" || window.innerWidth >= 1280;
            if (wideEnoughForSources) {
                setShowSources(true);
            }
        }
    }, [queryResult]);

    // Clear stale preview and source highlight when switching sessions or starting a new query.
    useEffect(() => {
        setSelectedSourcePreview(null);
        setHighlightedSourceId(null);
    }, [currentSessionId, queryResult?.trace_id]);

    useEffect(() => {
        if (typeof window === "undefined") return;
        const media = window.matchMedia("(max-width: 1023px)");
        const syncPanels = () => {
            setIsCompactViewport(media.matches);
            if (media.matches) {
                setShowHistory(false);
                setShowSources(false);
            }
        };
        syncPanels();
        media.addEventListener("change", syncPanels);
        return () => media.removeEventListener("change", syncPanels);
    }, []);

    // Close mobile drawers on Escape (yields when SourceDetailPanel or an aria-modal dialog is open)
    useEffect(() => {
        if (!isCompactViewport || (!showHistory && !showSources) || selectedSourcePreview) return;
        const onKeyDown = (e: KeyboardEvent) => {
            if (e.key === "Escape") {
                if (typeof document !== "undefined" && document.querySelector('[aria-modal="true"]')) {
                    return;
                }
                setShowHistory(false);
                setShowSources(false);
            }
        };
        window.addEventListener("keydown", onKeyDown);
        return () => window.removeEventListener("keydown", onKeyDown);
    }, [isCompactViewport, showHistory, showSources, selectedSourcePreview]);

    const handleStreamScroll = useCallback(() => {
        const el = streamContainerRef.current;
        if (!el) return;
        const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
        const pinned = distanceFromBottom < 80;
        isPinnedToBottomRef.current = pinned;
        setShowJumpToLatest(!pinned && (history.length > 0 || Boolean(queryResult?.answer)));
    }, [history.length, queryResult?.answer]);

    // Smart bottom-pinned auto-scroll: only scroll when the reader has not scrolled up.
    useEffect(() => {
        if (!isPinnedToBottomRef.current) return;
        const el = streamContainerRef.current;
        if (el) {
            el.scrollTop = el.scrollHeight;
        }
    }, [history.length, queryResult?.answer]);

    const jumpToLatest = useCallback(() => {
        const el = streamContainerRef.current;
        isPinnedToBottomRef.current = true;
        setShowJumpToLatest(false);
        if (el && typeof el.scrollTo === "function") {
            el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
        } else if (el) {
            el.scrollTop = el.scrollHeight;
        }
    }, []);

    // Auto-grow composer textarea
    useEffect(() => {
        const el = textareaRef.current;
        if (!el) return;
        el.style.height = "auto";
        el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
    }, [question, textareaRef]);

    const resolveDocumentForSource = useCallback((source: CitationSource): DocumentOut | undefined => {
        if (source.document_id) {
            const byDocId = documents.find(d => d.id === source.document_id);
            if (byDocId) return byDocId;
        }
        const byId = documents.find(d => d.id === source.id);
        if (byId) return byId;
        return documents.find(d => d.title === source.title);
    }, [documents]);

    const openSourcePreview = useCallback((source: CitationSource, trigger?: HTMLElement | null) => {
        if (trigger) lastCitationTriggerRef.current = trigger;
        const doc = resolveDocumentForSource(source);
        if (doc) {
            setSelectedSourcePreview({
                doc,
                startChar: source.start_char,
                endChar: source.end_char,
                snippet: source.snippet_preview,
            });
            return;
        }
        if (onFetchDocumentSpan && (source.document_id || source.id)) {
            setSelectedSourcePreview({
                doc: {
                    id: source.document_id ?? source.id,
                    title: source.title,
                    text: "",
                    metadata: {},
                    trust_level: source.trust_level,
                },
                startChar: source.start_char,
                endChar: source.end_char,
                snippet: source.snippet_preview,
            });
        }
    }, [resolveDocumentForSource, onFetchDocumentSpan]);

    const closeSourcePreview = useCallback(() => {
        setSelectedSourcePreview(null);
        requestAnimationFrame(() => {
            lastCitationTriggerRef.current?.focus();
        });
    }, []);

    const sourcesForDisplay: CitationSource[] = useMemo(() => {
        if (!queryResult) return [];
        if (queryResult.sources && queryResult.sources.length > 0) {
            return queryResult.sources;
        }
        return queryResult.chunks.map((chunk, idx) => ({
            id: chunk.id,
            title: chunk.title,
            snippet_preview: chunk.snippet,
            citation_number: idx + 1,
            score: chunk.score,
            trust_level: chunk.trust_level,
        }));
    }, [queryResult]);

    const inspectByTarget = useCallback(
        (target: { docId?: string; chunkId?: string; title?: string; sourceId?: string }, trigger?: HTMLElement | null) => {
            if (!showSources) setShowSources(true);

            const matchSource = sourcesForDisplay.find((s, idx) => {
                const citNum = String(s.citation_number ?? idx + 1);
                if (target.sourceId && (s.id === target.sourceId || s.chunk_id === target.sourceId || citNum === target.sourceId)) {
                    return true;
                }
                if (target.chunkId && (s.chunk_id === target.chunkId || s.id === target.chunkId)) {
                    return true;
                }
                if (target.docId && (s.document_id === target.docId || s.id === target.docId)) {
                    return true;
                }
                if (target.title && s.title === target.title) {
                    return true;
                }
                return false;
            });

            if (matchSource) {
                const citNum = String(matchSource.citation_number ?? sourcesForDisplay.indexOf(matchSource) + 1);
                setHighlightedSourceId(citNum);
                openSourcePreview(matchSource, trigger);
                return;
            }

            const fallbackDoc =
                (target.docId ? documents.find(d => d.id === target.docId) : undefined) ??
                (target.title ? documents.find(d => d.title === target.title) : undefined);

            if (fallbackDoc) {
                if (trigger) lastCitationTriggerRef.current = trigger;
                setSelectedSourcePreview({ doc: fallbackDoc });
            }
        },
        [showSources, sourcesForDisplay, openSourcePreview, documents],
    );

    const handleInspectClaimSource = useCallback(
        (claim: ClaimVerification, trigger?: HTMLElement | null) => {
            inspectByTarget(
                {
                    sourceId: claim.cited_source_ids?.[0],
                    docId: claim.cited_doc_ids?.[0],
                },
                trigger,
            );
        },
        [inspectByTarget],
    );

    const handleCitationClick = useCallback((id: string, trigger?: HTMLElement | null) => {
        setHighlightedSourceId(id);
        if (!showSources) setShowSources(true);

        const source = sourcesForDisplay.find((s, idx) => String(s.citation_number ?? idx + 1) === id);
        if (source) {
            openSourcePreview(source, trigger);
        }

        setTimeout(() => {
            const element = document.getElementById(`source-${id}`);
            if (element && typeof element.scrollIntoView === "function") {
                element.scrollIntoView({ behavior: "smooth", block: "center" });
            }
        }, 80);
    }, [showSources, sourcesForDisplay, openSourcePreview]);

    const liveStages = useMemo(() => ([
        { name: "cache", label: "Cache", icon: Database },
        { name: "planning", label: "Planning", icon: Target },
        { name: "gating", label: "Gating", icon: HelpCircle },
        { name: "routing", label: "Routing", icon: GitMerge },
        { name: "graph_build", label: "Graph Build", icon: Network },
        { name: "gatherer", label: "Gatherer", icon: FileSearch },
        { name: "graph_retrieval", label: "Graph Retrieval", icon: Network },
        { name: "retrieval", label: "Retrieval", icon: Search },
        { name: "compression", label: "Compression", icon: Box },
        { name: "conflict_detection", label: "Conflict Check", icon: AlertTriangle },
        { name: "thinking", label: "Thinking", icon: Brain },
        { name: "generation", label: "Generation", icon: Sparkles },
        { name: "verification", label: "Verification", icon: ShieldCheck },
        { name: "evidence_contract", label: "Evidence Contract", icon: ShieldCheck },
        { name: "citation_verification", label: "Citation Check", icon: ShieldCheck },
        { name: "reflection", label: "Reflection", icon: Activity },
    ]), []);

    const completedStages = useMemo(() => new Set(
        (queryResult?.steps ?? []).map(step => step.name)
    ), [queryResult?.steps]);

    const hasAnswer = Boolean(queryResult?.answer);
    const withheldSources = queryResult?.withheld_sources ?? [];
    const flaggedSources = queryResult?.flagged_sources ?? [];
    const conflicts = queryResult?.conflicts ?? [];
    const conflictStep = (queryResult?.steps ?? []).find(step => step.name === "conflict_detection");
    const stepHasConflicts = Boolean(conflictStep?.details?.has_conflicts);
    const rawStepCount = Number(conflictStep?.details?.conflict_count ?? 0);
    const stepConflictCount = stepHasConflicts
        ? (Number.isFinite(rawStepCount) && rawStepCount > 0 ? rawStepCount : 1)
        : 0;
    const hasConflicts = conflicts.length > 0 || stepHasConflicts || stepConflictCount > 0;
    const piiRedacted = queryResult?.metrics?.pii_redacted === true;
    const hasSources = sourcesForDisplay.length > 0;
    const showSourcesSkeleton = isQuerying && !hasSources;
    const layoutHasSources = hasSources || isQuerying || hasAnswer;

    const gridTemplate = isCompactViewport
        ? "minmax(0, 1fr)"
        : `${showHistory ? "260px" : "0px"} minmax(0, 1fr) ${showSources && layoutHasSources ? "340px" : "0px"}`;

    const allSelected = documents.length > 0 && selectedDocumentIds.length === documents.length;
    const providerReady = Boolean(providerConfig?.generator_model || providerConfig?.planner_model || providerConfig?.gatherer_model);
    const hasDocs = documents.length > 0;
    const missingDocs = !hasDocs;
    const missingProvider = !providerReady;

    const toggleAll = () => {
        if (selectedDocumentIds.length === 0) {
            setSelectedDocumentIds(documents.map(doc => doc.id));
            setShowScopeTray(true);
        } else {
            setSelectedDocumentIds([]);
            setShowScopeTray(false);
        }
    };

    const toggleDoc = (docId: string) => {
        setSelectedDocumentIds(prev => (
            prev.includes(docId)
                ? prev.filter(id => id !== docId)
                : [...prev, docId]
        ));
    };

    const historySidebarContent = (
        <div className="flex h-full flex-col bg-sidebar">
            <div className="flex items-center justify-between border-b border-border/60 px-4 py-3">
                <h3 className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
                    <History className="h-3.5 w-3.5" aria-hidden="true" />
                    History
                </h3>
                <div className="flex items-center gap-1">
                    {onClearHistory && savedSessions.length > 0 && (
                        <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            onClick={onClearHistory}
                            className="h-7 w-7 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
                            title="Clear all chat history"
                            aria-label="Clear all chat history"
                        >
                            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </Button>
                    )}
                    {onNewChat && (
                        <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            onClick={onNewChat}
                            className="h-7 w-7 text-muted-foreground hover:bg-accent hover:text-primary"
                            title="New chat"
                            aria-label="New chat"
                        >
                            <PlusCircle className="h-3.5 w-3.5" aria-hidden="true" />
                        </Button>
                    )}
                    {isCompactViewport && (
                        <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            onClick={() => setShowHistory(false)}
                            className="h-7 w-7 text-muted-foreground"
                            aria-label="Close history drawer"
                        >
                            <X className="h-4 w-4" aria-hidden="true" />
                        </Button>
                    )}
                </div>
            </div>
            <div className="flex-1 space-y-1 overflow-y-auto p-2.5">
                <div className="px-2 py-1 text-xs font-medium text-muted-foreground">
                    Sessions
                </div>

                {savedSessions.length === 0 ? (
                    <div className="p-4 text-center text-xs text-muted-foreground">
                        No saved sessions yet.
                    </div>
                ) : (
                    savedSessions.map((session) => {
                        const isActive = session.id === currentSessionId;
                        return (
                            <div
                                key={session.id}
                                className={`group flex items-center gap-1 rounded-lg border p-1 transition-colors ${isActive
                                    ? "border-primary/30 bg-primary/10"
                                    : "border-transparent hover:border-border/60 hover:bg-muted/50"
                                    }`}
                            >
                                <button
                                    type="button"
                                    onClick={() => {
                                        onLoadSession?.(session);
                                        if (isCompactViewport) setShowHistory(false);
                                    }}
                                    aria-label={`Load chat session: ${session.title || session.id}`}
                                    aria-current={isActive ? "true" : undefined}
                                    className="flex min-w-0 flex-1 items-center gap-2.5 rounded-md px-2 py-1.5 text-left"
                                >
                                    <MessageSquare className={`h-3.5 w-3.5 shrink-0 ${isActive ? "text-primary" : "text-muted-foreground"}`} aria-hidden="true" />
                                    <div className="min-w-0">
                                        <div className={`truncate text-sm ${isActive ? "font-semibold text-primary" : "font-medium text-foreground/85"}`}>
                                            {session.title}
                                        </div>
                                        <div className="mt-0.5 font-mono text-[11px] text-muted-foreground">
                                            {new Date(session.createdAt).toLocaleDateString()}
                                        </div>
                                    </div>
                                </button>
                                <Button
                                    type="button"
                                    variant="ghost"
                                    size="icon"
                                    aria-label={`Delete chat session: ${session.title || session.id}`}
                                    title={`Delete ${session.title || "chat session"}`}
                                    className={`h-7 w-7 shrink-0 transition-opacity hover:bg-destructive/10 hover:text-destructive ${isActive ? "opacity-80 text-primary/70" : "opacity-60 group-hover:opacity-100 group-focus-within:opacity-100"}`}
                                    onClick={() => onDeleteSession?.(session.id)}
                                >
                                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                </Button>
                            </div>
                        );
                    })
                )}
            </div>
        </div>
    );

    const sourcesSidebarContent = (
        <div className="relative flex h-full flex-col bg-sidebar">
            <div className="flex items-center justify-between border-b border-border/60 px-4 py-3">
                <h3 className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
                    <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                    Evidence
                </h3>
                <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    onClick={() => setShowSources(false)}
                    aria-label="Hide sources panel"
                    className="h-7 w-7"
                >
                    {isCompactViewport ? <X className="h-4 w-4" aria-hidden="true" /> : <PanelRightClose className="h-3.5 w-3.5" aria-hidden="true" />}
                </Button>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-4">
                <WhyAnswerPanel
                    queryResult={queryResult}
                    sources={sourcesForDisplay}
                    queryMode={queryMode}
                    isQuerying={isQuerying}
                    activeStage={activeStage}
                    progress={progress}
                    onInspectClaimSource={handleInspectClaimSource}
                />

                {isQuerying && (
                    <div className="rounded-lg border border-border/70 bg-card p-3.5">
                        <div className="mb-2.5 flex items-center justify-between text-xs">
                            <span className="font-medium text-foreground">Pipeline</span>
                            <span className="rounded-full bg-primary/10 px-2 py-0.5 font-mono text-[11px] text-primary">
                                {activeStage || "Running"}
                            </span>
                        </div>
                        <div className="space-y-1.5">
                            {liveStages.map((stage) => {
                                const isActive = activeStage === stage.name || progress?.stage === stage.name;
                                const isDone = completedStages.has(stage.name);
                                return (
                                    <div key={stage.name} className="flex items-center justify-between text-xs">
                                        <div className={`flex items-center gap-2 ${isActive ? "font-medium text-primary" : isDone ? "text-foreground/85" : "text-muted-foreground"}`}>
                                            {isActive ? (
                                                <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                                            ) : isDone ? (
                                                <CheckCircle2 className="h-3 w-3 text-primary" aria-hidden="true" />
                                            ) : (
                                                <span className="mr-1 ml-0.5 h-1.5 w-1.5 rounded-full bg-muted-foreground/30" aria-hidden="true" />
                                            )}
                                            {stage.label}
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    </div>
                )}

                {showSourcesSkeleton ? (
                    <div className="space-y-3">
                        <Skeleton className="h-20 w-full" />
                        <Skeleton className="h-20 w-full" />
                    </div>
                ) : !hasSources ? (
                    <Empty className="min-h-[160px]">
                        <EmptyHeader>
                            <EmptyMedia>
                                <FileSearch data-icon="inline-start" />
                            </EmptyMedia>
                            <EmptyTitle>No sources yet</EmptyTitle>
                            <EmptyDescription>
                                Ask a question to inspect cited passages, scores, and trust status here.
                            </EmptyDescription>
                        </EmptyHeader>
                    </Empty>
                ) : (
                    <SourcesList
                        sources={sourcesForDisplay}
                        highlightedSourceId={highlightedSourceId}
                        onSourceClick={(s, trigger) => openSourcePreview(s, trigger)}
                    />
                )}

                {!isQuerying && queryResult?.confidence && (
                    <div className="pt-1">
                        <ConfidenceIndicator
                            confidence={queryResult.confidence.overall}
                            factors={queryResult.confidence.factors}
                            hallucinationPass={queryResult.confidence.hallucination_pass}
                            evidenceContractPass={queryResult.confidence.evidence_contract_pass}
                            cappedBy={queryResult.confidence.capped_by}
                            uncapped={queryResult.confidence.uncapped}
                            reason={queryResult.confidence.reason}
                        />
                    </div>
                )}
            </div>

            {selectedSourcePreview && (
                <SourceDetailPanel
                    preview={selectedSourcePreview}
                    onClose={closeSourcePreview}
                    onFetchDocumentSpan={onFetchDocumentSpan}
                />
            )}
        </div>
    );

    const scopeSummary =
        selectedDocumentIds.length === 0 || allSelected
            ? `All docs (${documents.length})`
            : `${selectedDocumentIds.length} of ${documents.length} docs`;

    return (
        <TooltipProvider>
            <div className="flex h-full flex-col overflow-hidden p-3 sm:p-5">
                <div
                    className="relative grid min-h-0 flex-1 gap-0 overflow-hidden rounded-xl border border-border/70 bg-background transition-[grid-template-columns] duration-200 ease-[var(--ease-drawer)]"
                    style={{ gridTemplateColumns: gridTemplate }}
                >
                    {!isCompactViewport && (
                        <div className={`h-full overflow-hidden border-r border-border/60 transition-opacity duration-150 ${!showHistory && "invisible w-0 border-none opacity-0"}`}>
                            {historySidebarContent}
                        </div>
                    )}

                    {/* Center Desk */}
                    <div className="relative flex h-full min-w-0 flex-col overflow-hidden bg-background">
                        {/* Sticky Top Controls Toolbar */}
                        <div className="flex-none border-b border-border/60 bg-card/85 px-3 py-2.5 sm:px-4">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex flex-wrap items-center gap-2">
                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="icon"
                                        onClick={() => setShowHistory(v => !v)}
                                        aria-label={showHistory ? "Hide chat history sidebar" : "Show chat history sidebar"}
                                        className="h-8 w-8 text-muted-foreground hover:text-foreground"
                                    >
                                        {showHistory ? <PanelLeftClose className="h-4 w-4" aria-hidden="true" /> : <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />}
                                    </Button>

                                    <QueryModeToggle
                                        mode={queryMode}
                                        onChange={onQueryModeChange ?? (() => undefined)}
                                        disabled={isQuerying || !onQueryModeChange}
                                    />

                                    <PresetSelector
                                        value={preset}
                                        onChange={onPresetChange ?? (() => undefined)}
                                        disabled={isQuerying || !onPresetChange}
                                        compact
                                    />
                                </div>

                                <div className="flex items-center gap-1.5">
                                    <Button
                                        type="button"
                                        variant={selectedDocumentIds.length > 0 && !allSelected ? "secondary" : "outline"}
                                        size="sm"
                                        onClick={() => setShowScopeTray(v => !v)}
                                        aria-expanded={showScopeTray}
                                        className="h-8 gap-1.5 px-2.5 text-xs"
                                    >
                                        <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                                        <span className="font-mono">{scopeSummary}</span>
                                    </Button>

                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="icon"
                                        onClick={() => setShowSources(v => !v)}
                                        aria-label={showSources ? "Hide sources panel" : "Show sources panel"}
                                        className="h-8 w-8 text-muted-foreground hover:text-foreground"
                                    >
                                        {showSources ? <PanelRightClose className="h-4 w-4" aria-hidden="true" /> : <PanelRightOpen className="h-4 w-4" aria-hidden="true" />}
                                    </Button>
                                </div>
                            </div>

                            {showScopeTray && (
                                <div className="mt-2.5 border-t border-border/50 pt-2.5">
                                    <div className="flex items-center justify-between gap-4">
                                        <p className="text-xs text-muted-foreground">
                                            {selectedDocumentIds.length === 0 || allSelected
                                                ? "Searching all indexed documents."
                                                : `Restricting search to ${selectedDocumentIds.length} selected document${selectedDocumentIds.length === 1 ? "" : "s"}.`}
                                        </p>
                                        <button
                                            type="button"
                                            onClick={toggleAll}
                                            className="text-xs font-medium text-primary hover:text-foreground"
                                        >
                                            {selectedDocumentIds.length === 0 ? "Select specific" : "Use all"}
                                        </button>
                                    </div>
                                    {documents.length > 0 && (
                                        <div className="mt-2 grid max-h-36 gap-1.5 overflow-y-auto sm:grid-cols-2">
                                            {documents.map(doc => {
                                                const checked = selectedDocumentIds.includes(doc.id);
                                                return (
                                                    <label
                                                        key={doc.id}
                                                        className={`flex cursor-pointer items-center gap-2 rounded-md border px-2.5 py-1.5 text-xs transition-colors ${checked
                                                            ? "border-primary/40 bg-primary/10 text-foreground"
                                                            : "border-border/60 bg-background text-muted-foreground hover:text-foreground"
                                                            }`}
                                                    >
                                                        <input
                                                            type="checkbox"
                                                            checked={checked}
                                                            onChange={() => toggleDoc(doc.id)}
                                                            className="h-3.5 w-3.5 rounded accent-primary"
                                                        />
                                                        <span className="truncate">{doc.title}</span>
                                                    </label>
                                                );
                                            })}
                                        </div>
                                    )}
                                </div>
                            )}
                        </div>

                        {/* Conversation Stream */}
                        <div
                            ref={streamContainerRef}
                            onScroll={handleStreamScroll}
                            className="relative flex-1 overflow-y-auto px-4 py-6 sm:px-6"
                        >
                            <div className="mx-auto flex max-w-3xl flex-col gap-5">
                                {(missingDocs || missingProvider) && (
                                    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border/70 bg-muted/25 px-4 py-3 text-xs text-muted-foreground">
                                        <div className="flex flex-wrap items-center gap-3">
                                            <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
                                                <ShieldCheck className="h-4 w-4 text-primary" aria-hidden="true" />
                                                Before you ask
                                            </span>
                                            {missingDocs && (
                                                <button
                                                    type="button"
                                                    onClick={() => onOpenTab?.("documents")}
                                                    className="inline-flex items-center gap-1.5 rounded-md border border-border/70 bg-card px-2.5 py-1 font-medium text-foreground transition-colors hover:border-primary/40 hover:text-primary"
                                                >
                                                    <UploadCloud className="h-3.5 w-3.5" aria-hidden="true" />
                                                    Add documents in the Documents tab
                                                </button>
                                            )}
                                            {missingProvider && (
                                                <button
                                                    type="button"
                                                    onClick={() => onOpenTab?.("config")}
                                                    className="inline-flex items-center gap-1.5 rounded-md border border-border/70 bg-card px-2.5 py-1 font-medium text-foreground transition-colors hover:border-primary/40 hover:text-primary"
                                                >
                                                    Select a model in Configuration
                                                </button>
                                            )}
                                        </div>
                                    </div>
                                )}

                                {!hasAnswer && history.length === 0 && !isQuerying && (
                                    <div className="mx-auto flex min-h-[42vh] w-full max-w-2xl flex-col justify-center space-y-7 py-6">
                                        <div className="space-y-2.5">
                                            <p className="font-mono text-xs text-muted-foreground">
                                                {selectedDocumentIds.length || documents.length} documents in scope
                                            </p>
                                            <h2 className="font-editorial text-3xl font-medium tracking-tight text-foreground sm:text-4xl">
                                                Ask your documents.
                                            </h2>
                                            <p className="max-w-xl text-sm leading-relaxed text-muted-foreground">
                                                Every claim links back to a source passage. Click any numbered citation to read the exact excerpt in place.
                                            </p>
                                        </div>

                                        <div className="grid w-full gap-2.5 sm:grid-cols-2">
                                            {[
                                                {
                                                    title: "Summarize key architecture",
                                                    desc: "Summarize the main components and how they connect across these files.",
                                                    icon: Box,
                                                },
                                                {
                                                    title: "Check open risks",
                                                    desc: "Find any single points of failure, caveats, or open risks mentioned in the documents.",
                                                    icon: AlertTriangle,
                                                },
                                                {
                                                    title: "List dates and deadlines",
                                                    desc: "Pull every date, retention window, and milestone listed in the indexed files.",
                                                    icon: Activity,
                                                },
                                                {
                                                    title: "Spot conflicting numbers",
                                                    desc: "Check whether any two documents disagree on dates, limits, or figures.",
                                                    icon: Scale,
                                                },
                                            ].map((suggestion, i) => (
                                                <button
                                                    type="button"
                                                    key={i}
                                                    onClick={() => {
                                                        setQuestion(suggestion.desc);
                                                        requestAnimationFrame(() => textareaRef.current?.focus());
                                                    }}
                                                    className="group flex flex-col items-start gap-2 rounded-lg border border-border/70 bg-card p-4 text-left transition-[color,background-color,border-color,transform] duration-150 ease-[var(--ease-out)] hover:border-primary/40 hover:bg-muted/35 active:scale-[0.98]"
                                                >
                                                    <div className="flex w-full items-center justify-between gap-2">
                                                        <div className="flex items-center gap-2 text-sm font-medium text-foreground">
                                                            <suggestion.icon className="h-4 w-4 text-muted-foreground transition-colors group-hover:text-primary" aria-hidden="true" />
                                                            {suggestion.title}
                                                        </div>
                                                        <ArrowRight className="h-3.5 w-3.5 text-muted-foreground opacity-50 transition-opacity group-hover:text-primary group-hover:opacity-100" aria-hidden="true" />
                                                    </div>
                                                    <p className="line-clamp-2 text-xs leading-relaxed text-muted-foreground">
                                                        {suggestion.desc}
                                                    </p>
                                                </button>
                                            ))}
                                        </div>
                                    </div>
                                )}

                                {history.map((turn, idx) => {
                                    const isLastAssistant = turn.role === "assistant" && idx === history.length - 1;
                                    const lastUserMessage = [...history.slice(0, idx)].reverse().find(m => m.role === "user");
                                    return (
                                        <HistoryItem
                                            key={idx}
                                            role={turn.role}
                                            content={turn.content}
                                            sources={isLastAssistant ? sourcesForDisplay : undefined}
                                            notSent={turn.not_sent}
                                            historyNotSent={turn.history_not_sent}
                                            onCitationClick={handleCitationClick}
                                            onRegenerate={isLastAssistant && !isQuerying && lastUserMessage ? () => {
                                                handleAsk(lastUserMessage.content, true);
                                            } : undefined}
                                            onRetryInterrupted={!isQuerying && lastUserMessage ? () => {
                                                handleAsk(lastUserMessage.content, true);
                                            } : undefined}
                                        />
                                    );
                                })}

                                {/* Streaming partial answer */}
                                {isQuerying && queryResult?.answer && (
                                    <div aria-live="polite" aria-atomic="false">
                                        <HistoryItem
                                            role="assistant"
                                            content={queryResult.answer}
                                            sources={sourcesForDisplay}
                                            onCitationClick={handleCitationClick}
                                        />
                                    </div>
                                )}

                                {!isQuerying && lastQueryError && lastFailedQuestion && (
                                    <Alert variant="destructive">
                                        <AlertTriangle data-icon="inline-start" />
                                        <AlertTitle>Answer interrupted</AlertTitle>
                                        <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
                                            <span>{lastQueryError}</span>
                                            <Button
                                                type="button"
                                                variant="outline"
                                                size="sm"
                                                onClick={() => handleAsk(lastFailedQuestion, true)}
                                            >
                                                <RefreshCw className="h-3.5 w-3.5" data-icon="inline-start" />
                                                Retry
                                            </Button>
                                        </AlertDescription>
                                    </Alert>
                                )}

                                {!isQuerying && queryResult && hasConflicts && (
                                    <ConflictCallout
                                        conflicts={conflicts}
                                        stepHasConflicts={stepHasConflicts}
                                        stepConflictCount={stepConflictCount}
                                        answerKey={queryResult.trace_id || queryResult.answer.slice(0, 48)}
                                        onInspectSource={inspectByTarget}
                                    />
                                )}

                                {!isQuerying && queryResult && (piiRedacted || withheldSources.length > 0 || flaggedSources.length > 0) && (
                                    <div className="space-y-3">
                                        {piiRedacted && <RedactionNote />}
                                        <WithheldSourcesNotice sources={withheldSources} onSetTrust={onSetDocumentTrust} actionNote={trustActionNote} />
                                        <FlaggedSourcesNote sources={flaggedSources} />
                                    </div>
                                )}

                                {!isQuerying && queryResult && !hasSources && (
                                    <Alert variant="warning">
                                        <AlertTriangle data-icon="inline-start" />
                                        <AlertTitle>No cited evidence returned</AlertTitle>
                                        <AlertDescription>
                                            The answer did not include source evidence. Try a narrower question, select specific documents, or add files to the corpus.
                                        </AlertDescription>
                                    </Alert>
                                )}

                                {!isQuerying && queryResult?.confidence?.overall !== undefined && queryResult.confidence.overall < 0.5 && hasSources && (
                                    <Alert variant="warning">
                                        <ShieldCheck data-icon="inline-start" />
                                        <AlertTitle>Low confidence answer</AlertTitle>
                                        <AlertDescription>
                                            Evidence was found, but confidence is below the review threshold. Check the cited passages before relying on this answer.
                                        </AlertDescription>
                                    </Alert>
                                )}

                                {/* Shaped skeleton while waiting for first token */}
                                {isQuerying && !queryResult?.answer && (
                                    <div className="mt-2 flex items-start gap-3">
                                        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-primary/20 bg-primary/10 text-primary">
                                            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                                        </div>
                                        <div className="flex flex-1 flex-col gap-2.5 rounded-xl rounded-tl-sm border border-border/70 bg-card p-4">
                                            <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
                                                <span className="font-medium text-foreground">
                                                    {progress?.message || formatStageLabel(activeStage) || "Searching documents..."}
                                                </span>
                                                {progress?.elapsed_ms ? (
                                                    <span className="font-mono tabular-nums">
                                                        {(progress.elapsed_ms / 1000).toFixed(1)}s
                                                    </span>
                                                ) : null}
                                            </div>
                                            <div className="space-y-2">
                                                <Skeleton className="h-3.5 w-11/12" />
                                                <Skeleton className="h-3.5 w-4/5" />
                                                <Skeleton className="h-3.5 w-2/3" />
                                            </div>
                                            {progress?.detail && (
                                                <p className="text-xs text-muted-foreground">{progress.detail}</p>
                                            )}
                                            {typeof progress?.progress === "number" && progress.progress > 0 && (
                                                <ProgressIndicator value={Math.round(progress.progress * 100)} />
                                            )}
                                        </div>
                                    </div>
                                )}

                                <div ref={scrollRef} className="h-4 w-full" />
                            </div>
                        </div>

                        {showJumpToLatest && (
                            <div className="pointer-events-none relative z-20 flex justify-center">
                                <button
                                    type="button"
                                    onClick={jumpToLatest}
                                    className="pointer-events-auto -mt-10 mb-2 inline-flex items-center gap-1.5 rounded-full border border-border bg-card px-3 py-1 text-xs font-medium text-foreground shadow-sm transition-colors hover:border-primary/40 hover:text-primary"
                                >
                                    <ArrowDown className="size-3.5" aria-hidden="true" />
                                    Jump to latest
                                </button>
                            </div>
                        )}

                        {/* Composer */}
                        <div className="flex-none border-t border-border/60 bg-card/60 px-4 py-3.5">
                            <div className="mx-auto max-w-3xl">
                                <div className="flex flex-col rounded-xl border border-border/80 bg-card transition-colors focus-within:border-primary/70 focus-within:ring-2 focus-within:ring-ring/25">
                                    <textarea
                                        ref={textareaRef}
                                        rows={1}
                                        aria-label="Ask a grounded question"
                                        value={question}
                                        onChange={e => setQuestion(e.target.value)}
                                        onKeyDown={e => {
                                            if (e.key === "Enter" && !e.shiftKey) {
                                                e.preventDefault();
                                                if (!isQuerying) handleAsk();
                                            }
                                        }}
                                        placeholder="Ask a question across your documents... (Cmd/Ctrl+K to focus)"
                                        className="composer-textarea no-scrollbar max-h-[200px] min-h-[44px] w-full resize-none rounded-t-xl border-0 bg-transparent px-4 pt-3 pb-1.5 text-sm leading-relaxed text-foreground focus-visible:outline-none focus-visible:ring-0 placeholder:text-muted-foreground/70"
                                    />
                                    <div className="flex items-center justify-between gap-2 px-3 pb-2.5 pt-1">
                                        <div className="min-w-0">
                                            {question.length > 7500 && (
                                                <span
                                                    data-testid="composer-char-counter"
                                                    className={`font-mono text-[11px] tabular-nums ${
                                                        question.length > 10000
                                                            ? "font-medium text-destructive"
                                                            : question.length > 9000
                                                                ? "text-warning"
                                                                : "text-muted-foreground"
                                                    }`}
                                                >
                                                    {question.length.toLocaleString()} / 10,000
                                                </span>
                                            )}
                                        </div>
                                        <div className="flex shrink-0 items-center gap-1.5">
                                            {isQuerying && onCancel && (
                                                <Button
                                                    type="button"
                                                    size="sm"
                                                    variant="ghost"
                                                    onClick={onCancel}
                                                    className="h-8 gap-1.5 px-2.5 text-xs text-destructive hover:bg-destructive/10 hover:text-destructive"
                                                >
                                                    <XCircle className="h-3.5 w-3.5" data-icon="inline-start" />
                                                    Cancel
                                                </Button>
                                            )}
                                            <Button
                                                type="button"
                                                aria-label={isQuerying ? "Query running" : "Ask grounded question"}
                                                size="icon"
                                                disabled={isQuerying || !question.trim()}
                                                onClick={() => handleAsk()}
                                                className={`h-8 w-8 ${question.trim() ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground"}`}
                                            >
                                                {isQuerying ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
                                            </Button>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>

                    {!isCompactViewport && (
                        <div className={`relative h-full overflow-hidden border-l border-border/60 transition-opacity duration-150 ${!(showSources && layoutHasSources) && "invisible w-0 border-none opacity-0"}`}>
                            {sourcesSidebarContent}
                        </div>
                    )}

                    {/* Mobile/Tablet Slide-Over Drawers */}
                    {isCompactViewport && (showHistory || showSources) && (
                        <div className="fixed inset-0 z-50 flex">
                            <button
                                type="button"
                                aria-label="Close panel"
                                className="fixed inset-0 cursor-default border-0 bg-foreground/20 p-0 backdrop-blur-[1px]"
                                onClick={() => {
                                    setShowHistory(false);
                                    setShowSources(false);
                                }}
                            />
                            {showHistory && (
                                <aside
                                    aria-label="Chat history"
                                    className="drawer-surface relative z-10 h-full w-72 max-w-[85vw] border-r border-border bg-sidebar shadow-xl"
                                >
                                    {historySidebarContent}
                                </aside>
                            )}
                            {showSources && (
                                <aside
                                    aria-label="Evidence panel"
                                    className="drawer-surface relative z-10 ml-auto h-full w-80 max-w-[90vw] border-l border-border bg-sidebar shadow-xl"
                                >
                                    {sourcesSidebarContent}
                                </aside>
                            )}
                        </div>
                    )}
                </div>
            </div>
        </TooltipProvider>
    );
}
