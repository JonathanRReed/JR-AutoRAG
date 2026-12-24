import React, { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { TrustLevel } from "@/types";
import { TrustLabel } from "./TrustLabel";

export type CitationSource = {
    id: string;
    document_id?: string;
    source_document_ids?: string[];
    chunk_id?: string;
    title: string;
    snippet_preview?: string;
    citation_number?: number;
    score?: number;
    trust_level?: TrustLevel;
    start_char?: number;
    end_char?: number;
};

export type AnswerProps = {
    content: string;
    sources?: CitationSource[];
    onCitationClick?: (id: string, trigger?: HTMLElement | null) => void;
};

/** Where a link leads, when it leaves the console. The words of a link can claim anything. */
function outsideSite(href?: string): string | null {
    if (!href || !/^([a-z][a-z0-9+.-]*:|\/\/)/i.test(href)) return null;
    try {
        const address = new URL(href, "https://relative.invalid");
        return address.host || address.pathname;
    } catch {
        return href;
    }
}

export default function AnswerMarkdown({ content, sources = [], onCitationClick }: AnswerProps) {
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
                    a: ({ node, children, ...props }) => {
                        const site = outsideSite(props.href);
                        const words = node?.children.map(child => child.type === "text" ? child.value : "").join("");
                        return (
                            <a {...props} title={site ? props.href : undefined} className="text-primary underline-offset-4 hover:underline" target="_blank" rel="noopener noreferrer">
                                {children}
                                {site && words !== props.href && <span className="text-muted-foreground"> ({site})</span>}
                            </a>
                        );
                    },
                    // Answers never load pictures. An address in an answer is not ours to fetch.
                    img: ({ alt }) => <span className="text-muted-foreground">[Picture not loaded{alt ? `: ${alt}` : ""}]</span>,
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
}
