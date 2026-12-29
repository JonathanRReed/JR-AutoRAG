import { useEffect, useState } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { InlineHint } from "@/components/ui/shared";
import { Boxes, ChevronDown, GitMerge, Layers3, Package, Sliders, ShieldCheck, Loader2, Binary } from "lucide-react";
import type { FallbackConfig, ModelState, ModelStatus, RetrievalDefaults, SubsystemBackendConfig } from "@/types";

interface AdvancedRAGSettingsProps {
    retrieval: RetrievalDefaults | undefined;
    backends: Record<string, SubsystemBackendConfig> | undefined;
    fallbacks: Record<string, FallbackConfig> | undefined;
    updateBackend: (subsystem: string, patch: Partial<SubsystemBackendConfig>) => void;
    updateRetrieval: (field: keyof RetrievalDefaults, value: string | number | boolean) => void;
    onSave: () => Promise<boolean> | boolean | void;
    isSaving: boolean;
    modelStatus: ModelStatus;
    isCheckingModels: boolean;
    modelActionMessage: string;
    onRefreshModelStatus: () => void;
    onDownloadEmbedding: () => void;
    onDownloadReranker: () => void;
    onDeleteEmbedding: () => void;
    onDeleteReranker: () => void;
    isDownloadingEmbedding: boolean;
    isDownloadingReranker: boolean;
}

const MODEL_STATES: Record<ModelState, string> = {
    installed: "ready",
    missing: "not downloaded",
    needs_extra: "needs the optional PyTorch packages",
    unavailable: "needs ONNX Runtime",
    error: "could not be checked",
    unknown: "not checked yet",
};

const modelState = (status: ModelState) => MODEL_STATES[status] ?? "not checked yet";

export function AdvancedRAGSettings({
    retrieval,
    backends,
    fallbacks,
    updateBackend,
    updateRetrieval,
    onSave,
    isSaving,
    modelStatus,
    isCheckingModels,
    modelActionMessage,
    onRefreshModelStatus,
    onDownloadEmbedding,
    onDownloadReranker,
    onDeleteEmbedding,
    onDeleteReranker,
    isDownloadingEmbedding,
    isDownloadingReranker,
}: AdvancedRAGSettingsProps) {
    const [isExpanded, setIsExpanded] = useState(false);
    const [limitInput, setLimitInput] = useState<string>();
    const limit = limitInput ?? String(retrieval?.answer_time_limit_seconds ?? 120);
    const validLimit = limitInput === undefined;
    const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false);

    useEffect(() => {
        setLimitInput(undefined);
        setHasUnsavedChanges(false);
    }, [retrieval?.preset_id]);

    const chunkSizeOptions = [100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 800, 1000];
    const overlapOptions = [0, 50, 100, 150, 200];
    const targetTokenOptions = [800, 1000, 1200, 1500, 1800, 2000, 2400, 3000, 3600];
    const maxContextOptions = [2048, 3072, 4096, 6144, 8192, 12288];
    const coverageOptions = [0.5, 0.6, 0.7, 0.8, 0.9];
    const topNOptions = [3, 5, 8, 10, 12, 15, 20];
    const denseKOptions = [5, 10, 15, 20, 30, 40, 50];
    const sparseKOptions = [10, 20, 30, 40, 60, 80, 100];
    const rerankPoolOptions = [10, 20, 30, 40, 50, 60, 80, 100];
    const langExtractProfiles = ["generic_entities_v1", "compliance_risk_v1", "contract_terms_v1"];
    const langExtractTimeouts = [10, 15, 20, 30, 45, 60];
    const langExtractMaxChars = [4000, 8000, 12000, 16000, 24000];
    const langExtractMaxFacts = [50, 100, 150, 200, 300, 500];
    const embeddingModels = [
        // Light models: int8 on ONNX Runtime, no PyTorch.
        "hotchpotch/bekko-embedding-v1-a8m",
        "hotchpotch/bekko-embedding-v1-a25m",
        "ibm-granite/granite-embedding-97m-multilingual-r2",
        // These need the optional ML packages (bun run api:sync:ml).
        "google/embeddinggemma-2",
        "microsoft/harrier-oss-v1-0.6b",
        "Qwen/Qwen3-Embedding-4B",
        "BAAI/bge-base-en-v1.5",
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-small-en-v1.5",
        "intfloat/e5-base-v2",
        "intfloat/e5-large-v2",
        "intfloat/e5-small-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "thenlper/gte-base",
        "thenlper/gte-large",
        "BAAI/bge-m3",
    ];
    const rerankerModels = [
        // Light models: int8 on ONNX Runtime, no PyTorch. English only.
        "cross-encoder/ettin-reranker-17m-v1",
        "cross-encoder/ettin-reranker-32m-v1",
        "cross-encoder/ettin-reranker-68m-v1",
        // These need the optional ML packages (bun run api:sync:ml).
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "cross-encoder/ms-marco-TinyBERT-L-2-v2",
        "cross-encoder/ms-marco-electra-base",
        "BAAI/bge-reranker-base",
        "BAAI/bge-reranker-large",
        "mixedbread-ai/mxbai-rerank-base-v1",
    ];
    const retrievalBackends = [
        ["embedding", "Embedding Lane"],
        ["reranker", "Reranker Lane"],
        ["vector_store", "Vector Store"],
        ["sparse_index", "Sparse Index"],
        ["graph_store", "Graph Store"],
    ] as const;

    const handleRetrievalChange = (field: keyof RetrievalDefaults, value: string | number | boolean) => {
        setHasUnsavedChanges(true);
        updateRetrieval(field, value);
    };

    const handleBackendChange = (subsystem: string, patch: Partial<SubsystemBackendConfig>) => {
        setHasUnsavedChanges(true);
        updateBackend(subsystem, patch);
    };

    const activeSummary = [
        `Chunk ${retrieval?.chunk_size ?? 400}`,
        `Top ${retrieval?.top_n ?? 5}`,
        (retrieval?.use_reranking ?? true) ? "Rerank on" : "Rerank off",
        retrieval?.hybrid ? "Hybrid on" : "Dense only",
        retrieval?.raptor ? "RAPTOR" : null,
        retrieval?.graph ? "GraphRAG" : null,
        retrieval?.retrieval_mode === "binary" ? "Binary vectors" : null,
        retrieval?.bq_hybrid_shortlist ? "BQ shortlist" : null,
        retrieval?.fusion_mode === "cc_dbsf" ? "Fusion CC/DBSF" : null,
        retrieval?.thinking_outline_mode && retrieval.thinking_outline_mode !== "off"
            ? `Outline ${retrieval.thinking_outline_mode}`
            : null,
        retrieval?.datamark_unverified_evidence ? "Datamark on" : null,
        retrieval?.corpus_poisoning_guard && retrieval.corpus_poisoning_guard !== "flag"
            ? `Poison guard ${retrieval.corpus_poisoning_guard === "dedupe_cluster" ? "dedupe" : "off"}`
            : null,
    ].filter(Boolean) as string[];

    return (
        <Card className="overflow-hidden border-border/70">
            <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-4">
                    <CardTitle className="flex items-center gap-2 text-foreground">
                        <Sliders className="size-4 text-primary" aria-hidden="true" />
                        <span className="font-editorial text-lg font-medium">Retrieval and model tuning</span>
                        {hasUnsavedChanges && (
                            <span className="rounded-full bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary">
                                Unsaved changes
                            </span>
                        )}
                    </CardTitle>
                    <button
                        type="button"
                        onClick={() => setIsExpanded((prev) => !prev)}
                        className="inline-flex items-center gap-2 rounded-md border border-border/80 bg-card px-3 py-1.5 text-xs font-medium text-foreground transition-colors hover:bg-muted/60"
                        aria-expanded={isExpanded}
                    >
                        {isExpanded ? "Hide settings" : "Edit settings"}
                        <ChevronDown className={`h-4 w-4 transition-transform duration-150 ${isExpanded ? "rotate-180" : ""}`} aria-hidden="true" />
                    </button>
                </div>
                <CardDescription className="text-muted-foreground">
                    Fine-tune chunking, embedding models, reranking, and optional retrieval stages.
                </CardDescription>
                <div className="mt-2 flex flex-wrap gap-1.5">
                    {activeSummary.map((item) => (
                        <span key={item} className="rounded-full border border-border/60 bg-background/80 px-2.5 py-0.5 font-mono text-xs text-muted-foreground">
                            {item}
                        </span>
                    ))}
                </div>
                <div className="mt-2 flex flex-wrap gap-2 text-xs text-muted-foreground">
                    <span className="inline-flex items-center gap-1.5 rounded-md bg-muted px-2.5 py-1">
                        <ShieldCheck className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
                        Embedding model: {modelState(modelStatus.embedding)}
                    </span>
                    <span className="inline-flex items-center gap-1.5 rounded-md bg-muted px-2.5 py-1">
                        <ShieldCheck className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
                        Reranker: {modelState(modelStatus.reranker)}
                    </span>
                    {isCheckingModels && (
                        <span className="inline-flex items-center gap-1.5 rounded-md bg-muted px-2.5 py-1">
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-muted-foreground" aria-hidden="true" />
                            Checking models...
                        </span>
                    )}
                </div>
            </CardHeader>
            {isExpanded && (
                <CardContent className="pt-6">
                    <div className="mb-4 flex flex-wrap gap-1.5">
                        <InlineHint label="Chunking" detail="Adjust segment size and overlap to balance recall and speed." />
                        <InlineHint label="Hybrid + rerank" detail="Combine dense and sparse search, then rerank for precision." />
                    </div>
                    <div className="grid grid-cols-1 gap-5">
                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="text-sm font-semibold text-foreground">Backend routing</h4>
                                <p className="text-xs text-muted-foreground">Control local-first retrieval backends and fallback chains.</p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-2">
                                {retrievalBackends.map(([key, label]) => {
                                    const backend = backends?.[key];
                                    const fallback = fallbacks?.[key];
                                    return (
                                        <div key={key} className="space-y-1.5">
                                            <Label htmlFor={`routing-${key}`} className="text-xs">{label}</Label>
                                            <Input
                                                id={`routing-${key}`}
                                                value={backend?.backend_id ?? ""}
                                                onChange={(e) => handleBackendChange(key, { backend_id: e.target.value, label: backend?.label ?? label })}
                                                className="font-mono text-xs"
                                            />
                                            <p className="text-xs text-muted-foreground">
                                                {backend?.capabilities?.mode ?? "local"} / fallback {fallback?.enabled ? "on" : "off"} / {fallback?.order?.[0] ?? "none"}
                                            </p>
                                        </div>
                                    );
                                })}
                            </div>
                        </section>

                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="text-sm font-semibold text-foreground">Chunking configuration</h4>
                                <p className="text-xs text-muted-foreground">Control how documents are split before indexing.</p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-3">
                                <div className="space-y-1.5">
                                    <Label htmlFor="chunkingStrategy" className="text-xs">Strategy</Label>
                                    <Select
                                        value={retrieval?.chunking_strategy ?? "fixed"}
                                        onValueChange={(value) => handleRetrievalChange("chunking_strategy", value)}
                                    >
                                        <SelectTrigger id="chunkingStrategy" className="h-9">
                                            <SelectValue placeholder="Select strategy" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="fixed">Fixed Char Length</SelectItem>
                                            <SelectItem value="semantic">Semantic (LLM-based)</SelectItem>
                                            <SelectItem value="recursive">Recursive Character</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="chunkSize" className="text-xs">Chunk Size</Label>
                                    <Select
                                        value={String(retrieval?.chunk_size ?? 400)}
                                        onValueChange={(value) => handleRetrievalChange("chunk_size", Number(value))}
                                    >
                                        <SelectTrigger id="chunkSize" className="h-9">
                                            <SelectValue placeholder="Select size" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {chunkSizeOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="chunkOverlap" className="text-xs">Overlap</Label>
                                    <Select
                                        value={String(retrieval?.chunk_overlap ?? 50)}
                                        onValueChange={(value) => handleRetrievalChange("chunk_overlap", Number(value))}
                                    >
                                        <SelectTrigger id="chunkOverlap" className="h-9">
                                            <SelectValue placeholder="Select overlap" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {overlapOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                            </div>
                        </section>

                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="text-sm font-semibold text-foreground">Models and reranking</h4>
                                <p className="text-xs text-muted-foreground">Pick the local embedding and cross-encoder reranker models.</p>
                            </div>
                            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                                <div className="space-y-1.5">
                                    <Label htmlFor="embeddingModel" className="text-xs">Dense Embedding Model</Label>
                                    <Select
                                        value={retrieval?.embedding_model ?? "google/embeddinggemma-2"}
                                        onValueChange={(value) => handleRetrievalChange("embedding_model", value)}
                                    >
                                        <SelectTrigger id="embeddingModel" className="h-9 max-w-full font-mono text-xs">
                                            <SelectValue placeholder="Select model" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {embeddingModels.map(model => (
                                                <SelectItem key={model} value={model} className="font-mono text-xs">
                                                    {model === "microsoft/harrier-oss-v1-0.6b"
                                                        ? "Harrier 0.6B (quality alternative)"
                                                        : model === "google/embeddinggemma-2"
                                                            ? "EmbeddingGemma 2 (recommended)"
                                                            : model === "Qwen/Qwen3-Embedding-4B"
                                                                ? "Qwen3 Embedding 4B (high memory)"
                                                                : model}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                    <p className="text-xs leading-relaxed text-muted-foreground">
                                        Each model has to be downloaded first. The light ones need nothing else, and the others also need the optional PyTorch packages. Switching models rebuilds the index, and Qwen3 4B needs significantly more RAM.
                                    </p>
                                    <p className="text-xs leading-relaxed text-muted-foreground">
                                        For a light setup, choose Bekko a8m with Ettin 32M. It needs much less memory than the default models and finds the right passage slightly less often.
                                    </p>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="rerankerModel" className="text-xs">Cross-Encoder Reranker</Label>
                                    <Select
                                        value={retrieval?.reranker_model ?? "cross-encoder/ms-marco-MiniLM-L-6-v2"}
                                        onValueChange={(value) => handleRetrievalChange("reranker_model", value)}
                                    >
                                        <SelectTrigger id="rerankerModel" className="h-9 max-w-full font-mono text-xs">
                                            <SelectValue placeholder="Select reranker" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {rerankerModels.map(model => (
                                                <SelectItem key={model} value={model} className="font-mono text-xs">
                                                    {model}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                    <p className="text-xs leading-relaxed text-muted-foreground">
                                        Reads the passages that search found once more and puts the best ones first. How many it reads is the Rerank Pool. Ettin 68M is the largest of the light rerankers and takes the longest. It was tested with a pool of 50.
                                    </p>
                                </div>
                            </div>
                            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                                <div className="space-y-1.5">
                                    <Label htmlFor="useReranking" className="text-xs">Reranking</Label>
                                    <Select
                                        value={(retrieval?.use_reranking ?? true) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("use_reranking", value === "on")}
                                    >
                                        <SelectTrigger id="useReranking" className="h-9 max-w-full">
                                            <SelectValue placeholder="Select mode" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="on">Enabled (higher precision)</SelectItem>
                                            <SelectItem value="off">Disabled (faster)</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-2">
                                    <Label className="text-xs">Model Assets</Label>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${modelStatus.embedding === "installed"
                                            ? "bg-primary/10 text-primary"
                                            : modelStatus.embedding === "error"
                                                ? "bg-destructive/15 text-destructive"
                                                : "bg-muted text-muted-foreground"
                                            }`}>
                                            Embedding: {modelState(modelStatus.embedding)}
                                        </span>
                                        <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${modelStatus.reranker === "installed"
                                            ? "bg-primary/10 text-primary"
                                            : modelStatus.reranker === "error"
                                                ? "bg-destructive/15 text-destructive"
                                                : "bg-muted text-muted-foreground"
                                            }`}>
                                            Reranker: {modelState(modelStatus.reranker)}
                                        </span>
                                        <button
                                            type="button"
                                            onClick={onRefreshModelStatus}
                                            className="text-xs font-medium text-muted-foreground hover:text-foreground"
                                            disabled={isCheckingModels}
                                        >
                                            {isCheckingModels ? "Checking..." : "Refresh"}
                                        </button>
                                    </div>
                                    {modelStatus.embedding_message && (
                                        <p className="text-xs text-muted-foreground">Embedding model: {modelStatus.embedding_message}</p>
                                    )}
                                    {modelStatus.reranker_message && (
                                        <p className="text-xs text-muted-foreground">Reranker: {modelStatus.reranker_message}</p>
                                    )}
                                    {modelActionMessage && (
                                        <p className="text-xs text-muted-foreground">{modelActionMessage}</p>
                                    )}
                                    <div className="flex flex-wrap gap-2">
                                        <Button
                                            type="button"
                                            variant="outline"
                                            size="sm"
                                            onClick={onDownloadEmbedding}
                                            disabled={isDownloadingEmbedding}
                                            className="h-8 text-xs"
                                        >
                                            {isDownloadingEmbedding ? "Downloading Embedding..." : "Download Embedding"}
                                        </Button>
                                        <Button
                                            type="button"
                                            variant="outline"
                                            size="sm"
                                            onClick={onDownloadReranker}
                                            disabled={isDownloadingReranker}
                                            className="h-8 text-xs"
                                        >
                                            {isDownloadingReranker ? "Downloading Reranker..." : "Download Reranker"}
                                        </Button>
                                        <Button
                                            type="button"
                                            variant="outline"
                                            size="sm"
                                            onClick={onDeleteEmbedding}
                                            className="h-8 text-xs"
                                        >
                                            Remove Embedding
                                        </Button>
                                        <Button
                                            type="button"
                                            variant="outline"
                                            size="sm"
                                            onClick={onDeleteReranker}
                                            className="h-8 text-xs"
                                        >
                                            Remove Reranker
                                        </Button>
                                    </div>
                                </div>
                            </div>
                        </section>

                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="text-sm font-semibold text-foreground">Retrieval budgets</h4>
                                <p className="text-xs text-muted-foreground">Tune candidate pool sizes, coverage target, and context limits.</p>
                            </div>
                            <div className="grid grid-cols-2 gap-4 lg:grid-cols-3 xl:grid-cols-4">
                                <div className="space-y-1.5">
                                    <Label htmlFor="targetTokens" className="text-xs text-muted-foreground">Target Tokens</Label>
                                    <Select
                                        value={String(retrieval?.target_tokens ?? 1600)}
                                        onValueChange={(value) => handleRetrievalChange("target_tokens", Number(value))}
                                    >
                                        <SelectTrigger id="targetTokens" className="h-9">
                                            <SelectValue placeholder="Select target" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {targetTokenOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="maxContextTokens" className="text-xs text-muted-foreground">Max Context</Label>
                                    <Select
                                        value={String(retrieval?.max_context_tokens ?? 4096)}
                                        onValueChange={(value) => handleRetrievalChange("max_context_tokens", Number(value))}
                                    >
                                        <SelectTrigger id="maxContextTokens" className="h-9">
                                            <SelectValue placeholder="Select max" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {maxContextOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="coverageTarget" className="text-xs text-muted-foreground">Coverage</Label>
                                    <Select
                                        value={String(retrieval?.coverage_target ?? 0.7)}
                                        onValueChange={(value) => handleRetrievalChange("coverage_target", Number(value))}
                                    >
                                        <SelectTrigger id="coverageTarget" className="h-9">
                                            <SelectValue placeholder="Select coverage" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {coverageOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="topN" className="text-xs text-muted-foreground">Top N</Label>
                                    <Select
                                        value={String(retrieval?.top_n ?? 5)}
                                        onValueChange={(value) => handleRetrievalChange("top_n", Number(value))}
                                    >
                                        <SelectTrigger id="topN" className="h-9">
                                            <SelectValue placeholder="Select top N" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {topNOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="denseK" className="text-xs text-muted-foreground">Dense K</Label>
                                    <Select
                                        value={String(retrieval?.dense_k ?? 5)}
                                        onValueChange={(value) => handleRetrievalChange("dense_k", Number(value))}
                                    >
                                        <SelectTrigger id="denseK" className="h-9">
                                            <SelectValue placeholder="Select dense K" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {denseKOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="sparseK" className="text-xs text-muted-foreground">Sparse K</Label>
                                    <Select
                                        value={String(retrieval?.sparse_k ?? 10)}
                                        onValueChange={(value) => handleRetrievalChange("sparse_k", Number(value))}
                                    >
                                        <SelectTrigger id="sparseK" className="h-9">
                                            <SelectValue placeholder="Select sparse K" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {sparseKOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="rerankPool" className="text-xs text-muted-foreground">Rerank Pool</Label>
                                    <Select
                                        value={String(retrieval?.rerank_pool ?? 20)}
                                        onValueChange={(value) => handleRetrievalChange("rerank_pool", Number(value))}
                                    >
                                        <SelectTrigger id="rerankPool" className="h-9">
                                            <SelectValue placeholder="Select rerank pool" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {rerankPoolOptions.map(option => (
                                                <SelectItem key={option} value={String(option)}>
                                                    {option}
                                                </SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                            </div>
                        </section>

                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="text-sm font-semibold text-foreground">Pipeline stages</h4>
                                <p className="text-xs text-muted-foreground">Turn optional retrieval and compression stages on or off.</p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-[minmax(0,240px)_minmax(0,1fr)] sm:items-center">
                                <div className="space-y-1.5">
                                    <Label htmlFor="plannerMode" className="text-xs">Planner Mode</Label>
                                    <Select
                                        value={retrieval?.planner_mode ?? "smart"}
                                        onValueChange={(value) => handleRetrievalChange("planner_mode", value)}
                                    >
                                        <SelectTrigger id="plannerMode" className="h-9">
                                            <SelectValue placeholder="Select mode" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="smart">Smart (LLM-assisted)</SelectItem>
                                            <SelectItem value="simple">Simple (fast)</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="answerTimeLimit" className="text-xs">Answer time limit in seconds (0 for no limit)</Label>
                                    <Input
                                        id="answerTimeLimit"
                                        type="number"
                                        min={0}
                                        max={3600}
                                        step={1}
                                        className="h-9"
                                        value={limit}
                                        aria-invalid={!validLimit}
                                        onChange={event => {
                                            const { value, valueAsNumber } = event.currentTarget;
                                            if (Number.isInteger(valueAsNumber) && (valueAsNumber === 0 ||
                                                (valueAsNumber >= 10 && valueAsNumber <= 3600))) {
                                                setLimitInput(undefined);
                                                handleRetrievalChange("answer_time_limit_seconds", valueAsNumber);
                                            } else {
                                                setLimitInput(value);
                                            }
                                        }}
                                    />
                                    {!validLimit && <p role="alert" className="text-xs">Enter 0 or 10 to 3600 whole seconds.</p>}
                                </div>
                                <p className="text-xs text-muted-foreground sm:col-span-2">
                                    Smart planner breaks multi-part questions into sub-queries. Simple planner skips that call for lower latency.
                                </p>
                            </div>
                            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                                {[
                                    { id: "hybrid", label: "Hybrid Search", icon: Layers3 },
                                    { id: "compression", label: "Compression", icon: Package },
                                    { id: "raptor", label: "RAPTOR", icon: Boxes },
                                    { id: "graph", label: "Knowledge Graph", icon: GitMerge },
                                ].map((feature) => (
                                    <div key={feature.id} className="space-y-2 rounded-lg border border-border/60 bg-card p-3">
                                        <div className="flex items-center gap-2">
                                            <feature.icon className="h-4 w-4 text-foreground" aria-hidden="true" />
                                            <span className="text-xs font-medium">{feature.label}</span>
                                        </div>
                                        <Select
                                            value={retrieval?.[feature.id as keyof RetrievalDefaults] ? "on" : "off"}
                                            onValueChange={(value) => handleRetrievalChange(feature.id as keyof RetrievalDefaults, value === "on")}
                                        >
                                            <SelectTrigger
                                                className="h-8 text-xs"
                                                aria-label={`${feature.label} setting`}
                                            >
                                                <SelectValue placeholder="Select mode" />
                                            </SelectTrigger>
                                            <SelectContent>
                                                <SelectItem value="on">Enabled</SelectItem>
                                                <SelectItem value="off">Disabled</SelectItem>
                                            </SelectContent>
                                        </Select>
                                    </div>
                                ))}
                            </div>
                        </section>

                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="flex items-center gap-2 text-sm font-semibold text-foreground">
                                    <Binary className="h-4 w-4 text-primary" aria-hidden="true" />
                                    Binary quantization
                                </h4>
                                <p className="text-xs text-muted-foreground">
                                    Store compact binary vectors for lower memory use and fast Hamming-distance search.
                                </p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                                <div className="space-y-1.5">
                                    <Label htmlFor="retrievalMode" className="text-xs">Retrieval Mode</Label>
                                    <Select
                                        value={retrieval?.retrieval_mode ?? "float32"}
                                        onValueChange={(value) => handleRetrievalChange("retrieval_mode", value)}
                                    >
                                        <SelectTrigger id="retrievalMode" className="h-9">
                                            <SelectValue placeholder="Select mode" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="float32">Float32 (Standard)</SelectItem>
                                            <SelectItem value="binary">Binary (32x smaller)</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqEnabled" className="text-xs">Binary Quantization</Label>
                                    <Select
                                        value={(retrieval?.bq_enabled ?? false) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("bq_enabled", value === "on")}
                                    >
                                        <SelectTrigger id="bqEnabled" className="h-9">
                                            <SelectValue placeholder="Select" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="on">Enabled</SelectItem>
                                            <SelectItem value="off">Disabled</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqNormalize" className="text-xs">Normalize Before Quantization</Label>
                                    <Select
                                        value={(retrieval?.bq_normalize ?? false) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("bq_normalize", value === "on")}
                                    >
                                        <SelectTrigger id="bqNormalize" className="h-9">
                                            <SelectValue placeholder="Select" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="on">L2 Normalize</SelectItem>
                                            <SelectItem value="off">No Normalization</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqHybridShortlist" className="text-xs">Binary Hybrid Shortlist</Label>
                                    <Select
                                        value={(retrieval?.bq_hybrid_shortlist ?? false) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("bq_hybrid_shortlist", value === "on")}
                                    >
                                        <SelectTrigger id="bqHybridShortlist" className="h-9">
                                            <SelectValue placeholder="Select" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="off">Off (default)</SelectItem>
                                            <SelectItem value="on">On</SelectItem>
                                        </SelectContent>
                                    </Select>
                                    <p className="text-[11px] leading-relaxed text-muted-foreground">
                                        Use binary Hamming search to shortlist candidates before hybrid fusion and rescoring.
                                    </p>
                                </div>
                            </div>
                            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqTwoStage" className="text-xs">Two-Stage Retrieval</Label>
                                    <Select
                                        value={(retrieval?.bq_two_stage ?? false) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("bq_two_stage", value === "on")}
                                    >
                                        <SelectTrigger id="bqTwoStage" className="h-9">
                                            <SelectValue placeholder="Select" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="on">Enabled (binary + rerank)</SelectItem>
                                            <SelectItem value="off">Disabled</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqStage1Candidates" className="text-xs">Stage 1 Candidates</Label>
                                    <Select
                                        value={String(retrieval?.bq_stage1_candidates ?? 50)}
                                        onValueChange={(value) => handleRetrievalChange("bq_stage1_candidates", Number(value))}
                                    >
                                        <SelectTrigger id="bqStage1Candidates" className="h-9">
                                            <SelectValue placeholder="Select" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {[20, 50, 100, 150, 200].map(n => (
                                                <SelectItem key={n} value={String(n)}>{n}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqFallback" className="text-xs">Fallback to Float32</Label>
                                    <Select
                                        value={(retrieval?.bq_fallback_enabled ?? true) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("bq_fallback_enabled", value === "on")}
                                    >
                                        <SelectTrigger id="bqFallback" className="h-9 max-w-full">
                                            <SelectValue placeholder="Select" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="on">Auto-fallback on low confidence</SelectItem>
                                            <SelectItem value="off">No fallback</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqFallbackThreshold" className="text-xs">Fallback Threshold</Label>
                                    <Select
                                        value={String(retrieval?.bq_fallback_threshold ?? 500)}
                                        onValueChange={(value) => handleRetrievalChange("bq_fallback_threshold", Number(value))}
                                    >
                                        <SelectTrigger id="bqFallbackThreshold" className="h-9">
                                            <SelectValue placeholder="Select" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {[200, 300, 400, 500, 600, 700, 800].map(n => (
                                                <SelectItem key={n} value={String(n)}>{n}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                                <div className="space-y-1.5">
                                    <Label htmlFor="bqRule" className="text-xs">Quantization Rule</Label>
                                    <Select
                                        value={retrieval?.bq_rule ?? "sign_threshold_0"}
                                        onValueChange={(value) => handleRetrievalChange("bq_rule", value)}
                                    >
                                        <SelectTrigger id="bqRule" className="h-9">
                                            <SelectValue placeholder="Select rule" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="sign_threshold_0">Sign threshold (&gt;= 0)</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="milvusIndexType" className="text-xs">Local Binary Index Type</Label>
                                    <Select
                                        value={retrieval?.milvus_index_type ?? "BIN_FLAT"}
                                        onValueChange={(value) => handleRetrievalChange("milvus_index_type", value)}
                                    >
                                        <SelectTrigger id="milvusIndexType" className="h-9">
                                            <SelectValue placeholder="Select index" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="BIN_FLAT">BIN_FLAT</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="milvusMetric" className="text-xs">Local Distance Metric</Label>
                                    <Select
                                        value={retrieval?.milvus_metric ?? "HAMMING"}
                                        onValueChange={(value) => handleRetrievalChange("milvus_metric", value)}
                                    >
                                        <SelectTrigger id="milvusMetric" className="h-9">
                                            <SelectValue placeholder="Select metric" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="HAMMING">HAMMING</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                            </div>

                            <div className="space-y-1.5">
                                <Label htmlFor="milvusCollection" className="text-xs">Collection Name</Label>
                                <Input
                                    id="milvusCollection"
                                    value={retrieval?.milvus_collection ?? "jr_autorag_chunks_bq"}
                                    onChange={(e) => handleRetrievalChange("milvus_collection", e.target.value)}
                                    placeholder="jr_autorag_chunks_bq"
                                    className="h-9 max-w-sm"
                                />
                            </div>

                            <details className="rounded-lg border border-border/60 bg-background/70 px-3.5 py-2.5">
                                <summary className="cursor-pointer text-xs font-medium text-muted-foreground hover:text-foreground">
                                    Legacy compatibility
                                </summary>
                                <p className="mt-2 text-xs text-muted-foreground">
                                    This release uses in-process NumPy Hamming search, so these old Milvus fields stay inactive and read-only.
                                </p>
                                <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                                    <div className="space-y-1">
                                        <Label htmlFor="milvusHost" className="text-xs">Legacy Host</Label>
                                        <Input id="milvusHost" disabled value={retrieval?.milvus_host ?? "localhost"} className="h-8 text-xs" />
                                    </div>
                                    <div className="space-y-1">
                                        <Label htmlFor="milvusPort" className="text-xs">Legacy Port</Label>
                                        <Input id="milvusPort" disabled type="number" value={String(retrieval?.milvus_port ?? 19530)} className="h-8 text-xs" />
                                    </div>
                                    <div className="space-y-1">
                                        <Label htmlFor="milvusNlist" className="text-xs">Legacy nlist</Label>
                                        <Input id="milvusNlist" disabled type="number" value={String(retrieval?.milvus_nlist ?? 128)} className="h-8 text-xs" />
                                    </div>
                                    <div className="space-y-1">
                                        <Label htmlFor="milvusNprobe" className="text-xs">Legacy nprobe</Label>
                                        <Input id="milvusNprobe" disabled type="number" value={String(retrieval?.milvus_nprobe ?? 16)} className="h-8 text-xs" />
                                    </div>
                                </div>
                            </details>
                        </section>

                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="text-sm font-semibold text-foreground">Ranking, outline, and evidence guards</h4>
                                <p className="text-xs text-muted-foreground">
                                    Adjust how hybrid scores merge, whether the model drafts a brief outline first, and how unverified or repeated passages are handled.
                                </p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-2">
                                <div className="space-y-1.5">
                                    <Label htmlFor="fusionMode" className="text-xs">Hybrid score fusion</Label>
                                    <Select
                                        value={retrieval?.fusion_mode ?? "rrf"}
                                        onValueChange={(value) => handleRetrievalChange("fusion_mode", value)}
                                    >
                                        <SelectTrigger id="fusionMode" className="h-9">
                                            <SelectValue placeholder="Select fusion mode" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="rrf">Reciprocal rank fusion (default)</SelectItem>
                                            <SelectItem value="cc_dbsf">Distribution-based score fusion (CC/DBSF)</SelectItem>
                                        </SelectContent>
                                    </Select>
                                    <p className="text-[11px] leading-relaxed text-muted-foreground">
                                        Combine dense and sparse rankings by rank order or normalized score distribution.
                                    </p>
                                </div>

                                <div className="space-y-1.5">
                                    <Label htmlFor="thinkingOutlineMode" className="text-xs">Thinking outline</Label>
                                    <Select
                                        value={retrieval?.thinking_outline_mode ?? "off"}
                                        onValueChange={(value) => handleRetrievalChange("thinking_outline_mode", value)}
                                    >
                                        <SelectTrigger id="thinkingOutlineMode" className="h-9">
                                            <SelectValue placeholder="Select outline mode" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="off">Off (default)</SelectItem>
                                            <SelectItem value="async">Async (background)</SelectItem>
                                            <SelectItem value="sync">Sync (before answer)</SelectItem>
                                        </SelectContent>
                                    </Select>
                                    <p className="text-[11px] leading-relaxed text-muted-foreground">
                                        Draft a short plan before writing the final answer. Async keeps first-token latency lower.
                                    </p>
                                </div>

                                <div className="space-y-1.5">
                                    <Label htmlFor="datamarkUnverified" className="text-xs">Mark unverified evidence</Label>
                                    <Select
                                        value={(retrieval?.datamark_unverified_evidence ?? false) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("datamark_unverified_evidence", value === "on")}
                                    >
                                        <SelectTrigger id="datamarkUnverified" className="h-9">
                                            <SelectValue placeholder="Select mode" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="off">Off (default)</SelectItem>
                                            <SelectItem value="on">On</SelectItem>
                                        </SelectContent>
                                    </Select>
                                    <p className="text-[11px] leading-relaxed text-muted-foreground">
                                        Tag passages from unverified documents so the model treats them strictly as quoted evidence.
                                    </p>
                                </div>

                                <div className="space-y-1.5">
                                    <Label htmlFor="corpusPoisoningGuard" className="text-xs">Corpus poisoning guard</Label>
                                    <Select
                                        value={retrieval?.corpus_poisoning_guard ?? "flag"}
                                        onValueChange={(value) => handleRetrievalChange("corpus_poisoning_guard", value)}
                                    >
                                        <SelectTrigger id="corpusPoisoningGuard" className="h-9">
                                            <SelectValue placeholder="Select guard" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="flag">Flag repeated claims (default)</SelectItem>
                                            <SelectItem value="dedupe_cluster">Deduplicate repeated clusters</SelectItem>
                                            <SelectItem value="off">Off</SelectItem>
                                        </SelectContent>
                                    </Select>
                                    <p className="text-[11px] leading-relaxed text-muted-foreground">
                                        Watch for near-duplicate passages trying to crowd the top results.
                                    </p>
                                </div>
                            </div>
                        </section>

                        <section className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
                            <div>
                                <h4 className="text-sm font-semibold text-foreground">LangExtract enrichment</h4>
                                <p className="text-xs text-muted-foreground">
                                    Optional ingestion-time structured fact extraction. Failures fall back cleanly to normal indexing.
                                </p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractEnabled" className="text-xs">Enabled</Label>
                                    <Select
                                        value={(retrieval?.langextract_enabled ?? false) ? "on" : "off"}
                                        onValueChange={(value) => handleRetrievalChange("langextract_enabled", value === "on")}
                                    >
                                        <SelectTrigger id="langextractEnabled" className="h-9">
                                            <SelectValue placeholder="Select mode" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="off">Disabled</SelectItem>
                                            <SelectItem value="on">Enabled</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractProfileDefault" className="text-xs">Default Profile</Label>
                                    <Select
                                        value={retrieval?.langextract_profile_default ?? "generic_entities_v1"}
                                        onValueChange={(value) => handleRetrievalChange("langextract_profile_default", value)}
                                    >
                                        <SelectTrigger id="langextractProfileDefault" className="h-9">
                                            <SelectValue placeholder="Select profile" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {langExtractProfiles.map(profile => (
                                                <SelectItem key={profile} value={profile}>{profile}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractModelSource" className="text-xs">Model Source</Label>
                                    <Select
                                        value={retrieval?.langextract_model_source ?? "gatherer"}
                                        onValueChange={(value) => handleRetrievalChange("langextract_model_source", value)}
                                    >
                                        <SelectTrigger id="langextractModelSource" className="h-9">
                                            <SelectValue placeholder="Select role" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="planner">planner</SelectItem>
                                            <SelectItem value="gatherer">gatherer</SelectItem>
                                            <SelectItem value="generator">generator</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractTimeout" className="text-xs">Timeout (sec)</Label>
                                    <Select
                                        value={String(retrieval?.langextract_timeout_sec ?? 20)}
                                        onValueChange={(value) => handleRetrievalChange("langextract_timeout_sec", Number(value))}
                                    >
                                        <SelectTrigger id="langextractTimeout" className="h-9">
                                            <SelectValue placeholder="Select timeout" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {langExtractTimeouts.map(option => (
                                                <SelectItem key={option} value={String(option)}>{option}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractMaxChars" className="text-xs">Max Source Chars</Label>
                                    <Select
                                        value={String(retrieval?.langextract_max_chars ?? 12000)}
                                        onValueChange={(value) => handleRetrievalChange("langextract_max_chars", Number(value))}
                                    >
                                        <SelectTrigger id="langextractMaxChars" className="h-9">
                                            <SelectValue placeholder="Select max chars" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {langExtractMaxChars.map(option => (
                                                <SelectItem key={option} value={String(option)}>{option}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractMaxFacts" className="text-xs">Max Synthetic Facts</Label>
                                    <Select
                                        value={String(retrieval?.langextract_max_synthetic_facts ?? 200)}
                                        onValueChange={(value) => handleRetrievalChange("langextract_max_synthetic_facts", Number(value))}
                                    >
                                        <SelectTrigger id="langextractMaxFacts" className="h-9">
                                            <SelectValue placeholder="Select max facts" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {langExtractMaxFacts.map(option => (
                                                <SelectItem key={option} value={String(option)}>{option}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                            </div>
                        </section>

                        <div className="flex flex-wrap items-center justify-end gap-3 pt-2">
                            {hasUnsavedChanges && (
                                <span className="text-xs font-medium text-primary">Unsaved changes</span>
                            )}
                            <Button
                                type="button"
                                onClick={() => {
                                    void Promise.resolve(onSave()).then((saved) => {
                                        if (saved !== false) {
                                            setHasUnsavedChanges(false);
                                        }
                                    });
                                }}
                                disabled={isSaving || !validLimit}
                            >
                                {isSaving ? "Saving..." : "Save Retrieval Settings"}
                            </Button>
                        </div>
                    </div>
                </CardContent>
            )}
        </Card>
    );
}
