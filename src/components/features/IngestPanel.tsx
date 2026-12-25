import { type ChangeEvent, type DragEvent, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { InlineHint } from "@/components/ui/shared";
import { Textarea } from "@/components/ui/textarea";
import {
    AlertTriangle,
    CheckCircle2,
    FileText,
    FolderOpen,
    Loader2,
    ShieldCheck,
    SlidersHorizontal,
    X,
    XCircle,
} from "lucide-react";
import type { DocumentOut, OCRPolicy, UploadBatch } from "@/types";

interface UploadProgress {
    batchId: number;
    index: number;
    filename: string;
    status: "pending" | "uploading" | "processing" | "done" | "error" | "cancelled";
    readingMinutes?: number;
    error?: string;
}

const MAX_FILE_SIZE_MB = 25;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const SUPPORTED_EXT_RE = /\.(pdf|docx?|xlsx|pptx|eml|html?|txt|md|markdown)$/i;

const CANCELLED_NOT_SENT = "Connection changed before this file was sent; it was not uploaded.";
const CANCELLED_IN_FLIGHT =
    "Connection changed while this file was in progress; it may exist on the previous connection.";

interface IngestPanelProps {
    ingestTitle: string;
    setIngestTitle: (value: string) => void;
    ingestText: string;
    setIngestText: (value: string) => void;
    isIngesting: boolean;
    handleIngest: () => void;
    ingestSync: boolean;
    setIngestSync: (value: boolean) => void;
    documents: DocumentOut[];
    handleDeleteDocument: (id: string, title: string) => void;
    handleDeleteAllDocuments: () => void;
    isUploadingFile: boolean;
    // Starts one batch bound to the connection applied right now.
    startUploadBatch: () => UploadBatch;
    fileInputRef: React.RefObject<HTMLInputElement | null>;
    formatDateTime: (value?: string) => string;
    langextractProfileOverride: string;
    setLangextractProfileOverride: (value: string) => void;
    langextractPromptOverride: string;
    setLangextractPromptOverride: (value: string) => void;
    langextractDefaultProfile?: string;
    ocrPolicy: OCRPolicy;
    setOcrPolicy: (value: OCRPolicy) => void;
}

export function IngestPanel({
    ingestTitle,
    setIngestTitle,
    ingestText,
    setIngestText,
    isIngesting,
    handleIngest,
    ingestSync,
    setIngestSync,
    documents,
    isUploadingFile,
    startUploadBatch,
    fileInputRef,
    langextractProfileOverride,
    setLangextractProfileOverride,
    langextractPromptOverride,
    setLangextractPromptOverride,
    langextractDefaultProfile,
    ocrPolicy,
    setOcrPolicy,
}: IngestPanelProps) {
    const [uploadQueue, setUploadQueue] = useState<UploadProgress[]>([]);
    const [rejectedFiles, setRejectedFiles] = useState<string[]>([]);
    const [isDragOver, setIsDragOver] = useState(false);
    const profileOptions = ["generic_entities_v1", "compliance_risk_v1", "contract_terms_v1"];

    const batchSeq = useRef(0);
    const activeBatches = useRef(new Set<number>());

    const processFiles = async (files: FileList | File[]) => {
        const fileArray = Array.from(files);
        const validFiles: File[] = [];
        const rejected: string[] = [];

        for (const file of fileArray) {
            if (!SUPPORTED_EXT_RE.test(file.name)) {
                rejected.push(`${file.name} uses an unsupported format (use PDF, DOCX, XLSX, PPTX, EML, HTML, TXT, or Markdown).`);
                continue;
            }
            if (file.size > MAX_FILE_SIZE_BYTES) {
                const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
                rejected.push(`${file.name} is ${sizeMb} MB, which exceeds the ${MAX_FILE_SIZE_MB} MB limit.`);
                continue;
            }
            validFiles.push(file);
        }

        setRejectedFiles(rejected);

        if (validFiles.length === 0) {
            return;
        }

        // The whole batch is bound to the connection applied now. A later
        // connection replacement cancels what is left; it never redirects it.
        const batch = startUploadBatch();
        const batchId = ++batchSeq.current;
        activeBatches.current.add(batchId);
        const initialQueue: UploadProgress[] = validFiles.map((f, index) => ({
            batchId,
            index,
            filename: f.name,
            status: "pending",
        }));
        // Keep active batches and any prior errored rows until the operator dismisses them.
        setUploadQueue(prev => [
            ...prev.filter(item => activeBatches.current.has(item.batchId) || item.status === "error"),
            ...initialQueue,
        ]);

        const update = (index: number, patch: Partial<UploadProgress>) =>
            setUploadQueue(prev => prev.map(item =>
                item.batchId === batchId && item.index === index ? { ...item, ...patch } : item
            ));
        const cancelFrom = (index: number, inFlight: boolean) =>
            setUploadQueue(prev => prev.map(item =>
                item.batchId === batchId && item.index >= index
                    ? {
                        ...item,
                        status: "cancelled",
                        error: inFlight && item.index === index ? CANCELLED_IN_FLIGHT : CANCELLED_NOT_SENT,
                    }
                    : item
            ));

        try {
            for (let i = 0; i < validFiles.length; i++) {
                const file = validFiles[i];
                if (!file) continue;
                if (!batch.isCurrent()) {
                    cancelFrom(i, false);
                    break;
                }

                update(i, { status: "uploading" });
                try {
                    const result = await batch.upload(file, readingMinutes => update(i, { readingMinutes }));
                    if (!batch.isCurrent()) {
                        cancelFrom(i, true);
                        break;
                    }
                    update(i, { status: "processing" });
                    await batch.waitUntilReady(result, file.name);
                    update(i, { status: "done" });
                } catch (err) {
                    if (!batch.isCurrent()) {
                        cancelFrom(i, true);
                        break;
                    }
                    update(i, { status: "error", error: err instanceof Error ? err.message : String(err) });
                }
            }
        } finally {
            activeBatches.current.delete(batchId);
        }

        // Clear completed rows after 5s, while preserving errored rows so the operator can read and dismiss them.
        setTimeout(
            () => setUploadQueue(prev => prev.filter(item => item.batchId !== batchId || item.status === "error")),
            5000,
        );
    };

    const handleFileInputChange = (event: ChangeEvent<HTMLInputElement>) => {
        const files = event.target.files;
        if (files && files.length > 0) {
            void processFiles(files);
        }
    };

    const handleDrop = (event: DragEvent<HTMLDivElement>) => {
        event.preventDefault();
        setIsDragOver(false);
        const files = event.dataTransfer.files;
        if (files.length > 0) {
            void processFiles(files);
        }
    };

    const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
        event.preventDefault();
        setIsDragOver(true);
    };

    const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
        event.preventDefault();
        setIsDragOver(false);
    };

    const hasActiveUpload = isUploadingFile || uploadQueue.some(item => item.status === "pending" || item.status === "uploading" || item.status === "processing");
    const hasCustomOptions = ocrPolicy !== "auto" || !ingestSync || langextractProfileOverride !== "__global__" || Boolean(langextractPromptOverride.trim());

    return (
        <Card className="overflow-hidden border-border/70">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <FileText className="size-4 text-primary" aria-hidden="true" />
                    <span className="font-editorial text-lg font-medium">Add documents</span>
                    {documents.length > 0 && (
                        <span className="inline-flex h-5 items-center justify-center rounded-full bg-muted px-2 font-mono text-xs font-medium tabular-nums text-muted-foreground">
                            {documents.length}
                        </span>
                    )}
                </CardTitle>
                <CardDescription>
                    Upload files or paste text to index them locally for search and citations.
                </CardDescription>
                <div className="mt-2 flex flex-wrap gap-1.5">
                    <InlineHint label="PDF, DOCX, XLSX, PPTX, EML, HTML, TXT, MD" detail={`Supported formats up to ${MAX_FILE_SIZE_MB} MB per file.`} />
                    <InlineHint label={`Max ${MAX_FILE_SIZE_MB} MB`} detail="Files larger than 25 MB are blocked before upload." />
                </div>
            </CardHeader>
            <CardContent className="space-y-5 pt-5">
                <div
                    className={`group flex flex-col items-center justify-center rounded-lg border border-dashed p-7 text-center transition-colors ${isDragOver
                        ? "border-primary bg-primary/10"
                        : "border-border/80 bg-muted/15 hover:border-primary/40 hover:bg-muted/30"
                        }`}
                    onDrop={handleDrop}
                    onDragOver={handleDragOver}
                    onDragLeave={handleDragLeave}
                >
                    <div className="flex h-11 w-11 items-center justify-center rounded-full bg-muted text-muted-foreground">
                        <FolderOpen className="h-5 w-5" aria-hidden="true" />
                    </div>
                    <p className="mt-3 text-sm font-semibold text-foreground">
                        {isDragOver ? "Drop files to upload" : "Drop files here or choose from disk"}
                    </p>
                    <p className="mt-1 text-xs text-muted-foreground">
                        PDF, DOCX, XLSX, PPTX, EML, HTML, TXT, or Markdown, up to {MAX_FILE_SIZE_MB} MB per file
                    </p>
                    <div className="mt-4">
                        <input
                            type="file"
                            aria-label="Upload documents"
                            accept=".pdf,.doc,.docx,.xlsx,.pptx,.eml,.html,.htm,.txt,.md,.markdown"
                            multiple
                            ref={fileInputRef}
                            onChange={handleFileInputChange}
                            className="sr-only"
                            id="document-upload-input"
                        />
                        <Button
                            type="button"
                            variant="secondary"
                            size="sm"
                            onClick={() => fileInputRef.current?.click()}
                            disabled={hasActiveUpload}
                            className="px-6"
                        >
                            {hasActiveUpload ? (
                                <>
                                    <Loader2 className="h-4 w-4 animate-spin" data-icon="inline-start" />
                                    Processing...
                                </>
                            ) : (
                                "Select Files"
                            )}
                        </Button>
                    </div>
                </div>

                {rejectedFiles.length > 0 && (
                    <div role="alert" className="rounded-lg border border-destructive/35 bg-destructive/10 p-3.5 text-xs text-destructive">
                        <div className="flex items-start justify-between gap-2">
                            <div className="flex items-start gap-2">
                                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                                <div className="space-y-1">
                                    <p className="font-medium">
                                        {rejectedFiles.length === 1 ? "1 file could not be uploaded" : `${rejectedFiles.length} files could not be uploaded`}
                                    </p>
                                    <ul className="space-y-0.5">
                                        {rejectedFiles.map((reason, idx) => (
                                            <li key={idx}>{reason}</li>
                                        ))}
                                    </ul>
                                </div>
                            </div>
                            <button
                                type="button"
                                onClick={() => setRejectedFiles([])}
                                className="rounded p-0.5 hover:bg-destructive/15"
                                aria-label="Dismiss upload limit notice"
                            >
                                <X className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                        </div>
                    </div>
                )}

                {uploadQueue.length > 0 && (
                    <div className="rounded-lg border border-border/70 bg-muted/20 p-4">
                        <h4 className="mb-3 text-xs font-medium text-muted-foreground">
                            Upload Progress
                        </h4>
                        <div className="space-y-2.5">
                            {uploadQueue.map(item => (
                                <div
                                    key={`${item.batchId}-${item.index}`}
                                    className="flex flex-wrap items-center gap-2.5 rounded-md border border-border/50 bg-card px-2.5 py-2 text-sm"
                                    title={item.error}
                                >
                                    {item.status === "done" ? (
                                        <CheckCircle2 className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
                                    ) : item.status === "error" ? (
                                        <XCircle className="h-4 w-4 shrink-0 text-destructive" aria-hidden="true" />
                                    ) : item.status === "cancelled" ? (
                                        <XCircle className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                                    ) : item.status === "uploading" || item.status === "processing" ? (
                                        <Loader2 className="h-4 w-4 shrink-0 animate-spin text-muted-foreground" aria-hidden="true" />
                                    ) : (
                                        <div className="h-3.5 w-3.5 shrink-0 rounded-full bg-muted" aria-hidden="true" />
                                    )}
                                    <span className="min-w-0 flex-1 truncate text-xs font-medium text-foreground">{item.filename}</span>
                                    <span className={`font-mono text-xs font-medium ${item.status === "done" ? "text-primary" :
                                        item.status === "error" ? "text-destructive" :
                                            "text-muted-foreground"
                                        }`}>
                                        {item.status === "uploading" && item.readingMinutes !== undefined
                                            ? `reading${item.readingMinutes ? `, ${item.readingMinutes} min` : ""}`
                                            : item.status}
                                    </span>
                                    {item.status === "error" && (
                                        <Button
                                            type="button"
                                            variant="ghost"
                                            size="sm"
                                            className="h-6 px-2 text-xs text-muted-foreground hover:text-foreground"
                                            onClick={() => setUploadQueue(prev => prev.filter(row => !(row.batchId === item.batchId && row.index === item.index)))}
                                        >
                                            Dismiss
                                        </Button>
                                    )}
                                    {item.status === "error" && item.error && (
                                        <p className="w-full pl-6 text-xs text-destructive">{item.error}</p>
                                    )}
                                </div>
                            ))}
                        </div>
                    </div>
                )}

                <div className="space-y-3.5 rounded-lg border border-border/70 bg-muted/15 p-4">
                    <h4 className="text-sm font-medium text-foreground">Quick Text Ingest</h4>
                    <div className="space-y-3">
                        <div className="space-y-1.5">
                            <Label htmlFor="ingestTitle" className="text-xs">Document Title</Label>
                            <Input
                                id="ingestTitle"
                                placeholder="e.g., Company Handbook"
                                value={ingestTitle}
                                onChange={e => setIngestTitle(e.target.value)}
                            />
                        </div>
                        <div className="space-y-1.5">
                            <Label htmlFor="ingestText" className="text-xs">Content Snippet</Label>
                            <Textarea
                                id="ingestText"
                                rows={3}
                                value={ingestText}
                                onChange={e => setIngestText(e.target.value)}
                                placeholder="Paste text to index..."
                                className="resize-y"
                            />
                        </div>
                    </div>
                    <div className="flex justify-end">
                        <Button
                            type="button"
                            disabled={isIngesting || !ingestText.trim()}
                            onClick={handleIngest}
                            className="bg-primary text-primary-foreground hover:bg-primary/90"
                            size="sm"
                        >
                            {isIngesting ? "Ingesting..." : "Ingest Text"}
                        </Button>
                    </div>
                </div>

                <details className="rounded-lg border border-border/70 bg-muted/15 p-3.5">
                    <summary className="flex cursor-pointer items-center justify-between gap-2 text-xs font-medium text-foreground">
                        <span className="inline-flex items-center gap-2">
                            <SlidersHorizontal className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
                            Ingestion options
                        </span>
                        <span className="font-mono text-[11px] text-muted-foreground">
                            OCR: {ocrPolicy}{hasCustomOptions ? " (custom)" : ""}
                        </span>
                    </summary>

                    <div className="mt-4 space-y-4 border-t border-border/50 pt-4">
                        <div className="flex items-center justify-between gap-3 rounded-lg border border-border/60 bg-card px-3.5 py-2.5">
                            <div className="space-y-0.5">
                                <Label htmlFor="sync-ingest" className="text-xs font-medium text-foreground">
                                    Index immediately
                                </Label>
                                <p className="text-xs text-muted-foreground">
                                    Wait for indexing to finish before returning.
                                </p>
                            </div>
                            <input
                                id="sync-ingest"
                                type="checkbox"
                                checked={ingestSync}
                                onChange={event => setIngestSync(event.target.checked)}
                                className="h-4 w-4 accent-primary"
                            />
                        </div>

                        <div className="space-y-2">
                            <Label htmlFor="ocrPolicy" className="text-xs font-medium text-foreground">OCR Policy</Label>
                            <p className="text-xs text-muted-foreground">
                                Decide when scanned PDFs stay text-first or run through local OCR.
                            </p>
                            <Select value={ocrPolicy} onValueChange={(value) => setOcrPolicy(value as OCRPolicy)}>
                                <SelectTrigger id="ocrPolicy" className="h-9">
                                    <SelectValue placeholder="Select OCR policy" />
                                </SelectTrigger>
                                <SelectContent>
                                    <SelectItem value="off">Off</SelectItem>
                                    <SelectItem value="auto">Auto</SelectItem>
                                    <SelectItem value="vision_model">Vision Model</SelectItem>
                                    <SelectItem value="dedicated_ocr">Dedicated OCR</SelectItem>
                                    <SelectItem value="hybrid">Hybrid</SelectItem>
                                </SelectContent>
                            </Select>
                        </div>

                        <div className="space-y-3 border-t border-border/50 pt-3">
                            <div className="space-y-0.5">
                                <Label className="text-xs font-medium text-foreground">LangExtract per-document overrides</Label>
                                <p className="text-xs text-muted-foreground">
                                    Override the extraction profile or prompt for this ingest only.
                                </p>
                            </div>
                            <div className="space-y-3">
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractProfileOverride" className="text-xs">Profile Override</Label>
                                    <Select value={langextractProfileOverride} onValueChange={setLangextractProfileOverride}>
                                        <SelectTrigger id="langextractProfileOverride" className="h-9">
                                            <SelectValue placeholder="Use global default" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="__global__">
                                                Use global ({langextractDefaultProfile || "generic_entities_v1"})
                                            </SelectItem>
                                            {profileOptions.map(profile => (
                                                <SelectItem key={profile} value={profile}>{profile}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="space-y-1.5">
                                    <Label htmlFor="langextractPromptOverride" className="text-xs">Prompt Override (optional)</Label>
                                    <Textarea
                                        id="langextractPromptOverride"
                                        rows={2}
                                        value={langextractPromptOverride}
                                        onChange={e => setLangextractPromptOverride(e.target.value)}
                                        placeholder="Optional extraction prompt for this document..."
                                        className="resize-y"
                                    />
                                </div>
                            </div>
                        </div>
                    </div>
                </details>

                {documents.length === 0 && (
                    <div className="flex items-start gap-2.5 rounded-lg border border-border/70 bg-muted/15 p-3.5 text-xs text-muted-foreground">
                        <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
                        <p className="leading-relaxed">
                            Drop one or more files above or paste text to start indexing. Files stay on this machine and become searchable as soon as parsing completes.
                        </p>
                    </div>
                )}
            </CardContent>
        </Card>
    );
}
