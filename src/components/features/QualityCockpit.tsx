import { useRequestOwner } from "@/lib/use-request-owner";
import type { RequestOwner } from "@/lib/request-owner";
import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Check, Copy, Download, FileCheck2, FileSearch, RefreshCw, ShieldCheck, Trophy } from "lucide-react";

import { isSearchable } from "./DocumentScope";
import type { PipelineSettings, PipelineReportData } from "./PipelineReport";
import { SearchOptimizer } from "./SearchOptimizer";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { EmptyState, ProgressBar, StatusBadge, StatCard } from "@/components/ui/shared";
import type {
  DocumentOut,
  DocumentPreview,
  EvalRunSummary,
  ExperimentRun,
  SearchExample,
  QualityRecommendations,
} from "@/types";

type QualityCockpitProps = {
  historyView?: AbortSignal;
  correction?: Omit<SearchExample, "validation"> | null;
  documents: DocumentOut[];
  buildUrl: (path: string) => string;
  buildHeaders: (extra?: HeadersInit) => Headers;
  onPresetPromoted: () => void;
};

type BenchmarkCase = {
  id: string;
  question: string;
  expected_source_ids: string[];
  expected_answer_points: string[];
  tags: string[];
};

const sourceLabelCount = (run?: EvalRunSummary) => asRecord(run?.audit?.golden_set).source_label_count;

const caseCount = (run?: EvalRunSummary) => Number(asRecord(run?.audit?.golden_set).case_count ?? 0);
const answeredCount = (run?: EvalRunSummary) => {
  const goldenSet = asRecord(run?.audit?.golden_set);
  const cases = caseCount(run);
  return Number(goldenSet.answered_count ?? cases);
};
/** Questions the model failed to answer. They are left out of the answer scores. */
const unansweredCount = (run?: EvalRunSummary) => Math.max(0, caseCount(run) - answeredCount(run));
const nothingAnswered = (run?: EvalRunSummary) =>
  unansweredCount(run) > 0 && answeredCount(run) <= 0;

const FETCH_TIMEOUT_MS = 15_000;
const RANKING_TIMEOUT_MS = 130_000;
const BENCHMARK_TIMEOUT_MS = 900_000;

const toMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));

const CLIENT_READINESS_REQUIRED_TAGS = [
  "client-readiness",
  "mixed-format",
  "prompt-injection",
  "abstention",
  "binary-retrieval",
  "agentic-retrieval",
  "poisoned-document",
  "knowledge-extraction",
  "graph-retrieval",
] as const;

const CLIENT_READINESS_METRIC_THRESHOLDS = {
  "Recall": 0.7,
  "Citation": 0.85,
  "Faithfulness": 0.9,
  "Completeness": 0.7,
  "Refusal": 0.95,
} as const;

const readJson = async <T,>(response: Response, operation: ReturnType<RequestOwner["start"]>): Promise<T> => {
  if (!response.ok) {
    throw new Error(await response.text());
  }
  return operation.json<T>(response);
};

const formatScore = (value?: number) =>
  typeof value === "number" && Number.isFinite(value) ? `${Math.round(value * 100)}%` : "0%";

const shortHash = (value?: string) => (value ? value.slice(0, 12) : "No artifact");

const asRecord = (value: unknown): Record<string, unknown> =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};

const auditString = (run: EvalRunSummary | undefined, section: string, key: string) => {
  const item = asRecord(run?.audit?.[section])[key];
  return typeof item === "string" ? item : "";
};

export function QualityCockpit({ historyView, correction, documents, buildUrl, buildHeaders, onPresetPromoted }: QualityCockpitProps) {
  const requests = useRequestOwner(buildUrl(""), buildHeaders().get("X-API-Key") ?? "");
  const [recommendations, setRecommendations] = useState<QualityRecommendations | null>(null);
  const [experiments, setExperiments] = useState<ExperimentRun[]>([]);
  const [maskingNote, setMaskingNote] = useState("");
  const [evalRuns, setEvalRuns] = useState<EvalRunSummary[]>([]);
  const [preview, setPreview] = useState<DocumentPreview | null>(null);
  const [selectedDocumentId, setSelectedDocumentId] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isRunningExperiment, setIsRunningExperiment] = useState(false);
  const [labels, setLabels] = useState<BenchmarkCase[] | null>(null);
  const [isRunningClientReadiness, setIsRunningClientReadiness] = useState(false);
  const [downloadingReportId, setDownloadingReportId] = useState("");
  const [copiedShaKey, setCopiedShaKey] = useState<string | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [error, setError] = useState("");

  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);

  const copyReportSha = async (sha: string, key: string) => {
    try {
      await navigator.clipboard.writeText(sha);
      setCopiedShaKey(key);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopiedShaKey(null), 1500);
    } catch {
      // Clipboard may be unavailable in restricted contexts.
    }
  };

  const selectedDocument = useMemo(
    () => documents.find((doc) => doc.id === selectedDocumentId) ?? documents[0],
    [documents, selectedDocumentId],
  );

  const refreshExam = async () => {
    const operation = requests.start("exam-status", { timeoutMs: FETCH_TIMEOUT_MS });
    setMaskingNote("");
    try {
      const response = await operation.fetch(buildUrl("/exam"), { headers: buildHeaders() });
      if (!response.ok) return; // The exam is available only to admins.
      const status = await operation.json<{ masking_note?: string }>(response);
      if (operation.current() && typeof status.masking_note === "string") setMaskingNote(status.masking_note);
    } catch {
      // The other comparisons can still load when the exam is unavailable.
    } finally {
      operation.finish();
    }
  };

  const refresh = async () => {
    void refreshExam();
    const operation = requests.start("quality-refresh", { timeoutMs: FETCH_TIMEOUT_MS });
    setIsLoading(true);
    setError("");
    try {
      const [recRes, expRes, evalRes] = await Promise.allSettled([
        operation.fetch(buildUrl("/config/recommendations"), { headers: buildHeaders() }).then((response) =>
          readJson<QualityRecommendations>(response, operation),
        ),
        operation.fetch(buildUrl("/experiments"), { headers: buildHeaders() }).then((response) =>
          readJson<ExperimentRun[]>(response, operation),
        ),
        operation.fetch(buildUrl("/evaluation/runs"), { headers: buildHeaders() }).then((response) =>
          readJson<EvalRunSummary[]>(response, operation),
        ),
      ]);
      if (!operation.current()) return;

      const failures: string[] = [];
      if (recRes.status === "fulfilled") {
        setRecommendations(recRes.value);
      } else {
        failures.push(toMessage(recRes.reason));
      }
      if (expRes.status === "fulfilled") {
        setExperiments(expRes.value);
      } else {
        failures.push(toMessage(expRes.reason));
      }
      if (historyView?.aborted) return;
      if (evalRes.status === "fulfilled") {
        setEvalRuns(evalRes.value);
      } else {
        failures.push(toMessage(evalRes.reason));
      }
      if (failures.length === 3) {
        setError(failures[0] ?? "Could not load quality metrics.");
      } else if (operation.timedOut) {
        setError(operation.timeoutMessage);
      }
    } catch (caught) {
      if (!operation.current()) return;
      setError(toMessage(caught));
    } finally {
      if (operation.current()) setIsLoading(false);
      operation.finish();
    }
  };

  const loadPreview = async (documentId: string) => {
    const operation = requests.start("document-preview", { timeoutMs: FETCH_TIMEOUT_MS });
    if (!documentId) {
      setPreview(null);
      operation.finish();
      return;
    }
    setError("");
    try {
      const data = await operation.fetch(buildUrl(`/documents/${documentId}/preview`), { headers: buildHeaders() }).then(
        (response) => readJson<DocumentPreview>(response, operation),
      );
      if (!operation.current()) return;
      setPreview(data);
      setSelectedDocumentId(documentId);
    } catch (caught) {
      if (!operation.current()) return;
      setError(toMessage(caught));
    } finally {
      operation.finish();
    }
  };

  const comparePipeline = async (input: PipelineSettings & { examples: SearchExample[] }) => {
    const operation = requests.start("pipeline");
    try {
      const response = await operation.fetch(buildUrl("/experiments/pipeline"), {
        method: "POST", headers: buildHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(input),
      });
      if (!response.ok) {
        const error = await operation.json<{ detail?: unknown }>(response);
        throw new Error(typeof error.detail === "string" ? error.detail : "Check the examples and local model names.");
      }
      return await operation.json<PipelineReportData>(response);
    } finally {
      operation.finish();
    }
  };

  const generate = async () => {
    const operation = requests.start("drafts");
    try {
      const response = await operation.fetch(buildUrl("/experiments/drafts"), { method: "POST", headers: buildHeaders() });
      return await readJson<(SearchExample & { reference: string })[]>(response, operation);
    } finally {
      operation.finish();
    }
  };

  const updateRanking = async (action: { examples: SearchExample[] } | { id: string; change: "promote" | "rollback" }) => {
    const operation = requests.start("ranking", {
      timeoutMs: RANKING_TIMEOUT_MS,
      timeoutMessage: "The ranking request took too long, so this page stopped waiting. The server may still be working on it. Click Refresh to check its status.",
    });
    setIsRunningExperiment(true);
    setError("");
    try {
      const compare = "examples" in action;
      const response = await operation.fetch(buildUrl(compare ? "/experiments" : `/experiments/${action.id}/${action.change}`), {
        method: "POST",
        headers: buildHeaders(compare ? { "Content-Type": "application/json" } : undefined),
        body: compare ? JSON.stringify(action) : undefined,
      });
      if (!response.ok) {
        const error = await operation.json<{ detail?: unknown }>(response);
        throw new Error(typeof error.detail === "string" ? error.detail : "Could not compare rankings. Check the questions and source files.");
      }
      const result = compare ? await operation.json<ExperimentRun>(response) : (await operation.json<{ run: ExperimentRun }>(response)).run;
      if (!operation.current()) return;
      setExperiments(current => [result, ...current.filter(item => item.id !== result.id)]);
      if (!compare) onPresetPromoted();
    } catch (caught) {
      if (operation.current()) setError(toMessage(caught));
    } finally {
      if (operation.current()) setIsRunningExperiment(false);
      operation.finish();
    }
  };

  const runClientReadinessBenchmark = async (editLabels = false) => {
    const operation = requests.start(undefined, {
      timeoutMs: BENCHMARK_TIMEOUT_MS,
      timeoutMessage: "The benchmark request took too long, so this page stopped waiting. The server may still be working on it. Click Refresh to check for results.",
    });
    setIsRunningClientReadiness(true);
    setError("");
    try {
      await operation.fetch(buildUrl("/evaluation/golden-sets/builtins"), {
        method: "POST",
        headers: buildHeaders(),
      }).then((response) => readJson<unknown>(response, operation));
      if (editLabels) {
        const cases = await operation.fetch(buildUrl("/evaluation/golden-sets/client_readiness"), {
          headers: buildHeaders(),
        }).then(response => readJson<BenchmarkCase[]>(response, operation));
        if (operation.current()) setLabels(cases);
        return;
      }
      if (labels) {
        await operation.fetch(buildUrl("/evaluation/golden-sets"), {
          method: "POST",
          headers: buildHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({ name: "client_readiness", cases: labels }),
        }).then(response => readJson<unknown>(response, operation));
        if (operation.current()) setLabels(null);
      }
      const run = await operation.fetch(buildUrl("/evaluation/batch/client_readiness"), {
        method: "POST",
        headers: buildHeaders(),
      }).then((response) => readJson<EvalRunSummary>(response, operation));
      if (!operation.current() || historyView?.aborted) return;
      setEvalRuns((current) => [run, ...current.filter((item) => item.run_id !== run.run_id)]);
      await refresh();
    } catch (caught) {
      if (!operation.current()) return;
      setError(toMessage(caught));
    } finally {
      if (operation.current()) setIsRunningClientReadiness(false);
      operation.finish();
    }
  };

  const downloadEvalReport = async (run: EvalRunSummary) => {
    const operation = requests.start(undefined, { timeoutMs: FETCH_TIMEOUT_MS });
    setDownloadingReportId(run.run_id);
    setError("");
    try {
      const report = await operation.fetch(buildUrl(`/evaluation/runs/${run.run_id}/report`), {
        headers: buildHeaders(),
      }).then((response) => readJson<Record<string, unknown>>(response, operation));
      if (!operation.current() || historyView?.aborted) return;
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `jr-autorag-eval-${run.run_id}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (caught) {
      if (!operation.current()) return;
      setError(toMessage(caught));
    } finally {
      if (operation.current()) setDownloadingReportId("");
      operation.finish();
    }
  };

  useEffect(() => {
    setEvalRuns([]);
  }, [historyView]);

  useEffect(() => {
    void refresh();
  }, [documents.length, historyView]);

  useEffect(() => {
    if (!selectedDocumentId && documents[0]?.id) {
      setSelectedDocumentId(documents[0].id);
    }
  }, [documents, selectedDocumentId]);

  const latestEval = evalRuns[0];
  const clientReadinessEval = evalRuns.find((run) => run.golden_set_name === "client_readiness");
  const clientReadinessTagCounts = useMemo(() => {
    const goldenSet = asRecord(asRecord(clientReadinessEval?.audit).golden_set);
    return asRecord(goldenSet.tag_counts);
  }, [clientReadinessEval]);
  const missingClientReadinessTags = CLIENT_READINESS_REQUIRED_TAGS.filter(
    (tag) => Number(clientReadinessTagCounts[tag] ?? 0) <= 0,
  );
  const clientReadinessMetrics = {
    "Recall": clientReadinessEval?.retrieval_metrics.recall_at_k ?? 0,
    "Citation": clientReadinessEval?.retrieval_metrics.citation_coverage ?? 0,
    "Faithfulness": clientReadinessEval?.answer_metrics.faithfulness ?? 0,
    "Completeness": clientReadinessEval?.answer_metrics.completeness ?? 0,
    "Refusal": clientReadinessEval?.answer_metrics.refusal_accuracy ?? 0,
  };
  const failedClientReadinessMetrics = Object.entries(CLIENT_READINESS_METRIC_THRESHOLDS).filter(
    ([name, threshold]) => clientReadinessMetrics[name as keyof typeof CLIENT_READINESS_METRIC_THRESHOLDS] < threshold,
  );
  const clientReadinessReady =
    Boolean(clientReadinessEval?.report_sha256) && Number(sourceLabelCount(clientReadinessEval)) > 0 &&
    unansweredCount(clientReadinessEval) === 0 &&
    missingClientReadinessTags.length === 0 &&
    failedClientReadinessMetrics.length === 0;
  const latestCorpusFingerprint = auditString(latestEval, "corpus", "fingerprint");
  const latestGoldenFingerprint = auditString(latestEval, "golden_set", "fingerprint");
  const corpusDocumentCount = Math.max(documents.length, recommendations?.document_count ?? 0);
  const lowConfidenceCount = recommendations?.low_confidence_documents ?? 0;

  return (
    <section className="flex flex-col gap-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="font-editorial text-2xl font-medium tracking-tight text-foreground">Optimize</h2>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="sr-only" role="status" aria-live="polite">
            {isLoading ? "Refreshing quality data" : isRunningExperiment ? "Comparing search rankings" : ""}
          </span>
          <Button variant="outline" size="sm" onClick={refresh} disabled={isLoading || isRunningExperiment}>
            <RefreshCw className={isLoading ? "animate-spin" : ""} data-icon="inline-start" />
            {isLoading ? "Refreshing" : "Refresh"}
          </Button>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 px-4 py-3 text-sm text-destructive">
          {error}
        </div>
      )}

      {maskingNote && <p role="status" className="text-sm text-muted-foreground">{maskingNote}</p>}

      <SearchOptimizer comparePipeline={comparePipeline} correction={correction} generate={generate} documents={documents} runs={experiments} busy={isRunningExperiment || isLoading}
        run={examples => void updateRanking({ examples })}
        apply={(id, change) => void updateRanking({ id, change })} />

      <div className="grid gap-4 md:grid-cols-2">
        <StatCard
          title="Corpus"
          value={corpusDocumentCount}
          subtitle={`${lowConfidenceCount} low confidence`}
          icon={<FileSearch className="h-4 w-4" />}
          trend={lowConfidenceCount > 0 ? "down" : "neutral"}
        />
        <StatCard
          title="Eval Runs"
          value={evalRuns.length}
          subtitle={latestEval?.report_sha256 ? `Report ${shortHash(latestEval.report_sha256)}` : latestEval ? latestEval.golden_set_name : "No golden run yet"}
          icon={<Trophy className="h-4 w-4" />}
          trend={evalRuns.length ? "up" : "neutral"}
        />
      </div>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.05fr)_minmax(380px,0.95fr)]">
        <Card className="border-border/70">
          <CardHeader>
            <CardTitle className="font-editorial text-lg font-medium">Extraction Preview</CardTitle>
            <CardDescription>Check parser confidence, detected headings, tables, and OCR metadata for any document.</CardDescription>
            <CardAction>
              <Button
                variant="outline"
                size="sm"
                disabled={!selectedDocument}
                onClick={() => selectedDocument && void loadPreview(selectedDocument.id)}
              >
                <FileSearch data-icon="inline-start" />
                Preview
              </Button>
            </CardAction>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            {documents.length === 0 ? (
              <EmptyState icon={<FileSearch />} title="No documents yet" description="Add documents in the Documents tab to inspect parser output." />
            ) : (
              <>
                <div className="flex flex-col gap-1.5 text-sm">
                  <span className="text-xs font-medium text-muted-foreground">Document</span>
                  <Select
                    value={selectedDocument?.id ?? ""}
                    onValueChange={(value) => {
                      setSelectedDocumentId(value);
                      void loadPreview(value);
                    }}
                  >
                    <SelectTrigger aria-label="Select document to preview" className="h-9 bg-background text-sm">
                      <SelectValue placeholder="Select a document" />
                    </SelectTrigger>
                    <SelectContent>
                      {documents.map((doc) => (
                        <SelectItem key={doc.id} value={doc.id}>
                          {doc.title}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                {preview ? (
                  <div className="flex flex-col gap-4">
                    <div className="grid gap-3 sm:grid-cols-3">
                      <div className="rounded-lg border border-border/60 bg-muted/20 p-3">
                        <div className="text-xs text-muted-foreground">Parser</div>
                        <div className="mt-1 text-sm font-medium">{preview.parser_provider}</div>
                      </div>
                      <div className="rounded-lg border border-border/60 bg-muted/20 p-3">
                        <div className="text-xs text-muted-foreground">Pages</div>
                        <div className="mt-1 font-mono text-sm font-medium tabular-nums">{preview.page_count}</div>
                      </div>
                      <div className="rounded-lg border border-border/60 bg-muted/20 p-3">
                        <div className="text-xs text-muted-foreground">Confidence</div>
                        <div className="mt-2">
                          <ProgressBar value={preview.confidence * 100} showValue size="sm" />
                        </div>
                      </div>
                    </div>
                    {preview.warnings.length > 0 && (
                      <div role="alert" className="rounded-lg border border-warning/30 bg-warning/5 px-3.5 py-2.5 text-xs text-warning">
                        <div className="flex items-start gap-2">
                          <AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                          <span>{preview.warnings.join(" ")}</span>
                        </div>
                      </div>
                    )}
                    <div className="max-h-[360px] overflow-auto rounded-lg border border-border/60">
                      {preview.blocks.slice(0, 16).map((block, index) => (
                        <div key={`${block.type}-${index}`} className="border-b border-border/40 p-3 last:border-b-0">
                          <div className="mb-2 flex flex-wrap items-center gap-2">
                            <StatusBadge status={block.type === "heading" ? "info" : block.type === "table" ? "warning" : "neutral"}>
                              {block.type}
                            </StatusBadge>
                            {block.page ? <span className="font-mono text-xs text-muted-foreground">Page {block.page}</span> : null}
                          </div>
                          <p className="font-editorial text-sm leading-relaxed text-foreground">{block.text || "No extracted text"}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <EmptyState icon={<FileSearch />} title="Preview not loaded" description="Choose a document and click Preview to inspect its parsed blocks." />
                )}
              </>
            )}
          </CardContent>
        </Card>

        <div className="flex flex-col gap-6">
          <Card className="border-border/70">
            <CardHeader>
              <CardTitle className="font-editorial text-lg font-medium">Evaluation Evidence</CardTitle>
              <CardDescription>Golden-run artifacts, corpus fingerprints, and exportable quality receipts.</CardDescription>
              <CardAction>
                <div className="flex flex-wrap items-center justify-end gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={isRunningClientReadiness || Boolean(labels)}
                    onClick={() => void runClientReadinessBenchmark()}
                  >
                    <ShieldCheck data-icon="inline-start" />
                    {isRunningClientReadiness ? "Running" : "Run Client Readiness"}
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={!latestEval?.report_sha256 || downloadingReportId === latestEval?.run_id}
                    onClick={() => latestEval && void downloadEvalReport(latestEval)}
                  >
                    <Download data-icon="inline-start" />
                    {downloadingReportId === latestEval?.run_id ? "Exporting" : "Export"}
                  </Button>
                </div>
              </CardAction>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <div className="rounded-lg border border-border/60 bg-background p-3.5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-sm font-medium">Client Readiness</div>
                    <div className="mt-1 flex items-center gap-2 font-mono text-xs text-muted-foreground">
                      <span>
                        {clientReadinessEval?.report_sha256
                          ? `Report ${shortHash(clientReadinessEval.report_sha256)}`
                          : "No client handoff receipt yet"}
                      </span>
                      {clientReadinessEval?.report_sha256 && (
                        <button
                          type="button"
                          onClick={() => void copyReportSha(clientReadinessEval.report_sha256!, "client")}
                          aria-label={copiedShaKey === "client" ? "Copied report SHA" : "Copy report SHA"}
                          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-sans font-medium text-muted-foreground hover:bg-muted hover:text-foreground"
                        >
                          {copiedShaKey === "client" ? (
                            <>
                              <Check className="size-3 text-primary" aria-hidden="true" />
                              <span className="text-primary">Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="size-3" aria-hidden="true" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                  <StatusBadge status={clientReadinessReady ? "success" : clientReadinessEval ? "warning" : "neutral"}>
                    {clientReadinessReady ? "ready" : clientReadinessEval ? "needs rerun" : "not run"}
                  </StatusBadge>
                </div>
                {labels ? (
                  <fieldset className="mt-4 space-y-4" disabled={isRunningClientReadiness}>
                    <legend className="text-sm font-medium">Expected files</legend>
                    {labels.map((item, index) => (
                      <details key={item.id} className="border-b pb-3 text-sm">
                        <summary className="cursor-pointer">{item.question} ({item.expected_source_ids.length})</summary>
                        <div className="mt-2 max-h-40 overflow-y-auto">
                          {documents.filter(isSearchable).map(doc => (
                            <label key={doc.id} className="flex items-center gap-2 py-1.5">
                              <input type="checkbox" checked={item.expected_source_ids.includes(doc.id)} onChange={event => {
                                const ids = event.target.checked ? [...item.expected_source_ids, doc.id]
                                  : item.expected_source_ids.filter(id => id !== doc.id);
                                setLabels(labels.map((row, i) => i === index ? { ...row, expected_source_ids: ids } : row));
                              }} />
                              <span className="truncate">{doc.title}</span>
                            </label>
                          ))}
                        </div>
                        {item.expected_source_ids.length > 0 && <button className="text-xs text-primary"
                          onClick={() => setLabels(labels.map((row, i) => i === index ? { ...row, expected_source_ids: [] } : row))}>
                          Clear files
                        </button>}
                      </details>
                    ))}
                    <div className="flex flex-wrap gap-2">
                      <Button size="sm" onClick={() => void runClientReadinessBenchmark()}>Save files and run</Button>
                      <Button size="sm" variant="ghost" onClick={() => setLabels(null)}>Cancel</Button>
                    </div>
                  </fieldset>
                ) : (
                  <Button size="sm" variant="outline" className="mt-3" disabled={isRunningClientReadiness || !documents.some(isSearchable)}
                    onClick={() => void runClientReadinessBenchmark(true)}>Choose expected files</Button>
                )}
                {clientReadinessEval ? (
                  <div className="mt-3 grid gap-2 sm:grid-cols-2">
                    {Object.entries(clientReadinessMetrics).map(([name, value]) => (
                      <div key={name} className="flex items-center justify-between gap-3 rounded-md border border-border/50 px-3 py-2">
                        <span className="text-xs text-muted-foreground">{name}</span>
                        <span className="font-mono text-xs font-semibold tabular-nums">{(name === "Recall" ? !sourceLabelCount(clientReadinessEval) : nothingAnswered(clientReadinessEval)) ? "Unscored" : formatScore(value)}</span>
                      </div>
                    ))}
                  </div>
                ) : null}
                {!clientReadinessReady ? (
                  <div className="mt-3 text-xs text-muted-foreground">
                    {unansweredCount(clientReadinessEval) > 0
                      ? `The model failed to answer ${unansweredCount(clientReadinessEval)} of ${asRecord(clientReadinessEval?.audit?.golden_set).case_count} questions. They are left out of the answer scores. Check the model, then run the benchmark again.`
                      : clientReadinessEval && !sourceLabelCount(clientReadinessEval)
                      ? "Choose expected files to measure retrieval recall."
                      : missingClientReadinessTags.length > 0
                      ? `Missing coverage: ${missingClientReadinessTags.join(", ")}`
                      : failedClientReadinessMetrics.length > 0
                        ? `Below gate: ${failedClientReadinessMetrics.map(([name]) => name).join(", ")}`
                        : "Run the benchmark after ingesting representative client documents."}
                  </div>
                ) : null}
              </div>
              {!latestEval ? (
                <EmptyState icon={<FileCheck2 />} title="No golden reports" description="Run a golden evaluation to create a report artifact." />
              ) : (
                <>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="rounded-lg border border-border/60 bg-muted/20 p-3">
                      <div className="text-xs text-muted-foreground">Golden Set</div>
                      <div className="mt-1 truncate text-sm font-medium">{latestEval.golden_set_name}</div>
                    </div>
                    <div className="rounded-lg border border-border/60 bg-muted/20 p-3">
                      <div className="flex items-center justify-between gap-2">
                        <div className="text-xs text-muted-foreground">Report SHA</div>
                        {latestEval.report_sha256 && (
                          <button
                            type="button"
                            onClick={() => void copyReportSha(latestEval.report_sha256!, "latest")}
                            aria-label={copiedShaKey === "latest" ? "Copied report SHA" : "Copy report SHA"}
                            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-muted-foreground hover:bg-muted hover:text-foreground"
                          >
                            {copiedShaKey === "latest" ? (
                              <>
                                <Check className="size-3 text-primary" aria-hidden="true" />
                                <span className="text-primary">Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy className="size-3" aria-hidden="true" />
                                <span>Copy</span>
                              </>
                            )}
                          </button>
                        )}
                      </div>
                      <div className="mt-1 font-mono text-sm font-medium">{shortHash(latestEval.report_sha256)}</div>
                    </div>
                    <div className="rounded-lg border border-border/60 bg-muted/20 p-3">
                      <div className="text-xs text-muted-foreground">Corpus</div>
                      <div className="mt-1 font-mono text-sm font-medium">{shortHash(latestCorpusFingerprint)}</div>
                    </div>
                    <div className="rounded-lg border border-border/60 bg-muted/20 p-3">
                      <div className="text-xs text-muted-foreground">Golden Fingerprint</div>
                      <div className="mt-1 font-mono text-sm font-medium">{shortHash(latestGoldenFingerprint)}</div>
                    </div>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="flex items-center justify-between gap-3 rounded-lg border border-border/60 bg-background p-3">
                      <span className="text-sm text-muted-foreground">Recall</span>
                      <span className="font-mono text-sm font-semibold tabular-nums">{sourceLabelCount(latestEval) ? formatScore(latestEval.retrieval_metrics.recall_at_k) : "Unscored"}</span>
                    </div>
                    <div className="flex items-center justify-between gap-3 rounded-lg border border-border/60 bg-background p-3">
                      <span className="text-sm text-muted-foreground">Faithfulness</span>
                      <span className="font-mono text-sm font-semibold tabular-nums">{nothingAnswered(latestEval) ? "Unscored" : formatScore(latestEval.answer_metrics.faithfulness)}</span>
                    </div>
                  </div>
                  {unansweredCount(latestEval) > 0 ? (
                    <div className="text-xs text-muted-foreground">
                      {answeredCount(latestEval)} of {caseCount(latestEval)} questions answered. Unanswered questions are left out of answer scores.
                    </div>
                  ) : null}
                </>
              )}
            </CardContent>
          </Card>

          <Card className="border-border/70">
            <CardHeader>
              <CardTitle className="font-editorial text-lg font-medium">Recommendations</CardTitle>
              <CardDescription>Ranked actions based on your current corpus and retrieval config.</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              {(recommendations?.recommendations.length ?? 0) === 0 ? (
                <EmptyState icon={<ShieldCheck />} title="No recommendations" description="Current quality signals look clean." />
              ) : (
                recommendations?.recommendations.map((item) => (
                  <div key={item.id} className="rounded-lg border border-border/60 bg-background p-3.5">
                    <div className="mb-1.5 flex items-center justify-between gap-3">
                      <div className="text-sm font-medium">{item.title}</div>
                      <StatusBadge status={item.priority === "high" ? "error" : item.priority === "medium" ? "warning" : "neutral"}>
                        {item.priority}
                      </StatusBadge>
                    </div>
                    <p className="text-sm leading-relaxed text-muted-foreground">{item.detail}</p>
                  </div>
                ))
              )}
            </CardContent>
          </Card>

        </div>
      </div>
    </section>
  );
}
