import { useEffect, useRef, useState } from "react";
import { Download, Plus, Upload, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { DocumentOut, ExperimentRun, RankingTrial, SearchExample } from "@/types";
import { parseSearchExamples } from "@/lib/search-examples";
import { PipelineReport, type PipelineReportData, type PipelineSettings } from "./PipelineReport";
import { isSearchable } from "./DocumentScope";

const blank = (validation: boolean): SearchExample => ({ question: "", document_id: "", validation });
const inputClass = "h-9 min-w-0 w-full rounded-md border bg-background px-2.5 text-sm";

function RankingResult({ run, busy, apply }: {
  run: ExperimentRun;
  busy: boolean;
  apply: (id: string, action: "promote" | "rollback") => void;
}) {
  const trials = run.trials ?? [];
  const baseline = trials[0];
  const finalist = run.finalist != null ? trials[run.finalist] : undefined;
  if (!baseline) return <p className="text-sm text-muted-foreground">Legacy advisory. No measured ranking.</p>;
  const settings = (trial: RankingTrial) => {
    const fusion = trial.ranking.fusion_mode === "rrf" ? "Rank fusion" : "Score fusion";
    return run.config_snapshot.dense_enabled
      ? `${fusion}, ${Math.round(trial.ranking.dense_weight * 100)}% dense`
      : fusion;
  };
  const allFirst = baseline.tuning_ranks.every(rank => rank === 1);
  const verdict = run.rolled_back_at ? "Previous ranking restored"
    : run.promoted_at ? "Ranking applied"
    : run.eligible ? "Improved on both sets"
    : allFirst ? "The expected file ranked first on every tuning question"
    : finalist ? "Keep current ranking. Validation did not improve consistently." : "Keep current ranking. No candidate improved consistently.";

  return (
    <div className="min-w-0 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="font-medium" role="status">{verdict}</h4>
          <p className="text-xs text-muted-foreground">{new Date(run.created_at).toLocaleString()}</p>
        </div>
        {run.eligible && !run.rolled_back_at && (
          <Button size="sm" disabled={busy} variant={run.promoted_at ? "outline" : "default"}
            onClick={() => apply(run.id, run.promoted_at ? "rollback" : "promote")}>
            {run.promoted_at ? "Undo ranking change" : "Apply ranking"}
          </Button>
        )}
      </div>
      <div className="space-y-1 text-sm">
        <p>Baseline uses {settings(baseline).toLowerCase()}.</p>
        {finalist && <p>Candidate uses {settings(finalist).toLowerCase()}.</p>}
        {!run.config_snapshot.dense_enabled && <p className="text-muted-foreground">Keyword search only</p>}
      </div>
      <div className="max-h-96 overflow-auto">
        <table className="w-full text-left text-sm tabular-nums">
          <caption className="pb-2 text-left text-xs text-muted-foreground">Expected file rank in the first five passages</caption>
          <thead className="sticky top-0 bg-card"><tr className="border-b text-xs text-muted-foreground">
            <th className="py-2 pr-3 font-medium">Question</th>
            <th className="px-2 font-medium">Baseline</th>
            {finalist && <th className="pl-2 font-medium">Candidate</th>}
          </tr></thead>
          <tbody>
            {(["tuning_ranks", "validation_ranks"] as const).map(key => baseline[key].map((rank, i) => {
              const next = finalist?.[key][i];
              return (
                <tr key={key + i} className="border-b border-border/60">
                  <th className="py-2 pr-3 font-normal">{key === "tuning_ranks" ? "Tuning" : "Validation"} {i + 1}</th>
                  <td className="px-2">{rank ?? "Miss"}</td>
                  {finalist && <td className={`pl-2 font-medium ${(next ?? 6) < (rank ?? 6) ? "text-success" : (next ?? 6) > (rank ?? 6) ? "text-destructive" : ""}`}>{next ?? "Miss"}</td>}
                </tr>
              );
            }))}
          </tbody>
        </table>
      </div>
      <details>
        <summary className="cursor-pointer text-sm font-medium text-primary">{trials.length} rankings tested</summary>
        <ul className="mt-2 divide-y text-xs tabular-nums">
          {trials.map((trial, i) => (
            <li key={i} className="flex flex-wrap justify-between gap-2 py-2">
              <span>{settings(trial)} ({trial.ranking.fusion_mode === "rrf" ? "RRF" : "DBSF"})</span>
              <span>Tuning ranks {trial.tuning_ranks.map(rank => rank ?? "Miss").join(", ")}</span>
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}

export function SearchOptimizer({ documents, runs, busy, run, apply, correction, generate, comparePipeline }: {
  comparePipeline?: (input: PipelineSettings & { examples: SearchExample[] }) => Promise<PipelineReportData>;
  correction?: Omit<SearchExample, "validation"> | null;
  generate?: () => Promise<(SearchExample & { reference: string })[]>;
  documents: DocumentOut[];
  runs: ExperimentRun[];
  busy: boolean;
  run: (examples: SearchExample[]) => void;
  apply: (id: string, action: "promote" | "rollback") => void;
}) {
  const [examples, setExamples] = useState(() => [blank(false), blank(false), blank(true), blank(true)]);
  const [strategy, setStrategy] = useState<"ranking" | PipelineSettings["budget"]>("ranking");
  const [pipeline, setPipeline] = useState<PipelineReportData | null>(null);
  const [modelNames, setModelNames] = useState({ embedding: "", generator: "" });
  const [running, setRunning] = useState(false);
  const reportRef = useRef<HTMLDivElement>(null);
  const waitingFor = useRef<{ currentId?: string; pipeline: boolean } | null>(null);
  useEffect(() => {
    const pending = waitingFor.current;
    if (!pending || (pending.pipeline ? !pipeline : !runs[0] || runs[0].id === pending.currentId)) return;
    waitingFor.current = null;
    reportRef.current?.focus({ preventScroll: true });
    reportRef.current?.scrollIntoView?.({ block: "start" });
  }, [pipeline, runs]);
  const [importError, setImportError] = useState("");
  const ready = documents.filter(isSearchable);
  const lastCorrection = useRef<typeof correction>(null);
  const [references, setReferences] = useState(new Map<string, string>());
  const [drafting, setDrafting] = useState(false);
  useEffect(() => {
    if (!correction || correction === lastCorrection.current) return;
    lastCorrection.current = correction;
    const existing = examples.findIndex(e => e.question === correction.question);
    const slot = existing >= 0 ? existing : examples.findIndex(e => !e.validation && !e.question && !e.document_id);
    if (examples.length >= 50 && (slot < 0 || examples[slot]?.validation)) {
      setImportError("This set is full. Remove a question before adding the correction.");
      return;
    }
    const next = [...examples];
    const value = { ...correction, validation: false };
    if (slot >= 0) next[slot] = value;
    else next.unshift(value);
    if (next.filter(e => e.validation).length < 2) next.push(blank(true));
    setExamples(next);
    setImportError("");
    setPipeline(null);
    if (correction.expected_answer_points?.length) setStrategy("balanced");
  }, [correction, examples]);
  const draft = async () => {
    if (!generate) return;
    setDrafting(true);
    setImportError("");
    try {
      const drafts = await generate();
      if (!drafts.length) throw new Error("No questions found. Enter examples from your files.");
      const rows = examples.filter(row => row.question.trim() || row.document_id);
      const refs = new Map(references);
      for (const { reference, ...row } of drafts) {
        if (rows.length >= 50 || rows.some(e => e.question === row.question)) continue;
        refs.set(row.document_id + ":" + row.question, reference);
        rows.push(row);
      }
      for (const group of [false, true]) {
        while (rows.filter(row => row.validation === group).length < 2 && rows.length < 50) rows.push(blank(group));
      }
      setPipeline(null);
      setReferences(refs);
      setExamples(rows);
    } catch (error) {
      setImportError(error instanceof Error ? error.message : "Could not generate examples.");
    } finally {
      setDrafting(false);
    }
  };
  const compare = async () => {
    setImportError("");
    setPipeline(null);
    if (strategy === "ranking" || !comparePipeline) {
      waitingFor.current = { currentId: runs[0]?.id, pipeline: false };
      return run(examples.map(({ question, document_id, validation }) => ({ question, document_id, validation })));
    }
    if (examples.length > 20) {
      setImportError("Pipeline comparisons support up to 20 questions.");
      return;
    }
    const names = (value: string) => value.split(",").map(s => s.trim()).filter(Boolean);
    waitingFor.current = { pipeline: true };
    setRunning(true);
    try {
      setPipeline(await comparePipeline({
        examples: examples.map(row => ({ ...row, expected_answer_points: row.expected_answer_points?.map(p => p.trim()).filter(Boolean) ?? [] })),
        budget: strategy,
        ...(modelNames.embedding.trim() && { embedding_models: names(modelNames.embedding) }),
        ...(modelNames.generator.trim() && { generator_models: names(modelNames.generator) }),
      }));
    } catch (error) {
      setImportError(error instanceof Error ? error.message : "Could not compare pipelines.");
    } finally {
      setRunning(false);
    }
  };
  busy = busy || drafting || running;
  const importFile = async (file: File) => {
    try {
      if (file.size > 1_000_000) throw new Error("Choose a JSON file under 1 MB.");
      const rows = parseSearchExamples(await file.text(), ready);
      if (examples.some(row => row.question.trim() || row.document_id) && !window.confirm("Replace these questions with the imported set?")) return;
      setExamples(rows);
      setPipeline(null);
      setReferences(new Map());
      setImportError("");
    } catch (error) {
      setImportError(error instanceof Error ? error.message : "Could not read questions.");
    }
  };
  const edit = (index: number, patch: Partial<SearchExample>) => {
    setPipeline(null);
    setExamples(rows => rows.map((row, i) => i === index ? { ...row, ...patch } : row));
  };
  const questions = examples.map(row => row.question.trim().toLowerCase().replace(/\s+/g, " ").replace(/[?.!]+$/, ""));
  const duplicate = questions.some((q, i) => q && questions.indexOf(q) !== i);
  const complete = !duplicate && questions.every(Boolean) && examples.every(row => ready.some(doc => doc.id === row.document_id));
  const latest = runs[0];
  const saveExamples = () => {
    const data = new Blob([JSON.stringify({ examples: examples.map(row => ({ ...row, expected_answer_points: row.expected_answer_points?.map(p => p.trim()).filter(Boolean) })) }, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(data);
    link.download = "search-questions.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  return (
    <section className="min-w-0 rounded-xl border bg-card p-4 sm:p-6" aria-label="Optimize search">
      <div className="grid min-w-0 gap-6 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-editorial text-xl font-medium">Optimize search</h3>
            {ready.length >= 2 && generate && <Button type="button" size="sm" variant="outline" disabled={busy}
              onClick={() => void draft()}>{drafting ? "Generating…" : "Generate questions"}</Button>}
            {ready.length >= 2 && (
              <label className="inline-flex cursor-pointer items-center gap-1 rounded-md px-1 py-1 text-xs font-medium text-primary hover:underline focus-within:ring-2">
                <Upload className="size-3.5" /> Import JSON
                <input type="file" accept=".json,application/json" className="sr-only" disabled={busy}
                  onChange={event => {
                    const file = event.target.files?.[0];
                    event.target.value = "";
                    if (file) void importFile(file);
                  }} />
              </label>
            )}
          </div>
          {importError && <p role="alert" className="mt-2 text-sm text-destructive">{importError}</p>}
          {ready.length < 2 ? <p className="mt-2 text-sm text-muted-foreground">Index at least two documents to compare rankings.</p> : (
            <form onSubmit={event => { event.preventDefault(); if (complete && !busy) void compare(); }}>
              {comparePipeline && <fieldset disabled={busy} className="mt-4 space-y-2">
                <select className={inputClass} aria-label="Comparison budget" value={strategy}
                  onChange={event => { setStrategy(event.target.value as typeof strategy); setPipeline(null); }}>
                  <option value="ranking">Ranking only</option>
                  <option value="fast">Pipeline · Fast</option>
                  <option value="balanced">Pipeline · Balanced</option>
                  <option value="accurate">Pipeline · Highest accuracy</option>
                </select>
                {strategy !== "ranking" && <details className="text-sm">
                  <summary className="cursor-pointer text-primary">Local model options</summary>
                  {(["embedding", "generator"] as const).map(key => (
                    <label key={key} className="mt-2 block text-xs">Local {key} models, separated by commas
                      <input className={inputClass} value={modelNames[key]} onChange={e => { setPipeline(null); setModelNames({ ...modelNames, [key]: e.target.value }); }} />
                    </label>
                  ))}
                </details>}
              </fieldset>}
              {[false, true].map(validation => {
                const group = examples.filter(row => row.validation === validation);
                const label = validation ? "Validation" : "Tuning";
                return (
                  <fieldset key={label} disabled={busy} className="mt-4 min-w-0 space-y-2">
                    <legend className="mb-2 text-sm font-medium">{label}</legend>
                    {examples.map((row, index) => {
                      if (row.validation !== validation) return null;
                      const number = group.indexOf(row) + 1;
                      return (
                        <div key={index} className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-2 sm:grid-cols-[minmax(0,3fr)_minmax(0,2fr)_auto]">
                          <input className={inputClass} aria-label={`${label} question ${number}`} placeholder={`Question ${number}`}
                            maxLength={1000} value={row.question} onChange={e => edit(index, { question: e.target.value })} />
                          <select className={`${inputClass} col-start-1 sm:col-start-2`} aria-label={`${label} source ${number}`}
                            value={row.document_id} onChange={e => edit(index, { document_id: e.target.value })}>
                            <option value="">Expected file</option>
                            {ready.map(doc => <option key={doc.id} value={doc.id}>{doc.title}</option>)}
                          </select>
                          {references.has(row.document_id + ":" + row.question) && (
                            <details className="col-span-full text-xs text-muted-foreground">
                              <summary className="cursor-pointer">Reference passage</summary>
                              <p className="mt-1 break-words">{references.get(row.document_id + ":" + row.question)}</p>
                            </details>
                          )}
                          {strategy !== "ranking" && (
                            <input className={`${inputClass} col-span-full`} aria-label={`${label} expected answer ${number}`}
                              placeholder="Expected facts, separated by semicolons" value={(row.expected_answer_points ?? []).join(";")}
                              onChange={e => edit(index, { expected_answer_points: e.target.value.split(";") })} />
                          )}
                          {group.length > 2 && <Button type="button" variant="ghost" size="icon" className="col-start-2 row-start-1 sm:col-start-3"
                            aria-label={`Remove ${label} question ${number}`} onClick={() => { setPipeline(null); setExamples(rows => rows.filter((_, i) => i !== index)); }}><X /></Button>}
                        </div>
                      );
                    })}
                    {examples.length < 50 && <button type="button" className="flex items-center gap-1 text-xs font-medium text-primary hover:underline"
                      onClick={() => { setPipeline(null); setExamples(rows => [...rows, blank(validation)]); }}><Plus className="size-3" /> Add {label.toLowerCase()} question</button>}
                  </fieldset>
                );
              })}
              {duplicate && <p role="alert" className="mt-3 text-sm text-destructive">Use a different question in each row.</p>}
              <div className="mt-5 flex flex-wrap gap-2">
                <Button type="submit" disabled={busy || !complete}>{busy ? "Working…" : strategy === "ranking" ? "Compare rankings" : "Compare pipelines"}</Button>
                {complete && <Button type="button" variant="ghost" onClick={saveExamples}><Download /> Save questions</Button>}
              </div>
            </form>
          )}
        </div>
        <div ref={reportRef} tabIndex={-1} aria-label="Comparison results" className="min-w-0 scroll-mt-6 border-t pt-5 focus:outline-none xl:sticky xl:top-0 xl:max-h-[85dvh] xl:self-start xl:overflow-y-auto xl:border-l xl:border-t-0 xl:pl-6 xl:pt-0">
          {pipeline ? <PipelineReport report={pipeline} /> : latest ? <RankingResult run={latest} busy={busy} apply={apply} /> : (
            <div className="max-w-md space-y-3 text-sm leading-relaxed text-muted-foreground">
              <h4 className="font-medium text-foreground">How the comparison works</h4>
              <p>Pair each question with the file that should answer it. Tuning picks a candidate. Validation checks it against your current ranking on separate questions.</p>
              <p>You choose whether to apply the change. The test measures where each file appears in search results.</p>
            </div>
          )}
          {runs.slice(1, 6).map(item => <details key={item.id} className="mt-4 border-t pt-3">
            <summary className="mb-3 cursor-pointer text-sm">{new Date(item.created_at).toLocaleString()}</summary>
            <RankingResult run={item} busy={busy} apply={apply} />
          </details>)}
        </div>
      </div>
    </section>
  );
}
