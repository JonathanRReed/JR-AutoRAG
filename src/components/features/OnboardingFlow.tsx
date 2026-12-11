import { ArrowRight, CheckCircle2, Database, FileSearch, MessageSquare, Network, Play, ShieldCheck } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import { Separator } from "@/components/ui/separator";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { OnboardingExampleQuery, OnboardingState } from "@/types";

type OnboardingFlowProps = {
  onboarding: OnboardingState | null;
  apiReady: boolean;
  docsReady: boolean;
  modelsReady: boolean;
  readyPercent?: number;
  isSeedingDemo: boolean;
  activeMode: "guided" | "advanced";
  onModeChange: (mode: "guided" | "advanced") => void;
  onSeedDemo: () => void;
  onOpenTab: (tab: "config" | "documents" | "query" | "quality" | "metrics") => void;
  onAskExample: (query: string) => void;
};

const steps = [
  { id: "connect", title: "Connect API", description: "Verify local API health", icon: Network },
  { id: "knowledge", title: "Add documents", description: "Upload files or paste text", icon: Database },
  { id: "ask", title: "Ask a question", description: "Stream a cited answer", icon: MessageSquare },
  { id: "inspect", title: "Check evidence", description: "Review sources and traces", icon: FileSearch },
];

const fallbackQueries: OnboardingExampleQuery[] = [
  {
    query: "What should an operator verify before a client install?",
    category: "install",
    expected_docs: ["JR AutoRAG Evaluation Brief"],
  },
  {
    query: "Which RAG controls should be enabled for a high-risk knowledge base?",
    category: "research",
    expected_docs: ["State of the Art RAG Playbook"],
  },
  {
    query: "How should a client handoff explain evidence, traces, and quality receipts?",
    category: "workflow",
    expected_docs: ["Project Manager Demo Scenario"],
  },
  {
    query: "Compare hybrid search and RAPTOR for enterprise documents",
    category: "comparison",
    expected_docs: ["Advanced Retrieval Techniques"],
  },
];

function fallbackReadinessProgress(apiReady: boolean, docsReady: boolean, modelsReady: boolean) {
  const checks = [apiReady, docsReady, modelsReady];
  return Math.round((checks.filter(Boolean).length / checks.length) * 100);
}

function ExampleQueryButton({
  query,
  onAskExample,
}: {
  query: OnboardingExampleQuery;
  onAskExample: (query: string) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onAskExample(query.query)}
      className="group flex min-h-24 flex-col items-start justify-between gap-3 rounded-lg border border-border/70 bg-background/70 p-4 text-left transition-[color,background-color,border-color,transform] duration-150 ease-[var(--ease-out)] hover:border-primary/40 hover:bg-muted/40 active:scale-[0.98]"
    >
      <div className="flex w-full items-center justify-between gap-3">
        <Badge variant="outline" className="capitalize">{query.category}</Badge>
        <ArrowRight className="h-3.5 w-3.5 text-muted-foreground opacity-60 transition-opacity group-hover:text-primary group-hover:opacity-100" aria-hidden="true" />
      </div>
      <span className="text-sm font-medium leading-relaxed text-foreground">{query.query}</span>
    </button>
  );
}

export function OnboardingFlow({
  onboarding,
  apiReady,
  docsReady,
  modelsReady,
  readyPercent,
  isSeedingDemo,
  activeMode,
  onModeChange,
  onSeedDemo,
  onOpenTab,
  onAskExample,
}: OnboardingFlowProps) {
  const onboardingState = onboarding ?? {
    flow: {
      steps: [],
      current_step: 0,
      progress: 0,
      is_complete: false,
    },
    demo_mode: false,
    demo_seeded: docsReady,
    document_count: docsReady ? 1 : 0,
    demo_document_count: docsReady ? 1 : 0,
    sample_documents: [],
    example_queries: fallbackQueries,
  };
  const progress = typeof readyPercent === "number" ? readyPercent : fallbackReadinessProgress(apiReady, docsReady, modelsReady);
  const demoSeeded = Boolean(onboardingState.demo_seeded || onboardingState.demo_document_count);
  const examples = onboardingState.example_queries.slice(0, 4);

  return (
    <Card className="overflow-hidden border-border/70">
      <CardHeader>
        <CardTitle className="font-editorial text-xl font-medium">Getting started</CardTitle>
        <CardDescription className="col-start-1">
          Connect your local API, load documents, and try a question with verifiable citations.
        </CardDescription>
        <CardAction className="@max-sm/card-header:col-start-1 @max-sm/card-header:row-span-1 @max-sm/card-header:row-start-3 @max-sm/card-header:justify-self-start">
          <ToggleGroup aria-label="Onboarding mode">
            <ToggleGroupItem pressed={activeMode === "guided"} onClick={() => onModeChange("guided")}>
              Guided
            </ToggleGroupItem>
            <ToggleGroupItem pressed={activeMode === "advanced"} onClick={() => onModeChange("advanced")}>
              Advanced
            </ToggleGroupItem>
          </ToggleGroup>
        </CardAction>
      </CardHeader>
      <CardContent className="flex flex-col gap-5">
        <div className="flex flex-col gap-4">
          {onboardingState.demo_mode && (
            <Alert variant="info">
              <ShieldCheck data-icon="inline-start" />
              <AlertTitle>Demo walkthrough mode</AlertTitle>
              <AlertDescription>
                This session writes to a temporary directory for walkthroughs. Switch to persistent storage for real client documents.
              </AlertDescription>
            </Alert>
          )}

          {progress >= 100 ? (
            <details className="rounded-lg border border-border/60 bg-muted/20 px-3.5 py-2.5">
              <summary className="flex cursor-pointer items-center justify-between gap-2 text-xs font-medium text-foreground">
                <span className="inline-flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-primary" aria-hidden="true" />
                  All 4 setup steps complete
                </span>
                <span className="text-muted-foreground">Show steps</span>
              </summary>
              <div className="mt-3 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                {steps.map((step, index) => (
                  <div key={step.id} className="rounded-lg border border-border/60 bg-card p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-medium tabular-nums text-muted-foreground">
                        0{index + 1}
                      </span>
                      <CheckCircle2 className="h-3.5 w-3.5 text-primary" aria-label="Completed" />
                    </div>
                    <div className="mt-2 text-sm font-medium text-foreground">{step.title}</div>
                    <div className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{step.description}</div>
                  </div>
                ))}
              </div>
            </details>
          ) : (
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {steps.map((step, index) => {
                const Icon = step.icon;
                const complete =
                  (step.id === "connect" && apiReady) ||
                  (step.id === "knowledge" && (docsReady || demoSeeded)) ||
                  (step.id === "ask" && docsReady) ||
                  (step.id === "inspect" && docsReady);
                return (
                  <div key={step.id} className="rounded-lg border border-border/60 bg-muted/25 p-3.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-medium tabular-nums text-muted-foreground">
                        <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                        0{index + 1}
                      </span>
                      {complete ? (
                        <CheckCircle2 className="h-4 w-4 text-primary" aria-label="Completed" />
                      ) : (
                        <span className="size-2 rounded-full bg-muted-foreground/40" aria-hidden="true" />
                      )}
                    </div>
                    <div className="mt-2.5 text-sm font-medium text-foreground">{step.title}</div>
                    <div className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{step.description}</div>
                  </div>
                );
              })}
            </div>
          )}

          <details className="rounded-lg border border-border/60 bg-muted/20 px-3.5 py-2.5">
            <summary className="cursor-pointer text-xs font-medium text-muted-foreground hover:text-foreground">
              Sample corpus for walkthroughs
            </summary>
            <div className="mt-3 flex flex-col gap-3">
              <p className="text-xs leading-relaxed text-muted-foreground">
                Load built-in sample documents when you want to test queries right away. For your own files, use the Documents tab.
              </p>
              <Separator />
              <div className="flex flex-wrap gap-2">
                <Button variant="outline" size="sm" onClick={onSeedDemo} disabled={!apiReady || isSeedingDemo}>
                  <Play data-icon="inline-start" />
                  {isSeedingDemo ? "Loading sample docs" : demoSeeded ? "Refresh sample docs" : "Load sample docs"}
                </Button>
                <Button variant="ghost" size="sm" onClick={() => onOpenTab("documents")}>
                  Open Documents
                </Button>
              </div>
            </div>
          </details>
        </div>

        {activeMode === "guided" ? (
          <div className="space-y-2.5">
            <p className="text-xs font-medium text-muted-foreground">Quick-try prompts</p>
            <div className="grid gap-3 sm:grid-cols-2">
              {examples.map((query) => (
                <ExampleQueryButton key={query.query} query={query} onAskExample={onAskExample} />
              ))}
            </div>
          </div>
        ) : (
          <Empty className="min-h-[160px]">
            <EmptyHeader>
              <EmptyMedia>
                <FileSearch />
              </EmptyMedia>
              <EmptyTitle>Advanced setup</EmptyTitle>
              <EmptyDescription>
                Configure model providers, tune retrieval parameters, and inspect extraction previews before sharing this workspace.
              </EmptyDescription>
            </EmptyHeader>
            <EmptyContent>
              <Button variant="outline" onClick={() => onOpenTab("config")}>Open Configuration</Button>
              <Button variant="outline" onClick={() => onOpenTab("quality")}>Open Quality</Button>
            </EmptyContent>
          </Empty>
        )}
      </CardContent>
    </Card>
  );
}

export default OnboardingFlow;
