import { ArrowRight, BookOpen, CheckCircle2, Circle, Plug, Cpu, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { OnboardingState } from "@/types";
import type { WorkspaceView } from "./WorkspaceNav";

type Props = {
  onboarding: OnboardingState | null;
  apiReady: boolean;
  docsReady: boolean;
  modelsReady: boolean;
  securityReady: boolean;
  isSeedingDemo: boolean;
  onSeedDemo: () => void;
  onOpenTab: (id: WorkspaceView) => void;
  onAskExample: (question: string) => void;
};

export function OnboardingFlow({ onboarding, apiReady, docsReady, modelsReady, securityReady, isSeedingDemo, onSeedDemo, onOpenTab, onAskExample }: Props) {
  const rows = [
    { icon: Plug, label: apiReady ? "API connected" : "Connect the API", done: apiReady, view: "config" },
    { icon: BookOpen, label: docsReady ? "Indexed files" : "Add documents", done: docsReady, view: "documents" },
    { icon: Cpu, label: modelsReady ? "Models selected" : "Choose models", done: modelsReady, view: "config" },
    { icon: ShieldCheck, label: securityReady ? "Security checks passed" : "Review data policy", done: securityReady, view: "config" },
  ] as const;
  const seeded = Boolean(onboarding?.demo_document_count);
  return (
    <div className="min-w-0 space-y-7">
      <section>
        <h2 className="mb-3 font-editorial text-2xl">Workspace setup</h2>
        <div className="divide-y border-y">
          {rows.map(({ icon: Icon, label, done, view }) => (
            <button key={label} onClick={() => onOpenTab(view)} className="flex w-full items-center gap-3 px-1 py-4 text-left text-sm hover:text-primary">
              <Icon className="size-4" />{label}
              {done ? <CheckCircle2 className="ml-auto size-4 text-success" aria-label="Complete" /> : <Circle className="ml-auto size-4 text-muted-foreground" aria-label="Pending" />}
            </button>
          ))}
        </div>
      </section>
      <section>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-editorial text-xl">Sample documents</h3>
          <Button variant="outline" size="sm" disabled={!apiReady || isSeedingDemo} onClick={onSeedDemo}>
            {isSeedingDemo ? "Loading…" : seeded ? "Refresh samples" : "Load samples"}
          </Button>
        </div>
        {onboarding?.demo_mode && <p className="mt-3 text-sm text-warning">This demo uses temporary storage.</p>}
        {seeded && onboarding?.example_queries.slice(0,4).map(({ query }) => (
          <button key={query} onClick={() => onAskExample(query)} className="mt-2 flex w-full items-center gap-3 rounded-lg bg-muted p-3 text-left text-sm hover:bg-accent">
            {query}<ArrowRight className="ml-auto size-4 shrink-0" />
          </button>
        ))}
      </section>
    </div>
  );
}
