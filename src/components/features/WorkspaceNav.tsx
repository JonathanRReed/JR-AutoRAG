import { useState, type KeyboardEvent } from "react";
import { BookOpen, ChartNoAxesCombined, ChevronsLeft, ChevronsRight, CircleHelp, FileText, Keyboard, Layers, MessageCircle, Moon, Search, Settings2, SlidersHorizontal, Sun } from "lucide-react";
import type { DocumentOut } from "@/types";

export const destinations = [
  { id: "query", label: "Ask", icon: MessageCircle, keywords: "query questions answers chat" },
  { id: "documents", label: "Library", icon: BookOpen, keywords: "documents upload files folders" },
  { id: "quality", label: "Optimize", icon: SlidersHorizontal, keywords: "quality evaluation rankings experiments" },
  { id: "config", label: "Settings", icon: Settings2, keywords: "configuration models API connection" },
] as const;
export const tools = [
  { id: "home", label: "Setup", icon: CircleHelp, keywords: "home demo samples readiness" },
  { id: "metrics", label: "Metrics", icon: ChartNoAxesCombined, keywords: "traces cache activity" },
] as const;
export type WorkspaceView = (typeof destinations)[number]["id"] | (typeof tools)[number]["id"];

export function initialView(): WorkspaceView {
  const id = typeof window === "undefined" ? null : localStorage.getItem("activeTab");
  return [...destinations, ...tools].find(item => item.id === id)?.id ?? "query";
}

function moveFocus(event: KeyboardEvent<HTMLElement>) {
  const buttons = Array.from(event.currentTarget.querySelectorAll("button"));
  const current = buttons.indexOf(event.target as HTMLButtonElement);
  if (current < 0) return;
  const targets: Record<string, number> = {
    Home: 0, End: buttons.length - 1, ArrowUp: current - 1, ArrowLeft: current - 1,
    ArrowDown: current + 1, ArrowRight: current + 1,
  };
  const index = targets[event.key];
  if (index === undefined) return;
  event.preventDefault();
  buttons[(index + buttons.length) % buttons.length]?.focus();
}

export type ApiStatus = "Checking API" | "Retrying API" | "API online" | "API offline" | "API delayed" | "Check API";

type Props = {
  view: WorkspaceView;
  navigate: (view: WorkspaceView) => void;
  files: DocumentOut[];
  read: (id: string) => void;
  apiStatus: ApiStatus;
  provider: string;
  dark: boolean;
  theme: () => void;
  commands: () => void;
  shortcuts: () => void;
};

export function WorkspaceNav({ view, navigate, files, read, apiStatus, provider, dark, theme, commands, shortcuts }: Props) {
  const [compact, setCompact] = useState(() => localStorage.getItem("jr-compact") === "1");
  const active = tools.some(item => item.id === view) ? "config" : view;
  const iconButton = "grid size-10 shrink-0 place-items-center rounded-lg text-muted-foreground hover:bg-accent hover:text-foreground";
  const mode = dark ? "Switch to light mode" : "Switch to dark mode";
  const collapse = compact ? "Expand sidebar" : "Collapse sidebar";
  return (
    <aside className={`order-last flex shrink-0 flex-col border-t bg-sidebar text-sidebar-foreground pb-[env(safe-area-inset-bottom)] md:order-first md:min-h-0 md:border-r md:border-t-0 md:p-3 ${compact ? "md:w-[72px]" : "md:w-60"}`}>
      <div className="mb-5 hidden items-center justify-between md:flex">
        {!compact && <div className="flex items-center gap-2 px-2"><Layers className="size-6 text-primary" /><h1 className="font-editorial text-xl">JR AutoRAG</h1></div>}
        <button className={iconButton} aria-label={collapse} title={collapse} aria-expanded={!compact}
          onClick={() => { localStorage.setItem("jr-compact", compact ? "0" : "1"); setCompact(v => !v); }}>
          {compact ? <ChevronsRight className="size-4" /> : <ChevronsLeft className="size-4" />}
        </button>
      </div>
      <button onClick={commands} aria-label="Open command palette" title="Find files and actions"
        className="mb-4 hidden h-10 shrink-0 items-center gap-2 rounded-lg border bg-background px-3 text-sm text-muted-foreground hover:border-primary/50 md:flex">
        <Search className="size-4" />{!compact && <>Find <kbd className="ml-auto font-mono text-xs">⌘ J</kbd></>}
      </button>
      <nav aria-label="Main navigation" onKeyDown={moveFocus} className="grid grid-cols-4 gap-1 p-1 md:grid-cols-1 md:p-0">
        {destinations.map(({ id, label, icon: Icon }) => (
          <button key={id} id={`tab-${id}`} aria-label={label} title={label} aria-controls={`tabpanel-${id}`}
            aria-current={active === id ? "page" : undefined} onClick={() => navigate(id)}
            className={`flex min-h-12 flex-col items-center justify-center gap-1 rounded-lg text-xs md:min-h-11 md:flex-row md:gap-3 md:text-sm ${compact ? "" : "md:justify-start md:px-3"} ${active === id ? "bg-accent font-medium text-accent-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground"}`}>
            <Icon aria-hidden className={`size-[18px] ${active === id ? "text-primary" : ""}`} />
            <span className={compact ? "md:hidden" : ""}>{label}</span>
            {!compact && id === "documents" && <span aria-label="Document count" className="ml-auto hidden text-xs tabular-nums md:inline">{files.length}</span>}
          </button>
        ))}
      </nav>
      <div className="hidden min-h-0 flex-1 overflow-y-auto md:block">
        {!compact && files.length > 0 && <section aria-label="Quick access" className="mt-6 border-t pt-4">
          <h2 className="mb-2 px-3 text-xs font-medium text-muted-foreground">Recently added</h2>
          {[...files].sort((a,b) => (b.created_at ?? "").localeCompare(a.created_at ?? "")).slice(0,6).map(doc =>
            <button key={doc.id} title={doc.title} onClick={() => read(doc.id)} className="flex w-full items-center gap-2 rounded-md px-3 py-2 text-left text-sm hover:bg-accent">
              <FileText className="size-4 shrink-0 text-muted-foreground" /><span className="truncate">{doc.title}</span>
            </button>)}
        </section>}
      </div>
      {!compact && <button onClick={() => navigate("config")} className="mb-2 hidden truncate rounded-md px-3 py-2 text-left text-sm hover:bg-accent md:block" aria-label="Current provider">{provider}</button>}
      <div className={`hidden items-center border-t pt-2 md:flex ${compact ? "flex-col" : ""}`}>
        <button title={apiStatus} aria-label="API connection settings" onClick={() => navigate("config")}
          className="flex min-h-10 items-center gap-2 rounded-md px-2 text-xs hover:bg-muted">
          <span className={`size-2 rounded-full ${apiStatus === "API online" ? "bg-success" : apiStatus === "API offline" ? "bg-warning" : "bg-muted-foreground"}`} />
          {!compact && apiStatus}
        </button>
        <button className={iconButton + (compact ? "" : " ml-auto")} onClick={shortcuts} aria-label="Keyboard shortcuts" title="Keyboard shortcuts"><Keyboard className="size-4" /></button>
        <button className={iconButton} onClick={theme} aria-label={mode} title={mode}>{dark ? <Sun className="size-4" /> : <Moon className="size-4" />}</button>
      </div>
    </aside>
  );
}
