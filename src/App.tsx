import { selectLocalChatModel } from "./lib/local-models";
import { ScopedActivity } from "./lib/scoped-activity";
import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  Check,
  Command,
  Copy,
  Database,
  FileCheck2,
  FileText,
  FolderSync,
  Home,
  MessageSquare,
  Moon,
  Plug,
  Search,
  Settings,
  ShieldCheck,
  Sun,
  TerminalSquare,
  Trash2,
  Trophy,
} from "lucide-react";

import { ErrorBoundary } from "@/components/ErrorBoundary";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useToast } from "@/components/ui/toast";
import { LoadingSpinner } from "@/components/ui/loading";
import { buildApiUrl, normalizeApiBaseUrl, resolveDefaultApiBaseUrl } from "@/lib/api-url";
import { requestDocumentTrust, type TrustUpdateResult } from "@/lib/document-trust";
import { useMonitoringStream } from "@/lib/use-monitoring-stream";
import { TrustLabel } from "@/components/features/TrustLabel";

const AdvancedRAGSettings = lazy(() => import("@/components/features/AdvancedRAGSettings").then(m => ({ default: m.AdvancedRAGSettings })));
const ChatInterface = lazy(() => import("@/components/features/ChatInterface").then(m => ({ default: m.ChatInterface })));
const CommandPalette = lazy(() => import("@/components/features/CommandPalette").then(m => ({ default: m.CommandPalette })));
const DocumentReaderDrawer = lazy(() => import("@/components/features/DocumentReaderDrawer").then(m => ({ default: m.DocumentReaderDrawer })));
const EnterpriseStatusPanel = lazy(() => import("@/components/features/EnterpriseStatusPanel").then(m => ({ default: m.EnterpriseStatusPanel })));
const IngestPanel = lazy(() => import("@/components/features/IngestPanel").then(m => ({ default: m.IngestPanel })));
const MetricsDashboard = lazy(() => import("@/components/features/MetricsDashboard").then(m => ({ default: m.MetricsDashboard })));
const OnboardingFlow = lazy(() => import("@/components/features/OnboardingFlow").then(m => ({ default: m.OnboardingFlow })));
const ProviderConfig = lazy(() => import("@/components/features/ProviderConfig").then(m => ({ default: m.ProviderConfig })));
const ProviderCarousel = lazy(() => import("@/components/features/ProviderCarousel").then(m => ({ default: m.ProviderCarousel })));
const QualityCockpit = lazy(() => import("@/components/features/QualityCockpit").then(m => ({ default: m.QualityCockpit })));
const ShortcutsModal = lazy(() => import("@/components/features/ShortcutsModal").then(m => ({ default: m.ShortcutsModal })));
const TraceLog = lazy(() => import("@/components/features/TraceLog").then(m => ({ default: m.TraceLog })));
const PresetSelector = lazy(() => import("@/components/features/PresetSelector").then(m => ({ default: m.PresetSelector })));
const WatchedFoldersCard = lazy(() => import("@/components/features/WatchedFoldersCard").then(m => ({ default: m.WatchedFoldersCard })));

import "./index.css";
import type {
  AppConfig,
  CacheStats,
  DocumentOut,
  DocumentSpanResponse,
  IngestResponse,
  InstallReportResponse,
  LocalProviderInfo,
  ModelStatus,
  ProviderConfig as ProviderConfigType,
  ProviderProfile,
  QueryResponse,
  UploadBatch,
  RetrievalDefaults,
  RoleSelection,
  SecurityPostureResponse,
  TraceOut,
  ChatSession,
  ChatTurn,
  PresetLevel,
  QueryMode,
  SubsystemBackendConfig,
  OCRPolicy,
  DemoSeedResponse,
  OnboardingState,
  PIIRedactionState,
  TrustLevel,
} from "@/types";

const defaultBaseUrl = resolveDefaultApiBaseUrl();

const formatNumber = (value?: number) =>
  typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "0.00";

const toMessage = (error: unknown) => {
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
};

const originOf = (value: string) => {
  try {
    return new URL(normalizeApiBaseUrl(value)).origin;
  } catch {
    return null;
  }
};

type ConnectionCheck = { ok: true } | { ok: false; reason: string };

// Bound each heartbeat/Connect probe so a hung host cannot spin Connect forever.
// Deadline settles the caller-facing promise even when fetch/body ignore abort.
export const CONNECTION_CHECK_TIMEOUT_MS = 10_000;

export type ConnectionProbeTimeout = {
  timeoutMs: number;
};

const defaultConnectionProbeTimeout: ConnectionProbeTimeout = {
  timeoutMs: CONNECTION_CHECK_TIMEOUT_MS,
};

let connectionProbeTimeout: ConnectionProbeTimeout = defaultConnectionProbeTimeout;

// Injectable timeout for tests. Prefer this over exporting mutable settle/epoch flags.
export const setConnectionProbeTimeoutForTests = (timeout: ConnectionProbeTimeout | null) => {
  connectionProbeTimeout = timeout == null ? defaultConnectionProbeTimeout : timeout;
};

export const setConnectionCheckTimeoutMsForTests = (ms: number | null) => {
  setConnectionProbeTimeoutForTests(ms == null ? null : { timeoutMs: ms });
};

// Status text is not rendered; tests observe every write through this hook.
let statusObserverForTests: ((status: string) => void) | null = null;
export const observeStatusForTests = (observer: ((status: string) => void) | null) => {
  statusObserverForTests = observer;
};

// Operation identity. Every operation captures the applied connection once, when
// it starts, and uses that same immutable value for its transport (URL + key) and
// for deciding whether any later state write, toast, refresh, or poll may still
// happen. Connect to another URL/key replaces the value; retrying the applied
// URL/key keeps it. Nothing defaults to "whatever is current now" after an await,
// so an old handler can never pair its own transport with a newer generation.
export type ConnectionScope = Readonly<{
  generation: number;
  baseUrl: string;
  apiKey: string;
}>;

// Thrown by scoped polling once its connection has been replaced.
export class StaleConnectionError extends Error {
  constructor() {
    super("Connection changed before this operation finished");
    this.name = "StaleConnectionError";
  }
}

const JSON_HEADERS: HeadersInit = { "Content-Type": "application/json" };

const scopedHeaders = (scope: ConnectionScope, extra?: HeadersInit) => {
  const merged = new Headers(extra);
  // The scope's key is the only key this operation may send.
  merged.delete("X-API-Key");
  const trimmedKey = scope.apiKey.trim();
  if (trimmedKey) {
    merged.set("X-API-Key", trimmedKey);
  }
  return merged;
};

const scopedFetch = (scope: ConnectionScope, path: string, init?: RequestInit) =>
  fetch(buildApiUrl(scope.baseUrl, path), { ...init, headers: scopedHeaders(scope, init?.headers) });

// Connection status is owned by checkConnection (heartbeat and Connect). Data
// requests never write it, so a late response from a replaced connection can't.
const scopedFetchJson = async <T,>(scope: ConnectionScope, path: string, init?: RequestInit): Promise<T> => {
  const response = await scopedFetch(scope, path, init);
  if (!response.ok) {
    throw new Error(await response.text());
  }
  return response.json();
};

const isHttpUrl = (value: string) => {
  try {
    const { protocol } = new URL(value);
    return protocol === "http:" || protocol === "https:";
  } catch {
    return false;
  }
};

// Minimal fields agreed by api/app/schemas/security.py SecurityPostureResponse
// and src/types.ts SecurityPostureResponse. Present with auth on or off.
const SECURITY_POSTURE_LEVELS = new Set([
  "local_only",
  "client_ready",
  "needs_attention",
  "unsafe",
]);

const isSecurityPostureProbeBody = (value: unknown): boolean => {
  if (!value || typeof value !== "object") {
    return false;
  }
  const body = value as Record<string, unknown>;
  if (typeof body.level !== "string" || !SECURITY_POSTURE_LEVELS.has(body.level)) {
    return false;
  }
  if (typeof body.summary !== "string") {
    return false;
  }
  const settings = body.settings;
  if (!settings || typeof settings !== "object") {
    return false;
  }
  return typeof (settings as Record<string, unknown>).auth_enabled === "boolean";
};

// Fetch + posture body parse only. AbortError from fetch/body propagates so the
// bounded wrapper can classify timeout vs external cancel. JSON parse failures
// stay "unexpected response" and are not confused with abort.
const runConnectionProbe = async (
  baseUrl: string,
  apiKey: string,
  signal: AbortSignal,
): Promise<ConnectionCheck> => {
  const health = await fetch(buildApiUrl(baseUrl, "/healthz"), { method: "GET", signal });
  if (!health.ok) {
    return { ok: false, reason: `returned HTTP ${health.status} for /healthz` };
  }
  const key = apiKey.trim();
  const probe = await fetch(buildApiUrl(baseUrl, "/security/posture"), {
    method: "GET",
    headers: key ? { "X-API-Key": key } : undefined,
    signal,
  });
  if (probe.status === 401 || probe.status === 403) {
    return { ok: false, reason: `rejected the API key (HTTP ${probe.status})` };
  }
  if (!probe.ok) {
    return { ok: false, reason: `returned HTTP ${probe.status} for /security/posture` };
  }
  const text = await probe.text();
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return { ok: false, reason: "returned an unexpected response for /security/posture" };
  }
  if (!isSecurityPostureProbeBody(body)) {
    return { ok: false, reason: "returned an unexpected response for /security/posture" };
  }
  return { ok: true };
};

// Shared by heartbeat and Connect. Settles at the deadline independently of
// whether fetch or the response body honor abort, while still aborting the
// transport and cleaning the timer + external listener. A late probe result
// cannot resolve again after the operation has settled.
const checkConnection = (
  baseUrl: string,
  apiKey: string,
  signal: AbortSignal,
): Promise<ConnectionCheck> => {
  // Without a scheme, fetch resolves the URL against the page, and the UI
  // server answers every unknown path with index.html and HTTP 200.
  if (!isHttpUrl(baseUrl)) {
    return Promise.resolve({ ok: false, reason: "is not an http:// or https:// URL" });
  }
  if (signal.aborted) {
    return Promise.resolve({ ok: false, reason: "is unreachable" });
  }

  const local = new AbortController();
  let settled = false;

  return new Promise<ConnectionCheck>(resolve => {
    let timer: ReturnType<typeof setTimeout> | undefined;

    const finish = (result: ConnectionCheck) => {
      if (settled) {
        return;
      }
      settled = true;
      if (timer !== undefined) {
        clearTimeout(timer);
      }
      signal.removeEventListener("abort", onExternalAbort);
      resolve(result);
    };

    const onExternalAbort = () => {
      local.abort();
      finish({ ok: false, reason: "is unreachable" });
    };
    signal.addEventListener("abort", onExternalAbort);

    timer = setTimeout(() => {
      local.abort();
      finish({ ok: false, reason: "timed out" });
    }, connectionProbeTimeout.timeoutMs);

    runConnectionProbe(baseUrl, apiKey, local.signal).then(
      result => {
        if (signal.aborted) {
          finish({ ok: false, reason: "is unreachable" });
          return;
        }
        if (local.signal.aborted) {
          finish({ ok: false, reason: "timed out" });
          return;
        }
        finish(result);
      },
      () => {
        if (signal.aborted) {
          finish({ ok: false, reason: "is unreachable" });
          return;
        }
        if (local.signal.aborted) {
          finish({ ok: false, reason: "timed out" });
          return;
        }
        finish({ ok: false, reason: "is unreachable" });
      },
    );
  });
};

const readStoredJson = <T,>(key: string, fallback: T): T => {
  if (typeof window === "undefined") {
    return fallback;
  }
  const saved = localStorage.getItem(key);
  if (!saved) {
    return fallback;
  }
  try {
    return JSON.parse(saved) as T;
  } catch {
    localStorage.removeItem(key);
    return fallback;
  }
};

const formatDateTime = (value?: string) => {
  if (!value) return "Unknown";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "Unknown";
  }
  return date.toLocaleString();
};

type TabId = "home" | "config" | "documents" | "query" | "quality" | "metrics";

const tabs: { id: TabId; label: string; icon: typeof Settings }[] = [
  { id: "home", label: "Home", icon: Home },
  { id: "config", label: "Configuration", icon: Settings },
  { id: "documents", label: "Documents", icon: FileText },
  { id: "query", label: "Query", icon: MessageSquare },
  { id: "quality", label: "Quality", icon: Trophy },
  { id: "metrics", label: "Metrics", icon: BarChart3 },
];

const validTabs = tabs.map(tab => tab.id);

export function App() {
  const { toast } = useToast();
  // Applied connection: every request uses these. The inputs edit the draft
  // values, which are applied only when the user clicks Connect.
  const [baseUrl, setBaseUrl] = useState(defaultBaseUrl);
  const [apiKey, setApiKey] = useState(() => {
    if (typeof window === "undefined") {
      return "";
    }
    // Only reuse a session key that was saved for the origin we start on.
    if (sessionStorage.getItem("jr-autorag-api-key-origin") !== originOf(defaultBaseUrl)) {
      return "";
    }
    return sessionStorage.getItem("jr-autorag-api-key") || "";
  });
  const [draftBaseUrl, setDraftBaseUrl] = useState(baseUrl);
  const [draftApiKey, setDraftApiKey] = useState(apiKey);
  const [connectAttempt, setConnectAttempt] = useState(0);
  const pendingConnect = useRef<AbortController | null>(null);
  // Numbers each status probe of the applied connection (heartbeat tick or a
  // Connect retry). Only the latest one started may write isConnected.
  const latestStatusProbe = useRef(0);
  // The applied connection as one immutable value (see ConnectionScope). Connect
  // replaces it when the URL/key change. Operations capture it at their start.
  const appliedConnection = useRef<ConnectionScope>(Object.freeze({ generation: 0, baseUrl, apiKey }));
  const [activities] = useState(() => new ScopedActivity());
  const currentScope = () => appliedConnection.current;
  const isCurrentScope = (scope: ConnectionScope) => scope === appliedConnection.current;
  const [status, setStatusState] = useState("");
  const setStatus = (value: string) => {
    statusObserverForTests?.(value);
    setStatusState(value);
  };
  const [isConnected, setIsConnected] = useState(false); // New state for reliable connection tracking
  const [isTestingConnection, setIsTestingConnection] = useState(false);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [documents, setDocuments] = useState<DocumentOut[]>([]);
  const [trustPendingId, setTrustPendingId] = useState<string | null>(null);
  const [traces, setTraces] = useState<TraceOut[]>([]);
  const [cacheStats, setCacheStats] = useState<CacheStats | null>(null);
  const [securityPosture, setSecurityPosture] = useState<SecurityPostureResponse | null>(null);
  // What the server is running, from GET /config/policy. null when unknown.
  const [piiRedaction, setPiiRedaction] = useState<PIIRedactionState | null>(null);
  // An unsaved change to the redaction checkbox. null when there is none. It
  // is kept out of the config draft, which every save sends: only the provider
  // settings' Save Configuration sends it, so applying a provider or saving
  // another panel cannot turn redaction off as a side effect.
  const [piiRequiredDraft, setPiiRequiredDraft] = useState<boolean | null>(null);
  const latestPolicyRead = useRef(0);
  // Advanced on each successful config save. A GET /config that started before
  // the latest one holds an older config, and the next save would send it back.
  const configWrites = useRef(0);
  // Only the latest posture read applies, from a refresh or after a save.
  const latestPostureRead = useRef(0);
  const [question, setQuestion] = useState(() => {
    if (typeof window === "undefined") return "";
    return localStorage.getItem("jr-autorag-question-draft") ?? "";
  });
  const [lastQueryError, setLastQueryError] = useState<string | null>(null);
  const [lastFailedQuestion, setLastFailedQuestion] = useState<string | null>(null);
  const [showMobileConnection, setShowMobileConnection] = useState(false);
  const [isCommandPaletteOpen, setIsCommandPaletteOpen] = useState(false);
  const [isShortcutsModalOpen, setIsShortcutsModalOpen] = useState(false);
  const [readerDocumentId, setReaderDocumentId] = useState<string | null>(null);
  const [docSearchQuery, setDocSearchQuery] = useState("");
  const [highlightedDocumentId, setHighlightedDocumentId] = useState<string | null>(null);
  const [copiedDoctorCmd, setCopiedDoctorCmd] = useState(false);
  const doctorCopyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const apiUrlInputRef = useRef<HTMLInputElement>(null);
  const [queryResult, setQueryResult] = useState<QueryResponse | null>(null);
  // The connection that produced queryResult. null when it is unknown (a restored session).
  const [queryResultScope, setQueryResultScope] = useState<ConnectionScope | null>(null);
  const [chatHistory, setChatHistory] = useState<ChatTurn[]>(() => {
    return readStoredJson("chatHistory", []);
  });
  const [savedSessions, setSavedSessions] = useState<ChatSession[]>(() => {
    return readStoredJson("savedSessions", []);
  });
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const currentSessionIdRef = useRef(currentSessionId);
  useEffect(() => {
    currentSessionIdRef.current = currentSessionId;
  }, [currentSessionId]);
  const [currentTraceId, setCurrentTraceId] = useState<string | null>(null);
  // Each Ask gets a query id. Cancel and cleanup compare that id, not only the
  // connection, so a cancelled query cannot clear a newer one on the same
  // URL/key. The stream's scope keeps origin/key bound for cancel POSTs.
  type ActiveQueryTransport = {
    queryId: number;
    scope: ConnectionScope;
    controller: AbortController;
  };
  const queryIdSeq = useRef(0);
  const activeQueryTransport = useRef<ActiveQueryTransport | null>(null);
  const [selectedDocumentIds, setSelectedDocumentIds] = useState<string[]>(() => {
    return readStoredJson<string[]>("jr-autorag-selected-docs", []);
  });
  const [ingestTitle, setIngestTitle] = useState("Getting Started");
  const [ingestText, setIngestText] = useState("Paste onboarding doc content here...");
  const [isSavingConfig, setIsSavingConfig] = useState(false);
  const [isIngesting, setIsIngesting] = useState(false);
  const [isQuerying, setIsQuerying] = useState(false);
  const [activeStage, setActiveStage] = useState<string | null>(null);
  const [progress, setProgress] = useState<{
    stage: string;
    message: string;
    detail?: string;
    progress?: number;
    elapsed_ms?: number;
    estimated_remaining_ms?: number;
  } | null>(null);
  const discardActiveQuery = () => {
    const active = activeQueryTransport.current;
    if (!active) return null;
    activeQueryTransport.current = null;
    active.controller.abort();
    setIsQuerying(false);
    setActiveStage(null);
    setProgress(null);
    setCurrentTraceId(null);
    return active;
  };
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [evaluationSummary, setEvaluationSummary] = useState("");
  const [selectedProfile, setSelectedProfile] = useState("Default");
  const [newProfileName, setNewProfileName] = useState("Default");
  const [modelOptions, setModelOptions] = useState<string[]>([]);
  const [localProviders, setLocalProviders] = useState<LocalProviderInfo[]>([]);
  const [localProvidersStatus, setLocalProvidersStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [localSelections, setLocalSelections] = useState<Record<string, RoleSelection>>({});
  const [isUploadingFile, setIsUploadingFile] = useState(false);
  const [isClearingCache, setIsClearingCache] = useState(false);
  const [onboarding, setOnboarding] = useState<OnboardingState | null>(null);
  const [isSeedingDemo, setIsSeedingDemo] = useState(false);
  const [onboardingMode, setOnboardingMode] = useState<"guided" | "advanced">("guided");
  const [ingestSync, setIngestSync] = useState(true);
  const [langextractProfileOverride, setLangextractProfileOverride] = useState("__global__");
  const [langextractPromptOverride, setLangextractPromptOverride] = useState("");
  const [activeTab, setActiveTab] = useState<TabId>(() => {
    if (typeof window === "undefined") return "home";
    const saved = localStorage.getItem("activeTab");
    if (saved && validTabs.includes(saved as TabId)) {
      return saved as TabId;
    }
    return "home";
  });
  const [visitedTabs, setVisitedTabs] = useState<Set<TabId>>(() => new Set([activeTab]));

  useEffect(() => {
    localStorage.setItem("activeTab", activeTab);
    setVisitedTabs(prev => (prev.has(activeTab) ? prev : new Set([...prev, activeTab])));
  }, [activeTab]);
  const [modelStatus, setModelStatus] = useState<ModelStatus>({
    embedding: "unknown",
    reranker: "unknown",
  });
  const [checklistDismissed, setChecklistDismissed] = useState(false);
  const [isCheckingModels, setIsCheckingModels] = useState(false);
  const [isExportingInstallReport, setIsExportingInstallReport] = useState(false);
  const [isDownloadingEmbedding, setIsDownloadingEmbedding] = useState(false);
  const [isDownloadingReranker, setIsDownloadingReranker] = useState(false);
  const [modelActionMessage, setModelActionMessage] = useState("");
  const [isDarkMode, setIsDarkMode] = useState(() => {
    if (typeof window !== "undefined") {
      return localStorage.getItem("jr-autorag-theme") !== "light";
    }
    return true;
  });
  const fileInputRef = useRef<HTMLInputElement>(null);
  const buildHeaders = useCallback(
    (extra?: HeadersInit) => {
      const merged = new Headers(extra);
      const trimmedKey = apiKey.trim();
      if (trimmedKey) {
        merged.set("X-API-Key", trimmedKey);
      }
      return merged;
    },
    [apiKey],
  );
  const [activePreset, setActivePreset] = useState<PresetLevel>(() => {
    if (typeof window !== "undefined") {
      const saved = localStorage.getItem("jr-autorag-preset") as PresetLevel | null;
      if (saved && ["turbo", "fast", "balanced", "thorough", "ultra_accurate"].includes(saved)) {
        return saved;
      }
    }
    return "balanced";
  });
  const [queryMode, setQueryMode] = useState<QueryMode>(() => {
    if (typeof window !== "undefined") {
      const saved = localStorage.getItem("jr-autorag-query-mode");
      if (saved === "grounded" || saved === "open_domain") {
        return saved;
      }
    }
    return "grounded";
  });

  // Persist user workbench state
  useEffect(() => {
    if (typeof window === "undefined") return;
    if (question) {
      localStorage.setItem("jr-autorag-question-draft", question);
    } else {
      localStorage.removeItem("jr-autorag-question-draft");
    }
  }, [question]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    localStorage.setItem("jr-autorag-selected-docs", JSON.stringify(selectedDocumentIds));
  }, [selectedDocumentIds]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    localStorage.setItem("jr-autorag-query-mode", queryMode);
  }, [queryMode]);

  useEffect(() => {
    localStorage.setItem("chatHistory", JSON.stringify(chatHistory));
  }, [chatHistory]);

  useEffect(() => {
    localStorage.setItem("savedSessions", JSON.stringify(savedSessions));
  }, [savedSessions]);

  useEffect(() => {
    localStorage.setItem("jr-autorag-preset", activePreset);
  }, [activePreset]);

  useEffect(() => {
    if (config?.query_mode) {
      setQueryMode(config.query_mode);
    }
  }, [config?.query_mode]);

  useEffect(() => {
    if (typeof window === "undefined") {
      return;
    }
    const trimmed = apiKey.trim();
    const origin = originOf(baseUrl);
    if (trimmed && origin) {
      sessionStorage.setItem("jr-autorag-api-key", trimmed);
      sessionStorage.setItem("jr-autorag-api-key-origin", origin);
    } else {
      sessionStorage.removeItem("jr-autorag-api-key");
      sessionStorage.removeItem("jr-autorag-api-key-origin");
    }
  }, [apiKey, baseUrl]);

  useEffect(() => {
    if (isDarkMode) {
      document.documentElement.classList.add("dark");
      localStorage.setItem("jr-autorag-theme", "dark");
    } else {
      document.documentElement.classList.remove("dark");
      localStorage.setItem("jr-autorag-theme", "light");
    }
  }, [isDarkMode]);

  useEffect(() => {
    const onGlobalSingleKeyShortcut = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (typeof document !== "undefined" && document.querySelector('[role="dialog"]')) {
        return;
      }
      const isShiftCmdD = (event.metaKey || event.ctrlKey) && event.shiftKey && event.key.toLowerCase() === "d";
      const isPlainD = !event.metaKey && !event.ctrlKey && !event.altKey && !event.shiftKey && event.key.toLowerCase() === "d";
      if (isShiftCmdD || isPlainD) {
        event.preventDefault();
        setIsDarkMode(prev => !prev);
        return;
      }
      const isQuestionMark = event.key === "?" && !event.metaKey && !event.ctrlKey && !event.altKey;
      if (isQuestionMark) {
        event.preventDefault();
        setIsShortcutsModalOpen(true);
      }
    };
    window.addEventListener("keydown", onGlobalSingleKeyShortcut);
    return () => window.removeEventListener("keydown", onGlobalSingleKeyShortcut);
  }, []);

  const chatEndRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => () => {
    if (doctorCopyTimerRef.current) clearTimeout(doctorCopyTimerRef.current);
  }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setIsCommandPaletteOpen(false);
        setIsShortcutsModalOpen(false);
        setReaderDocumentId(null);
        setActiveTab("query");
        requestAnimationFrame(() => {
          composerRef.current?.focus();
        });
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "j") {
        e.preventDefault();
        setIsShortcutsModalOpen(false);
        setIsCommandPaletteOpen(prev => !prev);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  // Only for child components that issue their own requests (QualityCockpit).
  // App operations use scopedFetch/scopedFetchJson with a captured scope.
  const buildUrl = (path: string) => buildApiUrl(baseUrl, path);
  const fetchJson = scopedFetchJson;
  const monitoringStream = useMonitoringStream(baseUrl, apiKey, isConnected);
  const liveWatchers = monitoringStream.snapshot?.watchers ?? null;

  useEffect(() => {
    const controller = new AbortController();
    const check = async () => {
      const probe = ++latestStatusProbe.current;
      const result = await checkConnection(baseUrl, apiKey, controller.signal);
      if (!controller.signal.aborted && probe === latestStatusProbe.current) {
        setIsConnected(result.ok);
      }
    };

    // Initial check
    check();

    // Periodically check every 20 seconds
    const id = setInterval(check, 20000);
    return () => {
      controller.abort();
      clearInterval(id);
    };
  }, [baseUrl, apiKey]);

  useEffect(() => () => pendingConnect.current?.abort(), []);

  const refreshLocalProviders = async (scope: ConnectionScope, signal?: AbortSignal) => {
    const owns = () => !signal?.aborted && isCurrentScope(scope);
    if (!owns()) return;
    setLocalProvidersStatus("loading");
    try {
      const providers = await fetchJson<LocalProviderInfo[]>(scope, "/providers/local", { signal });
      if (!owns()) return;
      setLocalProviders(providers);
      setLocalProvidersStatus("ready");
      if (!providers.length) {
        setStatus("No local runtimes detected. Launch Ollama or LM Studio and rescan.");
      }
    } catch (error) {
      if (!owns()) return;
      setLocalProvidersStatus("error");
      setStatus(`Local provider scan failed: ${toMessage(error)}`);
    }
  };

  // Polls on the scope the upload/ingest started on, and stops (throwing
  // StaleConnectionError) as soon as that connection is replaced.
  const waitForDocumentReady = async (scope: ConnectionScope, documentId: string, label?: string) => {
    const timeoutMs = 120_000;
    const intervalMs = 1500;
    const deadline = Date.now() + timeoutMs;
    let lastDocs: DocumentOut[] = [];
    const ensureCurrent = () => {
      if (!isCurrentScope(scope)) throw new StaleConnectionError();
    };

    while (Date.now() < deadline) {
      ensureCurrent();
      const docs = await fetchJson<DocumentOut[]>(scope, "/documents");
      ensureCurrent();
      lastDocs = docs;
      const doc = docs.find(item => item.id === documentId);
      if (doc) {
        const processingStatus = doc.metadata?.processing_status;
        if (!processingStatus || processingStatus === "ready") {
          setDocuments(docs);
          if (label) {
            setStatus(`${label} ready`);
          }
          return;
        }
        if (processingStatus === "error") {
          const detail = doc.metadata?.processing_error || "Document processing failed";
          throw new Error(detail);
        }
      }
      if (label) {
        setStatus(`${label} processing...`);
      }
      await new Promise(resolve => setTimeout(resolve, intervalMs));
    }

    ensureCurrent();
    if (lastDocs.length) {
      setDocuments(lastDocs);
    }
    throw new Error("Document processing timed out");
  };

  const handleDeleteDocument = async (id: string, title: string) => {
    const confirmed = window.confirm(`Delete "${title}"? This cannot be undone.`);
    if (!confirmed) {
      return;
    }
    // Captured after confirm: the delete goes to the connection applied when the
    // user confirmed it, and only that connection's UI may hear about it.
    const scope = currentScope();
    try {
      const response = await scopedFetch(scope, `/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      if (!isCurrentScope(scope)) return;
      setStatus(`Deleted ${title}`);
      toast({ title: "Document deleted", description: title, variant: "success" });
      void refreshAll(scope);
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      setStatus(`Delete failed: ${toMessage(error)}`);
      toast({ title: "Delete failed", description: toMessage(error), variant: "error" });
    }
  };

  // Trust goes to the connection applied when the user confirmed, through the
  // same scoped transport (base URL and key) as every other document call.
  const handleSetDocumentTrust = async (documentId: string, trustLevel: TrustLevel): Promise<TrustUpdateResult> => {
    const scope = currentScope();
    const result = await requestDocumentTrust((path, init) => scopedFetch(scope, path, init), documentId, trustLevel);
    if (result.ok && isCurrentScope(scope)) {
      void refreshAll(scope);
    }
    return result;
  };

  // A withheld source belongs to the connection that answered. After a switch
  // to another API, or when a saved session is restored, the answer is still on
  // screen but its document ids mean nothing to the applied connection, or
  // worse, name a different document there. Trust actions from the answer are
  // only offered while the answer's connection is the applied one.
  const answerTrustAllowed = queryResultScope !== null && isCurrentScope(queryResultScope);
  const handleSetDocumentTrustFromAnswer = async (documentId: string, trustLevel: TrustLevel): Promise<TrustUpdateResult> => {
    if (queryResultScope === null || !isCurrentScope(queryResultScope)) {
      return { ok: false, status: null, message: "This answer came from another connection. Ask again to change its sources." };
    }
    return handleSetDocumentTrust(documentId, trustLevel);
  };

  const handleToggleDocumentTrust = async (doc: DocumentOut) => {
    const next: TrustLevel = doc.trust_level === "verified" ? "unverified" : "verified";
    if (
      next === "verified" &&
      !window.confirm(`Mark "${doc.title}" verified? Its text will be used in answers even if it contains text addressed to the assistant.`)
    ) {
      return;
    }
    const scope = currentScope();
    setTrustPendingId(doc.id);
    const result = await handleSetDocumentTrust(doc.id, next);
    setTrustPendingId(null);
    if (!isCurrentScope(scope)) return;
    if (result.ok) {
      toast({ title: next === "verified" ? "Marked verified" : "Marked unverified", description: doc.title, variant: "success" });
    } else {
      toast({ title: "Trust not changed", description: result.message, variant: "error" });
    }
  };

  const handleDeleteAllDocuments = async () => {
    if (!window.confirm("Are you sure you want to clear ALL ingested documents? This cannot be undone.")) {
      return;
    }
    const scope = currentScope();
    setStatus("Clearing knowledge base...");
    try {
      const response = await scopedFetch(scope, "/documents", {
        method: "DELETE",
        headers: JSON_HEADERS,
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      if (!isCurrentScope(scope)) return;
      setStatus("Knowledge base cleared");
      toast({ title: "Knowledge base cleared", description: "All documents deleted", variant: "success" });
      void refreshAll(scope);
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      setStatus(`Clear failed: ${toMessage(error)}`);
      toast({ title: "Clear failed", description: toMessage(error), variant: "error" });
    }
  };

  // Redaction can be on although the saved config says off (AUTORAG_PII_REDACT),
  // so the control needs the running state. Admin-only and absent on older
  // APIs: a failure means unknown, not an error worth reporting.
  const refreshPiiRedaction = async (scope: ConnectionScope, signal?: AbortSignal) => {
    // Only the latest read applies: one started before a save must not land after it.
    const read = ++latestPolicyRead.current;
    const isCurrent = () => !signal?.aborted && isCurrentScope(scope) && read === latestPolicyRead.current;
    try {
      const policy = await fetchJson<{ pii_redaction?: PIIRedactionState }>(scope, "/config/policy", { signal });
      if (!isCurrent()) return;
      // A lock the server puts on the control stays until a read that
      // reports the running state says otherwise.
      setPiiRedaction(previous => policy.pii_redaction ?? (previous?.env_enabled ? previous : null));
    } catch {
      if (!isCurrent()) return;
      setPiiRedaction(previous => (previous?.env_enabled ? previous : null));
    }
  };

  // The scope is required: a refresh always reads through, and may only apply
  // to, the connection its operation started on.
  const refreshAll = async (scope: ConnectionScope, signal?: AbortSignal) => {
    const isCurrent = () => !signal?.aborted && isCurrentScope(scope);
    if (!isCurrent()) return;
    // Not part of the load status below: it is optional.
    void refreshPiiRedaction(scope, signal);

    type Settled<T> = { ok: true; value: T } | { ok: false; error: unknown; aborted: boolean };

    const loadOne = async <T,>(path: string): Promise<Settled<T>> => {
      try {
        const value = await fetchJson<T>(scope, path, { signal });
        return { ok: true, value };
      } catch (error) {
        const aborted = Boolean(signal?.aborted) || (error instanceof DOMException && error.name === "AbortError");
        return { ok: false, error, aborted };
      }
    };

    // Each independently authorized load applies as soon as it settles. A hung
    // or 403 admin request must not block read-scoped documents.
    const failures: string[] = [];
    let applied = 0;
    let sawAbort = false;

    const apply = async <T,>(
      path: string,
      label: string,
      onSuccess: (value: T) => void,
    ) => {
      const result = await loadOne<T>(path);
      if (!isCurrent()) return;
      if (!result.ok) {
        if (result.aborted) {
          sawAbort = true;
          return;
        }
        failures.push(`${label} (${toMessage(result.error)})`);
        return;
      }
      onSuccess(result.value);
      applied += 1;
    };

    const configWritesAtRead = configWrites.current;
    const postureRead = ++latestPostureRead.current;
    await Promise.all([
      apply<DocumentOut[]>("/documents", "documents", value => {
        setDocuments(value);
      }),
      apply<AppConfig>("/config", "config", value => {
        if (configWrites.current !== configWritesAtRead) return;
        setConfig(value);
        setSelectedProfile(value.profile);
        setNewProfileName(value.profile);
      }),
      apply<TraceOut[]>("/monitoring/traces", "traces", value => {
        setTraces(value);
      }),
      apply<CacheStats>("/monitoring/cache", "cache", value => {
        setCacheStats(value);
      }),
      apply<SecurityPostureResponse>("/security/posture", "security posture", value => {
        if (postureRead === latestPostureRead.current) setSecurityPosture(value);
      }),
    ]);

    if (!isCurrent() || sawAbort) return;

    if (failures.length === 0) {
      setStatus("API data loaded");
    } else if (applied > 0) {
      setStatus(`Partial API data loaded; unavailable: ${failures.join(", ")}`);
    } else {
      setStatus(`Failed to load data: ${failures.join(", ")}`);
    }
  };

  const refreshOnboarding = async (scope: ConnectionScope, signal?: AbortSignal) => {
    const owns = () => !signal?.aborted && isCurrentScope(scope);
    if (!owns()) return;
    try {
      const data = await fetchJson<OnboardingState>(scope, "/onboarding", { signal });
      if (!owns()) return;
      setOnboarding(data);
    } catch (error) {
      if (!owns()) return;
      setStatus(`Onboarding failed to load: ${toMessage(error)}`);
    }
  };

  const refreshModelStatus = async (scope: ConnectionScope, embeddingModel?: string, rerankerModel?: string) => {
    if (!embeddingModel && !rerankerModel) {
      return;
    }
    if (!isCurrentScope(scope)) return;
    const finishActivity = activities.begin(scope, setIsCheckingModels);
    try {
      const status = await fetchJson<ModelStatus>(scope, "/config/models/status", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify({
          embedding_model: embeddingModel,
          reranker_model: rerankerModel,
        }),
      });
      if (!isCurrentScope(scope)) return;
      setModelStatus(status);
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      setModelStatus({
        embedding: "error",
        reranker: "error",
        embedding_message: toMessage(error),
        reranker_message: toMessage(error),
      });
    } finally {
      finishActivity();
    }
  };

  const downloadInstallReport = async () => {
    const scope = currentScope();
    const finishActivity = activities.begin(scope, setIsExportingInstallReport);
    try {
      const report = await fetchJson<InstallReportResponse>(scope, "/install/report");
      // A report for a replaced connection is not offered under the new one.
      if (!isCurrentScope(scope)) return;
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      const timestamp = report.generated_at.replace(/[:.]/g, "-");
      link.href = url;
      link.download = `jr-autorag-install-report-${timestamp}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      toast({ title: "Install report exported", description: report.status, variant: "success" });
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      setStatus(`Install report export failed: ${toMessage(error)}`);
      toast({ title: "Install report export failed", description: toMessage(error), variant: "error" });
    } finally {
      finishActivity();
    }
  };

  const downloadModel = async (kind: "embedding" | "reranker") => {
    if (!config?.retrieval) {
      return;
    }
    const model =
      kind === "embedding" ? config.retrieval.embedding_model : config.retrieval.reranker_model;
    if (!model) {
      return;
    }
    const scope = currentScope();
    const { embedding_model: embeddingModel, reranker_model: rerankerModel } = config.retrieval;
    const finishActivity = activities.begin(scope, kind === "embedding" ? setIsDownloadingEmbedding : setIsDownloadingReranker);
    try {
      await fetchJson(scope, "/config/models/download", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify({ kind, model }),
      });
      if (!isCurrentScope(scope)) return;
      const message = `Downloaded ${kind} model`;
      setStatus(message);
      setModelActionMessage(message);
      await refreshModelStatus(scope, embeddingModel, rerankerModel);
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      const message = `Download failed: ${toMessage(error)}`;
      setStatus(message);
      setModelActionMessage(message);
    } finally {
      finishActivity();
    }
  };

  const deleteModel = async (kind: "embedding" | "reranker") => {
    if (!config?.retrieval) {
      return;
    }
    const model =
      kind === "embedding" ? config.retrieval.embedding_model : config.retrieval.reranker_model;
    if (!model) {
      return;
    }
    const confirmed = window.confirm(`Remove cached ${kind} model "${model}"?`);
    if (!confirmed) {
      return;
    }
    const scope = currentScope();
    const { embedding_model: embeddingModel, reranker_model: rerankerModel } = config.retrieval;
    try {
      await fetchJson(scope, "/config/models/delete", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify({ kind, model }),
      });
      if (!isCurrentScope(scope)) return;
      const message = `Removed ${kind} model cache`;
      setStatus(message);
      setModelActionMessage(message);
      await refreshModelStatus(scope, embeddingModel, rerankerModel);
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      const message = `Remove failed: ${toMessage(error)}`;
      setStatus(message);
      setModelActionMessage(message);
    }
  };

  useEffect(() => {
    const controller = new AbortController();
    const scope = currentScope();
    void refreshAll(scope, controller.signal);
    void refreshOnboarding(scope, controller.signal);
    void refreshLocalProviders(scope, controller.signal);
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseUrl, apiKey, connectAttempt]);

  useEffect(() => {
    setLocalSelections(prev => {
      const next = { ...prev };
      localProviders.forEach(provider => {
        if (!next[provider.base_url]) {
          const fallback = selectLocalChatModel(provider.models, provider.running);
          next[provider.base_url] = {
            planner: fallback,
            gatherer: fallback,
            generator: fallback,
          };
        }
      });
      return next;
    });
  }, [localProviders]);

  useEffect(() => {
    setSelectedDocumentIds(prev => prev.filter(id => documents.some(doc => doc.id === id)));
  }, [documents]);

  useEffect(() => {
    if (!config?.retrieval) {
      return;
    }
    void refreshModelStatus(
      currentScope(),
      config.retrieval.embedding_model,
      config.retrieval.reranker_model,
    );
  }, [config?.retrieval?.embedding_model, config?.retrieval?.reranker_model]);

  // Editing the draft while Connect is pending cancels that attempt, so a
  // superseded attempt never applies and never overwrites the newer draft.
  const cancelPendingConnect = () => {
    if (!pendingConnect.current) return;
    pendingConnect.current.abort();
    pendingConnect.current = null;
    setIsTestingConnection(false);
  };

  const handleDraftBaseUrlChange = (value: string) => {
    cancelPendingConnect();
    // A key is only valid for the origin it was entered for. When the draft
    // moves to another origin, drop the draft key so it is never sent there
    // implicitly; when it moves back to the applied origin, restore the applied key.
    const nextOrigin = originOf(value);
    if (nextOrigin !== originOf(draftBaseUrl)) {
      setDraftApiKey(nextOrigin === originOf(baseUrl) ? apiKey : "");
    }
    setDraftBaseUrl(value);
  };

  const handleTestConnection = async () => {
    const nextBaseUrl = normalizeApiBaseUrl(draftBaseUrl);
    const nextApiKey = draftApiKey.trim();
    // Retrying the applied URL and key doesn't restart the heartbeat, so the
    // retry takes a probe number and older ticks can't overwrite its result.
    const retriesApplied = nextBaseUrl === baseUrl && nextApiKey === apiKey;
    const probe = retriesApplied ? ++latestStatusProbe.current : 0;
    const ownsStatus = () => !retriesApplied || probe === latestStatusProbe.current;
    pendingConnect.current?.abort();
    const controller = new AbortController();
    pendingConnect.current = controller;
    setIsTestingConnection(true);
    setStatus(`Connecting to ${nextBaseUrl}...`);
    const result = await checkConnection(nextBaseUrl, nextApiKey, controller.signal);
    if (controller.signal.aborted) {
      return;
    }
    pendingConnect.current = null;
    setIsTestingConnection(false);
    if (!result.ok) {
      // The previous connection stays applied and the drafts stay editable.
      if (retriesApplied && ownsStatus()) {
        setIsConnected(false);
      }
      const message = retriesApplied
        ? `${nextBaseUrl} ${result.reason}.`
        : `${nextBaseUrl} ${result.reason}. Still using ${baseUrl}.`;
      setStatus(`Connect failed: ${message}`);
      toast({ title: "Connect failed", description: message, variant: "error" });
      return;
    }
    setStatus(`Connected to ${nextBaseUrl}`);
    if (ownsStatus()) {
      setIsConnected(true);
    }
    toast({ title: "Connected", description: nextBaseUrl, variant: "success" });
    // Data loaded with another URL or key must not be shown under this one,
    // for example admin-only config after switching to a read-only key.
    if (!retriesApplied) {
      appliedConnection.current = Object.freeze({
        generation: appliedConnection.current.generation + 1,
        baseUrl: nextBaseUrl,
        apiKey: nextApiKey,
      });
      activities.reset();
      discardActiveQuery();
      setConfig(null);
      setPiiRequiredDraft(null);
      setDocuments([]);
      setTraces([]);
      setCacheStats(null);
      setSecurityPosture(null);
      setPiiRedaction(null);
      setOnboarding(null);
      setLocalProviders([]);
      setLocalSelections({});
      setSelectedDocumentIds([]);
      setReaderDocumentId(null);
    }
    setBaseUrl(nextBaseUrl);
    setApiKey(nextApiKey);
    setDraftBaseUrl(nextBaseUrl);
    setDraftApiKey(nextApiKey);
    setConnectAttempt(attempt => attempt + 1);
  };

  const handleSelectProfile = (name: string) => {
    setSelectedProfile(name);
    setConfig(cfg => {
      if (!cfg) {
        return cfg;
      }
      const profile = cfg.provider_profiles?.find(p => p.name === name);
      return profile ? { ...cfg, profile: name, provider: profile.provider } : cfg;
    });
  };

  const handleAddProfile = () => {
    if (!config?.provider || !newProfileName.trim()) {
      return;
    }
    const profile: ProviderProfile = { name: newProfileName.trim(), provider: config.provider };
    setConfig(cfg =>
      cfg
        ? {
          ...cfg,
          provider_profiles: [...(cfg.provider_profiles ?? []), profile],
          profile: profile.name,
        }
        : cfg,
    );
    setSelectedProfile(profile.name);
    setStatus(`Saved profile "${profile.name}"`);
    toast({ title: "Profile saved", description: profile.name, variant: "success" });
  };

  const persistConfigIn = async (scope: ConnectionScope, nextConfig: AppConfig, message = "Configuration saved") => {
    const finishActivity = activities.begin(scope, setIsSavingConfig);
    try {
      const updated = await fetchJson<AppConfig>(scope, "/config", {
        method: "PUT",
        headers: JSON_HEADERS,
        body: JSON.stringify({ ...nextConfig, profile: selectedProfile }),
      });
      if (!isCurrentScope(scope)) return;
      // After the scope check: a save that lands on a connection the user has
      // left must not discard the config read of the connection they are on.
      configWrites.current += 1;
      setConfig(updated);
      // What was read before the save no longer says what is running. Unknown
      // until it is read again, and the posture depends on it too.
      // A server-side override does not change with a save, so the lock it
      // puts on the control stays until a fresh read says otherwise.
      setPiiRedaction(previous => (previous?.env_enabled ? previous : null));
      void refreshPiiRedaction(scope);
      const postureRead = ++latestPostureRead.current;
      setSecurityPosture(null);
      void fetchJson<SecurityPostureResponse>(scope, "/security/posture").then(
        posture => {
          if (isCurrentScope(scope) && postureRead === latestPostureRead.current) setSecurityPosture(posture);
        },
        () => {},
      );
      setStatus(message);
      toast({ title: "Configuration saved", description: nextConfig.provider?.name || "Provider updated", variant: "success" });
    } catch (error) {
      if (!isCurrentScope(scope)) throw error;
      console.error("Error saving configuration:", error);
      setStatus(`Save failed: ${toMessage(error)}`);
      toast({ title: "Save failed", description: toMessage(error), variant: "error" });
      throw error;
    } finally {
      finishActivity();
    }
  };
  const persistConfig = (nextConfig: AppConfig, message?: string) =>
    persistConfigIn(currentScope(), nextConfig, message);

  const handleSaveConfig = async (): Promise<boolean> => {
    if (!config) {
      return false;
    }
    try {
      await persistConfig(config);
      return true;
    } catch {
      return false;
    }
  };

  // Save Configuration in the provider settings: the one save that sends an
  // unsaved redaction change.
  const handleSaveProviderConfig = async (): Promise<boolean> => {
    if (!config) {
      return false;
    }
    // Not while the server forces redaction on: the box is locked then, and
    // an edit made before that was known must not be saved from behind it.
    const draft = piiRedaction?.env_enabled ? null : piiRequiredDraft;
    const scope = currentScope();
    try {
      await persistConfigIn(
        scope,
        draft !== null && config.data_policy
          ? { ...config, data_policy: { ...config.data_policy, pii_redaction_required: draft } }
          : config,
      );
      // Saved on this connection. Clear the edit that was sent, and keep a
      // newer one, or one made on another connection since.
      if (isCurrentScope(scope)) setPiiRequiredDraft(current => (current === draft ? null : current));
      return true;
    } catch {
      return false;
    }
  };

  const handleFetchDocumentSpan = async (
    documentId: string,
    startChar: number,
    endChar: number,
    contextChars: number,
  ): Promise<DocumentSpanResponse | null> => {
    const scope = currentScope();
    try {
      const qs = new URLSearchParams({
        start_char: String(startChar),
        end_char: String(endChar),
        context_chars: String(contextChars),
      });
      const res = await scopedFetch(scope, `/documents/${encodeURIComponent(documentId)}/span?${qs.toString()}`);
      if (!res.ok || !isCurrentScope(scope)) return null;
      return (await res.json()) as DocumentSpanResponse;
    } catch {
      return null;
    }
  };

  const handleScanWatchers = async () => {
    const scope = currentScope();
    try {
      const res = await scopedFetch(scope, "/monitoring/watchers/scan", { method: "POST" });
      if (!isCurrentScope(scope)) return;
      if (res.ok) {
        const data = await res.json().catch(() => null) as { enabled?: boolean; message?: string } | null;
        if (!isCurrentScope(scope)) return;
        if (data && data.enabled === false) {
          toast({
            title: "Watcher not active",
            description: data.message || "Add a watched folder before running a scan.",
            variant: "info",
          });
          return;
        }
        toast({ title: "Watcher scan started", description: "Checking watched folders for changes.", variant: "success" });
        void refreshAll(scope);
      } else {
        toast({ title: "Watcher scan unavailable", description: `Server returned HTTP ${res.status}.`, variant: "info" });
      }
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      toast({ title: "Watcher scan failed", description: toMessage(error), variant: "error" });
    }
  };

  const handleCopyDoctorCommand = async () => {
    try {
      await navigator.clipboard.writeText("bun run doctor");
      setCopiedDoctorCmd(true);
      if (doctorCopyTimerRef.current) clearTimeout(doctorCopyTimerRef.current);
      doctorCopyTimerRef.current = setTimeout(() => setCopiedDoctorCmd(false), 1500);
    } catch {
      // Clipboard may be unavailable.
    }
  };

  const handleDiscoverModels = async () => {
    if (!config?.provider) {
      return;
    }
    const scope = currentScope();
    setStatus("Discovering models...");
    try {
      const models = await fetchJson<string[]>(scope, "/config/models", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(config.provider),
      });
      if (!isCurrentScope(scope)) return;
      setModelOptions(models);
      setStatus(`Found ${models.length} models`);
      toast({ title: "Models discovered", description: `${models.length} options found`, variant: "success" });
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      console.error("Error discovering models:", error);
      setStatus(`Model discovery failed: ${toMessage(error)}`);
      toast({ title: "Model discovery failed", description: toMessage(error), variant: "error" });
    }
  };

  const handleIngest = async () => {
    const scope = currentScope();
    const finishActivity = activities.begin(scope, setIsIngesting);
    try {
      const payload: Record<string, unknown> = {
        title: ingestTitle,
        text: ingestText,
        sync: ingestSync,
        ocr_policy: config?.ingest?.ocr?.policy,
      };
      if (langextractProfileOverride !== "__global__") {
        payload.langextract_profile_override = langextractProfileOverride;
      }
      const promptOverride = langextractPromptOverride.trim();
      if (promptOverride) {
        payload.langextract_prompt_override = promptOverride;
      }
      const result = await fetchJson<IngestResponse>(scope, "/documents/text", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(payload),
      });
      if (!isCurrentScope(scope)) return;
      setStatus(`Processing ${result.title}...`);
      setIngestText("");
      await waitForDocumentReady(scope, result.document_id, result.title);
      if (!isCurrentScope(scope)) return;
      toast({ title: "Ingest queued", description: result.title, variant: "success" });
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      setStatus(`Ingest failed: ${toMessage(error)}`);
      toast({ title: "Ingest failed", description: toMessage(error), variant: "error" });
    } finally {
      finishActivity();
    }
  };

  const handleAsk = async (overrideQuestion?: string, isRegenerate = false) => {
    if (isQuerying) return;

    const currentQuestion = overrideQuestion || question;
    if (!currentQuestion.trim()) return;
    const queryId = ++queryIdSeq.current;
    const queryScope = currentScope();
    const controller = new AbortController();
    const queryTransport: ActiveQueryTransport = {
      queryId,
      scope: queryScope,
      controller,
    };
    activeQueryTransport.current = queryTransport;
    const ownsQuery = () => activeQueryTransport.current?.queryId === queryId;
    const connectionStillCurrent = () => isCurrentScope(queryScope);
    const mayApplyQueryUi = () => ownsQuery() && connectionStillCurrent();

    // NEW: Session persistence logic
    let localSessionId = currentSessionId;
    let initialHistory: ChatTurn[] = chatHistory;

    if (isRegenerate) {
      initialHistory = chatHistory.slice(0, chatHistory[chatHistory.length - 1]?.role === "assistant" ? -1 : undefined);
      setChatHistory(initialHistory);
    } else {
      initialHistory = [...chatHistory, { role: "user", content: currentQuestion }];
      setChatHistory(initialHistory);
      setQuestion("");
    }

    if (!localSessionId) {
      localSessionId = crypto.randomUUID();
      setCurrentSessionId(localSessionId);
      const firstMsg = currentQuestion;
      const title = firstMsg.length > 40 ? firstMsg.slice(0, 37) + "..." : firstMsg;
      const newSession: ChatSession = {
        id: localSessionId,
        title,
        history: initialHistory,
        queryResult: null,
        createdAt: new Date().toISOString(),
      };
      setSavedSessions(prev => [newSession, ...prev]);
    } else {
      setSavedSessions(prev => prev.map(s => s.id === localSessionId ? { ...s, history: initialHistory } : s));
    }

    setIsQuerying(true);
    setQueryResult(null);
    setQueryResultScope(null);
    setLastQueryError(null);
    setLastFailedQuestion(null);
    setActiveStage("planning");
    setProgress(null);

    const STREAM_INACTIVITY_MS = 45_000;
    let inactivityTimer: ReturnType<typeof setTimeout> | null = null;
    let timedOut = false;
    const clearInactivityTimer = () => {
      if (inactivityTimer !== null) {
        clearTimeout(inactivityTimer);
        inactivityTimer = null;
      }
    };
    const armInactivityTimer = () => {
      clearInactivityTimer();
      inactivityTimer = setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, STREAM_INACTIVITY_MS);
    };

    try {
      // Use currentQuestion instead of state 'question'
      const useFilter = selectedDocumentIds.length > 0 && selectedDocumentIds.length < documents.length;

      // Earlier turns only: the server adds the question itself, so a trailing
      // copy of it here would reach the model twice. Each answer goes back with
      // its proof; the server sends an answer to the model only if it verifies.
      // historyToSend is a prefix of initialHistory, so the indexes the server
      // reports in history_turns_withheld are indexes into initialHistory too.
      let historyToSend = initialHistory;
      const lastItem = historyToSend.length > 0 ? historyToSend[historyToSend.length - 1] : null;
      if (lastItem && lastItem.role === "user" && lastItem.content === currentQuestion) {
        historyToSend = historyToSend.slice(0, -1);
      }
      // The proof is left off a turn that has none: a 0.3.0 API refuses a null there.
      const historyPayload = historyToSend.map(turn => (
        turn.screening_proof
          ? { role: turn.role, content: turn.content, screening_proof: turn.screening_proof }
          : { role: turn.role, content: turn.content }
      ));

      const payload = useFilter
        ? { question: currentQuestion, document_ids: selectedDocumentIds, history: historyPayload, conversation_id: localSessionId, query_mode: queryMode }
        : { question: currentQuestion, history: historyPayload, conversation_id: localSessionId, query_mode: queryMode };
      const response = await scopedFetch(queryScope, "/query/stream", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!response.ok || !response.body) {
        throw new Error(await response.text());
      }

      // Connection status stays with heartbeat/Connect ownership. A late stream
      // after a failed probe or a connection switch must not restore Connected.
      if (!mayApplyQueryUi()) {
        return;
      }

      const body = response.body;
      if (!body) {
        throw new Error("Response body is null");
      }

      const reader = body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let receivedResult = false;

      while (true) {
        if (controller.signal.aborted || !ownsQuery()) {
          clearInactivityTimer();
          try {
            await reader.cancel();
          } catch {
            // Reader may already be closed by fetch abort.
          }
          if (timedOut && ownsQuery()) {
            throw new Error("Stream timed out after 45 seconds of inactivity.");
          }
          break;
        }
        armInactivityTimer();
        let readResult: Awaited<ReturnType<typeof reader.read>>;
        try {
          readResult = await reader.read();
        } finally {
          clearInactivityTimer();
        }
        if (timedOut && ownsQuery()) {
          throw new Error("Stream timed out after 45 seconds of inactivity.");
        }
        const { value, done } = readResult;
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const chunk = buffer.slice(0, boundary).trim();
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");
          if (!chunk.startsWith("data:")) {
            continue;
          }
          const payloadText = chunk.replace(/^data:\s*/, "");
          let event: { type?: string; data?: any };
          try {
            event = JSON.parse(payloadText);
          } catch {
            continue;
          }
          if (event.type === "step") {
            if (mayApplyQueryUi() && localSessionId === currentSessionIdRef.current) {
              setQueryResult(prev => {
                const base: QueryResponse = prev ?? {
                  answer: "",
                  chunks: [],
                  sources: [],
                  trace_id: "",
                  metrics: {},
                  steps: [],
                };
                return {
                  ...base,
                  steps: [...(base.steps ?? []), event.data],
                };
              });
            }
          }
          if (event.type === "token") {
            const text = event.data?.text ?? "";
            if (text) {
              if (mayApplyQueryUi() && localSessionId === currentSessionIdRef.current) {
                setQueryResult(prev => {
                  const base: QueryResponse = prev ?? {
                    answer: "",
                    chunks: [],
                    sources: [],
                    trace_id: "",
                    metrics: {},
                    steps: [],
                  };
                  return {
                    ...base,
                    answer: `${base.answer}${text}`,
                  };
                });
              }
            }
          }
          if (event.type === "stage") {
            if (mayApplyQueryUi() && localSessionId === currentSessionIdRef.current) {
              setActiveStage(event.data?.name ?? null);
            }
          }
          if (event.type === "progress") {
            if (mayApplyQueryUi() && localSessionId === currentSessionIdRef.current) {
              setProgress(event.data);
              if (event.data?.trace_id) {
                setCurrentTraceId(event.data.trace_id);
              }
            }
          }

          if (event.type === "result") {
            receivedResult = true;
            const notSent = new Set<number>(Array.isArray(event.data.history_turns_withheld) ? event.data.history_turns_withheld : []);
            const updatedHistory: ChatTurn[] = [
              // What the server says about this request decides the mark: a turn
              // it sent this time is no longer marked.
              ...initialHistory.map((turn, index) => {
                if (notSent.has(index)) return { ...turn, not_sent: true };
                if (!turn.not_sent) return turn;
                const { not_sent: _cleared, ...sent } = turn;
                return sent;
              }),
              {
                role: "assistant",
                content: event.data.answer,
                screening_proof: event.data.screening_proof ?? null,
                ...(event.data.history_sent === false
                  ? { history_not_sent: event.data.history_not_sent_reason ?? "no_generation_call" }
                  : {}),
              }
            ];

            if (mayApplyQueryUi() && localSessionId === currentSessionIdRef.current) {
              setQueryResult(event.data);
              setQueryResultScope(queryScope);
              setStatus("Query succeeded");
              setActiveStage(null);
              setProgress(null);
              setChatHistory(updatedHistory);
            }

            // Session list keeps the answer under its session id; do not refresh
            // API data or toast when this stream's connection was replaced.
            if (mayApplyQueryUi()) {
              setSavedSessions(prev => prev.map(s =>
                s.id === localSessionId ? { ...s, history: updatedHistory, queryResult: event.data } : s
              ));
              void refreshAll(queryScope);
              toast({ title: "Query complete", description: "Results updated", variant: "success" });
            }
          }
          if (event.type === "error") {
            const message = event.data?.message ?? "Query failed";
            throw new Error(message);
          }
        }
      }

      if (!timedOut && (controller.signal.aborted || !ownsQuery())) {
        return;
      }

      if (!receivedResult) {
        throw new Error("Query ended before returning a result");
      }
    } catch (error) {
      if (!timedOut && (controller.signal.aborted || !ownsQuery())) {
        return;
      }
      if (!ownsQuery() || !connectionStillCurrent()) {
        return;
      }
      const errorMessage = timedOut ? "Stream timed out after 45 seconds of inactivity." : toMessage(error);
      console.error("Query execution error:", error);
      setStatus(`Query failed: ${errorMessage}`);
      setLastQueryError(errorMessage);
      setLastFailedQuestion(currentQuestion);

      setQueryResult((currentPartial) => {
        if (mayApplyQueryUi() && currentPartial?.answer && localSessionId === currentSessionIdRef.current) {
          const partialAnswer = currentPartial.answer + "\n\n*[Generation interrupted due to error]*";
          const updatedHistory = [
            ...initialHistory,
            { role: "assistant", content: partialAnswer }
          ];
          setChatHistory(updatedHistory);
          setSavedSessions(prev => prev.map(s =>
            s.id === localSessionId ? { ...s, history: updatedHistory } : s
          ));
        }
        return currentPartial;
      });

      toast({ title: "Query interrupted", description: errorMessage, variant: "error" });
    } finally {
      clearInactivityTimer();
      if (activeQueryTransport.current?.queryId === queryId) {
        activeQueryTransport.current = null;
        setIsQuerying(false);
        setActiveStage(null);
        setProgress(null);
        setCurrentTraceId(null);
      }
    }
  };

  const handleCancelQuery = async () => {
    const transport = activeQueryTransport.current;
    if (!transport) return;
    const cancelledQueryId = transport.queryId;
    const traceId = currentTraceId;
    const cancelPath = `/query/cancel${traceId ? `?trace_id=${encodeURIComponent(traceId)}` : ""}`;

    // Stop the local stream immediately and release ownership so a same-connection
    // Ask can start. A delayed cancel response must not clear that newer query.
    if (activeQueryTransport.current?.queryId === cancelledQueryId) {
      discardActiveQuery();
    } else {
      transport.controller.abort();
    }

    if (!traceId) {
      // No trace id yet, so there is nothing to ask the server to cancel. Only the
      // local stream stopped; the server may still finish this query.
      const message = "Stopped streaming. The server had not reported this query yet, so it was not asked to cancel.";
      setStatus(message);
      toast({ title: "Stopped streaming", description: message, variant: "info" });
      return;
    }

    // A late cancel reply may only report on the connection and query it was sent
    // for: not after a newer Ask, and not after Connect applied another URL/key.
    const noNewerQuery = () => queryIdSeq.current === cancelledQueryId && isCurrentScope(transport.scope);

    try {
      const response = await scopedFetch(transport.scope, cancelPath, { method: "POST" });
      if (!response.ok) {
        const detail = await response.text().catch(() => "");
        const message = detail.trim() || `Cancel failed (${response.status})`;
        if (noNewerQuery()) {
          setStatus(`Cancel failed: ${message}`);
          toast({ title: "Cancel failed", description: message, variant: "error" });
        }
        return;
      }
      if (noNewerQuery()) {
        setStatus("Query cancelled");
        toast({ title: "Query cancelled", variant: "info" });
      }
    } catch (e) {
      console.error("Cancel failed", e);
      if (noNewerQuery()) {
        setStatus(`Cancel failed: ${toMessage(e)}`);
        toast({ title: "Cancel failed", description: toMessage(e), variant: "error" });
      }
    }
  };

  const handleNewChat = () => {
    setChatHistory([]);
    setQueryResult(null);
    setQueryResultScope(null);
    setCurrentSessionId(null);
    setActiveStage(null);
    setProgress(null);
    setQuestion("");
    toast({ title: "New chat started", variant: "info" });
  };

  const handleClearHistory = () => {
    if (window.confirm("Delete all saved chat history? This cannot be undone.")) {
      setSavedSessions([]);
      toast({ title: "History cleared", variant: "success" });
    }
  };

  const handleLoadSession = (session: ChatSession) => {
    setCurrentSessionId(session.id);
    setChatHistory(session.history);
    setQueryResult(session.queryResult);
    // A saved session does not record which API answered it.
    setQueryResultScope(null);
    setActiveTab("query");
    toast({ title: "Session restored", description: session.title });
  };

  const handleDeleteSession = (id: string) => {
    setSavedSessions(prev => prev.filter(s => s.id !== id));
  };

  const handleEvaluation = async () => {
    const scope = currentScope();
    const finishActivity = activities.begin(scope, setIsEvaluating);
    try {
      const payload = {
        name: "Smoke Test",
        questions: ["What is JR AutoRAG?", "How do I onboard documents?"],
      };
      const result = await fetchJson<{ average_coverage: number; average_tokens: number }>(scope, "/evaluation", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(payload),
      });
      if (!isCurrentScope(scope)) return;
      setEvaluationSummary(
        `Avg coverage ${(result.average_coverage * 100).toFixed(1)}%, Avg tokens ${result.average_tokens.toFixed(0)}`,
      );
      setStatus("Evaluation complete");
      toast({ title: "Evaluation complete", description: "Coverage and tokens updated", variant: "success" });
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      const message = `Evaluation failed: ${toMessage(error)}`;
      setEvaluationSummary(message);
      setStatus(message);
      toast({ title: "Evaluation failed", description: toMessage(error), variant: "error" });
    } finally {
      finishActivity();
    }
  };

  const handleSeedDemo = async () => {
    const scope = currentScope();
    const finishActivity = activities.begin(scope, setIsSeedingDemo);
    setStatus("Loading demo corpus...");
    try {
      const result = await fetchJson<DemoSeedResponse>(scope, "/onboarding/demo/seed", {
        method: "POST",
        headers: JSON_HEADERS,
      });
      if (!isCurrentScope(scope)) return;
      setStatus(`Demo corpus ready with ${result.document_count} ${result.document_count === 1 ? "document" : "documents"}`);
      toast({
        title: "Demo corpus ready",
        description: `${result.seeded.length} added, ${result.skipped.length} already present`,
        variant: "success",
      });
      await refreshAll(scope);
      await refreshOnboarding(scope);
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      setStatus(`Demo setup failed: ${toMessage(error)}`);
      toast({ title: "Demo setup failed", description: toMessage(error), variant: "error" });
    } finally {
      finishActivity();
    }
  };

  const handleAskExample = (query: string) => {
    setActiveTab("query");
    setQuestion(query);
    if (documents.length > 0 && !isQuerying) {
      void handleAsk(query);
    }
  };

  const handleClearCache = async () => {
    const confirmed = window.confirm(
      "Clear all cached indexes and query results? This will require a rebuild on next query."
    );
    if (!confirmed) {
      return;
    }
    const scope = currentScope();
    const finishActivity = activities.begin(scope, setIsClearingCache);
    try {
      const result = await fetchJson<{ status: string; message: string }>(scope, "/api/cache/clear", {
        method: "DELETE",
      });
      if (!isCurrentScope(scope)) return;
      setStatus(result.message || "Cache cleared");
      void refreshAll(scope);
      toast({ title: "Cache cleared", description: "All indexes and query caches reset", variant: "success" });
    } catch (error) {
      if (!isCurrentScope(scope)) return;
      setStatus(`Cache clear failed: ${toMessage(error)}`);
      toast({ title: "Cache clear failed", description: toMessage(error), variant: "error" });
    } finally {
      finishActivity();
    }
  };

  const setLocalSelection = (baseUrl: string, field: keyof RoleSelection, value: string) => {
    setLocalSelections(prev => ({
      ...prev,
      [baseUrl]: {
        planner: prev[baseUrl]?.planner ?? "",
        gatherer: prev[baseUrl]?.gatherer ?? "",
        generator: prev[baseUrl]?.generator ?? "",
        [field]: value,
      },
    }));
  };

  const applyLocalProvider = async (provider: LocalProviderInfo) => {
    const scope = currentScope();
    const selection = (localSelections[provider.base_url] || {}) as Partial<RoleSelection>;
    const ensureConfig = async () => {
      if (config) {
        return config;
      }
      setStatus("Loading configuration...");
      try {
        const cfg = await fetchJson<AppConfig>(scope, "/config");
        if (!isCurrentScope(scope)) return null;
        setConfig(cfg);
        setSelectedProfile(cfg.profile);
        setNewProfileName(cfg.profile);
        return cfg;
      } catch (error) {
        if (!isCurrentScope(scope)) return null;
        setStatus(`Failed to load configuration: ${toMessage(error)}`);
        toast({ title: "Load config failed", description: toMessage(error), variant: "error" });
        return null;
      }
    };

    const activeConfig = await ensureConfig();
    if (!activeConfig) {
      return;
    }
    const firstRunning = selectLocalChatModel(provider.models, provider.running);
    if (!firstRunning) {
      setStatus(`No models available for ${provider.name}. Install or run one first.`);
      toast({ title: "No models available", description: provider.name, variant: "error" });
      return;
    }

    // Smart fallback: try to find a running model if no selection made
    const planner = selection.planner || firstRunning;
    const generator = selection.generator || firstRunning;
    const gatherer = selection.gatherer || firstRunning;

    const nextConfig: AppConfig = {
      ...activeConfig,
      provider: {
        name: provider.name,
        base_url: provider.base_url,
        planner_model: planner,
        generator_model: generator,
        gatherer_model: gatherer,
      },
    };
    if (!isCurrentScope(scope)) return;
    setConfig(nextConfig);
    try {
      await persistConfigIn(scope, nextConfig, `Applied ${provider.name} (${planner}/${generator})`);
      if (!isCurrentScope(scope)) return;
      setStatus(`Successfully applied ${provider.name} with ${planner}`);
      toast({ title: "Provider applied", description: `${provider.name} (${planner}/${generator})`, variant: "success" });
    } catch {
      // status already updated inside persistConfig
    }
  };

  // Sends one file on the batch's scope. Refuses to send once that connection
  // has been replaced, so a stale batch can never reach the new destination.
  const uploadFileIn = async (scope: ConnectionScope, file: File): Promise<IngestResponse> => {
    if (!isCurrentScope(scope)) throw new StaleConnectionError();
    const finishActivity = activities.begin(scope, setIsUploadingFile);
    setStatus(`Uploading ${file.name}...`);
    try {
      const formData = new FormData();
      const title = file.name.replace(/\.[^.]+$/, "");
      formData.append("title", title || file.name);
      formData.append("file", file);
      formData.append("sync", String(ingestSync));
      if (config?.ingest?.ocr?.policy) {
        formData.append("ocr_policy", config.ingest.ocr.policy);
      }
      if (langextractProfileOverride !== "__global__") {
        formData.append("langextract_profile_override", langextractProfileOverride);
      }
      const promptOverride = langextractPromptOverride.trim();
      if (promptOverride) {
        formData.append("langextract_prompt_override", promptOverride);
      }
      const resp = await scopedFetch(scope, "/documents/upload", {
        method: "POST",
        body: formData,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || "Upload failed");
      }
      const result: IngestResponse = await resp.json();
      if (!isCurrentScope(scope)) throw new StaleConnectionError();
      setStatus(`Processing ${file.name}...`);
      setIngestTitle("");
      setIngestText("");
      return result;
    } catch (error) {
      if (!isCurrentScope(scope)) throw error;
      setStatus(`Upload failed: ${toMessage(error)}`);
      toast({ title: "Upload failed", description: toMessage(error), variant: "error" });
      throw error;
    } finally {
      finishActivity();
      if (isCurrentScope(scope) && fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const startUploadBatch = (): UploadBatch => {
    const scope = currentScope();
    return Object.freeze({
      isCurrent: () => isCurrentScope(scope),
      upload: (file: File) => uploadFileIn(scope, file),
      waitUntilReady: (upload: IngestResponse, label?: string) =>
        waitForDocumentReady(scope, upload.document_id, label),
    });
  };

  const updateRetrieval = (field: keyof RetrievalDefaults, value: string | number | boolean) => {
    setConfig(cfg => (cfg ? { ...cfg, retrieval: { ...cfg.retrieval, [field]: value } } : cfg));
  };

  const updateDeploymentProfile = (value: AppConfig["deployment_profile"]) => {
    setConfig(cfg => (cfg ? { ...cfg, deployment_profile: value } : cfg));
  };

  const updatePiiRedactionRequired = (value: boolean) => {
    setPiiRequiredDraft(value);
  };

  // Once the server says redaction is forced on, the box is locked. Drop an
  // edit made before that was known.
  useEffect(() => {
    if (piiRedaction?.env_enabled) setPiiRequiredDraft(null);
  }, [piiRedaction?.env_enabled]);

  const updateIngestOcrPolicy = (value: OCRPolicy) => {
    setConfig(cfg =>
      cfg
        ? {
            ...cfg,
            ingest: {
              ...cfg.ingest,
              ocr: {
                ...cfg.ingest.ocr,
                policy: value,
              },
            },
          }
        : cfg,
    );
  };

  const updateBackend = (subsystem: string, patch: Partial<SubsystemBackendConfig>) => {
    setConfig(cfg =>
      cfg
        ? (() => {
            const current = cfg.backends[subsystem];
            if (!current) {
              return cfg;
            }
            return {
              ...cfg,
              backends: {
                ...cfg.backends,
                [subsystem]: {
                  ...current,
                  ...patch,
                  subsystem: patch.subsystem ?? current.subsystem,
                  label: patch.label ?? current.label,
                  backend_id: patch.backend_id ?? current.backend_id,
                  enabled: patch.enabled ?? current.enabled,
                  settings: patch.settings ?? current.settings,
                  capabilities: {
                    ...current.capabilities,
                    ...patch.capabilities,
                  },
                },
              },
            };
          })()
        : cfg,
    );
  };

  const docsReady = documents.length > 0;
  const modelsReady = Boolean(config?.provider?.planner_model && config?.provider?.generator_model);
  const apiReady = isConnected;
  const securityLevel = securityPosture?.level ?? "needs_attention";
  const securityReady = securityLevel === "client_ready" || securityLevel === "local_only";
  const securityLabel = securityLevel.replace("_", " ");
  const securityBlockers = securityPosture?.checks.filter(check => check.status === "fail").length ?? 0;
  const readyChecks = [
    { label: "API", ready: apiReady, detail: apiReady ? "FastAPI reachable" : "Connect local API" },
    {
      label: "Models",
      ready: modelsReady,
      detail: modelsReady ? "Planner and generator selected" : "Choose local or routed models",
    },
    {
      label: "Corpus",
      ready: docsReady,
      detail: docsReady ? `${documents.length} document${documents.length === 1 ? "" : "s"} indexed` : "Ingest client documents",
    },
    {
      label: "Security",
      ready: securityReady,
      detail: securityPosture?.summary ?? "Load security posture",
    },
  ];
  const readyCount = readyChecks.filter(check => check.ready).length;
  const readyPercent = Math.round((readyCount / readyChecks.length) * 100);
  const providerName = config?.provider?.name || "No provider selected";
  const retrievalMode = activePreset.replace("_", " ");
  const demoMode = onboarding?.demo_mode ?? false;
  const readerDocument = readerDocumentId ? documents.find(doc => doc.id === readerDocumentId) ?? null : null;

  const handlePresetChange = async (newPreset: PresetLevel) => {
    const scope = currentScope();
    const previousPreset = activePreset;
    setActivePreset(newPreset);
    try {
      const updated = await fetchJson<AppConfig>(scope, `/config/presets/${newPreset}`, { method: "POST" });
      if (!isCurrentScope(scope)) return;
      setConfig(updated);
      toast({ title: "Preset applied", description: `Switched to ${newPreset.replace("_", " ")}`, variant: "success" });
    } catch (e) {
      if (!isCurrentScope(scope)) return;
      setActivePreset(previousPreset);
      toast({ title: "Preset change failed", description: toMessage(e), variant: "error" });
    }
  };

  const filteredDocuments = docSearchQuery.trim()
    ? documents.filter(doc =>
      doc.title.toLowerCase().includes(docSearchQuery.trim().toLowerCase()) ||
      (doc.metadata?.source ?? "").toLowerCase().includes(docSearchQuery.trim().toLowerCase())
    )
    : documents;
  const showHeaderFreshnessPill = Boolean(
    liveWatchers && (liveWatchers.enabled || liveWatchers.dead_letter_count > 0),
  );

  return (
    <div className="flex h-screen w-full max-w-full flex-col overflow-hidden bg-background transition-colors duration-200">
      <div className="sr-only" role="status" aria-live="polite">
        {status}
      </div>

      <header className="relative z-50 w-full max-w-full flex-none border-b border-border/70 bg-background/95">
        <div className="mx-auto grid w-full min-w-0 max-w-[1600px] grid-cols-[minmax(0,1fr)_auto] items-center gap-2 px-3 py-2.5 sm:px-4 lg:grid-cols-[auto_minmax(0,1fr)_auto_auto] lg:gap-2 xl:gap-3">
          <div className="flex min-w-0 items-center gap-2">
            <img
              src="/HWC-Icon.png"
              alt="JR AutoRAG"
              className="size-8 shrink-0 rounded-md border border-border/60 object-cover"
            />
            <div className="min-w-0">
              <h1 className="truncate font-editorial text-lg font-medium leading-tight tracking-tight text-foreground sm:text-xl">
                JR AutoRAG
              </h1>
              <p className="hidden truncate text-[11px] text-muted-foreground 2xl:block">Research workbench</p>
            </div>
          </div>

          {/* Top Navigation: ARIA tablist with roving tabindex + arrow keys */}
          <nav
            className="no-scrollbar col-span-2 row-start-2 flex min-w-0 max-w-full items-center gap-0.5 overflow-x-auto lg:col-span-1 lg:col-start-2 lg:row-start-1 xl:gap-1"
            role="tablist"
            aria-label="Main navigation"
            onKeyDown={(e) => {
              if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                e.preventDefault();
                const currentIndex = tabs.findIndex(t => t.id === activeTab);
                const direction = e.key === "ArrowRight" ? 1 : -1;
                const nextIndex = (currentIndex + direction + tabs.length) % tabs.length;
                const nextTab = tabs[nextIndex];
                if (nextTab) {
                  setActiveTab(nextTab.id);
                  requestAnimationFrame(() => {
                    const btn = document.querySelector<HTMLButtonElement>(`[data-tab-id="${nextTab.id}"]`);
                    btn?.focus();
                  });
                }
              }
            }}
          >
            {tabs.map(tab => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`tab-${tab.id}`}
                  data-tab-id={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  role="tab"
                  aria-selected={isActive}
                  aria-controls={`tabpanel-${tab.id}`}
                  aria-label={tab.label}
                  title={tab.label}
                  tabIndex={isActive ? 0 : -1}
                  className={`flex min-h-9 shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[13px] font-medium transition-colors ${isActive
                    ? "bg-accent text-accent-foreground"
                    : "text-muted-foreground hover:bg-muted/70 hover:text-foreground"
                    }`}
                >
                  <Icon className="size-3.5 shrink-0" aria-hidden="true" />
                  <span className="inline">{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Connection form: direct grid child so mobile expand spans full row cleanly while staying mounted in DOM */}
          <form
            className={`${showMobileConnection ? "col-span-2 row-start-3 flex min-w-0 flex-wrap border-t border-border/60 pt-2.5" : "hidden"} items-center gap-1.5 lg:col-span-1 lg:col-start-3 lg:row-start-1 lg:flex lg:flex-nowrap lg:border-t-0 lg:pt-0`}
            onSubmit={(event) => {
              event.preventDefault();
              void handleTestConnection();
            }}
          >
            <Input
              ref={apiUrlInputRef}
              className="w-36 font-mono text-xs xl:w-40 2xl:w-44"
              type="url"
              autoComplete="url"
              required
              value={draftBaseUrl}
              onChange={e => handleDraftBaseUrlChange(e.target.value)}
              placeholder="API URL"
              aria-label="API base URL"
            />
            <Input
              className={`${showMobileConnection ? "block w-40 max-w-full" : "hidden 2xl:block w-36"} font-mono text-xs`}
              value={draftApiKey}
              onChange={e => {
                cancelPendingConnect();
                setDraftApiKey(e.target.value);
              }}
              type="password"
              autoComplete="off"
              placeholder="X-API-Key (session)"
              aria-label="API key"
            />
            <Button size="sm" variant="outline" type="submit" disabled={isTestingConnection} className="shrink-0">
              {isTestingConnection ? "Connecting" : apiReady ? "Connected" : "Connect"}
            </Button>
          </form>

          <div className="col-start-2 row-start-1 flex min-w-0 shrink-0 items-center justify-end gap-1.5 lg:col-start-4 xl:gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="hidden h-8 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground sm:inline-flex"
              onClick={() => setIsCommandPaletteOpen(true)}
              aria-label="Open command palette"
            >
              <Command className="size-3.5" aria-hidden="true" />
              <span>Jump</span>
              <kbd className="rounded bg-muted px-1 py-0.5 font-mono text-[10px]">⌘J</kbd>
            </Button>

            {showHeaderFreshnessPill && liveWatchers && (
              <button
                type="button"
                onClick={() => setActiveTab("documents")}
                className={`hidden items-center gap-1.5 rounded-full border px-2 py-1 text-xs font-medium transition-colors 2xl:inline-flex ${
                  liveWatchers.dead_letter_count > 0
                    ? "border-warning/40 bg-warning/10 text-warning"
                    : "border-border/70 bg-muted/40 text-muted-foreground hover:text-foreground"
                }`}
                title="Open watched folders in Documents"
              >
                <FolderSync className="size-3.5" aria-hidden="true" />
                <span className="font-mono tabular-nums">
                  {liveWatchers.dead_letter_count > 0
                    ? `${liveWatchers.dead_letter_count} failed`
                    : `Watching ${liveWatchers.watch_dirs.length}`}
                </span>
              </button>
            )}

            <Button
              type="button"
              variant={showMobileConnection ? "secondary" : "outline"}
              size="sm"
              className="h-8 gap-1.5 px-2 text-xs lg:hidden"
              onClick={() => setShowMobileConnection(v => !v)}
              aria-expanded={showMobileConnection}
              aria-label="Toggle API connection settings"
            >
              <Plug className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{apiReady ? "Connected" : "API"}</span>
            </Button>

            <div
              className="hidden items-center gap-1.5 rounded-full border border-border/60 bg-muted/40 px-2.5 py-1.5 text-xs text-muted-foreground xl:flex 2xl:gap-2 2xl:px-3"
              aria-label={`Readiness: API ${apiReady ? "ready" : "needs attention"}, models ${modelsReady ? "ready" : "needs attention"}, knowledge ${docsReady ? "ready" : "needs attention"}, security ${securityReady ? "ready" : "needs attention"}`}
            >
              {readyChecks.map(check => (
                <div key={check.label} className="flex items-center gap-1.5">
                  <span className={`h-1.5 w-1.5 rounded-full ${check.ready ? "bg-primary" : "bg-muted-foreground/40"}`} aria-hidden="true" />
                  <span className="hidden font-medium 2xl:inline">{check.label === "Corpus" ? "Knowledge" : check.label}</span>
                </div>
              ))}
              <span className="pl-0.5 font-mono text-[11px] font-medium tabular-nums text-foreground 2xl:hidden">
                {readyCount}/{readyChecks.length}
              </span>
            </div>

            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={() => setIsDarkMode(!isDarkMode)}
              className="h-8 w-8 shrink-0 text-foreground"
              aria-label={isDarkMode ? "Switch to light mode" : "Switch to dark mode"}
            >
              {isDarkMode ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto min-h-0 min-w-0 w-full max-w-[1600px] flex-1 overflow-x-hidden">
        <div className="flex h-full min-w-0 max-w-full flex-col">
          <div className={`min-w-0 max-w-full flex-1 bg-background ${activeTab === "query" ? "overflow-hidden p-0" : "overflow-y-auto overflow-x-hidden p-4 sm:p-6"}`}>
            {/* HOME TAB */}
            <div id="tabpanel-home" role="tabpanel" aria-labelledby="tab-home" tabIndex={0} className={`h-full min-w-0 max-w-full ${activeTab !== "home" ? "hidden" : ""}`}>
              {visitedTabs.has("home") && (
              <ErrorBoundary region="Home">
                <div className="mx-auto flex min-w-0 max-w-[1440px] flex-col gap-6">
                  {/* Zone 1: Editorial Hero + Unified Horizontal Readiness Bar */}
                  <section className="min-w-0 max-w-full overflow-hidden rounded-xl border border-border/70 bg-card p-5 sm:p-8">
                    <div className="flex min-w-0 flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
                      <div className="min-w-0 max-w-2xl">
                        <div className="mb-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-primary">
                          <ShieldCheck className="size-4 shrink-0" aria-hidden="true" />
                          <span>{demoMode ? "Walkthrough workspace" : "Local-first research desk"}</span>
                        </div>
                        <h2 className="break-words font-editorial text-2xl font-medium tracking-tight text-foreground sm:text-4xl">
                          Ask questions across your local documents.
                        </h2>
                        <p className="mt-3 max-w-xl text-sm leading-relaxed text-muted-foreground">
                          Index PDFs, notes, and handbooks on your own machine, stream grounded answers, and inspect every cited passage in place.
                        </p>
                      </div>

                      <div className="flex min-w-0 flex-wrap items-center gap-2.5">
                        <Button onClick={() => setActiveTab("query")}>
                          <MessageSquare className="size-4" data-icon="inline-start" />
                          Open Query
                        </Button>
                        <Button variant="outline" onClick={() => setActiveTab("documents")}>
                          <FileText className="size-4" data-icon="inline-start" />
                          Add documents
                        </Button>
                        <Button variant="ghost" onClick={() => setActiveTab("config")}>
                          <Settings className="size-4" data-icon="inline-start" />
                          Configure
                        </Button>
                      </div>
                    </div>

                    {/* Unified Horizontal Readiness Strip */}
                    <div className="mt-6 border-t border-border/60 pt-5">
                      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-medium text-muted-foreground">Workspace readiness</span>
                        <span className="font-mono font-semibold tabular-nums text-foreground">{readyPercent}%</span>
                      </div>
                      <div className="mb-4 h-1.5 overflow-hidden rounded-full bg-muted">
                        <div
                          className="h-full rounded-full bg-primary transition-[width] duration-200 ease-[var(--ease-out)]"
                          style={{ width: `${readyPercent}%` }}
                        />
                      </div>
                      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                        {readyChecks.map(check => {
                          const handleCheckClick = () => {
                            if (check.label === "API") {
                              setShowMobileConnection(true);
                              requestAnimationFrame(() => apiUrlInputRef.current?.focus());
                            } else if (check.label === "Corpus") {
                              setActiveTab("documents");
                            } else {
                              setActiveTab("config");
                            }
                          };
                          return (
                            <button
                              type="button"
                              key={check.label}
                              onClick={handleCheckClick}
                              className="flex min-w-0 items-start justify-between gap-3 rounded-lg border border-border/60 bg-muted/20 px-3.5 py-2.5 text-left transition-colors hover:border-primary/40 hover:bg-muted/35"
                            >
                              <div className="min-w-0">
                                <div className="flex items-center gap-2">
                                  <span className={`h-2 w-2 shrink-0 rounded-full ${check.ready ? "bg-primary" : "bg-muted-foreground/40"}`} aria-hidden="true" />
                                  <span className="text-xs font-medium text-foreground">
                                    {check.label === "Corpus" ? "Documents" : check.label}
                                  </span>
                                </div>
                                <p className="mt-1 truncate text-xs text-muted-foreground">{check.detail}</p>
                              </div>
                              <span className={`shrink-0 text-[11px] font-medium ${check.ready ? "text-primary" : "text-muted-foreground"}`}>
                                {check.ready ? "Ready" : "Pending"}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </section>

                  {/* Zone 2: Asymmetric 2-Column Workspace */}
                  <section className="grid min-w-0 max-w-full grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
                    <div className="min-w-0 max-w-full">
                      <Suspense fallback={<LoadingSpinner message="Loading onboarding..." />}>
                        <OnboardingFlow
                          onboarding={onboarding}
                          apiReady={apiReady}
                          docsReady={docsReady}
                          modelsReady={modelsReady}
                          readyPercent={readyPercent}
                          isSeedingDemo={isSeedingDemo}
                          activeMode={onboardingMode}
                          onModeChange={setOnboardingMode}
                          onSeedDemo={handleSeedDemo}
                          onOpenTab={setActiveTab}
                          onAskExample={handleAskExample}
                        />
                      </Suspense>
                    </div>

                    <div className="flex min-w-0 max-w-full flex-col gap-5">
                      {/* Unified Runtime, Security & Handoff Card */}
                      <div className="min-w-0 rounded-xl border border-border/70 bg-card p-5">
                        <div className="mb-4 flex items-center gap-2.5">
                          <TerminalSquare className="size-4 shrink-0 text-primary" aria-hidden="true" />
                          <div className="min-w-0">
                            <h3 className="font-editorial text-lg font-medium text-foreground">Runtime &amp; Handoff</h3>
                            <p className="text-xs text-muted-foreground">Active local configuration and export checks.</p>
                          </div>
                        </div>

                        <dl className="grid gap-2.5 text-sm">
                          <div className="flex items-center justify-between gap-3">
                            <dt className="text-muted-foreground">Provider</dt>
                            <dd className="max-w-[210px] truncate font-medium text-foreground">{providerName}</dd>
                          </div>
                          <div className="flex items-center justify-between gap-3">
                            <dt className="text-muted-foreground">Preset</dt>
                            <dd className="font-medium capitalize text-foreground">{retrievalMode}</dd>
                          </div>
                          <div className="flex items-center justify-between gap-3">
                            <dt className="text-muted-foreground">Documents</dt>
                            <dd className="font-mono tabular-nums text-foreground">{documents.length}</dd>
                          </div>
                          <div className="flex items-center justify-between gap-3">
                            <dt className="text-muted-foreground">Traces</dt>
                            <dd className="font-mono tabular-nums text-foreground">{traces.length}</dd>
                          </div>
                        </dl>

                        <div className="my-4 border-t border-border/60 pt-4">
                          <div className="mb-2.5 flex items-center justify-between gap-2 text-xs">
                            <span className="font-medium text-foreground">Security posture</span>
                            <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${securityReady ? "bg-primary/10 text-primary" : "bg-destructive/10 text-destructive"}`}>
                              {securityLabel}
                            </span>
                          </div>
                          <div className="flex items-center justify-between text-xs text-muted-foreground">
                            <span>Blocking checks</span>
                            <span className="font-mono tabular-nums text-foreground">{securityBlockers}</span>
                          </div>
                        </div>

                        <div className="space-y-2 border-t border-border/60 pt-4 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/50 bg-muted/20 px-3 py-2">
                            <span className="text-muted-foreground">Install doctor</span>
                            <button
                              type="button"
                              onClick={() => void handleCopyDoctorCommand()}
                              aria-label={copiedDoctorCmd ? "Copied bun run doctor" : "Copy bun run doctor command"}
                              className="inline-flex items-center gap-1.5 rounded bg-muted px-2 py-0.5 font-mono text-foreground transition-colors hover:bg-muted/80"
                            >
                              <span>bun run doctor</span>
                              {copiedDoctorCmd ? (
                                <span className="inline-flex items-center gap-1 font-sans text-[11px] font-medium text-primary">
                                  <Check className="size-3" aria-hidden="true" />
                                  Copied
                                </span>
                              ) : (
                                <Copy className="size-3 text-muted-foreground" aria-hidden="true" />
                              )}
                            </button>
                          </div>
                          <div className="grid grid-cols-2 gap-2 pt-1">
                            <Button
                              variant="outline"
                              size="sm"
                              onClick={() => void downloadInstallReport()}
                              disabled={!apiReady || isExportingInstallReport}
                            >
                              {isExportingInstallReport ? "Exporting..." : "Export Report"}
                            </Button>
                            <Button variant="ghost" size="sm" onClick={() => setActiveTab("quality")}>
                              Quality
                              <ArrowRight className="size-3.5" data-icon="inline-end" />
                            </Button>
                          </div>
                        </div>
                      </div>
                    </div>
                  </section>
                </div>
              </ErrorBoundary>
              )}
            </div>

            {/* CONFIGURATION TAB */}
            <div id="tabpanel-config" role="tabpanel" aria-labelledby="tab-config" tabIndex={0} className={`h-full min-w-0 max-w-full ${activeTab !== "config" ? "hidden" : ""}`}>
              {visitedTabs.has("config") && (
              <ErrorBoundary region="Configuration">
                <div className="mx-auto min-w-0 max-w-[1440px] space-y-6">
                  <div>
                    <h2 className="font-editorial text-2xl font-medium tracking-tight text-foreground">System Configuration</h2>
                    <p className="text-sm text-muted-foreground">Connect model providers, pick a retrieval preset, and manage data policy.</p>
                  </div>

                  <div className="grid min-w-0 grid-cols-1 gap-6">
                    <Suspense fallback={<LoadingSpinner message="Loading providers..." />}>
                      <ProviderCarousel
                        key={currentScope().generation}
                        config={config}
                        setConfig={setConfig}
                        isSavingConfig={isSavingConfig}
                        handleSaveConfig={handleSaveConfig}
                        persistConfig={persistConfig}
                        localProviders={localProviders}
                        localProvidersStatus={localProvidersStatus}
                        refreshLocalProviders={() => void refreshLocalProviders(currentScope())}
                        localSelections={localSelections}
                        setLocalSelection={setLocalSelection}
                        applyLocalProvider={applyLocalProvider}
                        apiBaseUrl={baseUrl}
                        apiKey={apiKey}
                        isConnected={isConnected}
                      />
                    </Suspense>

                    <Suspense fallback={<LoadingSpinner message="Loading configuration..." />}>
                      <ProviderConfig
                        key={currentScope().generation}
                        config={config}
                        setConfig={setConfig}
                        updateDeploymentProfile={updateDeploymentProfile}
                        piiRedaction={piiRedaction}
                        piiRequiredDraft={piiRequiredDraft}
                        updatePiiRedactionRequired={updatePiiRedactionRequired}
                        updateBackend={updateBackend}
                        handleSaveConfig={handleSaveProviderConfig}
                        modelOptions={modelOptions}
                        handleDiscoverModels={handleDiscoverModels}
                        isSavingConfig={isSavingConfig}
                        selectedProfile={selectedProfile}
                        handleSelectProfile={handleSelectProfile}
                        handleAddProfile={handleAddProfile}
                        newProfileName={newProfileName}
                        setNewProfileName={setNewProfileName}
                        refreshAll={() => {
                          setPiiRequiredDraft(null);
                          void refreshAll(currentScope());
                        }}
                      />
                    </Suspense>

                    <div className="rounded-lg border border-border/70 bg-card p-6">
                      <div className="mb-1.5 flex items-center gap-2.5">
                        <Settings className="h-4 w-4 text-primary" aria-hidden="true" />
                        <h3 className="font-editorial text-lg font-medium text-foreground">Retrieval presets</h3>
                      </div>
                      <p className="mb-4 text-sm text-muted-foreground">
                        Switch between fast local lookup and multi-stage verification.
                      </p>
                      <Suspense fallback={<LoadingSpinner message="Loading presets..." />}>
                        <PresetSelector
                          value={activePreset}
                          onChange={handlePresetChange}
                          disabled={isSavingConfig}
                        />
                      </Suspense>
                    </div>

                    <Suspense fallback={<LoadingSpinner message="Loading RAG settings..." />}>
                      <AdvancedRAGSettings
                        key={currentScope().generation}
                        retrieval={config?.retrieval}
                        backends={config?.backends}
                        fallbacks={config?.fallbacks}
                        updateBackend={updateBackend}
                        updateRetrieval={updateRetrieval}
                        onSave={handleSaveConfig}
                        isSaving={isSavingConfig}
                        modelStatus={modelStatus}
                        onRefreshModelStatus={() => refreshModelStatus(currentScope(), config?.retrieval?.embedding_model, config?.retrieval?.reranker_model)}
                        onDownloadEmbedding={() => downloadModel("embedding")}
                        onDownloadReranker={() => downloadModel("reranker")}
                        onDeleteEmbedding={() => deleteModel("embedding")}
                        onDeleteReranker={() => deleteModel("reranker")}
                        isDownloadingEmbedding={isDownloadingEmbedding}
                        isDownloadingReranker={isDownloadingReranker}
                        isCheckingModels={isCheckingModels}
                        modelActionMessage={modelActionMessage}
                      />
                    </Suspense>

                    <div className="rounded-lg border border-border/70 bg-card p-6">
                      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                        <div className="flex items-center gap-2.5">
                          <BarChart3 className="h-4 w-4 text-primary" aria-hidden="true" />
                          <h3 className="font-editorial text-lg font-medium text-foreground">Local cache</h3>
                        </div>
                        <Button
                          variant="destructive"
                          size="sm"
                          onClick={handleClearCache}
                          disabled={isClearingCache}
                        >
                          {isClearingCache ? "Clearing..." : "Clear All Caches"}
                        </Button>
                      </div>
                      <div className="grid grid-cols-2 gap-4 text-sm lg:grid-cols-3">
                        <div className="rounded-lg border border-border/60 bg-muted/25 p-3.5">
                          <div className="mb-1 text-xs text-muted-foreground">Embedding cache</div>
                          <div className="font-mono text-xl font-medium tabular-nums">{cacheStats?.embeddings?.size || 0}</div>
                        </div>
                        <div className="rounded-lg border border-border/60 bg-muted/25 p-3.5">
                          <div className="mb-1 text-xs text-muted-foreground">Query cache</div>
                          <div className="font-mono text-xl font-medium tabular-nums">{cacheStats?.queries?.size || 0}</div>
                        </div>
                        <div className="rounded-lg border border-border/60 bg-muted/25 p-3.5">
                          <div className="mb-1 text-xs text-muted-foreground">Total entries</div>
                          <div className="font-mono text-xl font-medium tabular-nums">{(cacheStats?.embeddings?.size || 0) + (cacheStats?.queries?.size || 0)}</div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </ErrorBoundary>
              )}
            </div>

            {/* DOCUMENTS TAB */}
            <div id="tabpanel-documents" role="tabpanel" aria-labelledby="tab-documents" tabIndex={0} className={`h-full min-w-0 max-w-full ${activeTab !== "documents" ? "hidden" : ""}`}>
              {visitedTabs.has("documents") && (
              <ErrorBoundary region="Documents">
                <div className="mx-auto flex min-w-0 max-w-[1440px] flex-col space-y-6">
                  <div className="flex flex-wrap items-end justify-between gap-3">
                    <div className="min-w-0">
                      <h2 className="font-editorial text-2xl font-medium tracking-tight text-foreground">Documents</h2>
                      <p className="text-sm text-muted-foreground">Upload files, paste text, and manage trust levels for your local corpus.</p>
                    </div>
                    {liveWatchers && (
                      <div className="inline-flex items-center gap-2 rounded-full border border-border/70 bg-card px-3 py-1 text-xs text-muted-foreground">
                        <span
                          className={`h-2 w-2 rounded-full ${
                            liveWatchers.dead_letter_count > 0
                              ? "bg-warning"
                              : liveWatchers.running
                                ? "bg-primary"
                                : "bg-muted-foreground/40"
                          }`}
                          aria-hidden="true"
                        />
                        <span className="font-mono tabular-nums">
                          {liveWatchers.watch_dirs.length} watched · {liveWatchers.tracked_files} tracked
                          {liveWatchers.dead_letter_count > 0 ? ` · ${liveWatchers.dead_letter_count} failed` : ""}
                        </span>
                      </div>
                    )}
                  </div>

                  <div className="grid min-h-0 min-w-0 max-w-full grid-cols-1 gap-6 lg:grid-cols-[380px_minmax(0,1fr)]">
                    <div className="flex min-w-0 flex-col gap-5">
                      <Suspense fallback={<LoadingSpinner message="Loading ingest panel..." />}>
                        <IngestPanel
                          ingestTitle={ingestTitle}
                          setIngestTitle={setIngestTitle}
                          ingestText={ingestText}
                          setIngestText={setIngestText}
                          handleIngest={handleIngest}
                          isIngesting={isIngesting}
                          ingestSync={ingestSync}
                          setIngestSync={setIngestSync}
                          startUploadBatch={startUploadBatch}
                          isUploadingFile={isUploadingFile}
                          fileInputRef={fileInputRef}
                          documents={documents}
                          handleDeleteDocument={handleDeleteDocument}
                          handleDeleteAllDocuments={handleDeleteAllDocuments}
                          formatDateTime={formatDateTime}
                          langextractProfileOverride={langextractProfileOverride}
                          setLangextractProfileOverride={setLangextractProfileOverride}
                          langextractPromptOverride={langextractPromptOverride}
                          setLangextractPromptOverride={setLangextractPromptOverride}
                          langextractDefaultProfile={config?.retrieval?.langextract_profile_default}
                          ocrPolicy={config?.ingest?.ocr?.policy ?? "auto"}
                          setOcrPolicy={updateIngestOcrPolicy}
                        />
                      </Suspense>

                      <Suspense fallback={<LoadingSpinner message="Loading watched folders..." />}>
                        <WatchedFoldersCard
                          key={currentScope().generation}
                          baseUrl={baseUrl}
                          apiKey={apiKey}
                          streamWatchers={liveWatchers}
                          streamMode={monitoringStream.mode}
                          onCorpusChanged={() => void refreshAll(currentScope())}
                          compact
                        />
                      </Suspense>
                    </div>

                    <div className="flex min-h-0 min-w-0 flex-col rounded-lg border border-border/70 bg-card">
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/60 px-4 py-3.5">
                        <h3 className="flex items-center gap-2 font-editorial text-lg font-medium text-foreground">
                          <FileText className="h-4 w-4 text-primary" aria-hidden="true" />
                          Documents ({documents.length})
                        </h3>
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-8 text-destructive hover:bg-destructive/10 hover:text-destructive"
                          onClick={handleDeleteAllDocuments}
                          disabled={documents.length === 0}
                        >
                          Delete All
                        </Button>
                      </div>

                      {documents.length > 5 && (
                        <div className="border-b border-border/50 px-4 py-2.5">
                          <div className="relative">
                            <Search className="pointer-events-none absolute top-1/2 left-3 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
                            <Input
                              value={docSearchQuery}
                              onChange={e => setDocSearchQuery(e.target.value)}
                              placeholder="Filter documents by title or source..."
                              aria-label="Filter documents"
                              className="h-8 pl-8 text-xs"
                            />
                          </div>
                        </div>
                      )}

                      <div className="flex-1 overflow-auto p-3">
                        {documents.length === 0 ? (
                          <div className="flex h-full min-h-[260px] flex-col items-center justify-center p-8 text-center text-muted-foreground">
                            <FileText className="mb-3 h-10 w-10 opacity-30" aria-hidden="true" />
                            <p className="font-medium text-foreground">No documents indexed yet</p>
                            <p className="mt-1 text-xs">Drop files or paste text in the panel on the left to get started.</p>
                          </div>
                        ) : filteredDocuments.length === 0 ? (
                          <div className="flex min-h-[200px] flex-col items-center justify-center p-8 text-center text-muted-foreground">
                            <p className="text-sm font-medium text-foreground">
                              No documents matched &ldquo;{docSearchQuery.trim()}&rdquo;.
                            </p>
                            <Button
                              type="button"
                              variant="outline"
                              size="sm"
                              className="mt-3"
                              onClick={() => setDocSearchQuery("")}
                            >
                              Clear filter
                            </Button>
                          </div>
                        ) : (
                          <div className="space-y-2">
                            {filteredDocuments.map((doc) => {
                              const isHighlighted = highlightedDocumentId === doc.id;
                              const isTrustBusy = trustPendingId === doc.id;
                              return (
                                <div
                                  key={doc.id}
                                  id={`document-row-${doc.id}`}
                                  className={`group flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-background px-3.5 py-3 transition-colors ${
                                    isHighlighted
                                      ? "border-primary ring-1 ring-primary/35"
                                      : "border-border/60 hover:border-primary/40"
                                  }`}
                                >
                                  <div className="min-w-0 flex-1">
                                    <button
                                      type="button"
                                      onClick={() => setReaderDocumentId(doc.id)}
                                      className="block max-w-full truncate text-left text-sm font-medium text-foreground hover:text-primary hover:underline"
                                    >
                                      {doc.title}
                                    </button>
                                    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                                      <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px]">{doc.metadata?.source || "text"}</span>
                                      <span>{formatDateTime(doc.created_at)}</span>
                                      <span className="font-mono tabular-nums">{doc.chunk_count ?? 0} chunks</span>
                                      {doc.trust_level && <TrustLabel level={doc.trust_level} />}
                                    </div>
                                  </div>
                                  <div className="flex flex-wrap items-center gap-2 opacity-80 transition-opacity hover:opacity-100 focus-within:opacity-100">
                                    <span className={`rounded-full px-2 py-0.5 font-mono text-[11px] ${doc.metadata?.processing_status === "ready" ? "bg-primary/10 text-primary" :
                                      doc.metadata?.processing_status === "error" ? "bg-destructive/10 text-destructive" :
                                        "bg-muted text-muted-foreground"
                                      }`}>
                                      {doc.metadata?.processing_status || "unknown"}
                                    </span>
                                    <Button
                                      type="button"
                                      variant="ghost"
                                      size="sm"
                                      className="h-8 px-2 text-xs text-muted-foreground hover:text-foreground"
                                      aria-label={`Preview ${doc.title}`}
                                      onClick={() => setReaderDocumentId(doc.id)}
                                    >
                                      Preview
                                    </Button>
                                    {doc.trust_level && (
                                      <Button
                                        variant="ghost"
                                        size="sm"
                                        className="h-8 px-2 text-xs text-muted-foreground hover:text-foreground"
                                        disabled={isTrustBusy}
                                        aria-busy={isTrustBusy}
                                        aria-label={`${doc.trust_level === "verified" ? "Mark unverified" : "Mark verified"}: ${doc.title}`}
                                        onClick={() => void handleToggleDocumentTrust(doc)}
                                      >
                                        {isTrustBusy
                                          ? "Updating..."
                                          : doc.trust_level === "verified"
                                            ? "Mark unverified"
                                            : "Mark verified"}
                                      </Button>
                                    )}
                                    <Button
                                      variant="ghost"
                                      size="icon"
                                      aria-label={`Delete ${doc.title}`}
                                      className="h-8 w-8 text-muted-foreground hover:text-destructive"
                                      onClick={() => handleDeleteDocument(doc.id, doc.title)}
                                    >
                                      <span className="sr-only">Delete</span>
                                      <Trash2 className="size-4" aria-hidden="true" />
                                    </Button>
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              </ErrorBoundary>
              )}
            </div>

            {/* QUERY TAB */}
            <div id="tabpanel-query" role="tabpanel" aria-labelledby="tab-query" tabIndex={0} className={`h-full min-w-0 max-w-full ${activeTab !== "query" ? "hidden" : ""}`}>
              {visitedTabs.has("query") && (
              <ErrorBoundary region="Query">
                <Suspense fallback={<LoadingSpinner message="Loading chat interface..." />}>
                  <ChatInterface
                    question={question}
                    setQuestion={setQuestion}
                    handleAsk={handleAsk}
                    isQuerying={isQuerying}
                    queryResult={queryResult}
                    history={chatHistory}
                    documents={documents}
                    selectedDocumentIds={selectedDocumentIds}
                    setSelectedDocumentIds={setSelectedDocumentIds}
                    activeStage={activeStage}
                    progress={progress ? { ...progress, progress: progress.progress || 0 } : undefined}
                    providerConfig={config?.provider}
                    baseUrl={baseUrl}
                    apiKey={apiKey}
                    onNewChat={handleNewChat}
                    onCancel={handleCancelQuery}
                    savedSessions={savedSessions}
                    onLoadSession={handleLoadSession}
                    onDeleteSession={handleDeleteSession}
                    onClearHistory={handleClearHistory}
                    scrollRef={chatEndRef}
                    composerRef={composerRef}
                    currentSessionId={currentSessionId}
                    preset={activePreset}
                    queryMode={queryMode}
                    onQueryModeChange={setQueryMode}
                    onSetDocumentTrust={answerTrustAllowed ? handleSetDocumentTrustFromAnswer : undefined}
                    trustActionNote={answerTrustAllowed ? undefined : "This answer came from another connection or a saved session. Ask again to change its sources."}
                    onPresetChange={handlePresetChange}
                    lastQueryError={lastQueryError}
                    lastFailedQuestion={lastFailedQuestion}
                    onFetchDocumentSpan={handleFetchDocumentSpan}
                    onOpenTab={tab => setActiveTab(tab)}
                  />
                </Suspense>
              </ErrorBoundary>
              )}
            </div>

            {/* QUALITY TAB */}
            <div id="tabpanel-quality" role="tabpanel" aria-labelledby="tab-quality" tabIndex={0} className={`h-full min-w-0 max-w-full ${activeTab !== "quality" ? "hidden" : ""}`}>
              {visitedTabs.has("quality") && (
              <ErrorBoundary region="Quality">
                <div className="mx-auto min-w-0 max-w-[1400px]">
                  <Suspense fallback={<LoadingSpinner message="Loading quality cockpit..." />}>
                    <QualityCockpit
                      key={currentScope().generation}
                      documents={documents}
                      buildUrl={buildUrl}
                      buildHeaders={buildHeaders}
                      onPresetPromoted={() => void refreshAll(currentScope())}
                    />
                  </Suspense>
                </div>
              </ErrorBoundary>
              )}
            </div>

            {/* METRICS TAB */}
            <div id="tabpanel-metrics" role="tabpanel" aria-labelledby="tab-metrics" tabIndex={0} className={`h-full min-w-0 max-w-full ${activeTab !== "metrics" ? "hidden" : ""}`}>
              {visitedTabs.has("metrics") && (
              <ErrorBoundary region="Metrics">
                <div className="mx-auto min-w-0 max-w-5xl space-y-6">
                  <Suspense fallback={<LoadingSpinner message="Loading status panel..." />}>
                    <EnterpriseStatusPanel
                      key={currentScope().generation}
                      baseUrl={baseUrl}
                      apiKey={apiKey}
                      monitoringSnapshot={monitoringStream.snapshot}
                      streamMode={monitoringStream.mode}
                    />
                  </Suspense>

                  <Suspense fallback={<LoadingSpinner message="Loading metrics..." />}>
                    <MetricsDashboard
                      traces={traces}
                      cacheStats={cacheStats ?? undefined}
                      onClearCache={handleClearCache}
                      isClearingCache={isClearingCache}
                      streamMode={monitoringStream.mode}
                    />
                  </Suspense>

                  <Suspense fallback={<LoadingSpinner message="Loading traces..." />}>
                    <TraceLog
                      isEvaluating={isEvaluating}
                      handleEvaluation={handleEvaluation}
                      evaluationSummary={evaluationSummary}
                      traces={traces}
                      formatNumber={formatNumber}
                    />
                  </Suspense>
                </div>
              </ErrorBoundary>
              )}
            </div>
          </div>
        </div>
      </main>

      {isCommandPaletteOpen && (
        <Suspense fallback={null}>
          <CommandPalette
            open={isCommandPaletteOpen}
            onClose={() => setIsCommandPaletteOpen(false)}
            activeTab={activeTab}
            onSelectTab={setActiveTab}
            onNewChat={() => {
              setActiveTab("query");
              handleNewChat();
            }}
            onFocusComposer={() => {
              setActiveTab("query");
              requestAnimationFrame(() => composerRef.current?.focus());
            }}
            isDarkMode={isDarkMode}
            onToggleTheme={() => setIsDarkMode(prev => !prev)}
            onScanWatchers={() => void handleScanWatchers()}
            onExportInstallReport={() => void downloadInstallReport()}
            onOpenShortcuts={() => setIsShortcutsModalOpen(true)}
            activePreset={activePreset}
            onSelectPreset={preset => void handlePresetChange(preset)}
            documents={documents}
            onOpenDocument={doc => {
              setActiveTab("documents");
              setDocSearchQuery("");
              setHighlightedDocumentId(doc.id);
              setReaderDocumentId(doc.id);
              requestAnimationFrame(() => {
                const row = document.getElementById(`document-row-${doc.id}`);
                if (row && typeof row.scrollIntoView === "function") {
                  row.scrollIntoView({ behavior: "smooth", block: "center" });
                }
              });
            }}
          />
        </Suspense>
      )}

      {readerDocument && (
        <Suspense fallback={null}>
          <DocumentReaderDrawer
            document={readerDocument}
            baseUrl={baseUrl}
            apiKey={apiKey}
            onClose={() => setReaderDocumentId(null)}
            onToggleTrust={doc => void handleToggleDocumentTrust(doc)}
            isTrustPending={trustPendingId === readerDocument.id}
            onAskAboutDocument={doc => {
              setSelectedDocumentIds([doc.id]);
              setReaderDocumentId(null);
              setActiveTab("query");
              requestAnimationFrame(() => composerRef.current?.focus());
            }}
          />
        </Suspense>
      )}

      {isShortcutsModalOpen && (
        <Suspense fallback={null}>
          <ShortcutsModal
            open={isShortcutsModalOpen}
            onClose={() => setIsShortcutsModalOpen(false)}
          />
        </Suspense>
      )}
    </div>
  );
}
