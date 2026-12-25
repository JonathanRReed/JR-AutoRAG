import { isLikelyChatModel } from "@/lib/local-models";
import { useRequestOwner } from "@/lib/use-request-owner";
import { useState, useEffect } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { CheckCircle2, Loader2, Server, Cloud, Shield, ExternalLink } from "lucide-react";
import type { AppConfig, LocalProviderInfo, RoleSelection, OpenRouterStatus, OpenRouterModel, RAGFuzzStatus } from "@/types";

type ProviderTab = "ollama" | "ollama_cloud" | "lmstudio" | "openrouter";

interface ProviderCarouselProps {
  config: AppConfig | null;
  isSavingConfig: boolean;
  handleSaveConfig: () => void;
  persistConfig: (cfg: AppConfig, message?: string) => Promise<void>;
  localProviders: LocalProviderInfo[];
  localProvidersStatus: "idle" | "loading" | "ready" | "error";
  refreshLocalProviders: () => void;
  localSelections: Record<string, RoleSelection>;
  setLocalSelection: (baseUrl: string, field: keyof RoleSelection, value: string) => void;
  applyLocalProvider: (provider: LocalProviderInfo) => void;
  apiBaseUrl?: string;
  apiKey?: string;
  isConnected?: boolean;
}

export function ProviderCarousel({
  config,
  isSavingConfig,
  persistConfig,
  localProviders,
  localProvidersStatus,
  refreshLocalProviders,
  localSelections,
  setLocalSelection,
  applyLocalProvider,
  apiBaseUrl = "",
  apiKey = "",
  isConnected = false,
}: ProviderCarouselProps) {
  const requests = useRequestOwner(apiBaseUrl, apiKey);
  const [activeTab, setActiveTab] = useState<ProviderTab>("ollama");

  const [openRouterStatus, setOpenRouterStatus] = useState<OpenRouterStatus | null>(null);
  const [openRouterModels, setOpenRouterModels] = useState<OpenRouterModel[]>([]);
  const [openRouterLoading, setOpenRouterLoading] = useState(false);
  const [openRouterApiKey, setOpenRouterApiKey] = useState("");
  const [openRouterFilter, setOpenRouterFilter] = useState("");
  const [openRouterSelection, setOpenRouterSelection] = useState<RoleSelection>({
    planner: "",
    gatherer: "",
    generator: "",
  });

  const [ragfuzzStatus, setRagfuzzStatus] = useState<RAGFuzzStatus | null>(null);
  const [ragfuzzChecked, setRagfuzzChecked] = useState(false);
  const [ollamaFilter, setOllamaFilter] = useState("");
  const [lmstudioFilter, setLmstudioFilter] = useState("");

  const [ollamaCloudApiKey, setOllamaCloudApiKey] = useState("");
  const [ollamaCloudModels, setOllamaCloudModels] = useState<string[]>([]);
  const [ollamaCloudLoading, setOllamaCloudLoading] = useState(false);
  const [ollamaCloudFilter, setOllamaCloudFilter] = useState("");
  const [ollamaCloudSelection, setOllamaCloudSelection] = useState<RoleSelection>({
    planner: "",
    gatherer: "",
    generator: "",
  });

  const filterModels = (models: string[], term: string) => {
    if (!term.trim()) return models;
    const q = term.toLowerCase();
    return models.filter(m => m.toLowerCase().includes(q));
  };

  const filterOpenRouterModels = (models: OpenRouterModel[], term: string) => {
    if (!term.trim()) return models;
    const q = term.toLowerCase();
    return models.filter(m => (m.name || m.id).toLowerCase().includes(q));
  };

  const tabs: { id: ProviderTab; label: string; icon: React.ReactNode }[] = [
    { id: "ollama", label: "Ollama", icon: <Server className="h-4 w-4" aria-hidden="true" /> },
    { id: "ollama_cloud", label: "Ollama Cloud", icon: <Cloud className="h-4 w-4" aria-hidden="true" /> },
    { id: "lmstudio", label: "LM Studio", icon: <Server className="h-4 w-4" aria-hidden="true" /> },
    { id: "openrouter", label: "OpenRouter", icon: <Cloud className="h-4 w-4" aria-hidden="true" /> },
  ];

  useEffect(() => {
    refreshLocalProviders();
    setRagfuzzStatus(null);
    setRagfuzzChecked(false);
    if (apiBaseUrl && isConnected) {
      fetchOpenRouterStatus();
      fetchRagfuzzStatus();
    } else {
      setRagfuzzChecked(true);
    }
  }, [apiBaseUrl, apiKey, isConnected]);

  const fetchOpenRouterStatus = async () => {
    const operation = requests.start("fetchOpenRouterStatus");
    const authHeaders: Record<string, string> = {};
    const trimmedApiKey = apiKey.trim();
    if (trimmedApiKey) {
      authHeaders["X-API-Key"] = trimmedApiKey;
    }
    if (openRouterApiKey) {
      authHeaders["x-openrouter-key"] = openRouterApiKey;
      authHeaders.Authorization = `Bearer ${openRouterApiKey}`;
    }
    try {
      const res = await operation.fetch(`${apiBaseUrl}/providers/openrouter/status`, {
        headers: Object.keys(authHeaders).length ? authHeaders : undefined,
      });
      if (res.ok) {
        const data = await operation.json<OpenRouterStatus>(res);
        if (!operation.current()) return;
        setOpenRouterStatus(data);
        if (data.available) {
          fetchOpenRouterModels();
        }
      }
    } catch {
      // Status may be unavailable while the API starts.
    } finally {
      operation.finish();
    }
  };

  const fetchOpenRouterModels = async () => {
    const operation = requests.start("fetchOpenRouterModels");
    setOpenRouterLoading(true);
    const authHeaders: Record<string, string> = {};
    const trimmedApiKey = apiKey.trim();
    if (trimmedApiKey) {
      authHeaders["X-API-Key"] = trimmedApiKey;
    }
    if (openRouterApiKey) {
      authHeaders["x-openrouter-key"] = openRouterApiKey;
      authHeaders.Authorization = `Bearer ${openRouterApiKey}`;
    }
    try {
      const res = await operation.fetch(`${apiBaseUrl}/providers/openrouter/models`, {
        headers: Object.keys(authHeaders).length ? authHeaders : undefined,
      });
      if (res.ok) {
        const data = await operation.json<OpenRouterModel[]>(res);
        if (!operation.current()) return;
        setOpenRouterModels(data);
      }
    } catch (err) {
      if (!operation.current()) return;
      console.error("Failed to fetch OpenRouter models", err);
    } finally {
      if (operation.current()) setOpenRouterLoading(false);
      operation.finish();
    }
  };

  const fetchRagfuzzStatus = async () => {
    const operation = requests.start("fetchRagfuzzStatus");
    const authHeaders: Record<string, string> = {};
    const trimmedApiKey = apiKey.trim();
    if (trimmedApiKey) {
      authHeaders["X-API-Key"] = trimmedApiKey;
    }
    try {
      const res = await operation.fetch(`${apiBaseUrl}/rag/audit/health`, {
        headers: Object.keys(authHeaders).length ? authHeaders : undefined,
      });
      if (res.ok) {
        const data = await operation.json<RAGFuzzStatus>(res);
        if (!operation.current()) return;
        setRagfuzzStatus(data);
      } else if (operation.current()) {
        setRagfuzzStatus(null);
      }
    } catch {
      if (operation.current()) setRagfuzzStatus(null);
    } finally {
      if (operation.current()) setRagfuzzChecked(true);
      operation.finish();
    }
  };

  const applyOpenRouter = async () => {
    if (!config) return;
    const model = openRouterSelection.planner || openRouterStatus?.default_model || "openai/gpt-4o-mini";
    const selected = openRouterSelection.planner || openRouterSelection.generator || openRouterSelection.gatherer;
    const nextConfig: AppConfig = {
      ...config,
      provider: {
        name: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        planner_model: openRouterSelection.planner || selected || model,
        generator_model: openRouterSelection.generator || selected || model,
        gatherer_model: openRouterSelection.gatherer || selected || model,
        // Only the key typed in this card. Empty means: keep the one saved for OpenRouter.
        api_key: openRouterApiKey,
      },
    };
    await persistConfig(nextConfig, `Applied OpenRouter (${nextConfig.provider?.planner_model})`).catch(() => {}); // It has said why.
  };

  const [ollamaCloudError, setOllamaCloudError] = useState<string | null>(null);

  const fetchOllamaCloudModels = async () => {
    if (!ollamaCloudApiKey) {
      setOllamaCloudError("Enter your Ollama API key first.");
      return;
    }
    const operation = requests.start();
    setOllamaCloudLoading(true);
    setOllamaCloudError(null);
    try {
      const authHeaders: Record<string, string> = {
        "x-ollama-key": ollamaCloudApiKey,
        Authorization: `Bearer ${ollamaCloudApiKey}`,
      };
      const trimmedApiKey = apiKey.trim();
      if (trimmedApiKey) {
        authHeaders["X-API-Key"] = trimmedApiKey;
      }
      const res = await operation.fetch(`${apiBaseUrl}/providers/ollama-cloud/models`, {
        headers: authHeaders,
      });
      if (res.ok) {
        const data = await operation.json<string[]>(res);
        if (!operation.current()) return;
        setOllamaCloudModels(data);
        if (data.length === 0) {
          setOllamaCloudError("No models returned. Check your API key.");
        }
      } else {
        const errorData = await operation.json<{ detail?: string }>(res).catch(() => ({ detail: res.statusText }));
        if (!operation.current()) return;
        setOllamaCloudError(errorData.detail || `Error: ${res.status}`);
      }
    } catch (err) {
      if (!operation.current()) return;
      console.error("Failed to fetch Ollama Cloud models", err);
      setOllamaCloudError("Could not reach Ollama Cloud. Check your network connection.");
    } finally {
      if (operation.current()) setOllamaCloudLoading(false);
      operation.finish();
    }
  };

  const applyOllamaCloud = async () => {
    if (!config) return;
    const selected = ollamaCloudSelection.planner || ollamaCloudSelection.generator || ollamaCloudSelection.gatherer || "llama3";
    const nextConfig: AppConfig = {
      ...config,
      provider: {
        name: "Ollama Cloud",
        base_url: "https://ollama.com",
        planner_model: ollamaCloudSelection.planner || selected,
        generator_model: ollamaCloudSelection.generator || selected,
        gatherer_model: ollamaCloudSelection.gatherer || selected,
        // Only the key typed in this card. Empty means: keep the one saved for Ollama Cloud.
        api_key: ollamaCloudApiKey,
      },
    };
    await persistConfig(nextConfig, `Applied Ollama Cloud (${nextConfig.provider?.planner_model})`).catch(() => {}); // It has said why.
  };

  const ollamaProvider = localProviders.find(p => p.kind === "ollama");
  const lmstudioProvider = localProviders.find(p => p.kind === "lmstudio");

  const renderModelSelect = (
    provider: LocalProviderInfo | undefined,
    field: keyof RoleSelection | "all",
    label: string,
    filterTerm: string
  ) => {
    if (!provider) return null;
    const selection = localSelections[provider.base_url];
    const value = field === "all" ? (selection?.planner || "") : (selection?.[field] ?? "");
    const models = filterModels(provider.models.filter(isLikelyChatModel), filterTerm);

    return (
      <div className="space-y-1.5">
        <Label className="text-xs font-medium text-muted-foreground">{label}</Label>
        <Select
          value={value}
          onValueChange={(val: string) => {
            if (field === "all") {
              setLocalSelection(provider.base_url, "planner", val);
              setLocalSelection(provider.base_url, "generator", val);
              setLocalSelection(provider.base_url, "gatherer", val);
            } else {
              setLocalSelection(provider.base_url, field, val);
            }
          }}
          disabled={!provider.models.length}
        >
          <SelectTrigger
            className="h-9 bg-muted/30 text-sm"
            aria-label={`${provider.name} ${label}`}
          >
            <SelectValue placeholder="Select model" />
          </SelectTrigger>
          <SelectContent>
            {models.map(model => (
              <SelectItem key={model} value={model} className="text-sm">
                <div className="flex items-center gap-2">
                  {model}
                  {provider.running.includes(model) && (
                    <span className="flex h-1.5 w-1.5 rounded-full bg-primary" title="Running" />
                  )}
                </div>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
    );
  };

  const renderLocalProvider = (
    provider: LocalProviderInfo | undefined,
    name: string,
    downloadUrl: string,
    filterTerm: string,
    setFilter: (val: string) => void,
  ) => {
    if (localProvidersStatus === "loading") {
      return (
        <div className="flex flex-col items-center justify-center py-10">
          <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
          <p className="mt-3 text-sm text-muted-foreground">Scanning for {name}...</p>
        </div>
      );
    }

    if (!provider || provider.status === "error") {
      return (
        <div className="flex flex-col items-center justify-center py-8 text-center">
          <Server className="h-9 w-9 text-muted-foreground/60" aria-hidden="true" />
          <h3 className="mt-3 font-medium text-foreground">{name} not detected</h3>
          <p className="mt-1 max-w-xs text-sm text-muted-foreground">
            Start {name} locally, then click Refresh to load installed models.
          </p>
          <div className="mt-4 flex gap-2">
            <Button variant="outline" size="sm" onClick={refreshLocalProviders}>
              Refresh
            </Button>
            <Button variant="outline" size="sm" asChild>
              <a href={downloadUrl} target="_blank" rel="noreferrer">
                Download <ExternalLink className="h-3 w-3" data-icon="inline-end" />
              </a>
            </Button>
          </div>
        </div>
      );
    }

    const filteredChatModels = filterModels(provider.models.filter(isLikelyChatModel), filterTerm);

    return (
      <div className="space-y-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="font-medium text-foreground">{provider.name}</p>
            <p className="font-mono text-xs text-muted-foreground">{provider.base_url}</p>
          </div>
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <span className="flex h-2 w-2 rounded-full bg-primary" aria-hidden="true" />
            <span className="font-mono tabular-nums">{filteredChatModels.length} / {provider.models.length} models</span>
          </div>
        </div>

        <div className="flex gap-2">
          <Input
            aria-label={`Search ${provider.name} models`}
            value={filterTerm}
            onChange={e => setFilter(e.target.value)}
            placeholder="Filter models..."
            className="h-9 text-sm"
          />
          <Button variant="outline" size="sm" onClick={refreshLocalProviders}>
            Refresh
          </Button>
        </div>

        {renderModelSelect(provider, "all", "Use for all roles", filterTerm)}

        <div className="grid gap-3 border-t border-border/60 pt-3 sm:grid-cols-3">
          {renderModelSelect(provider, "planner", "Planner", filterTerm)}
          {renderModelSelect(provider, "gatherer", "Gatherer", filterTerm)}
          {renderModelSelect(provider, "generator", "Generator", filterTerm)}
        </div>

        <Button
          onClick={() => applyLocalProvider(provider)}
          disabled={!provider.models.length || isSavingConfig}
          className="w-full"
        >
          <CheckCircle2 className="h-4 w-4" data-icon="inline-start" />
          Apply {provider.name}
        </Button>
      </div>
    );
  };

  const renderOllamaCloud = () => {
    const filtered = filterModels(ollamaCloudModels, ollamaCloudFilter);

    return (
      <div className="space-y-4">
        <div className="flex items-start gap-3 rounded-lg border border-primary/20 bg-primary/5 p-3.5">
          <Cloud className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
          <div className="text-sm">
            <p className="font-medium text-foreground">Ollama Cloud</p>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Run larger hosted models when a local GPU is not available.
            </p>
          </div>
        </div>

        <form
          className="space-y-1.5"
          onSubmit={(event) => {
            event.preventDefault();
            void fetchOllamaCloudModels();
          }}
        >
          <Label htmlFor="ollama-cloud-api-key" className="text-xs font-medium text-muted-foreground">API Key</Label>
          <div className="flex gap-2">
            <Input
              id="ollama-cloud-api-key"
              aria-label="Ollama Cloud API key"
              type="password"
              required
              value={ollamaCloudApiKey}
              onChange={(e) => setOllamaCloudApiKey(e.target.value)}
              autoComplete="off"
              placeholder="Enter your Ollama API key"
              className="flex-1"
            />
            <Button variant="outline" size="sm" asChild>
              <a href="https://ollama.com/settings/keys" target="_blank" rel="noreferrer">
                Get Key <ExternalLink className="h-3 w-3" data-icon="inline-end" />
              </a>
            </Button>
          </div>
        </form>

        {ollamaCloudError && (
          <div role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
            {ollamaCloudError}
          </div>
        )}

        {ollamaCloudLoading ? (
          <div className="flex items-center justify-center py-6">
            <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
          </div>
        ) : ollamaCloudModels.length > 0 ? (
          <>
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <Input
                aria-label="Search Ollama Cloud models"
                value={ollamaCloudFilter}
                onChange={e => setOllamaCloudFilter(e.target.value)}
                placeholder="Filter cloud models..."
                className="h-9 text-sm"
              />
              <div className="font-mono text-xs tabular-nums text-muted-foreground">
                {filtered.length} / {ollamaCloudModels.length} shown
              </div>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs font-medium text-muted-foreground">
                Use for all roles
              </Label>
              <Select
                value={ollamaCloudSelection.planner}
                onValueChange={(val) => setOllamaCloudSelection({ planner: val, generator: val, gatherer: val })}
              >
                <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="Ollama Cloud model for all roles">
                  <SelectValue placeholder="Select a model" />
                </SelectTrigger>
                <SelectContent className="max-h-[250px]">
                  {filtered.slice(0, 50).map(model => (
                    <SelectItem key={model} value={model} className="text-sm">
                      {model}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="grid gap-3 border-t border-border/60 pt-3 sm:grid-cols-3">
              <div className="space-y-1.5">
                <Label className="text-xs font-medium text-muted-foreground">Planner</Label>
                <Select
                  value={ollamaCloudSelection.planner}
                  onValueChange={(val) => setOllamaCloudSelection(prev => ({ ...prev, planner: val }))}
                >
                  <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="Ollama Cloud planner model">
                    <SelectValue placeholder="Select" />
                  </SelectTrigger>
                  <SelectContent className="max-h-[250px]">
                    {filtered.slice(0, 50).map(model => (
                      <SelectItem key={model} value={model} className="text-sm">
                        {model}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs font-medium text-muted-foreground">Gatherer</Label>
                <Select
                  value={ollamaCloudSelection.gatherer}
                  onValueChange={(val) => setOllamaCloudSelection(prev => ({ ...prev, gatherer: val }))}
                >
                  <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="Ollama Cloud gatherer model">
                    <SelectValue placeholder="Select" />
                  </SelectTrigger>
                  <SelectContent className="max-h-[250px]">
                    {filtered.slice(0, 50).map(model => (
                      <SelectItem key={model} value={model} className="text-sm">
                        {model}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs font-medium text-muted-foreground">Generator</Label>
                <Select
                  value={ollamaCloudSelection.generator}
                  onValueChange={(val) => setOllamaCloudSelection(prev => ({ ...prev, generator: val }))}
                >
                  <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="Ollama Cloud generator model">
                    <SelectValue placeholder="Select" />
                  </SelectTrigger>
                  <SelectContent className="max-h-[250px]">
                    {filtered.slice(0, 50).map(model => (
                      <SelectItem key={model} value={model} className="text-sm">
                        {model}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>
          </>
        ) : (
          <div className="py-4 text-center text-sm text-muted-foreground">
            Enter an API key and click Refresh Models to load available models.
          </div>
        )}

        <div className="flex gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={fetchOllamaCloudModels}
            disabled={ollamaCloudLoading}
          >
            {ollamaCloudLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : "Refresh Models"}
          </Button>
          <Button
            onClick={() => {
              void applyOllamaCloud();
            }}
            disabled={isSavingConfig}
            className="flex-1"
          >
            <CheckCircle2 className="h-4 w-4" data-icon="inline-start" />
            Apply Ollama Cloud
          </Button>
        </div>
      </div>
    );
  };

  const renderOpenRouter = () => {
    const filtered = filterOpenRouterModels(openRouterModels, openRouterFilter);

    return (
      <div className="space-y-4">
        <form
          className="space-y-1.5"
          onSubmit={(event) => {
            event.preventDefault();
            void fetchOpenRouterModels();
          }}
        >
          <Label htmlFor="openrouter-api-key" className="text-xs font-medium text-muted-foreground">API Key</Label>
          <div className="flex gap-2">
            <Input
              id="openrouter-api-key"
              aria-label="OpenRouter API key"
              type="password"
              required
              value={openRouterApiKey}
              onChange={(e) => setOpenRouterApiKey(e.target.value)}
              autoComplete="off"
              placeholder="sk-or-v1-..."
              className="flex-1"
            />
            <Button variant="outline" size="sm" asChild>
              <a href="https://openrouter.ai/keys" target="_blank" rel="noreferrer">
                Get Key <ExternalLink className="h-3 w-3" data-icon="inline-end" />
              </a>
            </Button>
          </div>
        </form>

        {openRouterLoading ? (
          <div className="flex items-center justify-center py-6">
            <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
          </div>
        ) : openRouterModels.length > 0 ? (
          <>
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <Input
                aria-label="Search OpenRouter models"
                value={openRouterFilter}
                onChange={e => setOpenRouterFilter(e.target.value)}
                placeholder="Filter OpenRouter models..."
                className="h-9 text-sm"
              />
              <div className="font-mono text-xs tabular-nums text-muted-foreground">
                {filtered.length} / {openRouterModels.length} shown
              </div>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs font-medium text-muted-foreground">
                Use for all roles
              </Label>
              <Select
                value={openRouterSelection.planner}
                onValueChange={(val) => setOpenRouterSelection({ planner: val, generator: val, gatherer: val })}
              >
                <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="OpenRouter model for all roles">
                  <SelectValue placeholder="Select a model" />
                </SelectTrigger>
                <SelectContent className="max-h-[250px]">
                  {filtered.slice(0, 50).map(model => (
                    <SelectItem key={model.id} value={model.id} className="text-sm">
                      {model.name || model.id}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="grid gap-3 border-t border-border/60 pt-3 sm:grid-cols-3">
              <div className="space-y-1.5">
                <Label className="text-xs font-medium text-muted-foreground">Planner</Label>
                <Select
                  value={openRouterSelection.planner}
                  onValueChange={(val) => setOpenRouterSelection(prev => ({ ...prev, planner: val }))}
                >
                  <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="OpenRouter planner model">
                    <SelectValue placeholder="Select" />
                  </SelectTrigger>
                  <SelectContent className="max-h-[250px]">
                    {filtered.slice(0, 50).map(model => (
                      <SelectItem key={model.id} value={model.id} className="text-sm">
                        {model.name || model.id}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs font-medium text-muted-foreground">Gatherer</Label>
                <Select
                  value={openRouterSelection.gatherer}
                  onValueChange={(val) => setOpenRouterSelection(prev => ({ ...prev, gatherer: val }))}
                >
                  <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="OpenRouter gatherer model">
                    <SelectValue placeholder="Select" />
                  </SelectTrigger>
                  <SelectContent className="max-h-[250px]">
                    {filtered.slice(0, 50).map(model => (
                      <SelectItem key={model.id} value={model.id} className="text-sm">
                        {model.name || model.id}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs font-medium text-muted-foreground">Generator</Label>
                <Select
                  value={openRouterSelection.generator}
                  onValueChange={(val) => setOpenRouterSelection(prev => ({ ...prev, generator: val }))}
                >
                  <SelectTrigger className="h-9 bg-muted/30 text-sm" aria-label="OpenRouter generator model">
                    <SelectValue placeholder="Select" />
                  </SelectTrigger>
                  <SelectContent className="max-h-[250px]">
                    {filtered.slice(0, 50).map(model => (
                      <SelectItem key={model.id} value={model.id} className="text-sm">
                        {model.name || model.id}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>
          </>
        ) : (
          <div className="py-4 text-center text-sm text-muted-foreground">
            Enter an API key and click Refresh Models to load available models.
          </div>
        )}

        <div className="flex gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={fetchOpenRouterModels}
            disabled={openRouterLoading}
          >
            {openRouterLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : "Refresh Models"}
          </Button>
          <Button
            onClick={applyOpenRouter}
            disabled={!openRouterSelection.planner || isSavingConfig}
            className="flex-1"
          >
            <CheckCircle2 className="h-4 w-4" data-icon="inline-start" />
            Apply OpenRouter
          </Button>
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-5">
      <Card className="overflow-hidden border-border/70">
        <div className="border-b border-border/60 px-4 py-3">
          <div
            className="inline-flex flex-wrap gap-1 rounded-lg border border-border/70 bg-background/80 p-1"
            role="tablist"
            aria-label="AI providers"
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
                    document.getElementById(`provider-tab-${nextTab.id}`)?.focus();
                  });
                }
              }
            }}
          >
            {tabs.map((tab) => {
              const isSelected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`provider-tab-${tab.id}`}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  role="tab"
                  aria-selected={isSelected}
                  aria-controls={`provider-panel-${tab.id}`}
                  tabIndex={isSelected ? 0 : -1}
                  className={`flex items-center gap-2 rounded-md px-3.5 py-2 text-sm font-medium transition-[color,background-color,transform] duration-150 ease-[var(--ease-out)] active:scale-[0.98] ${
                    isSelected
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:bg-muted hover:text-foreground"
                  }`}
                >
                  {tab.icon}
                  {tab.label}
                </button>
              );
            })}
          </div>
        </div>

        <CardContent
          id={`provider-panel-${activeTab}`}
          role="tabpanel"
          aria-labelledby={`provider-tab-${activeTab}`}
          className="pt-5"
        >
          {activeTab === "ollama" &&
            renderLocalProvider(ollamaProvider, "Ollama", "https://ollama.com/download", ollamaFilter, setOllamaFilter)}
          {activeTab === "ollama_cloud" && renderOllamaCloud()}
          {activeTab === "lmstudio" &&
            renderLocalProvider(lmstudioProvider, "LM Studio", "https://lmstudio.ai/", lmstudioFilter, setLmstudioFilter)}
          {activeTab === "openrouter" && renderOpenRouter()}
        </CardContent>
      </Card>

      <Card className="border-border/70">
        <CardContent className="py-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <Shield className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden="true" />
              <div>
                <p className="text-sm font-medium text-foreground">RAGFuzz Integration</p>
                <p className="text-xs text-muted-foreground">
                  {ragfuzzStatus?.ragfuzz_enabled
                    ? "Ready to connect RAGFuzz to this API."
                    : ragfuzzChecked
                      ? "Audit endpoint not enabled on this API."
                      : "Checking local audit endpoint..."}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {ragfuzzStatus?.ragfuzz_enabled && (
                <span className="flex h-2 w-2 rounded-full bg-primary" aria-hidden="true" />
              )}
              <code className="rounded bg-muted px-2.5 py-1 font-mono text-xs text-foreground">
                ragfuzz connect {typeof window !== "undefined" ? window.location.origin : "http://localhost:8000"}
              </code>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
