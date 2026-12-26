import { useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { InlineHint } from "@/components/ui/shared";
import { ScanReaderSetting } from "@/components/features/ScanReaderSetting";
import { SavedProviderKeys } from "@/components/features/SavedProviderKeys";
import { savedOriginalPages } from "@/lib/original-pages";
import { Settings2 } from "lucide-react";
import type {
  AppConfig,
  DeploymentProfile,
  OriginalPagesState,
  PIIRedactionState,
  ProviderConfig as ProviderConfigType,
  SubsystemBackendConfig,
} from "@/types";

interface ProviderConfigProps {
  config: AppConfig | null;
  setConfig: React.Dispatch<React.SetStateAction<AppConfig | null>>;
  apiBaseUrl: string;
  apiKey: string;
  isConnected: boolean;
  updateDeploymentProfile: (value: DeploymentProfile) => void;
  piiRedaction: PIIRedactionState | null;
  // An unsaved change to the checkbox, or null. Sent only by Save Configuration here.
  piiRequiredDraft: boolean | null;
  updatePiiRedactionRequired: (value: boolean) => void;
  originalPages: OriginalPagesState | null;
  showOriginalPagesDraft: boolean | null;
  updateShowOriginalPages: (value: boolean) => void;
  updateBackend: (subsystem: string, patch: Partial<SubsystemBackendConfig>) => void;
  selectedProfile: string;
  handleSelectProfile: (name: string) => void;
  newProfileName: string;
  setNewProfileName: (name: string) => void;
  handleAddProfile: () => void;
  handleDiscoverModels: () => void;
  isSavingConfig: boolean;
  handleSaveConfig: () => Promise<boolean> | boolean | void;
  refreshAll: () => void;
  modelOptions: string[];
}

// What the checkbox shows is what will run: AUTORAG_PII_REDACT on the server
// keeps redaction on whatever the saved setting says. `draft` is an unsaved
// edit, or null. The line under it never states more than the console knows.
function PiiRedactionSetting({
  saved,
  draft,
  running,
  onChange,
}: {
  saved: boolean;
  draft: boolean | null;
  running: PIIRedactionState | null;
  onChange: (value: boolean) => void;
}) {
  const forced = running?.env_enabled === true;
  const required = draft ?? saved;
  const unknown = "The console could not read whether the server is redacting.";
  let state: React.ReactNode = null;
  if (forced) {
    state = (
      <>
        On: <code className="font-mono">AUTORAG_PII_REDACT</code> is set on the server, and this setting cannot turn it off.
      </>
    );
  } else if (!required && !running) {
    // Unknown is not off: the server may still be redacting.
    state = unknown;
  } else if (draft !== null && draft !== saved) {
    state = draft
      ? "On once saved."
      : "Off once saved. Answers, sources and logs will then show personal data as written.";
  } else if (!saved) {
    // Saved off. Say "off" only when the server agrees.
    state = running && !running.active ? "Off. Answers, sources and logs show personal data as written." : unknown;
  }

  return (
    <div
      data-pii-redaction
      className="flex items-start justify-between gap-4 rounded-lg border border-border/70 bg-muted/15 p-4"
    >
      <div className="space-y-1">
        <Label htmlFor="piiRedactionRequired" className="text-sm font-medium text-foreground">
          Redact personal data in results
        </Label>
        <p id="piiRedactionHelp" className="max-w-2xl text-xs leading-relaxed text-muted-foreground">
          Masks emails, phone, card and ID numbers, IP addresses and dates of birth in answers, sources, traces, caches, memory and logs, not in your stored documents.
        </p>
        <p id="piiRedactionState" aria-live="polite" className="text-xs font-medium text-foreground empty:hidden">
          {state}
        </p>
      </div>
      <input
        id="piiRedactionRequired"
        type="checkbox"
        checked={forced || required}
        disabled={forced}
        onChange={event => onChange(event.target.checked)}
        aria-describedby="piiRedactionHelp piiRedactionState"
        className="mt-0.5 h-4 w-4 shrink-0 accent-primary disabled:cursor-not-allowed"
      />
    </div>
  );
}

function ShowOriginalPagesSetting({
  saved,
  draft,
  running,
  piiForced,
  onChange,
}: {
  saved: boolean | null | undefined;
  draft: boolean | null;
  running: OriginalPagesState | null;
  piiForced: boolean;
  onChange: (value: boolean) => void;
}) {
  const forcedOff = running?.forced_off === true || piiForced;
  const authRequired = running?.auth_required === true;
  const effectiveSaved =
    saved === true ? true : saved === false ? false : running ? !running.auth_required : false;
  const enabled = forcedOff ? false : (draft ?? effectiveSaved);
  const unknown = "The console could not read whether the server allows original pages.";
  let state: React.ReactNode = null;
  if (forcedOff) {
    state = (
      <>
        Off: <code className="font-mono">AUTORAG_PII_REDACT</code> is set on the server, so original pages cannot be shown.
      </>
    );
  } else if (!running) {
    state = unknown;
  } else if (draft !== null && draft !== effectiveSaved) {
    state = draft ? "On once saved." : "Off once saved.";
  } else if (!running.allowed && (!authRequired || saved === false)) {
    state = "Off.";
  }

  return (
    <div
      data-show-original-pages
      className="flex items-start justify-between gap-4 rounded-lg border border-border/70 bg-muted/15 p-4"
    >
      <div className="space-y-1">
        <Label htmlFor="showOriginalPages" className="text-sm font-medium text-foreground">
          Show original pages
        </Label>
        <p id="showOriginalPagesHelp" className="max-w-2xl text-xs leading-relaxed text-muted-foreground">
          Shows the PDF page an answer came from. Personal details are not hidden on it.
          {authRequired && " Off until you turn it on, because other people can read from this server."}
        </p>
        <p id="showOriginalPagesState" aria-live="polite" className="text-xs font-medium text-foreground empty:hidden">
          {state}
        </p>
      </div>
      <input
        id="showOriginalPages"
        type="checkbox"
        checked={enabled}
        disabled={forcedOff}
        onChange={event => onChange(event.target.checked)}
        aria-describedby="showOriginalPagesHelp showOriginalPagesState"
        className="mt-0.5 h-4 w-4 shrink-0 accent-primary disabled:cursor-not-allowed"
      />
    </div>
  );
}

function CloudReadingSetting({ config, onChange }: { config: AppConfig; onChange: (value: boolean) => void }) {
  // The server refuses to save it on under these two profiles.
  const refused = config.deployment_profile === "local_only" || config.deployment_profile === "client_safe";
  const allowed = config.ingest.ocr.allow_cloud_fallback;
  return (
    <div data-cloud-reading className="flex items-start justify-between gap-4 rounded-lg border border-border/70 bg-muted/15 p-4">
      <div className="space-y-1">
        <Label htmlFor="cloudReading" className="text-sm font-medium text-foreground">
          Send scanned pages to a model on another computer
        </Label>
        <p id="cloudReadingHelp" className="max-w-2xl text-xs leading-relaxed text-muted-foreground">
          Only needed when your model runs in the cloud or on another machine. While this is off, scanned pages are read on this computer or not at all, and pages that could not be read are named.
          {refused && ` The ${config.deployment_profile === "local_only" ? "local-only" : "client-safe"} profile does not allow it.`}
        </p>
      </div>
      <input
        id="cloudReading"
        type="checkbox"
        checked={allowed}
        disabled={refused && !allowed}
        onChange={event => onChange(event.target.checked)}
        aria-describedby="cloudReadingHelp"
        className="mt-0.5 h-4 w-4 shrink-0 accent-primary disabled:cursor-not-allowed"
      />
    </div>
  );
}

export function ProviderConfig({
  config,
  setConfig,
  updateDeploymentProfile,
  piiRedaction,
  piiRequiredDraft,
  updatePiiRedactionRequired,
  originalPages,
  showOriginalPagesDraft,
  updateShowOriginalPages,
  updateBackend,
  selectedProfile,
  handleSelectProfile,
  newProfileName,
  setNewProfileName,
  handleAddProfile,
  handleDiscoverModels,
  isSavingConfig,
  handleSaveConfig,
  refreshAll,
  modelOptions,
  apiBaseUrl,
  apiKey,
  isConnected,
}: ProviderConfigProps) {
  const [localDirty, setLocalDirty] = useState(false);

  const profileOptions = useMemo(() => {
    const names = new Set<string>([selectedProfile]);
    (config?.provider_profiles ?? []).forEach(profile => names.add(profile.name));
    return Array.from(names);
  }, [config, selectedProfile]);

  const configProvider = config?.provider;
  const backendEntries = [
    ["document_parser", "Document Parser"],
    ["ocr", "OCR Backend"],
    ["llm", "LLM Lane"],
    ["memory", "Memory"],
    ["telemetry", "Telemetry"],
  ] as const;
  const ocrVisionModel = config?.backends?.ocr?.settings?.vision_model;
  const piiDirty =
    config?.data_policy !== undefined &&
    piiRequiredDraft !== null &&
    piiRequiredDraft !== config.data_policy.pii_redaction_required;
  const effectiveSavedPages = savedOriginalPages(config, originalPages);
  const pagesDirty =
    config?.data_policy !== undefined &&
    showOriginalPagesDraft !== null &&
    showOriginalPagesDraft !== effectiveSavedPages;
  const hasUnsavedChanges = localDirty || piiDirty || pagesDirty;

  const updateProvider = (field: keyof ProviderConfigType, value: string) => {
    setLocalDirty(true);
    setConfig(cfg =>
      cfg
        ? {
            ...cfg,
            provider: {
              name: cfg.provider?.name ?? "",
              base_url: cfg.provider?.base_url ?? "",
              ...cfg.provider,
              [field]: value,
            },
          }
        : cfg,
    );
  };

  // Otherwise the next save would send a key that was just removed.
  const forgetKeys = (providers: string[]) => {
    const withoutKey = <P extends ProviderConfigType | null | undefined>(provider: P): P =>
      provider && providers.includes(provider.name) ? { ...provider, api_key: null } : provider;
    setConfig(cfg => cfg && {
      ...cfg,
      provider: withoutKey(cfg.provider),
      provider_profiles: cfg.provider_profiles?.map(profile => ({ ...profile, provider: withoutKey(profile.provider) })),
    });
  };

  return (
    <Card className="overflow-hidden border-border/70">
      <CardHeader>
        <CardTitle className="flex flex-wrap items-center gap-2">
          <Settings2 className="size-4 text-primary" aria-hidden="true" />
          <span className="font-editorial text-lg font-medium">Provider and data policy</span>
          <span className="rounded-full border border-border/60 bg-muted px-2.5 py-0.5 text-xs font-medium text-muted-foreground">
            {selectedProfile || "Default"}
          </span>
          {hasUnsavedChanges && (
            <span className="rounded-full bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary">
              Unsaved changes
            </span>
          )}
        </CardTitle>
        <CardDescription>
          Configure custom endpoints, model roles, saved profiles, and personal data redaction.
        </CardDescription>
        <div className="mt-2 flex flex-wrap gap-1.5">
          <InlineHint label="Saved profiles" detail="Switch between provider endpoints without re-entering settings." />
          <InlineHint label="Local-first lanes" detail="Choose which backend runs each pipeline stage." />
        </div>
      </CardHeader>
      <CardContent className="space-y-6 pt-5">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[240px_1fr]">
          <div className="space-y-4 rounded-lg border border-border/70 bg-muted/15 p-4">
            <div className="space-y-1.5">
              <Label htmlFor="active-provider-profile" className="text-xs">Active Profile</Label>
              <Select value={selectedProfile} onValueChange={handleSelectProfile}>
                <SelectTrigger id="active-provider-profile">
                  <SelectValue placeholder="Choose profile" />
                </SelectTrigger>
                <SelectContent>
                  {profileOptions.map(name => (
                    <SelectItem key={name} value={name}>
                      {name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-2">
              <Label htmlFor="newProfile" className="text-xs">Save current as</Label>
              <Input
                id="newProfile"
                value={newProfileName}
                onChange={(e: React.ChangeEvent<HTMLInputElement>) => setNewProfileName(e.target.value)}
                placeholder="Profile name"
                className="h-8 text-xs"
              />
              <div className="grid grid-cols-2 gap-2">
                <Button variant="default" size="sm" onClick={handleAddProfile} className="text-xs">
                  Save Profile
                </Button>
                <Button variant="outline" size="sm" onClick={handleDiscoverModels} className="text-xs">
                  Scan Models
                </Button>
              </div>
            </div>

            {config?.provider_profiles && config.provider_profiles.length > 0 && (
              <div className="border-t border-border/60 pt-3">
                <p className="text-xs font-medium text-muted-foreground">Saved profiles</p>
                <ul className="mt-2 space-y-1.5">
                  {config.provider_profiles.map(profile => (
                    <li key={profile.name} className="flex flex-col rounded-md border border-border/60 bg-card p-2 text-xs">
                      <span className="font-medium text-foreground">{profile.name}</span>
                      <span className="truncate text-muted-foreground">{profile.provider.name}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="deploymentProfile" className="text-xs">Deployment Profile</Label>
                <Select
                  value={config?.deployment_profile ?? "local_only"}
                  onValueChange={(value) => {
                    setLocalDirty(true);
                    updateDeploymentProfile(value as DeploymentProfile);
                  }}
                >
                  <SelectTrigger id="deploymentProfile">
                    <SelectValue placeholder="Select deployment mode" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="local_only">Local Only</SelectItem>
                    <SelectItem value="hybrid">Hybrid</SelectItem>
                    <SelectItem value="cloud_accelerated">Cloud Accelerated</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="providerName" className="text-xs">Provider Name</Label>
                <Input
                  id="providerName"
                  value={configProvider?.name ?? ""}
                  onChange={(e: React.ChangeEvent<HTMLInputElement>) => updateProvider("name", e.target.value)}
                  placeholder="e.g. OpenAI, Ollama"
                />
              </div>
              <div className="space-y-1.5 sm:col-span-2">
                <Label htmlFor="providerUrl" className="text-xs">Base URL</Label>
                <Input
                  id="providerUrl"
                  value={configProvider?.base_url ?? ""}
                  onChange={(e: React.ChangeEvent<HTMLInputElement>) => updateProvider("base_url", e.target.value)}
                  placeholder="http://localhost:11434"
                />
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-3">
              <div className="space-y-1.5">
                <Label htmlFor="plannerModel" className="text-xs">Planner Model</Label>
                <Input
                  id="plannerModel"
                  list="modelOptions"
                  value={configProvider?.planner_model ?? ""}
                  onChange={(e: React.ChangeEvent<HTMLInputElement>) => updateProvider("planner_model", e.target.value)}
                  placeholder="qwen3.5:4b"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="generatorModel" className="text-xs">Generator Model</Label>
                <Input
                  id="generatorModel"
                  list="modelOptions"
                  value={configProvider?.generator_model ?? ""}
                  onChange={(e: React.ChangeEvent<HTMLInputElement>) => updateProvider("generator_model", e.target.value)}
                  placeholder="qwen3.5:4b"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="gathererModel" className="text-xs">Gatherer Model</Label>
                <Input
                  id="gathererModel"
                  list="modelOptions"
                  value={configProvider?.gatherer_model ?? ""}
                  onChange={(e: React.ChangeEvent<HTMLInputElement>) => updateProvider("gatherer_model", e.target.value)}
                  placeholder="qwen3.5:9b"
                />
              </div>
            </div>

            <form className="space-y-1.5" onSubmit={(event) => event.preventDefault()}>
              <Label htmlFor="apiKey" className="text-xs">API Key (if required)</Label>
              <Input
                id="apiKey"
                type="password"
                value={configProvider?.api_key ?? ""}
                onChange={(e: React.ChangeEvent<HTMLInputElement>) => updateProvider("api_key", e.target.value)}
                autoComplete="off"
                placeholder="sk-..."
                className="max-w-md"
              />
            </form>

            <SavedProviderKeys apiBaseUrl={apiBaseUrl} apiKey={apiKey} isConnected={isConnected} saving={isSavingConfig} onRemoved={forgetKeys} />

            {config?.data_policy && (
              <>
                <PiiRedactionSetting
                  saved={config.data_policy.pii_redaction_required}
                  draft={piiRequiredDraft}
                  running={piiRedaction}
                  onChange={updatePiiRedactionRequired}
                />
                <ShowOriginalPagesSetting
                  saved={config.data_policy.show_original_pages}
                  draft={showOriginalPagesDraft}
                  running={originalPages}
                  piiForced={piiRedaction?.env_enabled === true}
                  onChange={updateShowOriginalPages}
                />
              </>
            )}

            {config?.ingest?.ocr && (
              <CloudReadingSetting
                config={config}
                onChange={value => {
                  setLocalDirty(true);
                  setConfig(cfg => cfg && {
                    ...cfg,
                    ingest: { ...cfg.ingest, ocr: { ...cfg.ingest.ocr, allow_cloud_fallback: value } },
                  });
                }}
              />
            )}

            {config?.ingest?.ocr?.scan_reader && (
              <ScanReaderSetting
                reader={config.ingest.ocr.scan_reader}
                policy={config.ingest.ocr.policy}
                apiBaseUrl={apiBaseUrl}
                apiKey={apiKey}
                onChange={value => {
                  setLocalDirty(true);
                  setConfig(cfg => cfg && { ...cfg, ingest: { ...cfg.ingest, ocr: { ...cfg.ingest.ocr, scan_reader: value } } });
                }}
              />
            )}

            <div className="space-y-3 rounded-lg border border-border/70 bg-muted/15 p-4">
              <div>
                <p className="text-sm font-medium text-foreground">Local-first backend lanes</p>
                <p className="text-xs text-muted-foreground">Choose the active backend ID for each stage.</p>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                {backendEntries.map(([key, label]) => {
                  const backend = config?.backends?.[key];
                  return (
                    <div key={key} className="space-y-1.5">
                      <Label htmlFor={`backend-${key}`} className="text-xs">{label}</Label>
                      <Input
                        id={`backend-${key}`}
                        value={backend?.backend_id ?? ""}
                        onChange={(e: React.ChangeEvent<HTMLInputElement>) => {
                          setLocalDirty(true);
                          updateBackend(key, { backend_id: e.target.value, label: backend?.label ?? label });
                        }}
                        placeholder={`${key}.local.default`}
                        className="font-mono text-xs"
                      />
                      <p className="text-xs text-muted-foreground">
                        {backend?.capabilities?.mode ?? "local"} / {backend?.capabilities?.requires_network ? "networked" : "offline-capable"}
                      </p>
                    </div>
                  );
                })}
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="ocrVisionModel" className="text-xs">OCR Vision Model</Label>
                <Input
                  id="ocrVisionModel"
                  value={typeof ocrVisionModel === "string" ? ocrVisionModel : ""}
                  onChange={(e: React.ChangeEvent<HTMLInputElement>) => {
                    setLocalDirty(true);
                    updateBackend("ocr", {
                      settings: {
                        ...(config?.backends?.ocr?.settings ?? {}),
                        vision_model: e.target.value,
                      },
                    });
                  }}
                  placeholder="Uses provider generator model if empty"
                  className="font-mono text-xs"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <Button
                onClick={() => {
                  void Promise.resolve(handleSaveConfig()).then((saved) => {
                    if (saved !== false) {
                      setLocalDirty(false);
                    }
                  });
                }}
                disabled={isSavingConfig}
              >
                {isSavingConfig ? "Saving..." : "Save Configuration"}
              </Button>
              <Button
                variant="ghost"
                onClick={() => {
                  setLocalDirty(false);
                  refreshAll();
                }}
              >
                Reset
              </Button>
              {hasUnsavedChanges && (
                <span className="text-xs font-medium text-primary">Unsaved changes</span>
              )}
            </div>
          </div>
        </div>
      </CardContent>

      <datalist id="modelOptions">
        {modelOptions.map(model => (
          <option key={model} value={model} />
        ))}
      </datalist>
    </Card>
  );
}
