export const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

const LOCALHOST_PORT_ORIGIN_PATTERN = /^http:\/\/localhost:(\d+)(?=\/|$)/i;

function isRunningOnLocalhost(): boolean {
  if (typeof window === "undefined" || !window.location?.hostname) {
    return true;
  }
  const hostname = window.location.hostname.toLowerCase();
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "::1" || hostname === "[::1]";
}

export function normalizeApiBaseUrl(value?: string): string {
  const trimmed = value?.trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_API_BASE_URL;
}

export function buildApiUrl(baseUrl: string | undefined, path: string): string {
  const root = normalizeApiBaseUrl(baseUrl);
  const route = path.startsWith("/") ? path : `/${path}`;
  return `${root}${route}`;
}

export function normalizeEnvApiBaseUrl(value?: string): string {
  const normalized = normalizeApiBaseUrl(value);
  if (isRunningOnLocalhost()) {
    return normalized.replace(LOCALHOST_PORT_ORIGIN_PATTERN, "http://127.0.0.1:$1");
  }
  return normalized;
}

export function resolveDefaultApiBaseUrl(): string {
  let bunPublicBase: string | undefined;
  try {
    bunPublicBase = process.env.BUN_PUBLIC_BROWSER_API_BASE_URL;
  } catch {
    bunPublicBase = undefined;
  }
  const envBase =
    bunPublicBase ||
    (import.meta.env?.BUN_PUBLIC_BROWSER_API_BASE_URL as string | undefined) ||
    (import.meta.env?.VITE_BROWSER_API_BASE_URL as string | undefined);
  if (envBase) {
    return normalizeEnvApiBaseUrl(envBase);
  }
  return DEFAULT_API_BASE_URL;
}
