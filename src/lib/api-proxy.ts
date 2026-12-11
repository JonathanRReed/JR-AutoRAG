const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

const SENSITIVE_API_PREFIXES = [
  "/api/traces",
  "/api/artifacts",
  "/api/cache",
  "/api/metrics",
];

const STRIPPED_PROXY_HEADERS = new Set([
  "host",
  "connection",
  "keep-alive",
  "transfer-encoding",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "upgrade",
]);

const PUBLIC_MANAGEMENT_STATUS_PATHS = new Set([
  "/api/artifacts/status",
  "/api/cache/status",
]);

export const getApiBaseUrl = (): string => (
  process.env.BUN_PUBLIC_API_BASE_URL ||
  process.env.VITE_API_BASE_URL ||
  DEFAULT_API_BASE_URL
).replace(/\/+$/, "");

export const isApiAuthEnabled = (): boolean => (
  ["true", "1", "yes"].includes((process.env.AUTORAG_AUTH_ENABLED || "false").toLowerCase())
);

export const getBackendPath = (requestPath: string, prefix: string): string => (
  prefix && requestPath.startsWith(prefix)
    ? requestPath.slice(prefix.length) || "/"
    : requestPath
);

const decodePercentEncodedPath = (path: string): string => (
  path.replace(/%([0-9a-fA-F]{2})/g, (_, hex: string) => (
    String.fromCharCode(Number.parseInt(hex, 16))
  ))
);

export const isSensitiveManagementApiPath = (path: string): boolean => {
  const normalizedPath = decodePercentEncodedPath(path).replace(/\/+$/, "") || "/";

  if (PUBLIC_MANAGEMENT_STATUS_PATHS.has(normalizedPath)) {
    return false;
  }

  return SENSITIVE_API_PREFIXES.some((prefix) => (
    normalizedPath === prefix || normalizedPath.startsWith(`${prefix}/`)
  ));
};

export const isProxyRequestAllowed = (backendPath: string): boolean => (
  isApiAuthEnabled() || !isSensitiveManagementApiPath(backendPath)
);

export const buildProxyHeaders = (source: Headers): Headers => {
  const headers = new Headers();
  const connectionTokens = new Set(
    (source.get("connection") || "")
      .split(",")
      .map((token) => token.trim().toLowerCase())
      .filter(Boolean),
  );

  source.forEach((value, key) => {
    const normalized = key.toLowerCase();
    if (STRIPPED_PROXY_HEADERS.has(normalized) || connectionTokens.has(normalized)) {
      return;
    }
    headers.append(key, value);
  });

  return headers;
};

const isAbortError = (error: unknown, signal?: AbortSignal): boolean => {
  if (signal?.aborted) {
    return true;
  }
  return error instanceof Error && error.name === "AbortError";
};

export const proxyApiRequest = async (req: Request, prefix: string): Promise<Response> => {
  const url = new URL(req.url);
  const path = getBackendPath(url.pathname, prefix);

  if (!isProxyRequestAllowed(path)) {
    return Response.json(
      {
        detail: (
          "This management API is not available through the unauthenticated UI proxy. " +
          "Enable AUTORAG_AUTH_ENABLED=true and configure AUTORAG_API_KEYS before exposing it."
        ),
      },
      { status: 403 },
    );
  }

  try {
    return await fetch(getApiBaseUrl() + path + url.search, {
      method: req.method,
      headers: buildProxyHeaders(req.headers),
      body: req.body,
      // Preserve streaming and stop upstream work when the client disconnects.
      signal: req.signal,
    });
  } catch (error) {
    if (isAbortError(error, req.signal)) {
      return new Response(null, { status: 499 });
    }
    const reason = error instanceof Error ? error.message : String(error);
    console.error(`[api-proxy] Upstream request failed (${req.method} ${path}): ${reason}`);
    return Response.json(
      { detail: "Upstream API unreachable" },
      { status: 502 },
    );
  }
};
