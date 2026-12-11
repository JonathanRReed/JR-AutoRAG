import { afterEach, describe, expect, mock, test } from "bun:test";

import {
  buildProxyHeaders,
  isProxyRequestAllowed,
  isSensitiveManagementApiPath,
  proxyApiRequest,
} from "./api-proxy";

afterEach(() => {
  delete process.env.AUTORAG_AUTH_ENABLED;
});

describe("API proxy management-route guard", () => {
  test("propagates client cancellation without buffering the upstream body", async () => {
    const originalFetch = globalThis.fetch;
    const controller = new AbortController();
    let upstreamSignal: AbortSignal | null | undefined;
    const body = new ReadableStream({ start(stream) { stream.enqueue(new TextEncoder().encode("first chunk")); } });
    globalThis.fetch = (async (_url, options) => {
      upstreamSignal = options?.signal;
      return new Response(body);
    }) as typeof fetch;
    try {
      const response = await proxyApiRequest(new Request("http://ui.example/api/artifacts/status", { signal: controller.signal }), "");
      expect(response.body).toBe(body);
      expect(upstreamSignal?.aborted).toBe(false);
      controller.abort();
      expect(upstreamSignal?.aborted).toBe(true);
      await response.body?.cancel();
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  test("identifies sensitive trace, artifact, cache, and metrics management APIs", () => {
    expect(isSensitiveManagementApiPath("/api/traces/download")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/artifacts/graph")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/artifacts/build")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/cache/clear")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/cache/rebuild")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/metrics")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/metrics/presets/clear")).toBe(true);
  });

  test("allows status APIs and unrelated application APIs", () => {
    expect(isSensitiveManagementApiPath("/api/artifacts/status")).toBe(false);
    expect(isSensitiveManagementApiPath("/api/cache/status")).toBe(false);
    expect(isSensitiveManagementApiPath("/api/%63ache/status")).toBe(false);
    expect(isSensitiveManagementApiPath("/query")).toBe(false);
  });

  test("identifies sensitive management APIs with percent-encoded prefixes", () => {
    expect(isSensitiveManagementApiPath("/api/%74races/download")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/%61rtifacts/graph")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/%63ache/clear")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/cache%2fclear")).toBe(true);
  });

  test("allows sensitive APIs to reach FastAPI when backend API-key auth is enabled", () => {
    process.env.AUTORAG_AUTH_ENABLED = "true";

    expect(isProxyRequestAllowed("/api/traces/last")).toBe(true);
    expect(isProxyRequestAllowed("/api/cache/clear")).toBe(true);

    process.env.AUTORAG_AUTH_ENABLED = "1";
    expect(isProxyRequestAllowed("/api/artifacts/graph")).toBe(true);
  });

  test("returns 403 before proxying sensitive APIs without backend API-key auth", async () => {
    process.env.AUTORAG_AUTH_ENABLED = "false";

    const legacyProxyResponse = await proxyApiRequest(
      new Request("http://ui.example/api/cache/clear?include_disk=true", { method: "DELETE" }),
      "",
    );
    const prefixedProxyResponse = await proxyApiRequest(
      new Request("http://ui.example/__api/api/traces/download"),
      "/__api",
    );

    const encodedProxyResponse = await proxyApiRequest(
      new Request("http://ui.example/api/%63ache/clear?include_disk=true", { method: "DELETE" }),
      "",
    );
    const metricsProxyResponse = await proxyApiRequest(
      new Request("http://ui.example/api/metrics/presets/clear", { method: "DELETE" }),
      "",
    );

    expect(legacyProxyResponse.status).toBe(403);
    expect(prefixedProxyResponse.status).toBe(403);
    expect(encodedProxyResponse.status).toBe(403);
    expect(metricsProxyResponse.status).toBe(403);
  });

  test("strips host and hop-by-hop headers when proxying upstream", async () => {
    const originalFetch = globalThis.fetch;
    let forwardedHeaders: Headers | undefined;
    globalThis.fetch = (async (_url, options) => {
      forwardedHeaders = new Headers(options?.headers);
      return Response.json({ ok: true });
    }) as typeof fetch;

    try {
      const req = new Request("http://ui.example/api/artifacts/status", {
        headers: {
          Host: "ui.example",
          Connection: "keep-alive, x-custom-hop",
          "Keep-Alive": "timeout=5",
          "Transfer-Encoding": "chunked",
          "Proxy-Authenticate": "Basic",
          "Proxy-Authorization": "Basic secret",
          TE: "trailers",
          Trailer: "Expires",
          Upgrade: "websocket",
          "X-Custom-Hop": "drop-me",
          "X-API-Key": "secret-key",
          Accept: "application/json",
        },
      });
      const response = await proxyApiRequest(req, "");
      expect(response.status).toBe(200);
      expect(forwardedHeaders?.get("host")).toBeNull();
      expect(forwardedHeaders?.get("connection")).toBeNull();
      expect(forwardedHeaders?.get("keep-alive")).toBeNull();
      expect(forwardedHeaders?.get("transfer-encoding")).toBeNull();
      expect(forwardedHeaders?.get("proxy-authenticate")).toBeNull();
      expect(forwardedHeaders?.get("proxy-authorization")).toBeNull();
      expect(forwardedHeaders?.get("te")).toBeNull();
      expect(forwardedHeaders?.get("trailer")).toBeNull();
      expect(forwardedHeaders?.get("upgrade")).toBeNull();
      expect(forwardedHeaders?.get("x-custom-hop")).toBeNull();
      expect(forwardedHeaders?.get("x-api-key")).toBe("secret-key");
      expect(forwardedHeaders?.get("accept")).toBe("application/json");
    } finally {
      globalThis.fetch = originalFetch;
    }

    const stripped = buildProxyHeaders(new Headers({ Host: "ui.example", Connection: "close", "X-Trace-Id": "123" }));
    expect(stripped.get("host")).toBeNull();
    expect(stripped.get("connection")).toBeNull();
    expect(stripped.get("x-trace-id")).toBe("123");
  });

  test("returns JSON 502 on upstream fetch failure and handles client AbortError cleanly", async () => {
    const originalFetch = globalThis.fetch;
    const originalConsoleError = console.error;
    const errorLog = mock(() => {});
    console.error = errorLog as typeof console.error;

    try {
      globalThis.fetch = (async () => {
        throw new Error("ECONNREFUSED");
      }) as unknown as typeof fetch;

      const failedResponse = await proxyApiRequest(
        new Request("http://ui.example/api/artifacts/status"),
        "",
      );
      expect(failedResponse.status).toBe(502);
      expect(failedResponse.headers.get("content-type")).toContain("application/json");
      expect(await failedResponse.json()).toEqual({ detail: "Upstream API unreachable" });
      expect(errorLog).toHaveBeenCalledTimes(1);

      errorLog.mockClear();
      const controller = new AbortController();
      globalThis.fetch = (async () => {
        const abortErr = new Error("The operation was aborted");
        abortErr.name = "AbortError";
        throw abortErr;
      }) as unknown as typeof fetch;
      controller.abort();

      const abortedResponse = await proxyApiRequest(
        new Request("http://ui.example/api/artifacts/status", { signal: controller.signal }),
        "",
      );
      expect(abortedResponse.status).toBe(499);
      expect(errorLog).toHaveBeenCalledTimes(0);
    } finally {
      globalThis.fetch = originalFetch;
      console.error = originalConsoleError;
    }
  });
});
