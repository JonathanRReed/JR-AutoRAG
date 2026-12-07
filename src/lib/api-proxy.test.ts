import { afterEach, describe, expect, test } from "bun:test";

import {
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

  test("identifies sensitive trace, artifact, and cache management APIs", () => {
    expect(isSensitiveManagementApiPath("/api/traces/download")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/artifacts/graph")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/artifacts/build")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/cache/clear")).toBe(true);
    expect(isSensitiveManagementApiPath("/api/cache/rebuild")).toBe(true);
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

    expect(legacyProxyResponse.status).toBe(403);
    expect(prefixedProxyResponse.status).toBe(403);
    expect(encodedProxyResponse.status).toBe(403);
  });
});
