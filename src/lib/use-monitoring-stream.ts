import { useCallback, useEffect, useRef, useState } from "react";
import { buildApiUrl } from "@/lib/api-url";
import type { MonitoringSnapshot } from "@/types";

export type StreamMode = "live" | "polling" | "offline";

const BACKOFF_MS = [2000, 5000, 15000] as const;

export interface MonitoringStreamState {
    snapshot: MonitoringSnapshot | null;
    mode: StreamMode;
    lastUpdatedAt: string | null;
    reconnect: () => void;
}

function parseSseFrames(
    rawBuffer: string,
    onFrame: (eventName: string, dataText: string) => void,
): string {
    const normalized = rawBuffer.replace(/\r\n/g, "\n");
    let remaining = normalized;
    let boundary = remaining.indexOf("\n\n");

    while (boundary !== -1) {
        const block = remaining.slice(0, boundary);
        remaining = remaining.slice(boundary + 2);
        boundary = remaining.indexOf("\n\n");

        if (!block.trim()) continue;

        let eventName = "message";
        const dataLines: string[] = [];

        for (const line of block.split("\n")) {
            if (!line || line.startsWith(":")) continue;
            if (line.startsWith("event:")) {
                eventName = line.slice("event:".length).trim() || "message";
            } else if (line.startsWith("data:")) {
                dataLines.push(line.slice("data:".length).trimStart());
            }
        }

        if (dataLines.length > 0) {
            onFrame(eventName, dataLines.join("\n"));
        }
    }

    return remaining;
}

export function useMonitoringStream(
    baseUrl: string,
    apiKey: string,
    enabled: boolean,
): MonitoringStreamState {
    const [snapshot, setSnapshot] = useState<MonitoringSnapshot | null>(null);
    const [mode, setMode] = useState<StreamMode>(enabled ? "polling" : "offline");
    const [lastUpdatedAt, setLastUpdatedAt] = useState<string | null>(null);
    const [reconnectNonce, setReconnectNonce] = useState(0);

    const prevConnectionRef = useRef({ baseUrl, apiKey });

    const reconnect = useCallback(() => {
        setReconnectNonce(n => n + 1);
    }, []);

    // Strict connection-scope reset whenever baseUrl or apiKey changes.
    useEffect(() => {
        if (
            prevConnectionRef.current.baseUrl !== baseUrl ||
            prevConnectionRef.current.apiKey !== apiKey
        ) {
            prevConnectionRef.current = { baseUrl, apiKey };
            setSnapshot(null);
            setLastUpdatedAt(null);
            setMode(enabled ? "polling" : "offline");
        }
    }, [baseUrl, apiKey, enabled]);

    useEffect(() => {
        if (!enabled || !baseUrl) {
            setMode("offline");
            return;
        }

        let cancelled = false;
        let unsupported = false;
        let attempt = 0;
        let activeController: AbortController | null = null;
        let retryTimer: ReturnType<typeof setTimeout> | null = null;

        const clearRetry = () => {
            if (retryTimer !== null) {
                clearTimeout(retryTimer);
                retryTimer = null;
            }
        };

        const abortActive = () => {
            if (activeController) {
                activeController.abort();
                activeController = null;
            }
        };

        const parseRetryAfterMs = (headerValue: string | null): number | undefined => {
            if (!headerValue) return undefined;
            const trimmed = headerValue.trim();
            if (!trimmed) return undefined;
            const seconds = Number(trimmed);
            if (Number.isFinite(seconds) && seconds >= 0) {
                return Math.min(60_000, Math.max(1_000, Math.round(seconds * 1000)));
            }
            const dateMs = Date.parse(trimmed);
            if (Number.isFinite(dateMs)) {
                const delta = dateMs - Date.now();
                return Math.min(60_000, Math.max(1_000, delta));
            }
            return undefined;
        };

        const scheduleReconnect = (overrideDelayMs?: number) => {
            if (cancelled || unsupported) return;
            if (typeof document !== "undefined" && document.hidden) return;
            clearRetry();
            const fallbackDelay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)] ?? 15000;
            const delay = overrideDelayMs !== undefined ? overrideDelayMs : fallbackDelay;
            attempt += 1;
            retryTimer = setTimeout(() => {
                retryTimer = null;
                void connect();
            }, delay);
        };

        const connect = async () => {
            if (cancelled || unsupported) return;
            if (typeof document !== "undefined" && document.hidden) return;

            clearRetry();
            abortActive();

            const controller = new AbortController();
            activeController = controller;

            const headers = new Headers({ Accept: "text/event-stream" });
            const trimmedKey = apiKey.trim();
            if (trimmedKey) {
                headers.set("X-API-Key", trimmedKey);
            }

            try {
                const response = await fetch(buildApiUrl(baseUrl, "/monitoring/stream"), {
                    method: "GET",
                    headers,
                    signal: controller.signal,
                });

                if (cancelled || controller.signal.aborted) return;

                if (response.status === 404 || response.status === 405) {
                    unsupported = true;
                    setMode("polling");
                    return;
                }

                if (response.status === 401 || response.status === 403) {
                    unsupported = true;
                    setMode("offline");
                    return;
                }

                if (response.status === 429) {
                    const retryDelay = parseRetryAfterMs(response.headers.get("retry-after"));
                    setMode("polling");
                    scheduleReconnect(retryDelay);
                    return;
                }

                const contentType = response.headers.get("content-type")?.toLowerCase() ?? "";
                if (!response.ok || !response.body || !contentType.includes("text/event-stream")) {
                    setMode("polling");
                    scheduleReconnect();
                    return;
                }

                attempt = 0;
                setMode("live");

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let buffer = "";

                const handleFrame = (eventName: string, dataText: string) => {
                    if (cancelled || controller.signal.aborted) return;
                    if (eventName !== "snapshot" && eventName !== "message") return;
                    try {
                        const parsed: unknown = JSON.parse(dataText);
                        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                            const typed = parsed as MonitoringSnapshot;
                            setSnapshot(typed);
                            setLastUpdatedAt(typed.timestamp ?? new Date().toISOString());
                            setMode("live");
                        }
                    } catch {
                        // Ignore malformed SSE keepalive or partial frames.
                    }
                };

                try {
                    while (!cancelled && !controller.signal.aborted) {
                        const { value, done } = await reader.read();
                        if (done) {
                            const tail = decoder.decode();
                            if (tail) {
                                buffer += tail;
                            }
                            if (buffer.trim()) {
                                buffer = parseSseFrames(`${buffer}\n\n`, handleFrame);
                            }
                            break;
                        }
                        if (!value) continue;

                        buffer += decoder.decode(value, { stream: true });
                        buffer = parseSseFrames(buffer, handleFrame);
                    }
                } finally {
                    try {
                        await reader.cancel();
                    } catch {
                        // Reader may already be closed.
                    }
                }

                if (!cancelled && !controller.signal.aborted && !unsupported) {
                    setMode("polling");
                    scheduleReconnect();
                }
            } catch {
                if (cancelled || controller.signal.aborted || unsupported) return;
                setMode("polling");
                scheduleReconnect();
            } finally {
                if (activeController === controller) {
                    activeController = null;
                }
            }
        };

        const handleVisibilityChange = () => {
            if (cancelled || unsupported) return;
            if (typeof document !== "undefined" && document.hidden) {
                clearRetry();
                abortActive();
                return;
            }
            attempt = 0;
            void connect();
        };

        if (typeof document !== "undefined") {
            document.addEventListener("visibilitychange", handleVisibilityChange);
        }

        void connect();

        return () => {
            cancelled = true;
            clearRetry();
            abortActive();
            if (typeof document !== "undefined") {
                document.removeEventListener("visibilitychange", handleVisibilityChange);
            }
        };
    }, [baseUrl, apiKey, enabled, reconnectNonce]);

    return {
        snapshot,
        mode,
        lastUpdatedAt,
        reconnect,
    };
}
