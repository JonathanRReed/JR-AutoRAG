export const DEFAULT_TIMEOUT_MESSAGE =
  "This request took too long, so this page stopped waiting. The server may still be working on it.";

export class RequestTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number, message = DEFAULT_TIMEOUT_MESSAGE) {
    super(message);
    this.name = "RequestTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

export function isRequestTimeoutError(error: unknown): error is RequestTimeoutError {
  return error instanceof RequestTimeoutError;
}

export interface RequestStartOptions {
  timeoutMs?: number;
  timeoutMessage?: string;
}

type TrackedOperation = {
  cancel: () => void;
};

export class RequestOwner {
  private active = true;
  private readonly operations = new Set<TrackedOperation>();
  private readonly named = new Map<string, TrackedOperation>();

  activate(): void { this.active = true; }
  close(): void {
    this.active = false;
    for (const op of this.operations) op.cancel();
    this.operations.clear();
    this.named.clear();
  }

  start(key?: string, options: RequestStartOptions = {}) {
    if (key) {
      const previous = this.named.get(key);
      if (previous) {
        previous.cancel();
        this.operations.delete(previous);
      }
    }
    const controller = new AbortController();
    const timeoutMs = options.timeoutMs;
    const timeoutMessage = options.timeoutMessage ?? DEFAULT_TIMEOUT_MESSAGE;
    let cancelled = false;
    let timedOut = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const timeoutListeners = new Set<() => void>();

    const clearTimer = () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
    };

    const makeTimeoutError = () => new RequestTimeoutError(timeoutMs ?? 0, timeoutMessage);

    const cancel = () => {
      cancelled = true;
      clearTimer();
      timeoutListeners.clear();
      controller.abort();
    };

    const tracked: TrackedOperation = { cancel };
    if (key) this.named.set(key, tracked);
    this.operations.add(tracked);

    const current = () => this.active && !cancelled;

    if (typeof timeoutMs === "number" && Number.isFinite(timeoutMs) && timeoutMs > 0) {
      timer = setTimeout(() => {
        timer = null;
        if (!current()) return;
        timedOut = true;
        controller.abort();
        for (const notify of timeoutListeners) notify();
        timeoutListeners.clear();
      }, timeoutMs);
    }

    const check = () => {
      if (!current()) throw new DOMException("Connection changed", "AbortError");
      if (timedOut) throw makeTimeoutError();
    };

    const raceWithTimeout = <T,>(promise: Promise<T>): Promise<T> => {
      if (!current()) {
        promise.catch(() => {});
        return Promise.reject(new DOMException("Connection changed", "AbortError"));
      }
      if (timedOut) {
        promise.catch(() => {});
        return Promise.reject(makeTimeoutError());
      }
      if (timer === null) {
        return promise.then(
          value => {
            check();
            return value;
          },
          error => {
            if (timedOut && current()) throw makeTimeoutError();
            throw error;
          },
        );
      }
      return new Promise<T>((resolve, reject) => {
        const onTimeout = () => {
          timeoutListeners.delete(onTimeout);
          if (!current()) {
            reject(new DOMException("Connection changed", "AbortError"));
          } else {
            reject(makeTimeoutError());
          }
        };
        timeoutListeners.add(onTimeout);
        promise.then(
          value => {
            timeoutListeners.delete(onTimeout);
            try {
              check();
              resolve(value);
            } catch (err) {
              reject(err);
            }
          },
          error => {
            timeoutListeners.delete(onTimeout);
            if (timedOut && current()) {
              reject(makeTimeoutError());
            } else {
              reject(error);
            }
          },
        );
      });
    };

    const release = () => {
      cancel();
      this.operations.delete(tracked);
      if (key && this.named.get(key) === tracked) this.named.delete(key);
    };

    return {
      current,
      get timedOut() {
        return timedOut;
      },
      timeoutMessage,
      abort: release,
      finish: release,
      fetch: async (input: RequestInfo | URL, init: Omit<RequestInit, "signal"> = {}) => {
        check();
        return raceWithTimeout(fetch(input, { ...init, signal: controller.signal }));
      },
      json: async <T = unknown>(response: Response): Promise<T> => {
        check();
        return raceWithTimeout(response.json() as Promise<T>);
      },
      blob: async (response: Response): Promise<Blob> => {
        check();
        return raceWithTimeout(response.blob());
      },
    };
  }
}
