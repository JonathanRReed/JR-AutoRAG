import { createContext, useCallback, useContext, useMemo, useState, useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";

export type ToastVariant = "default" | "success" | "error" | "info";

export interface ToastItem {
  id: string;
  title: string;
  description?: string;
  variant?: ToastVariant;
}

interface ToastContextValue {
  toasts: ToastItem[];
  toast: (item: Omit<ToastItem, "id">) => void;
  dismiss: (id: string) => void;
}

const DEFAULT_DURATION_MS = 4000;

interface TimerMeta {
  timer?: ReturnType<typeof setTimeout>;
  remaining: number;
  startedAt: number | null;
}

const ToastContext = createContext<ToastContextValue | null>(null);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const timers = useRef(new Map<string, TimerMeta>());
  const hoveredRef = useRef(false);
  const hiddenRef = useRef(typeof document !== "undefined" ? document.hidden : false);

  const dismiss = useCallback((id: string) => {
    const meta = timers.current.get(id);
    if (meta?.timer !== undefined) clearTimeout(meta.timer);
    timers.current.delete(id);
    setToasts(prev => prev.filter(t => t.id !== id));
  }, []);

  const scheduleTimer = useCallback((id: string) => {
    const meta = timers.current.get(id);
    if (!meta || hoveredRef.current || hiddenRef.current) return;
    if (meta.timer !== undefined) clearTimeout(meta.timer);
    const delay = Math.max(0, meta.remaining);
    meta.startedAt = Date.now();
    meta.timer = setTimeout(() => dismiss(id), delay);
  }, [dismiss]);

  const pauseAll = useCallback(() => {
    const now = Date.now();
    for (const meta of timers.current.values()) {
      if (meta.timer !== undefined) {
        clearTimeout(meta.timer);
        meta.timer = undefined;
      }
      if (meta.startedAt !== null) {
        meta.remaining = Math.max(0, meta.remaining - (now - meta.startedAt));
        meta.startedAt = null;
      }
    }
  }, []);

  const resumeAll = useCallback(() => {
    if (hoveredRef.current || hiddenRef.current) return;
    for (const id of timers.current.keys()) {
      scheduleTimer(id);
    }
  }, [scheduleTimer]);

  useEffect(() => {
    if (typeof document === "undefined") return;
    const onVisibilityChange = () => {
      hiddenRef.current = document.hidden;
      if (document.hidden) {
        pauseAll();
      } else {
        resumeAll();
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [pauseAll, resumeAll]);

  useEffect(() => () => {
    for (const meta of timers.current.values()) {
      if (meta.timer !== undefined) clearTimeout(meta.timer);
    }
    timers.current.clear();
  }, []);

  const toast = useCallback((item: Omit<ToastItem, "id">) => {
    const id = crypto.randomUUID();
    setToasts(prev => [...prev, { ...item, id }]);
    timers.current.set(id, {
      remaining: DEFAULT_DURATION_MS,
      startedAt: null,
    });
    scheduleTimer(id);
  }, [scheduleTimer]);

  const handlePointerEnter = useCallback(() => {
    hoveredRef.current = true;
    pauseAll();
  }, [pauseAll]);

  const handlePointerLeave = useCallback(() => {
    hoveredRef.current = false;
    resumeAll();
  }, [resumeAll]);

  const value = useMemo(() => ({ toasts, toast, dismiss }), [toasts, toast, dismiss]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <ToastViewport
        toasts={toasts}
        dismiss={dismiss}
        onPointerEnter={handlePointerEnter}
        onPointerLeave={handlePointerLeave}
      />
    </ToastContext.Provider>
  );
}

export function useToast() {
  const ctx = useContext(ToastContext);
  if (!ctx) throw new Error("useToast must be used within ToastProvider");
  return ctx;
}

function Tone({ variant }: { variant?: ToastVariant }) {
  if (variant === "success") return <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-primary" />;
  if (variant === "error") return <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-destructive" />;
  if (variant === "info") return <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-secondary" />;
  return <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-primary" />;
}

function ToastViewport({
  toasts,
  dismiss,
  onPointerEnter,
  onPointerLeave,
}: {
  toasts: ToastItem[];
  dismiss: (id: string) => void;
  onPointerEnter: () => void;
  onPointerLeave: () => void;
}) {
  return (
    <div
      className="pointer-events-none fixed inset-0 z-50 flex flex-col items-end gap-2.5 px-4 py-4 sm:top-4 sm:right-4 sm:left-auto"
      role="status"
      aria-live="polite"
      aria-atomic="false"
    >
      {toasts.map(toast => (
        <div
          key={toast.id}
          onPointerEnter={onPointerEnter}
          onPointerLeave={onPointerLeave}
          className="toast-item pointer-events-auto flex w-full max-w-sm items-start gap-3 rounded-lg border border-border bg-card p-3.5 shadow-md"
        >
          <Tone variant={toast.variant} />
          <div className="min-w-0 flex-1">
            <p className="text-sm font-medium text-foreground">{toast.title}</p>
            {toast.description && <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{toast.description}</p>}
          </div>
          <button
            type="button"
            onClick={() => dismiss(toast.id)}
            className="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
            aria-label="Dismiss notification"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      ))}
    </div>
  );
}
