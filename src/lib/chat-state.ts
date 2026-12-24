import type { ChatQueryFailure, ChatSession, ChatTurn, QueryResponse } from "@/types";

export type DocumentSelectionState = {
  ids: string[];
  missingCount: number;
};

export function normalizeStoredDocumentIds(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const ids: string[] = [];
  for (const item of raw) {
    if (typeof item === "string" && item.length > 0 && !seen.has(item)) {
      seen.add(item);
      ids.push(item);
    }
  }
  return ids;
}

export function reconcileSelectedDocuments(
  prev: DocumentSelectionState,
  loadedDocs: ReadonlyArray<{ id: string }>,
): DocumentSelectionState {
  if (prev.ids.length === 0) {
    return prev;
  }
  const available = new Set(loadedDocs.map(doc => doc.id));
  const kept = prev.ids.filter(id => available.has(id));
  if (kept.length === prev.ids.length) {
    return prev;
  }
  if (kept.length === 0) {
    return { ids: [], missingCount: prev.ids.length };
  }
  return { ids: kept, missingCount: 0 };
}

export type ChatRequestPlan =
  | {
      allowed: false;
    }
  | {
      allowed: true;
      mode: "ask" | "retry_unanswered" | "replace_answer";
      // History before the new assistant turn is appended (ends with the user question).
      baseHistory: ChatTurn[];
      // History shown on screen and stored in savedSessions while the request is in flight.
      pendingHistory: ChatTurn[];
      // Earlier turns sent to the server (excludes the trailing user question).
      historyToSend: ChatTurn[];
    };

export function canReplaceLastAssistant(history: ReadonlyArray<ChatTurn>, question: string): boolean {
  if (history.length < 2) return false;
  const last = history[history.length - 1];
  const prev = history[history.length - 2];
  return last?.role === "assistant" && prev?.role === "user" && prev.content === question;
}

export function isTrailingUnansweredQuestion(history: ReadonlyArray<ChatTurn>, question: string): boolean {
  if (history.length < 1) return false;
  const last = history[history.length - 1];
  return last?.role === "user" && last.content === question;
}

export function planChatRequest(params: {
  history: ChatTurn[];
  question: string;
  isRegenerate: boolean;
  currentSessionId: string | null;
  expectedSessionId?: string | null;
}): ChatRequestPlan {
  const { history, question, isRegenerate, currentSessionId, expectedSessionId } = params;
  if (!question.trim()) {
    return { allowed: false };
  }

  if (isRegenerate) {
    if (expectedSessionId !== undefined && expectedSessionId !== currentSessionId) {
      return { allowed: false };
    }
    if (canReplaceLastAssistant(history, question)) {
      const baseHistory = history.slice(0, -1);
      return {
        allowed: true,
        mode: "replace_answer",
        baseHistory,
        pendingHistory: history,
        historyToSend: baseHistory.slice(0, -1),
      };
    }
    if (isTrailingUnansweredQuestion(history, question)) {
      return {
        allowed: true,
        mode: "retry_unanswered",
        baseHistory: history,
        pendingHistory: history,
        historyToSend: history.slice(0, -1),
      };
    }
    return { allowed: false };
  }

  const nextHistory: ChatTurn[] = [...history, { role: "user", content: question }];
  return {
    allowed: true,
    mode: "ask",
    baseHistory: nextHistory,
    pendingHistory: nextHistory,
    historyToSend: history,
  };
}

export function setSessionFailure(
  sessions: ChatSession[],
  sessionId: string,
  failure: ChatQueryFailure | null,
): ChatSession[] {
  let changed = false;
  const next = sessions.map(session => {
    if (session.id !== sessionId) return session;
    changed = true;
    if (failure) {
      return { ...session, lastFailure: failure };
    }
    if (!session.lastFailure) {
      return session;
    }
    const { lastFailure: _cleared, ...rest } = session;
    return rest;
  });
  return changed ? next : sessions;
}

export function updateSessionOnStart(
  sessions: ChatSession[],
  sessionId: string,
  pendingHistory: ChatTurn[],
): ChatSession[] {
  return sessions.map(session => {
    if (session.id !== sessionId) return session;
    const { lastFailure: _cleared, ...rest } = session;
    return { ...rest, history: pendingHistory };
  });
}

export function updateSessionOnResult(
  sessions: ChatSession[],
  sessionId: string,
  updatedHistory: ChatTurn[],
  queryResult: QueryResponse,
): ChatSession[] {
  return sessions.map(session => {
    if (session.id !== sessionId) return session;
    const { lastFailure: _cleared, ...rest } = session;
    return { ...rest, history: updatedHistory, queryResult };
  });
}

export function getActiveSessionFailure(
  sessions: ReadonlyArray<ChatSession>,
  currentSessionId: string | null,
): ChatQueryFailure | null {
  if (!currentSessionId) return null;
  const session = sessions.find(item => item.id === currentSessionId);
  return session?.lastFailure ?? null;
}
