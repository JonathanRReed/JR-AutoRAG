import { describe, expect, test } from "bun:test";
import {
  canReplaceLastAssistant,
  getActiveSessionFailure,
  normalizeStoredDocumentIds,
  planChatRequest,
  reconcileSelectedDocuments,
  storedSessions,
  updateSession,
} from "./chat-state";
import type { ChatSession, ChatTurn, QueryResponse } from "@/types";

const sampleResult = (answer: string): QueryResponse => ({
  answer,
  chunks: [],
  sources: [],
  trace_id: `trace-${answer}`,
  metrics: {},
  steps: [],
});

describe("planChatRequest", () => {
  test("refuses Retry for a different session", () => {
    const history: ChatTurn[] = [
      { role: "user", content: "Q1" },
      { role: "assistant", content: "A1" },
    ];
    expect(
      planChatRequest({
        history,
        question: "Q1",
        isRegenerate: true,
        currentSessionId: "chat-b",
        expectedSessionId: "chat-a",
      }),
    ).toEqual({ allowed: false });
  });

  test("refuses Retry when the question does not match the last user turn", () => {
    const history: ChatTurn[] = [
      { role: "user", content: "B question" },
      { role: "assistant", content: "B answer" },
    ];
    expect(
      planChatRequest({
        history,
        question: "X question",
        isRegenerate: true,
        currentSessionId: "chat-b",
        expectedSessionId: "chat-b",
      }),
    ).toEqual({ allowed: false });
  });

  test("refuses Retry in an empty chat", () => {
    expect(
      planChatRequest({
        history: [],
        question: "X question",
        isRegenerate: true,
        currentSessionId: null,
        expectedSessionId: null,
      }),
    ).toEqual({ allowed: false });
  });

  test("keeps the old answer in pendingHistory during Regenerate", () => {
    const history: ChatTurn[] = [
      { role: "user", content: "Q1" },
      { role: "assistant", content: "A1" },
      { role: "user", content: "Q2" },
      { role: "assistant", content: "Old A2" },
    ];
    expect(canReplaceLastAssistant(history, "Q2")).toBe(true);
    const plan = planChatRequest({
      history,
      question: "Q2",
      isRegenerate: true,
      currentSessionId: "s1",
      expectedSessionId: "s1",
    });
    expect(plan).toEqual({
      allowed: true,
      mode: "replace_answer",
      baseHistory: history.slice(0, 3),
      pendingHistory: history,
      historyToSend: history.slice(0, 2),
    });
  });

  test("retries a trailing unanswered question without duplicating it or dropping earlier answers", () => {
    const history: ChatTurn[] = [
      { role: "user", content: "Q1" },
      { role: "assistant", content: "A1" },
      { role: "user", content: "Q2" },
    ];
    const plan = planChatRequest({
      history,
      question: "Q2",
      isRegenerate: true,
      currentSessionId: "s1",
      expectedSessionId: "s1",
    });
    expect(plan).toEqual({
      allowed: true,
      mode: "retry_unanswered",
      baseHistory: history,
      pendingHistory: history,
      historyToSend: history.slice(0, 2),
    });
  });
});

describe("session failure ownership", () => {
  const makeSession = (id: string): ChatSession => ({
    id,
    title: id,
    history: [{ role: "user", content: `Q-${id}` }],
    queryResult: null,
    createdAt: "2026-12-24T00:00:00.000Z",
  });

  test("binds failures to one session and ignores deleted sessions", () => {
    const sessions = [makeSession("a"), makeSession("b")];
    const withFailure = updateSession(sessions, "a", { lastFailure: { question: "Q-a", error: "boom" } });
    expect(getActiveSessionFailure(withFailure, "a")).toEqual({ question: "Q-a", error: "boom" });
    expect(getActiveSessionFailure(withFailure, "b")).toBeNull();
    expect(getActiveSessionFailure(withFailure, null)).toBeNull();

    // Updating a deleted session does nothing and does not recreate it.
    const untouched = updateSession(withFailure, "deleted", { lastFailure: { question: "Q-d", error: "late" } });
    expect(untouched).toEqual(withFailure);

    // Starting or completing a query on session a clears its failure without affecting b.
    const started = updateSession(withFailure, "a", { history: [{ role: "user", content: "Q-a" }] });
    expect(getActiveSessionFailure(started, "a")).toBeNull();

    const finished = updateSession(withFailure, "a", { history: [{ role: "user", content: "Q-a" }, { role: "assistant", content: "A-a" }], queryResult: sampleResult("A-a") });
    expect(getActiveSessionFailure(finished, "a")).toBeNull();
  });
});

describe("document selection reconciliation", () => {
  test("normalizes stored IDs from legacy browser storage", () => {
    expect(normalizeStoredDocumentIds(["d1", "d2", "d1", "", 42, null])).toEqual(["d1", "d2"]);
    expect(normalizeStoredDocumentIds("not-an-array")).toEqual([]);
  });

  test("drops missing IDs and flags when none remain", () => {
    expect(reconcileSelectedDocuments({ ids: ["d1", "d2"], missingCount: 0 }, [{ id: "d2" }])).toEqual({
      ids: ["d2"],
      missingCount: 0,
    });
    expect(reconcileSelectedDocuments({ ids: ["d1", "d2"], missingCount: 0 }, [{ id: "d3" }])).toEqual({
      ids: [],
      missingCount: 2,
    });
    // Subsequent refreshes keep missingCount until the user chooses.
    expect(reconcileSelectedDocuments({ ids: [], missingCount: 2 }, [{ id: "d3" }])).toEqual({
      ids: [],
      missingCount: 2,
    });
  });
});
