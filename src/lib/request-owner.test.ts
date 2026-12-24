import { expect, test } from "bun:test";
import { RequestOwner, isRequestTimeoutError } from "./request-owner";

test("closing an owner stops late body data even if transport ignored cancellation", async () => {
  const owner = new RequestOwner();
  const operation = owner.start();
  let release!: (value: unknown) => void;
  const response = { json: () => new Promise(resolve => { release = resolve; }) } as Response;
  const pending = operation.json(response);
  owner.close();
  release({ stale: true });
  await expect(pending).rejects.toThrow("Connection changed");
  expect(operation.current()).toBe(false);
});

test("strict-effect reactivation never revives cancelled operations", () => {
  const owner = new RequestOwner();
  const old = owner.start();
  owner.close();
  owner.activate();
  const next = owner.start();
  expect(old.current()).toBe(false);
  expect(next.current()).toBe(true);
  next.finish();
  expect(next.current()).toBe(false);
});

test("a newer named read cancels its predecessor without losing cleanup ownership", () => {
  const owner = new RequestOwner();
  const first = owner.start("preview");
  const next = owner.start("preview");
  const independent = owner.start("refresh");
  expect(first.current()).toBe(false);
  first.finish();
  expect(next.current()).toBe(true);
  expect(independent.current()).toBe(true);
  owner.close();
  expect(next.current()).toBe(false);
  expect(independent.current()).toBe(false);
});

test("a request timeout fails the current operation while keeping current() true for cleanup", async () => {
  const owner = new RequestOwner();
  const realFetch = globalThis.fetch;
  let receivedSignal: AbortSignal | undefined;
  globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) => {
    receivedSignal = init?.signal ?? undefined;
    return new Promise<Response>((_resolve, reject) => {
      receivedSignal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
    });
  }) as typeof fetch;

  try {
    const operation = owner.start("slow-read", { timeoutMs: 20 });
    let caught: unknown;
    try {
      await operation.fetch("http://127.0.0.1:9/slow");
    } catch (error) {
      caught = error;
    }

    expect(receivedSignal?.aborted).toBe(true);
    expect(operation.current()).toBe(true);
    expect(operation.timedOut).toBe(true);
    expect(isRequestTimeoutError(caught)).toBe(true);
    expect((caught as Error).message).toContain("server may still be working");
    operation.finish();
    expect(operation.current()).toBe(false);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("a request timeout rejects even when the transport ignores AbortSignal", async () => {
  const owner = new RequestOwner();
  const operation = owner.start("hung-body", { timeoutMs: 20 });
  const response = { json: () => new Promise(() => {}) } as Response;

  let caught: unknown;
  try {
    await operation.json(response);
  } catch (error) {
    caught = error;
  }

  expect(operation.current()).toBe(true);
  expect(operation.timedOut).toBe(true);
  expect(isRequestTimeoutError(caught)).toBe(true);
  operation.finish();
});

test("closing or superseding cancels a pending timeout silently", async () => {
  const owner = new RequestOwner();
  const first = owner.start("scan", { timeoutMs: 15 });
  const second = owner.start("scan", { timeoutMs: 15 });
  expect(first.current()).toBe(false);
  expect(first.timedOut).toBe(false);

  owner.close();
  await new Promise(resolve => setTimeout(resolve, 35));
  expect(first.current()).toBe(false);
  expect(first.timedOut).toBe(false);
  expect(second.current()).toBe(false);
  expect(second.timedOut).toBe(false);
});
