import { GlobalRegistrator } from "@happy-dom/global-registrator";
import { afterAll, afterEach, expect, spyOn, test } from "bun:test";
import type { AnswerProps } from "./AnswerMarkdown";

const ownsDom = !GlobalRegistrator.isRegistered;
if (ownsDom) GlobalRegistrator.register({ url: "http://localhost:3000/" });
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const { act, createElement } = await import("react");
const { createRoot } = await import("react-dom/client");
const { createAnswer } = await import("./Answer");

let root: ReturnType<typeof createRoot> | undefined;
const warn = spyOn(console, "warn").mockImplementation(() => {});

afterEach(async () => {
  await act(async () => root?.unmount());
  document.body.innerHTML = "";
});
afterAll(async () => {
  warn.mockRestore();
  if (ownsDom) await GlobalRegistrator.unregister();
});

test("an answer survives a reader that can't be fetched, and the next answer tries again", async () => {
  let online = false;
  let attempts = 0;
  const Answer = createAnswer(async () => {
    attempts += 1;
    if (!online) throw new TypeError("Failed to fetch dynamically imported module");
    return { default: ({ content }: AnswerProps) => createElement("article", null, content) };
  });
  const show = (...answers: string[]) => act(async () => {
    root!.render(answers.map(content => createElement(Answer, { key: content, content })));
  });
  const container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);

  await show("First **answer** [1]");
  expect(container.textContent).toContain("First **answer** [1]");
  expect(container.textContent).toContain("Shown as plain text");
  expect(container.querySelector("article")).toBeNull();

  await show("First **answer** [1]", "Second");
  expect(attempts).toBe(2);
  expect(container.textContent).toContain("Second");

  online = true;
  await show("First **answer** [1]", "Second", "Third");
  expect(attempts).toBe(3);
  expect([...container.querySelectorAll("article")].map(node => node.textContent)).toEqual(["First **answer** [1]", "Second", "Third"]);
  expect(container.textContent).not.toContain("Shown as plain text");

  await show("Fourth");
  expect(attempts).toBe(3);
});
