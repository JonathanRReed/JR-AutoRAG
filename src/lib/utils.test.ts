import { describe, expect, test } from "bun:test";

import { cn, formatSourceScore } from "./utils";

describe("cn", () => {
  test("merges only truthy class names", () => {
    expect(cn("p-2", undefined, "text-lg", "", false && "hidden")).toBe("p-2 text-lg");
  });

  test("deduplicates classes with tailwind merge semantics", () => {
    expect(cn("p-2", "p-4", "p-2")).toBe("p-2");
  });
});

describe("formatSourceScore", () => {
  test("shows a score between 0 and 1 as a percentage", () => {
    expect(formatSourceScore(0.42)).toEqual({ text: "42%", isPercent: true });
    expect(formatSourceScore(0)).toEqual({ text: "0%", isPercent: true });
    expect(formatSourceScore(1)).toEqual({ text: "100%", isPercent: true });
  });

  test("shows a raw reranker score as a number, never as a percentage", () => {
    expect(formatSourceScore(-3.94)).toEqual({ text: "\u22123.94", isPercent: false });
    expect(formatSourceScore(4.2000075)).toEqual({ text: "4.20", isPercent: false });
    expect(formatSourceScore(-9.77).text).not.toContain("%");
  });

  test("does not render NaN or infinity", () => {
    expect(formatSourceScore(Number.NaN).text).toBe("n/a");
    expect(formatSourceScore(Number.POSITIVE_INFINITY).text).toBe("n/a");
  });
});
