import { describe, expect, test } from "bun:test";

import { countOf, formatSourceScore } from "./utils";

test("counts one thing and several", () => {
  expect([1, 2].map(n => countOf(n, "chunk"))).toEqual(["1 chunk", "2 chunks"]);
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
