import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** "1 chunk", "3 chunks". */
export const countOf = (count: number, thing: string): string => `${count} ${thing}${count === 1 ? "" : "s"}`;

/**
 * Label for a source's retrieval score.
 *
 * Fused and reranked scores are not probabilities: a cross-encoder returns raw
 * logits, so a good match can score 4.2 and a weak one -9.8. Only a score that
 * is actually between 0 and 1 is shown as a percentage. Anything else is shown
 * as the number it is, so the list never reads "-394%".
 */
export function formatSourceScore(score: number): { text: string; isPercent: boolean } {
  if (!Number.isFinite(score)) return { text: "n/a", isPercent: false };
  if (score >= 0 && score <= 1) return { text: `${Math.round(score * 100)}%`, isPercent: true };
  return { text: score.toFixed(2).replace("-", "\u2212"), isPercent: false };
}
