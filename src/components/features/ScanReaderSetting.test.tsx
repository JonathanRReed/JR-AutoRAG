import { expect, test } from "bun:test";
import { renderToStaticMarkup } from "react-dom/server";

import type { OCRPolicy } from "@/types";
import { ScanReaderSetting } from "./ScanReaderSetting";

const shown = (policy: OCRPolicy) =>
  renderToStaticMarkup(<ScanReaderSetting reader="darkline" policy={policy} apiBaseUrl="" apiKey="" onChange={() => {}} />);

test("says when another setting makes the choice without effect", () => {
  expect(shown("off")).toContain("switched off now, so this has no effect");
  expect(shown("vision_model")).toContain("A vision model reads scanned pages now, so this has no effect");
  for (const policy of ["auto", "dedicated_ocr", "hybrid"] as const) expect(shown(policy)).not.toContain("no effect");
});
