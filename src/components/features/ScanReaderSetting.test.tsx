import { expect, test } from "bun:test";
import { createElement, type ComponentProps } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ProviderConfig } from "./ProviderConfig";

const box = (ocr: Record<string, unknown>) => {
    const props = { config: { ingest: { ocr } }, modelOptions: [] } as unknown as ComponentProps<typeof ProviderConfig>;
    return renderToStaticMarkup(createElement(ProviderConfig, props)).match(/<input id="scanReader"[^>]*>/)?.[0];
};

test("the reader of scanned pages shows what is saved", () => {
    expect(box({ scan_reader: "tesseract" })).not.toMatch(/checked/);
    expect(box({ scan_reader: "darkline" })).toContain("checked");
});

test("an API that does not know the setting gets no switch for it", () => {
    expect(box({})).toBeUndefined();
});
