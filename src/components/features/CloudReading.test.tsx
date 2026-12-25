import { expect, test } from "bun:test";
import { createElement, type ComponentProps } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ProviderConfig } from "./ProviderConfig";
import type { AppConfig, DeploymentProfile } from "@/types";

const box = (profile: DeploymentProfile, allowed: boolean) => {
    const config = {
        deployment_profile: profile,
        ingest: { ocr: { allow_cloud_fallback: allowed } },
    } as unknown as AppConfig;
    const props = { config, modelOptions: [] } as unknown as ComponentProps<typeof ProviderConfig>;
    const page = renderToStaticMarkup(createElement(ProviderConfig, props));
    return { page, input: page.match(/<input id="cloudReading"[^>]*>/)?.[0] ?? "" };
};

test("sending scanned pages away is a visible setting that shows what is saved", () => {
    expect(box("hybrid", false).input).not.toMatch(/checked|disabled=/);
    expect(box("hybrid", true).input).toContain("checked");
});

test("the profiles that refuse it say so, and still let it be switched off", () => {
    const off = box("local_only", false);
    expect(off.input).toContain("disabled=");
    expect(off.page).toContain("The local-only profile does not allow it.");
    expect(box("client_safe", true).input).not.toContain("disabled=");
});
