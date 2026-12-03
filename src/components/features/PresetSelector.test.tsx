import { readFileSync } from "node:fs";
import { describe, expect, test } from "bun:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { PresetSelector } from "./PresetSelector";

// The active full-size preset tile is a plain <button> tinted with
// `bg-primary/10` and coloured with `text-primary`. src/index.css paints
// `button[class*="bg-primary"]` solid --primary with a more specific selector
// than the utility, and the substring match catches `bg-primary/10` too, which
// put pink text on a pink tile. This test models that one cascade step from
// the source files; it does not load the stylesheet or compute layout.

const indexCss = readFileSync(new URL("../../index.css", import.meta.url), "utf8");
const themeCss = readFileSync(new URL("../../../styles/globals.css", import.meta.url), "utf8");

const token = (theme: string, name: string) => {
  const block = themeCss.slice(themeCss.indexOf(`${theme} {`)).split("}")[0]!;
  return block.match(new RegExp(`--${name}:\\s*(#[a-f\\d]{6})`, "i"))![1]!;
};
const rgb = (hex: string) => hex.match(/[a-f\d]{2}/gi)!.map(value => parseInt(value, 16));
const luminance = (channels: number[]) => {
  const [r, g, b] = channels.map(value => value / 255)
    .map(value => value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4);
  return r! * 0.2126 + g! * 0.7152 + b! * 0.0722;
};
const contrast = (a: number[], b: number[]) => {
  const [high, low] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (high! + 0.05) / (low! + 0.05);
};

const activeTileClasses = () => {
  const html = renderToStaticMarkup(createElement(PresetSelector, { value: "balanced", onChange: () => undefined }));
  const buttons = [...html.matchAll(/<button[^>]*class="([^"]*)"/g)].map(match => match[1]!.split(/\s+/));
  const active = buttons.filter(classes => classes.includes("border-primary"));
  expect(active).toHaveLength(1);
  return active[0]!;
};

// Global rules of the form `button[class*="..."] { background: ... }`.
const solidButtonRules = [...indexCss.matchAll(/button\[class\*="([^"]+)"\]\s*\{([^}]*)\}/g)]
  .filter(match => /(^|;|\s)background(-color)?\s*:/.test(match[2]!))
  .map(match => match[1]!);

describe("active preset tile", () => {
  test("its tint is not replaced by the solid primary button rule", () => {
    expect(solidButtonRules).not.toHaveLength(0);
    const classes = activeTileClasses();
    const tint = classes.find(name => /^!?bg-primary\/10!?$/.test(name));
    expect(tint).toBeDefined();
    const classAttribute = classes.join(" ");
    for (const substring of solidButtonRules.filter(value => classAttribute.includes(value))) {
      // A matching global rule wins over a plain utility; only an important one survives it.
      expect({ substring, tint, important: tint!.startsWith("!") || tint!.endsWith("!") })
        .toEqual({ substring, tint, important: true });
    }
  });

  for (const theme of [":root", ".dark"]) {
    test(`${theme} label, description and icon meet WCAG AA on the tint`, () => {
      // bg-primary/10 is --primary at 10% alpha over the card the tiles sit on.
      const primary = rgb(token(theme, "primary"));
      const card = rgb(token(theme, "card"));
      const tile = primary.map((value, index) => value * 0.1 + card[index]! * 0.9);
      expect(contrast(primary, tile)).toBeGreaterThanOrEqual(4.5);
      expect(contrast(rgb(token(theme, "muted-foreground")), tile)).toBeGreaterThanOrEqual(4.5);
    });
  }
});
