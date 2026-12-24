import { expect, test } from "bun:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import AnswerMarkdown from "./AnswerMarkdown";

const html = (content: string) => renderToStaticMarkup(createElement(AnswerMarkdown, { content }));

test("an answer never loads a picture, however it is written", () => {
  for (const picture of [
    "![chart](https://pictures.example/p.png)",
    "![chart][x]\n\n[x]: https://pictures.example/p.png",
    "[![chart](https://pictures.example/p.png)](https://ok.example)",
    '<img src="https://pictures.example/p.png">',
    "![chart](//pictures.example/p.png)",
  ]) {
    const page = html(`Before\n\n${picture}\n\nAfter`);
    expect(page).not.toMatch(/<(img|picture|source|iframe|video|audio|object|embed|link|style)\b/i);
    // Text that only looks like a tag is escaped, so look inside real tags.
    expect((page.match(/<[^>]*>/g) ?? []).join("")).not.toMatch(/pictures|\b(src|srcset|poster|style)=/i);
  }
  expect(html("![Sales by month](https://pictures.example/a.png)")).toContain("Picture not loaded: Sales by month");
});

test("formatting and citations still render", () => {
  const page = html("**Bold** and a claim [1]\n\n| a | b |\n|---|---|\n| 1 | 2 |");
  expect(page).toContain("<strong><span>Bold</span></strong>");
  expect(page).toContain("<table");
  expect(page).toContain('aria-label="Citation 1 - inspect source"');
});

test("a link that leaves the console names the site, whatever its words say", () => {
  const words = (content: string) => html(content).replace(/<[^>]*>/g, "");
  expect(words("[the policy](https://other.example/a?b=c)")).toBe("the policy (other.example)");
  expect(words("[bank.example](https://bank.example.other.example/)")).toBe("bank.example (bank.example.other.example)");
  expect(words("[x](https://bank.example@other.example/)")).toBe("x (other.example)");
  expect(words("[x](//other.example:8080/a)")).toBe("x (other.example:8080)");
  expect(words("[write](mailto:a@other.example)")).toBe("write (a@other.example)");
  expect(html("[the policy](https://other.example/a?b=c)")).toContain('title="https://other.example/a?b=c"');
  // Already showing the address, or staying in the console.
  expect(words("https://other.example/a")).toBe("https://other.example/a");
  expect(words("[top](#top)")).toBe("top");
});
