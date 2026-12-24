/**
 * The console's own fonts, so opening it contacts nobody else. The browser fetches
 * a file only when a page uses that face. They hold Latin letters; other scripts
 * use the reader's fonts. Licences are next to the files.
 *
 * Registered here and not in CSS because Bun folds fonts named in a stylesheet into it,
 * which would send all of them on every first visit.
 */
import consoleMono from "./console-mono.woff2";
import consoleSans from "./console-sans.woff2";
import newsreaderItalic from "./newsreader-italic.woff2";
import newsreader from "./newsreader.woff2";

const LATIN =
  "U+20-7E, U+A0-FF, U+131, U+152-153, U+2C6, U+2DA, U+2DC, U+2013-2014, U+2018-201A, U+201C-201E, U+2020-2022, U+2026, U+2030, U+2039-203A, U+20AC, U+2122, U+2190-2193, U+2212";

export function registerFonts(fonts: FontFaceSet): void {
  const add = (family: string, file: string, weight: string, style = "normal") =>
    fonts.add(new FontFace(family, `url("${file}") format("woff2")`, { weight, style, display: "swap", unicodeRange: LATIN }));
  add("Console Sans", consoleSans, "400 600");
  add("Console Mono", consoleMono, "400");
  add("Newsreader", newsreader, "400 600");
  add("Newsreader", newsreaderItalic, "400", "italic");
}
