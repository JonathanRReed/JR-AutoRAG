import { expect, test } from "bun:test";
import { citedPlaceIn, splitAtPlace } from "./cited-place";

test("a citation link names a document and a range", () => {
  expect(citedPlaceIn("?document=a%20b&start=3&end=9&version=abc")).toEqual({ documentId: "a b", start: 3, end: 9, version: "abc" });
  for (const wrong of ["", "?document=a", "?document=a&start=5&end=5", "?document=a&start=-1&end=5", "?document=a&start=1e3&end=9999", "?start=1&end=2"]) {
    expect(citedPlaceIn(wrong)).toBeNull();
  }
});

test("characters are counted as the API counts them", () => {
  const text = "Ä 🚢 boat costs 340 euros.";
  const place = { documentId: "a", start: 4, end: 8, version: "" };
  expect(splitAtPlace(text, null, place)).toEqual(["Ä 🚢 ", "boat", " costs 340 euros."]);
  expect(splitAtPlace(text, null, { ...place, end: 99 })).toBeNull();
});

test("a changed document has no such place", () => {
  const place = { documentId: "a", start: 0, end: 2, version: "aaaa" };
  expect(splitAtPlace("text", "aaaa1111", place)).toEqual(["", "te", "xt"]);
  expect(splitAtPlace("text", "bbbb1111", place)).toBeNull();
});
