import { expect, test } from "bun:test";
import { unreadPages } from "./unread-pages";

test("names the pages a PDF could not give", () => {
    expect(unreadPages({ pages_total: "5", pages_unread: "2-5" })).toBe("Pages 2-5 of 5 could not be read, so answers cannot use them.");
    expect(unreadPages({ pages_total: "5", pages_unread: "3" })).toBe("Page 3 of 5 could not be read, so answers cannot use it.");
});

test("says nothing when every page was read, or the file has no pages", () => {
    expect(unreadPages({ pages_total: "5" })).toBe("");
    expect(unreadPages(undefined)).toBe("");
});
