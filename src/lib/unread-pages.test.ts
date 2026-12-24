import { expect, test } from "bun:test";
import { unreadPages } from "./unread-pages";

test("names the pages a PDF could not give", () => {
    expect(unreadPages({ pages_total: "5", pages_unread: "2-5" })).toBe("Pages 2-5 of 5 could not be read, so answers cannot use them.");
    expect(unreadPages({ pages_total: "5", pages_unread: "3" })).toBe("Page 3 of 5 could not be read, so answers cannot use it.");
});

test("warns when a PDF could not be opened at all", () => {
    expect(unreadPages({ extraction_method: "pdf_failed", pages_total: "0" })).toBe(
        "This PDF could not be read. It may be damaged or protected with a password.",
    );
    expect(unreadPages({ extraction_method: "pdf_failed", pages_total: "3", pages_unread: "1-3" })).toBe(
        "Pages 1-3 of 3 could not be read, so answers cannot use them.",
    );
});

test("says nothing when every page was read, or the file has no pages", () => {
    expect(unreadPages({ pages_total: "5" })).toBe("");
    expect(unreadPages(undefined)).toBe("");
});
