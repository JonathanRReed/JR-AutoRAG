export const UNREADABLE_PDF_WARNING =
    "This PDF could not be read. It may be damaged or protected with a password.";

/** What a PDF's row says when some or all of its pages could not be read. Empty when all were, or for other files. */
export function unreadPages(metadata: Record<string, string> | undefined): string {
    if (metadata?.extraction_method === "pdf_failed" && metadata?.pages_total === "0") {
        return UNREADABLE_PDF_WARNING;
    }
    const unread = metadata?.pages_unread;
    if (!unread) return "";
    const one = /^\d+$/.test(unread);
    const cloud = metadata.cloud_reading === "off" ? " Cloud reading is off, so no page was sent to a model on another computer." : "";
    return `${one ? "Page" : "Pages"} ${unread} of ${metadata.pages_total ?? "?"} could not be fully read, so answers may miss what is on ${one ? "it" : "them"}.${cloud}`;
}
