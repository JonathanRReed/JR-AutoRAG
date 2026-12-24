/** What a PDF's row says when some of its pages could not be read. Empty when all were, or for other files. */
export function unreadPages(metadata: Record<string, string> | undefined): string {
    const unread = metadata?.pages_unread;
    if (!unread) return "";
    const one = /^\d+$/.test(unread);
    return `${one ? "Page" : "Pages"} ${unread} of ${metadata.pages_total ?? "?"} could not be read, so answers cannot use ${one ? "it" : "them"}.`;
}
