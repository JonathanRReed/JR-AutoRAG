import type { TrustLevel } from "@/types";

// Sends one request through the caller's transport. App passes scopedFetch bound
// to the connection applied when the user confirmed, so the base URL and key
// are the same ones every other console call uses.
export type TrustFetcher = (path: string, init: RequestInit) => Promise<Response>;

export type TrustUpdateResult =
    | { ok: true; documentId: string; title: string; trustLevel: TrustLevel }
    | { ok: false; status: number | null; message: string };

export const trustPath = (documentId: string) => `/documents/${encodeURIComponent(documentId)}/trust`;

export function trustErrorMessage(status: number): string {
    switch (status) {
        case 400:
            return "Could not check which text you saw. Reload the documents and review it again.";
        case 401:
            return "The API key was not accepted.";
        case 403:
            return "Changing trust needs an API key with admin scope.";
        case 404:
            return "This document no longer exists.";
        case 405:
            return "This API version cannot change document trust.";
        case 409:
            return "The document text changed after it was loaded. Read the updated text and decide again.";
        case 422:
            return "The API did not accept this trust level.";
        default:
            return `Trust was not changed (HTTP ${status}).`;
    }
}

export async function requestDocumentTrust(
    fetcher: TrustFetcher,
    documentId: string,
    trustLevel: TrustLevel,
    contentSha256?: string | null,
): Promise<TrustUpdateResult> {
    const payload: { trust_level: TrustLevel; content_sha256?: string } = { trust_level: trustLevel };
    const digest = typeof contentSha256 === "string" ? contentSha256.trim() : "";
    if (trustLevel === "verified" && digest) {
        payload.content_sha256 = digest;
    }
    let response: Response;
    try {
        response = await fetcher(trustPath(documentId), {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
    } catch {
        return { ok: false, status: null, message: "Could not reach the API. Check the connection and try again." };
    }
    if (!response.ok) {
        return { ok: false, status: response.status, message: trustErrorMessage(response.status) };
    }
    let body: Partial<{ document_id: string; title: string; trust_level: TrustLevel }> = {};
    try {
        body = await response.json();
    } catch {
        // The status is what matters; the body only confirms the stored value.
    }
    return {
        ok: true,
        documentId: typeof body.document_id === "string" ? body.document_id : documentId,
        title: typeof body.title === "string" ? body.title : "",
        trustLevel: body.trust_level === "verified" || body.trust_level === "unverified" ? body.trust_level : trustLevel,
    };
}
