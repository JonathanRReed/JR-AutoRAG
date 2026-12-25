import type { IngestResponse, UploadStatus } from "../types";

const LOST_FOR_AT_MOST_MS = 10 * 60_000;

let askEveryMs = 1500;
export const setAskEveryMsForTests = (ms: number | null) => {
  askEveryMs = ms ?? 1500;
};

/** Ask until the server has read and stored the file. A scan may take many minutes, so the reading has no time limit here. */
export async function waitUntilRead(
  upload: UploadStatus,
  fileName: string,
  ask: (path: string) => Promise<Response>,
  ensureCurrent: () => void,
  reading: (minutes: number) => void,
): Promise<IngestResponse> {
  const began = Date.now();
  let now = upload;
  let answered = began;
  while (now.status === "reading") {
    reading(Math.floor((Date.now() - began) / 60_000));
    await new Promise(resolve => setTimeout(resolve, askEveryMs));
    ensureCurrent();
    const answer = await ask(`/documents/reading/${encodeURIComponent(upload.upload_id)}`).catch(() => null);
    ensureCurrent();
    if (answer?.ok) {
      const parsed = await answer.json().catch(() => null);
      ensureCurrent();
      if (parsed && typeof parsed === "object" && typeof (parsed as UploadStatus).status === "string") {
        now = parsed as UploadStatus;
        answered = Date.now();
        continue;
      }
    } else if (answer?.status === 401 || answer?.status === 403) {
      throw new Error(`Sign in again to check on ${fileName}. If it is not in the Library, upload it again.`);
    } else if (answer?.status === 404) {
      throw new Error(`The app was started again and no longer reads ${fileName}. If it is not in the Library, upload it again.`);
    }
    if (Date.now() - answered > LOST_FOR_AT_MOST_MS) {
      throw new Error(`The app has not answered for 10 minutes. ${fileName} may still appear in the Library, so look there before you upload it again.`);
    }
  }
  if (now.status === "failed" || !now.document_id) throw new Error(now.error || "Upload failed");
  return { document_id: now.document_id, title: now.title, chunk_count: now.chunk_count ?? 0 };
}
