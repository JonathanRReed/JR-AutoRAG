import type { IngestResponse, UploadStatus } from "../types";

const LOST_ANSWERS_ALLOWED = 10;

let askEveryMs = 1500;
export const setAskEveryMsForTests = (ms: number | null) => {
  askEveryMs = ms ?? 1500;
};

/** Ask until the server has read and stored the file. A scan may take many minutes, so there is no time limit here. */
export async function waitUntilRead(
  upload: UploadStatus,
  fileName: string,
  ask: (path: string) => Promise<UploadStatus>,
  ensureCurrent: () => void,
  tell: (status: string) => void,
): Promise<IngestResponse> {
  const began = Date.now();
  let now = upload;
  let lost = 0;
  while (now.status === "reading") {
    await new Promise(resolve => setTimeout(resolve, askEveryMs));
    ensureCurrent();
    const minutes = Math.floor((Date.now() - began) / 60_000);
    tell(`Reading ${fileName}...${minutes ? ` ${minutes} min so far. Scanned pages take a while.` : ""}`);
    try {
      now = await ask(`/documents/reading/${encodeURIComponent(upload.upload_id)}`);
      lost = 0;
    } catch (error) {
      ensureCurrent();
      if (++lost < LOST_ANSWERS_ALLOWED) continue;
      const reason = error instanceof Error ? error.message : String(error);
      throw new Error(
        `The app no longer says how far ${fileName} is (${reason}). It may still appear in the Library, so look there before you upload it again.`,
      );
    }
  }
  if (now.status === "failed" || !now.document_id) throw new Error(now.error || "Upload failed");
  return { document_id: now.document_id, title: now.title, chunk_count: now.chunk_count ?? 0 };
}
