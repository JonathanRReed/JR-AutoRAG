import type { AppConfig, OriginalPagesState } from "@/types";

/** What the saved setting does on this server. Not chosen means on, unless the server asks for API keys. */
export const savedOriginalPages = (config: AppConfig | null, running: OriginalPagesState | null): boolean =>
  config?.data_policy?.show_original_pages ?? (running ? !running.auth_required : false);
