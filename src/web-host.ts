/** The web server answers only this computer, unless WEB_HOST names another address. The container sets it. */
export const webHost = (): string => process.env.WEB_HOST?.trim() || "127.0.0.1";

/** Browsers keep chats per address, so keep printing the one people already use. */
export const printedAddress = ({ hostname = "", port }: { hostname?: string; port?: number }): string => {
  const host = hostname === "127.0.0.1" ? "localhost" : hostname.includes(":") ? `[${hostname}]` : hostname;
  return `http://${host}:${port}/`;
};
