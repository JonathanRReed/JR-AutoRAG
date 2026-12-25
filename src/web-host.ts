/** The web server answers only this computer, unless WEB_HOST names another address. The container sets it. */
export const webHost = (): string => process.env.WEB_HOST?.trim() || "127.0.0.1";

/** Browsers keep chats per address, so keep printing the one people already use. */
export const printedAddress = (server: { hostname?: string; port?: number }): string =>
  `http://${server.hostname === "127.0.0.1" ? "localhost" : server.hostname}:${server.port}/`;
