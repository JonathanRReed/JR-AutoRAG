/** The place a citation link points to. The API counts whole characters, JavaScript counts an emoji as two. */
export type CitedPlace = { documentId: string; start: number; end: number; version: string };

const NUMBER = /^\d{1,9}$/;

export function citedPlaceIn(search: string): CitedPlace | null {
  const query = new URLSearchParams(search);
  const [documentId, start, end] = ["document", "start", "end"].map(name => query.get(name) ?? "") as [string, string, string];
  if (!documentId || !NUMBER.test(start) || !NUMBER.test(end) || Number(start) >= Number(end)) return null;
  return { documentId, start: Number(start), end: Number(end), version: query.get("version") ?? "" };
}

/** The text before, in and after the place, or null when the document has other text by now. */
export function splitAtPlace(text: string, version: string | null | undefined, place: CitedPlace): [string, string, string] | null {
  if (place.version && version && !version.startsWith(place.version)) return null;
  let unit = 0;
  let from = -1;
  for (let character = 0; character < place.end; character++) {
    if (character === place.start) from = unit;
    const code = text.codePointAt(unit);
    if (code === undefined) return null;
    unit += code > 0xffff ? 2 : 1;
  }
  return [text.slice(0, from), text.slice(from, unit), text.slice(unit)];
}
