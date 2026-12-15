"""Recover matching table rows with their header, keeping source coordinates."""
import re

from .gatherer import EvidenceChunk


def table_evidence(query, chunks, store, screener, scope):
    if store is None or not chunks:
        return []
    terms = set(re.findall(r"\w+", query.casefold())) - {
        "the", "in", "on", "is", "of", "and", "how", "what", "which", "was", "for", "a",
    }
    if len(terms) < 2:
        return []
    results = []
    candidate_ids = dict.fromkeys(c.doc_id for c in chunks if c.doc_id and ("|" in c.snippet or "\t" in c.snippet))
    for doc_id in list(candidate_ids)[:5]:
        if scope and doc_id not in scope:
            continue
        doc = store.get(doc_id)
        if not doc or screener.is_withheld(doc_id):
            continue
        header = None
        for line in re.finditer(r"[^\n]+|^$", doc.text[:200_000], re.M):
            text = line.group()
            separator = "|" if "|" in text else "\t"
            cells = text.strip().strip("|").split(separator)
            if len(cells) < 2:
                header = None
                continue
            if not re.search(r"\w", text):
                continue
            if header is None or len(cells) != header[1]:
                header = (line, len(cells), set(re.findall(r"\w+", text.casefold())))
                continue
            column_terms = header[2] & terms
            row_terms = set(re.findall(r"\w+", text.casefold())) & terms
            if not column_terms or not row_terms - column_terms:
                continue
            # Avoid merging distant rows into a fabricated contiguous excerpt.
            for match in (header[0], line):
                start, end = match.span()
                if end - start > 1600 or any(c.doc_id == doc_id and c.start_char == start for c in results):
                    continue
                results.append(EvidenceChunk(id=f"{doc_id}-table-{start}", doc_id=doc_id, title=doc.title,
                                             snippet=match.group(), start_char=start, end_char=end, score=0.0))
            if len(results) >= 6:
                return screener.screen_chunks(results)
    return screener.screen_chunks(results)
