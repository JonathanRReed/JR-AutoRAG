"""Hallucination firewall for post-generation verification.

Cross-checks generated claims against source citations,
zeroing out unsupported spans.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .answer_prompt import REFUSAL
from .citation_verifier import extract_slot_citations
from .evidence_packing import stem

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk


@dataclass
class FirewallResult:
    """Result of hallucination firewall check."""
    original_answer: str
    cleaned_answer: str
    flagged_claims: list[str]
    verified_claims: int
    total_claims: int
    pass_rate: float
    details: dict = field(default_factory=dict)
    claim_verifications: list[dict] = field(default_factory=list)
    # The answer only says that the documents do not cover the question.
    declined: bool = False
    statements_skipped: int = 0


_NUMBER_WORDS = {
    word: str(value) for value, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen twenty".split(), 2)
} | {"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90"}
_QUAL = r"(?:provided|available|given|retrieved|current|supplied|source|uploaded|indexed)"
_SOURCES = (
    rf"\b(?:(?:the|these|those|this|your|our|my)\s+(?:{_QUAL}\s+)*|{_QUAL}\s+)"
    r"(?:knowledge base|documents?|passages?|sources?|context)\b"
)
_GAP = (
    r"(?:information|details?|mention\w*|available|found|find|specif\w+|stated?|provided?|contain\w*|cover\w*|says?|"
    r"includ\w*|describe\w*|address\w*|answer\w*)"
)
_AUX_NEG = r"\b(?:do|does|did|is|are)(?:\s+not|n't)\b"
_DO_NEG = r"\b(?:do|does|did)(?:\s+not|n't)\b"
_NEG_NEAR_GAP = rf"(?:{_AUX_NEG}|\bno\b)(?:\s+\w+){{0,2}}\s+\b{_GAP}\b"
_DO_NEG_NEAR_GAP = (
    rf"(?:{_DO_NEG}(?:\s+\w+){{0,2}}\s+\b{_GAP}\b"
    rf"|\b(?:contain|contains|have|has|include|includes|provide|provides|offer|offers)\s+no\s+(?:\w+\s+){{0,2}}\b{_GAP}\b)"
)
# "The documents do not say", "I cannot answer this", "not available in the knowledge base".
_REFUSAL_RE = re.compile(
    rf"\bI\s+(?:(?:cannot|can't|could not|couldn't)\s+(?:answer|find|determine|locate)"
    rf"|(?:am|was)\s+unable\s+to\s+(?:answer|find|determine|locate))\b"
    rf"|\bI'm\s+unable\s+to\s+(?:answer|find|determine|locate)\b"
    rf"|{_SOURCES}(?:\s+\w+){{0,2}}\s+{_DO_NEG_NEAR_GAP}"
    rf"|{_NEG_NEAR_GAP}[^.]*\b(?:in|by|from|within)\s+{_SOURCES}",
    re.IGNORECASE,
)
_LEADING_CONTRAST_RE = re.compile(r"^(?:although|though|while|whereas)\b\s*", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*;\s*"
    r"|,\s*(?:and|or)\b\s*"
    r"|(?:,\s*)?\b(?:but|however|although|though|while|whereas|instead|except)\b\s*"
    r"|\band\b(?=\s+(?:the|it|they|you|your|he|she|we|there|this|that)\b)\s*",
    re.IGNORECASE,
)


def _split_clauses(sentence: str) -> list[str]:
    text = sentence.strip()
    leading = _LEADING_CONTRAST_RE.match(text)
    if leading:
        parts = text[leading.end():].split(",", 1)
    else:
        parts = [text]
    clauses: list[str] = []
    for part in parts:
        for piece in _CLAUSE_SPLIT_RE.split(part):
            cleaned = piece.strip(" ,;.")
            if cleaned:
                clauses.append(cleaned)
    return clauses


class HallucinationFirewall:
    """Post-generation verifier that flags unsupported claims.

    Acts as a safety layer between generation and response,
    catching potential hallucinations before they reach the user.

    Key features:
    - Cross-checks claims against source citations
    - Flags sentences with low evidence overlap
    - In strict mode, removes/marks unsupported claims
    - Provides pass rate metrics for monitoring
    """

    # Stopwords always excluded from overlap calculation
    STOPWORDS = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'shall', 'can', 'and', 'but', 'or',
        'if', 'then', 'else', 'when', 'where', 'why', 'how', 'all', 'each',
        'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
        'not', 'only', 'same', 'so', 'than', 'too', 'very', 'just', 'also',
        'now', 'here', 'there', 'this', 'that', 'these', 'those', 'for', 'to',
        'of', 'in', 'on', 'at', 'by', 'with', 'from', 'as', 'into', 'through',
    }

    _NO_SPACE_SCRIPT_RE = re.compile(
        r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f]+"
    )
    _ARABIC_VOWEL_SIGNS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")  # Usually left out, and never needed to tell words apart here.
    _TOKEN_RE = re.compile(r"\b[^\W_]+(?:[./%-][^\W_]+)*%?")
    # Leading +/- is treated as a sign only after start-of-string or delimiter
    # whitespace/punctuation so hyphenated ranges like "5-10" or "5%-10%" parse
    # as {"5", "10"} rather than {"5", "-10"}.
    _NUMBER_RE = re.compile(
        r"(?:(?<=^)|(?<=[\s(\[:,=]))[+-]?\d+(?:[,.]\d+)*(?:%)?|(?<!\w)\d+(?:[,.]\d+)*(?:%)?"
    )
    # Quantity-aware numeric token extractor for claim verification:
    # preserves version strings (v2.1), % suffixes (50% != 50), and signed
    # currency (-$500 != $500) while normalizing equivalent floats (1000.0 == 1000).
    _NUMERIC_TOKEN_RE = re.compile(
        r"(?P<version>\bv\d+(?:\.\d+)+\b)"
        r"|(?:(?P<lead_sign>(?:(?<=^)|(?<=[\s(\[:,=]))[+-])\s*(?P<curr_after>[$€£])?"
        r"|(?P<curr_before>[$€£])\s*(?P<sign_after>[+-])?)?"
        r"(?<!\w)(?P<num>\d+(?:,\d{3})*(?:\.\d+)*)(?P<pct>%?)",
        re.IGNORECASE,
    )
    _UNIT_RE = re.compile(
        r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)[\s-]*"
        r"(%|percent\b|(?:(?:business|working|calendar)\s+)?(?:second|minute|hour|day|week|month|year)s?\b)",
        re.IGNORECASE,
    )
    _NEGATION_RE = re.compile(
        r"\b(?:not|no|never|without|cannot|can't|won't|isn't|aren't|doesn't|didn't|wasn't|weren't|neither|nor)\b",
        re.IGNORECASE,
    )
    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n+")
    _SENTENCE_PARTS_RE = re.compile(r"((?<=[.!?])\s+|(?<=[。！？])\s*|\n+)")
    _TABLE_SEPARATOR_RE = re.compile(
        r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$|^\s*\|\s*:?-{3,}:?\s*\|\s*$"
    )
    _LEADING_MARKERS_RE = re.compile(r"(?:\[(?:Source:\s*)?\d{1,3}(?:\s*[-–,]\s*\d{1,3})*\]\s*)+")
    _LIST_NUMBER_RE = re.compile(r"[\s*_#>-]*\d{1,3}[.)](?:\s+|$)")  # Only at the start of a line: "2." there is not a figure.
    _LEAD_IN_RE = re.compile(r"\W*(?:here (?:is|are)|below|the following)\b", re.IGNORECASE)
    _YES_NO_RE = re.compile(r"\W*(?:yes|no)\W*", re.IGNORECASE)
    _CITATION_PATTERNS = (
        ("ref", re.compile(r"\(Doc:\s*([^\)]+)\)")),
        ("ref", re.compile(r"\(Source:\s*([^\)]+)\)")),
        ("id", re.compile(r"ChunkID:\s*([^\s\]\)]+)")),
    )

    def __init__(
        self,
        strict_mode: bool = False,
        min_overlap: float = 0.5,
        min_pass_rate: float = 0.5,
    ):
        """Initialize hallucination firewall.

        Args:
            strict_mode: If True, remove/mark unsupported claims
            min_overlap: Minimum term overlap to consider supported
            min_pass_rate: Minimum pass rate threshold
        """
        self.strict_mode = strict_mode
        self.min_overlap = min_overlap
        self.min_pass_rate = min_pass_rate

    def _tokenize(self, text: str) -> set[str]:
        """Tokenize Unicode words, no-space script character pairs, and numeric tokens."""
        normalized = self._ARABIC_VOWEL_SIGNS_RE.sub("", unicodedata.normalize("NFC", text)).lower()
        result: set[str] = set()
        for match in self._NO_SPACE_SCRIPT_RE.finditer(normalized):
            run = match.group(0)
            if len(run) == 1:
                result.add(run)
            else:
                for i in range(len(run) - 1):
                    result.add(run[i : i + 2])
        spaced = self._NO_SPACE_SCRIPT_RE.sub(" ", normalized)
        for token in self._TOKEN_RE.findall(spaced):
            token = _NUMBER_WORDS.get(token, token)
            if any(ch.isdigit() for ch in token):
                result.add(token)
            elif token not in self.STOPWORDS and len(token) > 2:
                result.add(token)
        return result

    @staticmethod
    def _has_word_term(terms: set[str]) -> bool:
        """True when at least one term is a word rather than a number."""
        return any(
            any(ch.isalpha() for ch in term) and not any(ch.isdigit() for ch in term)
            for term in terms
        )

    def _terms(self, text: str) -> set[str]:
        return {stem(token) for token in self._tokenize(text)}

    @staticmethod
    def _normalize_numeric_part(raw_num: str) -> str:
        """Normalize comma-grouped and trailing-zero floats (1,000.00 -> 1000)."""
        cleaned = raw_num.replace(",", "")
        if cleaned.count(".") > 1:
            return cleaned
        if "." in cleaned:
            int_part, frac_part = cleaned.split(".", 1)
            frac_part = frac_part.rstrip("0")
            int_part = int_part.lstrip("0") or "0"
            return f"{int_part}.{frac_part}" if frac_part else int_part
        return cleaned.lstrip("0") or "0"

    def _extract_numbers(self, text: str) -> set[str]:
        """Extract normalized bare numeric literals (commas and trailing % stripped)."""
        spaced = self._NO_SPACE_SCRIPT_RE.sub(" ", text)
        nums: set[str] = set()
        for raw in self._NUMBER_RE.findall(spaced):
            cleaned = raw.replace(",", "").rstrip("%")
            if cleaned:
                nums.add(cleaned)
        return nums

    def _extract_numeric_tokens(self, text: str) -> set[str]:
        """Extract normalized quantity/version tokens preserving %, currency, and sign."""
        spaced = self._NO_SPACE_SCRIPT_RE.sub(" ", text)
        tokens: set[str] = set()
        for match in self._NUMERIC_TOKEN_RE.finditer(spaced):
            version = match.group("version")
            if version:
                tokens.add(version.lower())
                continue
            raw_num = match.group("num")
            if not raw_num:
                continue
            normalized = self._normalize_numeric_part(raw_num)
            sign = match.group("lead_sign") or match.group("sign_after") or ""
            currency = match.group("curr_after") or match.group("curr_before") or ""
            pct = match.group("pct") or ""
            prefix_sign = "-" if sign == "-" and normalized != "0" else ""
            tokens.add(f"{prefix_sign}{currency}{normalized}{pct}")
        return tokens

    def _numbers_in_source(self, text: str) -> set[str]:
        """Quantities a claim may state: the digits in the source and its number words."""
        words = {_NUMBER_WORDS[word] for word in re.findall(r"[a-z]+", text.lower()) if word in _NUMBER_WORDS}
        return self._extract_numeric_tokens(text) | words

    def _units(self, text: str) -> dict[str, set[str]]:
        """The time or percent unit each number is written with."""
        units: dict[str, set[str]] = {}
        for number, unit in self._UNIT_RE.findall(text):
            unit = " ".join(unit.lower().split()).rstrip("s").replace("percent", "%")
            units.setdefault(self._normalize_numeric_part(number), set()).add(unit)
        return units

    def _units_agree(self, claim: str, source: str) -> bool:
        """False when the source gives the same number only with other units ("30 days", not "30 years")."""
        source_units = self._units(source)
        return all(
            units & source_units[number] for number, units in self._units(claim).items() if number in source_units
        )

    @staticmethod
    def _names_in_source(claim: str, source: str) -> bool:
        """False when the claim names someone or something that the source does not mention."""
        # The first word of a sentence has a capital letter whatever it is.
        names = re.findall(r"(?<=[\w,;:] )[A-Z][\w-]+", claim)
        known = {stem(word) for word in re.findall(r"[\w-]+", source.casefold())}
        return all(stem(name.casefold()) in known for name in names)

    def _is_negated(self, text: str) -> bool:
        return bool(self._NEGATION_RE.search(text))

    def _extract_citations_typed(self, sentence: str) -> list[tuple[str, str, str]]:
        """Return list of (kind, citation_key, matched_text) tuples."""
        matches: list[tuple[str, str, str]] = [
            ("slot", key, text) for key, text in extract_slot_citations(sentence)
        ]
        for kind, pattern in self._CITATION_PATTERNS:
            for match in pattern.finditer(sentence):
                matches.append((kind, match.group(1).strip(), match.group(0)))
        return matches

    def _is_marker_only(self, sentence: str) -> bool:
        """True when a fragment holds only citation marker(s) and punctuation."""
        citations = self._extract_citations(sentence)
        if not citations:
            return False
        remainder = self._strip_citations(sentence, citations)
        return not remainder.strip(" \t\r\n.,;:!?")

    def _merge_trailing_citations(self, parts: list[str]) -> list[str]:
        """Give a citation marker that follows a sentence's full stop to that sentence."""
        merged: list[str] = []
        idx = 0
        while idx < len(parts):
            part = parts[idx]
            if idx % 2 == 0 and len(merged) >= 2 and "\n" not in merged[-1]:
                # "It is 30 days. [1] Shipping ..." cites the first sentence, unless that one has its own
                # marker: then the answer puts its markers in front.
                leading = self._LEADING_MARKERS_RE.match(part)
                before = merged[-2].strip()
                if (leading and leading.end() < len(part) and before and not self._has_citation(before)
                        and not self._LIST_NUMBER_RE.fullmatch(before) and not self._LEAD_IN_RE.match(before)):
                    merged[-2] = f"{merged[-2]}{merged[-1]}{leading.group(0).rstrip()}"
                    merged[-1] = leading.group(0)[len(leading.group(0).rstrip()):] or " "
                    part = part[leading.end():]
            if (
                idx % 2 == 0
                and len(merged) >= 2
                and merged[-2].strip()
                and self._is_marker_only(part.strip())
            ):
                sep = merged.pop()
                merged[-1] = f"{merged[-1]}{sep}{part}"
                if idx + 1 < len(parts):
                    merged.append(parts[idx + 1])
                idx += 2
                continue
            merged.append(part)
            idx += 1
        return merged

    def _extract_citations(self, sentence: str) -> list[tuple[str, str]]:
        """Return list of (citation_key, matched_text) tuples."""
        return [(key, text) for _, key, text in self._extract_citations_typed(sentence)]

    def _strip_citations(self, sentence: str, citations: list[tuple[str, str]]) -> str:
        cleaned = sentence
        for _, marker in citations:
            cleaned = cleaned.replace(marker, "")
        return cleaned

    def _has_citation(self, sentence: str) -> bool:
        """Check if sentence has citation markers."""
        return bool(self._extract_citations(sentence))

    def _is_refusal(self, sentence: str, query_numbers: set[str]) -> bool:
        """True only when the whole sentence says the sources lack the answer."""
        if sentence.strip() == REFUSAL:
            return True
        if self._has_citation(sentence):
            return False
        sentence_numbers = self._numbers_in_source(sentence)
        if sentence_numbers and not sentence_numbers.issubset(query_numbers):
            return False
        clauses = _split_clauses(sentence)
        return bool(clauses) and all(_REFUSAL_RE.search(clause) for clause in clauses)

    def _is_meta_sentence(self, sentence: str) -> bool:
        """Check if a sentence is a heading, a lead-in or short line without numbers."""
        stripped = sentence.strip()
        tokens = self._tokenize(stripped)
        if not tokens:
            return True
        if self._has_citation(stripped) or self._extract_numeric_tokens(stripped):
            return False
        is_heading = bool(re.match(r"^#{1,6}\s", stripped)) or stripped.startswith("##")
        is_short = (
            len(tokens) < 4
            if self._NO_SPACE_SCRIPT_RE.search(stripped)
            else len(stripped.split()) < 4
        )
        return is_heading or stripped.endswith(":") or is_short

    def _polarity_consistent(
        self,
        claim_terms: set[str],
        claim_negated: bool,
        candidate_sentences: list[tuple[set[str], bool]],
    ) -> bool:
        """Check whether the best-matching evidence sentence(s) agree on negation polarity."""
        if not candidate_sentences:
            return False
        best_overlap = 0.0
        best_polarities: list[bool] = []
        for sent_terms, sent_negated in candidate_sentences:
            if not sent_terms:
                continue
            ov = len(claim_terms & sent_terms) / len(claim_terms) if claim_terms else 0.0
            if ov <= 0.0:
                continue
            if ov > best_overlap + 1e-9:
                best_overlap = ov
                best_polarities = [sent_negated]
            elif abs(ov - best_overlap) <= 1e-9:
                best_polarities.append(sent_negated)
        if not best_polarities:
            return False
        return claim_negated in best_polarities

    def verify(
        self,
        answer: str,
        chunks: list[EvidenceChunk],
        query: str,
    ) -> FirewallResult:
        """Verify answer against source chunks.

        When a sentence cites specific chunk(s) like ``[1]``, support is
        verified specifically against those cited chunks (requiring lexical
        overlap, numeric consistency, and polarity consistency). Uncited
        sentences fall back to checking overlap and consistency across all
        chunks. A bare citation marker alone never approves an unsupported
        claim.
        """
        # Precompute per-chunk terms, numeric tokens, and sentence-level polarity
        chunk_features: list[tuple[EvidenceChunk, set[str], set[str], list[tuple[set[str], bool]]]] = []
        all_source_terms: set[str] = set()
        all_source_numbers: set[str] = set()
        all_source_sentences: list[tuple[set[str], bool]] = []
        # Store 1-based numeric citation slots first and keep chunk IDs and titles
        # separate so a document titled "1" can never overwrite citation slot [1],
        # and multiple chunks sharing a title all resolve together.
        slot_lookup: dict[str, int] = {}
        id_lookup: dict[str, int] = {}
        title_lookup: dict[str, list[int]] = {}

        for idx, chunk in enumerate(chunks):
            snippet = chunk.snippet or ""
            terms = self._terms(snippet)
            numbers = self._numbers_in_source(snippet)
            sent_list = [
                (self._terms(s), self._is_negated(s))
                for s in self._SENTENCE_SPLIT_RE.split(snippet)
                if s.strip()
            ]
            chunk_features.append((chunk, terms, numbers, sent_list))
            all_source_terms.update(terms)
            all_source_numbers.update(numbers)
            all_source_sentences.extend(sent_list)

            slot_lookup[str(idx + 1)] = idx
            if chunk.id:
                id_lookup.setdefault(str(chunk.id), idx)
                id_lookup.setdefault(str(chunk.id).lower(), idx)
            explicit_chunk_id = getattr(chunk, "chunk_id", None)
            if explicit_chunk_id:
                id_lookup.setdefault(str(explicit_chunk_id), idx)
                id_lookup.setdefault(str(explicit_chunk_id).lower(), idx)
            if chunk.title:
                title_key = chunk.title.strip().lower()
                if title_key:
                    title_lookup.setdefault(title_key, []).append(idx)

        parts = self._merge_trailing_citations(self._SENTENCE_PARTS_RE.split(answer))
        query_numbers = self._numbers_in_source(query) | self._extract_numbers(query)

        flagged: list[str] = []
        verified_count = 0
        claim_count = 0
        refusals = 0
        skipped_count = 0
        in_table = False
        header_terms: set[str] = set()
        per_sentence_details: list[dict] = []
        claim_verifications: list[dict] = []
        cleaned_parts: list[str] = list(parts)

        for part_idx in range(0, len(parts), 2):
            raw_part = parts[part_idx]
            sentence = raw_part.strip()

            if self._TABLE_SEPARATOR_RE.match(sentence):
                in_table = True
                continue
            if (
                "|" in sentence
                and part_idx + 2 < len(parts)
                and "\n" in parts[part_idx + 1]
                and self._TABLE_SEPARATOR_RE.match(parts[part_idx + 2].strip())
            ):
                if self._tokenize(sentence):
                    skipped_count += 1
                header_terms = self._terms(sentence)
                continue
            if in_table and "|" not in sentence:
                in_table = False

            if not self._tokenize(sentence):
                continue
            opens_line = part_idx == 0 or "\n" in parts[part_idx - 1]
            if (opens_line and self._LIST_NUMBER_RE.fullmatch(sentence)
                    and part_idx + 2 < len(parts) and "\n" not in parts[part_idx + 1] and parts[part_idx + 2].strip()):
                continue
            if not in_table and self._is_meta_sentence(sentence):
                skipped_count += 1
                continue
            if self._is_refusal(sentence, query_numbers):
                # Saying that something is not in the documents is not a claim about them.
                refusals += 1
                continue

            if self._has_citation(sentence) and self._YES_NO_RE.fullmatch(
                self._strip_citations(sentence, self._extract_citations(sentence))
            ):
                skipped_count += 1  # One word: there is nothing to compare.
                continue

            claim_count += 1

            typed_citations = self._extract_citations_typed(sentence)
            citations = [(key, text) for _, key, text in typed_citations]
            has_citation = bool(citations)
            clean_sentence = self._strip_citations(sentence, citations) if has_citation else sentence
            if opens_line and (numbered := self._LIST_NUMBER_RE.match(clean_sentence)):
                clean_sentence = clean_sentence[numbered.end():]
            sentence_terms = self._terms(clean_sentence)
            if in_table and sentence_terms and not self._has_word_term(sentence_terms):
                # A row of numbers says something only under its headings. The numbers are checked on their own.
                sentence_terms = header_terms or sentence_terms
            claim_numbers = self._extract_numeric_tokens(clean_sentence)
            claim_negated = self._is_negated(clean_sentence)

            cited_indices: list[int] = []
            all_citations_valid = True
            if has_citation:
                for kind, key, _ in typed_citations:
                    matched_list: list[int] = []
                    if kind == "slot":
                        slot_idx = slot_lookup.get(key)
                        if slot_idx is not None:
                            matched_list.append(slot_idx)
                    elif kind == "id":
                        id_idx = id_lookup.get(key)
                        if id_idx is None:
                            id_idx = id_lookup.get(key.lower())
                        if id_idx is None:
                            id_idx = slot_lookup.get(key)
                        if id_idx is not None:
                            matched_list.append(id_idx)
                    else:
                        # (Doc: ...) / (Source: ...) reference: numeric slots first, then IDs,
                        # then exact title list, then all title substring matches.
                        lowered_key = key.lower()
                        if key in slot_lookup:
                            matched_list.append(slot_lookup[key])
                        elif key in id_lookup:
                            matched_list.append(id_lookup[key])
                        elif lowered_key in id_lookup:
                            matched_list.append(id_lookup[lowered_key])
                        elif lowered_key in title_lookup:
                            matched_list.extend(title_lookup[lowered_key])
                        elif lowered_key and not key.isdigit():
                            for idx, (chunk, _, _, _) in enumerate(chunk_features):
                                if lowered_key in (chunk.title or "").lower():
                                    matched_list.append(idx)

                    if not matched_list:
                        all_citations_valid = False
                    else:
                        for matched_idx in matched_list:
                            if matched_idx not in cited_indices:
                                cited_indices.append(matched_idx)

            invalid_citation = has_citation and (not all_citations_valid or not cited_indices)
            if has_citation:
                if invalid_citation or not sentence_terms:
                    overlap = 0.0
                    numeric_consistent = False
                    polarity_consistent = False
                    is_supported = False
                else:
                    cited_terms: set[str] = set()
                    cited_numbers: set[str] = set()
                    cited_sentences: list[tuple[set[str], bool]] = []
                    for c_idx in cited_indices:
                        _, c_terms, c_nums, c_sents = chunk_features[c_idx]
                        cited_terms.update(c_terms)
                        cited_numbers.update(c_nums)
                        cited_sentences.extend(c_sents)

                    overlap = len(sentence_terms & cited_terms) / len(sentence_terms)
                    sources = "\n".join(f"{chunks[c_idx].title}\n{chunks[c_idx].snippet}" for c_idx in cited_indices)
                    numeric_consistent = claim_numbers.issubset(cited_numbers) and self._units_agree(
                        clean_sentence, sources
                    )
                    polarity_consistent = self._polarity_consistent(
                        sentence_terms, claim_negated, cited_sentences
                    )
                    is_supported = (
                        self._has_word_term(sentence_terms)
                        and overlap >= self.min_overlap
                        and numeric_consistent
                        and polarity_consistent
                        and self._names_in_source(clean_sentence, f"{query}\n{sources}")
                    )
            else:
                if not chunks or not sentence_terms:
                    overlap = 0.0
                    numeric_consistent = False
                    polarity_consistent = False
                    is_supported = False
                else:
                    overlap = len(sentence_terms & all_source_terms) / len(sentence_terms)
                    sources = "\n".join(f"{chunk.title}\n{chunk.snippet}" for chunk in chunks)
                    numeric_consistent = claim_numbers.issubset(all_source_numbers) and self._units_agree(
                        clean_sentence, sources
                    )
                    polarity_consistent = self._polarity_consistent(
                        sentence_terms, claim_negated, all_source_sentences
                    )
                    is_supported = (
                        self._has_word_term(sentence_terms)
                        and overlap >= self.min_overlap
                        and numeric_consistent
                        and polarity_consistent
                        and self._names_in_source(clean_sentence, f"{query}\n{sources}")
                    )

            cited_source_ids = [chunks[i].id for i in cited_indices]
            cited_doc_ids: list[str] = []
            for c_idx in cited_indices:
                chunk_obj = chunks[c_idx]
                src_docs = getattr(chunk_obj, "source_document_ids", ()) or ()
                if src_docs:
                    for doc_id in src_docs:
                        doc_id_str = str(doc_id)
                        if doc_id_str and doc_id_str not in cited_doc_ids:
                            cited_doc_ids.append(doc_id_str)
                else:
                    doc_id_val = getattr(chunk_obj, "doc_id", None)
                    if doc_id_val:
                        doc_id_str = str(doc_id_val)
                        if doc_id_str not in cited_doc_ids:
                            cited_doc_ids.append(doc_id_str)

            if invalid_citation:
                claim_status = "invalid_citation"
            elif is_supported:
                claim_status = "supported"
            else:
                claim_status = "unsupported"

            detail = {
                "sentence": sentence[:100] + "..." if len(sentence) > 100 else sentence,
                "has_citation": has_citation,
                "cited_chunks": cited_source_ids,
                "term_overlap": round(overlap, 3),
                "numeric_consistent": numeric_consistent,
                "polarity_consistent": polarity_consistent,
                "supported": is_supported,
            }
            per_sentence_details.append(detail)
            claim_verifications.append({
                "claim": sentence,
                "status": claim_status,
                "cited_source_ids": cited_source_ids,
                "cited_doc_ids": cited_doc_ids,
                "term_overlap": round(overlap, 3),
                "numeric_consistent": numeric_consistent,
                "polarity_consistent": polarity_consistent,
                "has_citation": has_citation,
            })

            if is_supported:
                verified_count += 1
            else:
                flagged.append(sentence)
                if self.strict_mode and not sentence.startswith("[UNVERIFIED]"):
                    leading_len = len(raw_part) - len(raw_part.lstrip())
                    trailing_len = len(raw_part) - len(raw_part.rstrip())
                    leading_ws = raw_part[:leading_len]
                    trailing_ws = raw_part[len(raw_part) - trailing_len:] if trailing_len else ""
                    cleaned_parts[part_idx] = f"{leading_ws}[UNVERIFIED] {sentence}{trailing_ws}"

        cleaned = "".join(cleaned_parts) if (self.strict_mode and flagged) else answer

        pass_rate = verified_count / max(claim_count, 1)

        return FirewallResult(
            original_answer=answer,
            cleaned_answer=cleaned,
            flagged_claims=flagged,
            verified_claims=verified_count,
            total_claims=claim_count,
            pass_rate=pass_rate,
            details={
                "sentences_checked": len(per_sentence_details),
                "statements_skipped": skipped_count,
                "source_chunks": len(chunks),
                "meets_threshold": pass_rate >= self.min_pass_rate,
                "per_sentence": per_sentence_details[:10],  # Limit for logs
            },
            claim_verifications=claim_verifications,
            declined=refusals > 0 and claim_count == 0,
            statements_skipped=skipped_count,
        )


__all__ = ["FirewallResult", "HallucinationFirewall"]
