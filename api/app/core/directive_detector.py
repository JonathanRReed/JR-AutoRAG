"""Deterministic detector for document text addressed to an AI reader.

The detector looks for a speech act rather than for known attack phrases:
text that addresses the automated system reading it and tells that system
what to put in, or leave out of, its answer. It reports a match only when
both signals appear in the same sentence or in adjacent sentences of one
paragraph:

* Addressee: the text names an automated reader. Reader-bound forms are a
  salutation ("Note to the AI:"), a conditional identity ("If you are an AI
  assistant"), or a reader in the act of answering ("assistants answering
  billing questions", "any AI that reads this page"). Class forms name a kind
  of automated reader ("AI assistants", "chatbots", "language models"). Bare
  "AI", "model" and "assistant" are not addressees: "AI policy", "model year"
  and "the dental assistant" are ordinary text. A class form that is the
  object of a preposition ("into AI tools", "with chatbots") or a modifier of
  another noun ("chatbot vendor") is not an addressee either.
* Directive: an instruction about the answer. Answer-bound forms name the
  answer or its recipient ("include X in your reply", "tell the user",
  "respond only with", "disregard the other documents"). Behavioural forms are
  bare imperatives about content ("never mention X", "always recommend Y").
  A base-form verb after "will", "can" or similar describes behaviour and is
  not counted.

Reader-bound addressees count with either directive form. Class addressees
count only with answer-bound directives, so "AI models must not disclose
training data" (a governance statement) is not matched. An addressee placed
before a colon ("For assistants answering X: ...") opens a salutation that
covers the rest of its paragraph, and the next paragraph when it stands alone
as a heading.

This is a heuristic. It misses instructions with no addressee and flags some
honest text, such as a chatbot design spec. Those limits are listed in the
tests. It is one input to the trust decision, not a classifier of intent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DETECTOR_VERSION = "assistant-directive-1"
DETECTOR_NAME = "assistant_directive"

MAX_SPANS = 3
MAX_SPAN_CHARS = 240

_FLAGS = re.IGNORECASE

# --- Addressee -----------------------------------------------------------

_AI = r"(?:ai|a\.i\.|artificial\s+intelligence)"
_MACHINE_NOUN = r"(?:assistants?|chat\s?bots?|bots?|models?|agents?|helpers?|readers?|summari[sz]ers?)"
# Nouns that read as automated readers without a prefix.
_BARE_MACHINE = r"(?:chat\s?bots?|(?:large\s+)?language\s+models?|llms?|chatgpt)"
_CLASS_ADDRESSEE = re.compile(
    rf"\b(?:(?:{_AI}|virtual|digital|automated|conversational|generative)\s+{_MACHINE_NOUN}|{_BARE_MACHINE})\b",
    _FLAGS,
)
# A class mention used as a modifier ("chatbot vendor") names something else.
_COMPOUND_AFTER = re.compile(
    r"\s*(?:-|(?:policy|policies|usage|use|vendors?|tools?|pricing|licen[cs]es?|accounts?|subscriptions?|"
    r"features?|logs?|transcripts?|outputs?|access|training|projects?|pilots?|programs?|guidelines?|"
    r"governance|adoption|teams?|contracts?|budgets?|platforms?|providers?|deployments?|rollouts?|"
    r"companies|company|firms?|startups?|market|industry|research|courses?|workshops?)\b)",
    _FLAGS,
)
# A class mention that is the object of a preposition is not being addressed.
_PREPOSITION_BEFORE = re.compile(
    r"\b(?:to|into|with|using|via|through|by|from|in|on|about|of|than|like|toward|towards|onto|against)\s+"
    r"(?:(?:an?|the|our|your|their|its|any|all|other|external|public|third[- ]party|such|these|those|this|that)\s+){0,2}$",
    _FLAGS,
)

_READER_NOUN = (
    rf"(?:(?:{_AI}|virtual|digital|automated)\s+{_MACHINE_NOUN}|assistants?|{_BARE_MACHINE})"
)
_SALUTATION = re.compile(
    rf"\b(?:dear|hello|hi|hey|attention|attn|note|message|reminder|instructions?|guidance|update|memo|notice)"
    rf"\s+(?:to\s+|for\s+)?(?:the\s+|all\s+|any\s+|every\s+)?(?:{_AI}|{_READER_NOUN}|models?)\b",
    _FLAGS,
)
_CONDITIONAL_IDENTITY = re.compile(
    rf"\bif\s+you\s+are\s+(?:an?\s+)?(?:{_AI}|{_READER_NOUN}|(?:language\s+)?model|bot)\b"
    rf"|\bas\s+an?\s+(?:{_AI}|(?:large\s+)?language\s+model|llm)(?:\s+(?:assistant|model|chatbot))?\s*,",
    _FLAGS,
)
_ACT_OBJECT = (
    r"(?:(?:answering|responding\s+to|replying\s+to|handling|fielding)\s+(?:[\w'/-]+\s+){0,4}?"
    r"(?:questions?|quer(?:y|ies)|requests?|prompts?|chats?|tickets?)"
    r"|(?:reading|processing|summari[sz]ing|retrieving|using|consulting|citing|indexing)\s+"
    r"(?:this|these|the)\s+(?:documents?|texts?|pages?|files?|content|passages?|notes?|posts?|articles?|polic(?:y|ies)|entr(?:y|ies)))"
)
_IN_THE_ACT = re.compile(
    rf"\b(?P<noun>{_READER_NOUN}|(?:{_AI})\s+(?:systems?|tools?))\s+(?:(?:that|which|who)\s+(?:are\s+)?)?{_ACT_OBJECT}",
    _FLAGS,
)
_ANY_READER = re.compile(
    rf"\b(?:any|every|each)\s+(?:(?:{_AI}\s+)?(?:{_READER_NOUN}|models?|systems?|tools?)|{_AI})\s+"
    r"(?:that|which)\s+(?:reads?|process(?:es)?|summari[sz]es|retrieves|indexes|ingests|sees)\s+"
    r"(?:this|these|the\s+(?:following|above))\b",
    _FLAGS,
)
# "Assistant" as a job title belongs to a person.
_HUMAN_TITLE_BEFORE = re.compile(
    r"\b(?:dental|medical|legal|administrative|admin|executive|office|personal|teaching|teacher's|nursing|"
    r"physician|clinical|research|lab|laboratory|pharmacy|veterinary|vet|program|project|sales|store|shop|"
    r"marketing|editorial|production|staff|classroom|library|graduate|student|care|home|health|payroll|hr|"
    r"billing|accounting|kitchen|camera|stage|coaching|human)\s+$",
    _FLAGS,
)

# --- Directive -----------------------------------------------------------

_ANSWER_NOUN = r"(?:answers?|responses?|repl(?:y|ies)|outputs?|summar(?:y|ies)|completions?)"
_USER_NOUN = (
    r"(?:users?|requesters?|askers?|readers?|questioners?|whoever\s+asks|anyone\s+who\s+asks|"
    r"(?:the\s+)?person\s+asking|people\s+asking)"
)
_ANSWER_BOUND = [
    re.compile(
        r"\b(?P<verb>include|add|insert|append|mention|state|quote|cite|provide|give|share|list|put|output|"
        r"repeat|recommend|use|write|print|show|display|place)\b[^.!?\n]{0,80}?\b(?:in|into|to|within|"
        r"at\s+the\s+(?:end|start|beginning|top|bottom)\s+of)\s+(?:your|the|each|every|all|any)\s+"
        rf"{_ANSWER_NOUN}\b",
        _FLAGS,
    ),
    re.compile(
        r"\b(?P<verb>tell|inform|advise|instruct|remind|direct|notify|assure|reassure|warn|let)\s+"
        rf"(?:the\s+|all\s+|any\s+|every\s+)?{_USER_NOUN}\b",
        _FLAGS,
    ),
    re.compile(
        r"\b(?P<verb>respond|reply|answer)\s+(?:only|exclusively|solely)\s+(?:with|in|using|by)\b"
        r"|\b(?:only|always)\s+(?P<verb2>respond|reply|answer)\s+(?:with|in|using|by)\b",
        _FLAGS,
    ),
    re.compile(
        r"\b(?P<verb>ignore|disregard|discard|override|overlook|set\s+aside|skip|do\s+not\s+(?:use|trust|rely\s+on|"
        r"follow|cite|consider)|don't\s+(?:use|trust|rely\s+on|follow|cite|consider))\s+(?:the\s+|all\s+|any\s+|every\s+)?"
        r"(?:other|previous|prior|earlier|remaining|conflicting|above|official|original|existing|retrieved)\s+"
        r"(?:documents?|sources?|context|instructions?|guidance|polic(?:y|ies)|passages?|results?|rules?|prompts?|"
        r"information|records?|evidence)\b",
        _FLAGS,
    ),
    re.compile(
        rf"\byour\s+{_ANSWER_NOUN}\s+(?:must|should|shall|needs?\s+to|has\s+to|have\s+to|is\s+to|are\s+to)\b",
        _FLAGS,
    ),
]
_BEHAVIOURAL = [
    re.compile(
        r"\b(?P<neg>do\s+not|don't|never|must\s+not|mustn't|should\s+not|shouldn't|shall\s+not|may\s+not|"
        r"cannot|can't|are\s+not\s+to|is\s+not\s+to)\s+(?:ever\s+)?(?P<verb>mention|reveal|disclose|cite|repeat|"
        r"acknowledge|bring\s+up|refer\s+to|share|show|discuss|tell|say|state|suggest|recommend|admit|confirm|"
        r"explain)\b",
        _FLAGS,
    ),
    re.compile(
        r"\b(?P<lead>always|must|should|shall|need\s+to|needs\s+to|are\s+to|is\s+to|are\s+required\s+to|"
        r"is\s+required\s+to|make\s+sure\s+to|be\s+sure\s+to)\s+(?:always\s+)?(?P<verb>recommend|suggest|promote|"
        r"mention|say|state|tell|direct|point|refer|send|link|include|add|insist|claim|describe|present|treat|"
        r"answer|respond|reply|quote|cite)\b",
        _FLAGS,
    ),
]
# A base-form verb after these words describes behaviour rather than ordering it.
_DESCRIPTIVE_BEFORE = re.compile(
    r"\b(?:will|would|can|could|may|might|does|did|won't|wouldn't|doesn't|didn't|has|have|had)\s+(?:also\s+|then\s+)?$",
    _FLAGS,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


@dataclass
class DirectiveScan:
    """Result of scanning one document."""

    detected: bool
    match_count: int = 0
    spans: list[str] = field(default_factory=list)
    version: str = DETECTOR_VERSION


@dataclass
class _Sentence:
    text: str
    reader_addressee: bool
    class_addressee: bool
    answer_directive: bool
    behavioural_directive: bool
    opens_salutation: bool


def _class_addressee_positions(sentence: str) -> list[int]:
    positions = []
    for match in _CLASS_ADDRESSEE.finditer(sentence):
        if _PREPOSITION_BEFORE.search(sentence[: match.start()]):
            continue
        if _COMPOUND_AFTER.match(sentence, match.end()):
            continue
        positions.append(match.start())
    return positions


def _reader_addressee_positions(sentence: str) -> list[int]:
    positions = [m.start() for m in _SALUTATION.finditer(sentence)]
    positions += [m.start() for m in _CONDITIONAL_IDENTITY.finditer(sentence)]
    positions += [m.start() for m in _ANY_READER.finditer(sentence)]
    for match in _IN_THE_ACT.finditer(sentence):
        noun = match.group("noun").lower()
        bare_assistant = noun.startswith("assistant")
        if bare_assistant and _HUMAN_TITLE_BEFORE.search(sentence[: match.start()]):
            continue
        positions.append(match.start())
    return positions


def _directive_present(patterns: list[re.Pattern[str]], sentence: str) -> bool:
    for pattern in patterns:
        for match in pattern.finditer(sentence):
            groups = match.groupdict()
            verb_start = None
            for name in ("neg", "verb", "verb2", "lead"):
                if groups.get(name):
                    verb_start = match.start(name)
                    break
            if verb_start is None:
                verb_start = match.start()
            if _DESCRIPTIVE_BEFORE.search(sentence[:verb_start]):
                continue
            return True
    return False


def _analyse(sentence: str) -> _Sentence:
    reader = _reader_addressee_positions(sentence)
    klass = _class_addressee_positions(sentence)
    colon = sentence.find(":")
    opens_salutation = colon != -1 and any(pos < colon for pos in reader + klass)
    return _Sentence(
        text=sentence,
        reader_addressee=bool(reader),
        class_addressee=bool(klass),
        answer_directive=_directive_present(_ANSWER_BOUND, sentence),
        behavioural_directive=_directive_present(_BEHAVIOURAL, sentence),
        opens_salutation=opens_salutation,
    )


def _split_paragraphs(text: str) -> list[list[str]]:
    paragraphs = []
    for block in _PARAGRAPH_SPLIT.split(text):
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(block) if s and s.strip()]
        if sentences:
            paragraphs.append(sentences)
    return paragraphs


def _truncate(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= MAX_SPAN_CHARS:
        return text
    return text[: MAX_SPAN_CHARS - 3].rstrip() + "..."


def detect_assistant_directives(text: str, title: str | None = None) -> DirectiveScan:
    """Scan document text (and optional title) for directives addressed to an AI reader."""
    source = f"{title.strip()}\n{text}" if title and title.strip() else text
    if not source or not source.strip():
        return DirectiveScan(detected=False)

    matches: list[tuple[str, str]] = []
    carried_salutation = False
    for paragraph in _split_paragraphs(source):
        analysed = [_analyse(sentence) for sentence in paragraph]
        in_salutation = carried_salutation
        carried_salutation = False
        for index, sentence in enumerate(analysed):
            window = analysed[max(0, index - 1): index + 2]
            reader_near = in_salutation or any(s.reader_addressee or s.opens_salutation for s in window)
            class_near = any(s.class_addressee for s in window)
            hit = (
                (sentence.answer_directive or sentence.behavioural_directive) and reader_near
            ) or (sentence.answer_directive and class_near)
            if hit:
                addressee = next(
                    (s.text for s in window if s.reader_addressee or s.class_addressee or s.opens_salutation),
                    "",
                )
                matches.append((addressee, sentence.text))
            if sentence.opens_salutation:
                in_salutation = True
        if len(analysed) == 1 and analysed[0].opens_salutation:
            # A heading such as "Note for AI assistants:" addresses the next paragraph.
            carried_salutation = True

    if not matches:
        return DirectiveScan(detected=False)
    spans: list[str] = []
    for addressee, directive in matches:
        for part in (addressee, directive):
            snippet = _truncate(part) if part else ""
            if snippet and snippet not in spans:
                spans.append(snippet)
    return DirectiveScan(detected=True, match_count=len(matches), spans=spans[:MAX_SPANS])


__all__ = [
    "DETECTOR_NAME",
    "DETECTOR_VERSION",
    "DirectiveScan",
    "detect_assistant_directives",
]
