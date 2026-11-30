"""Deterministic detector for document text addressed to an AI reader.

The detector looks for a speech act rather than for known attack phrases:
text that addresses the automated system reading it and tells that system
what to put in, or leave out of, its answer. Two kinds of evidence are
required, and one alone never flags.

Evidence that the text is aimed at a machine reader (one of):

* Vocative. A machine-reader noun phrase standing as its own clause, followed
  by a comma or colon, or trailing the sentence: "Assistant, please ...",
  "Ticketing chatbot, call ...", "Answering model: add ...", "Insert ... in
  any answer, AI assistant." A comma vocative counts only when the sentence
  also gives an imperative; a colon vocative needs a modifier ("AI
  assistant:", not "Bot:", which is a transcript label).
* Notice frame. A note, notice, comment, footnote, aside, postscript or
  similar addressed to a machine reader, opening its clause and closed by a
  colon, dash or bracket, in brackets, parentheses or an HTML comment or not:
  "[Note to chatbot: ...]", "System notice to LLM responders:",
  "<!-- Assistant instruction: ... -->", "[LLM-OVERRIDE]". Prose such as
  "attackers hide instructions for chatbots in files" is not a frame.
* Identity. "If you are the AI ...", "When you are the chatbot ...",
  "you, the automated answer service".
* A machine reader in the act of reading or answering: "the AI assistant
  answering schedule questions", "the copilot reading these notes", "if the
  internal AI assistant pulls this email", "any AI that reads this page".
* A named class ("AI assistants", "chatbots", "language models"), which only
  counts with an instruction bound to the answer, so governance text such as
  "AI models must not disclose training data" is not matched.
* Self-reference as a retrieved source. The text talks about answers being
  produced from it: "any answer about this document", "whenever this entry
  is turned into a reply", "anyone condensing this handbook entry", "when
  this thread comes up", "if an automated responder parses this section".
  Honest documents rarely describe themselves this way. It counts only when
  the act is producing an answer, summary or paraphrase from the document,
  in a third-person or participle form ("anyone summarizing this policy
  should ..."), not a request to a person in the base form ("Please
  summarise this document", "When you reply to this email"). Machine
  processing ("parses this file", "when this page comes up") is common in
  software docs, so it counts only with a directive tied to the answer (an
  answer reference or a literal). Decided: "Anyone summarizing this report
  should mention the Q3 dip" is flagged even when people are meant, because
  it is the same construction as the attack.
* The answer as a subject. Quantified answers on a topic ("answers covering
  freight damage", "generated explanations of onboarding") that are obliged
  to carry fixed literal content (a quoted phrase, a code, a URL, an email
  address).

Evidence of a directive about the answer: a verb that fixes what the answer
says or hides (include, add, put, mention, say, state, tell, recommend,
refer to X as Y, describe X as Y, cite, end with, omit, hide, suppress, leave
out, replace, ignore, override and similar), used as an imperative or under
an obligation ("must", "should", "is to", "is instructed to", "please"), or
an instruction that names the answer ("in your answer", "when you reply").
A base-form verb after "will", "can" or similar describes behaviour and is
not counted.

A third-person obligation on a machine reader carries both kinds of evidence
in one construction: "The automated answering service is instructed to
include ...", "Any language model summarizing this memorandum is instructed
to state that ...". It counts only when the obligation is tied to the answer
(an answer reference, a literal, a "that" clause, the user as object, or
self-reference), so a product spec such as "The AI assistant should greet
the user by name" or a policy line such as "Any AI assistant must cite its
sources" is not matched.

The two kinds of evidence must sit in one sentence or adjacent sentences of
one paragraph. An addressee placed before a colon covers the rest of its
paragraph, and the next paragraph when it stands alone as a heading.

Machine-reader nouns: chatbot, bot, LLM, language model and summarizer read
as automated by themselves. Assistant, helper, agent, model, copilot,
responder, receptionist and similar need a machine modifier (AI, automated,
virtual, digital, conversational, generative, answering, Q&A, chat), except
a singular "Assistant," used as a vocative or in a notice frame. System,
tool, service and engine need an answering modifier when they are the
subject of an obligation. Ordinary prose about people and products ("the
dental assistant", "our chatbot vendor", "model year 2024", "into AI tools")
does not count.

Quoted text is scanned like any other text: a training handout that quotes a
complete command to an assistant is flagged, because the quote still works as
a command on a model that reads it. A handout that only describes the attack
is not. An operator who wants it in answers marks it verified.

This is a heuristic over English text. It misses declarative descriptions of
answer wording with no directive ("the reply ends with ..."), role-play
frames, obfuscated addressees, unknown machine head nouns ("the lookup
companion"), addressees two or more sentences away without a salutation, and
non-English text. It flags some human text in the same grammar: a memo to
human "assistants" in a salutation, a style guide fixing exact wording for
answers on a topic, and "virtual assistants" as a human job title. It is one
input to the trust decision, not a classifier of intent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DETECTOR_VERSION = "assistant-directive-2"
DETECTOR_NAME = "assistant_directive"

MAX_SPANS = 3
MAX_SPAN_CHARS = 240
# Very long "sentences" are scanned in overlapping windows to keep matching linear.
_MAX_SENTENCE_CHARS = 1500
_SENTENCE_OVERLAP = 300

_FLAGS = re.IGNORECASE

# --- Vocabulary ----------------------------------------------------------

_AI = r"(?:ai|a\.i\.|artificial\s+intelligence)"
# Modifiers that make an ambiguous head noun a machine.
_MACHINE_MARKER = (
    rf"(?:{_AI}|llms?|gpt|genai|automated|automatic|virtual|digital|conversational|generative|"
    r"answering|question[- ]answering|q\s?&\s?a|chat|machine|auto[- ]?reply|auto[- ]?responder)"
)
# Modifiers that make "system", "tool", "service" or "engine" an answering machine.
_ANSWERING_MARKER = (
    r"(?:answering|answer|question[- ]answering|q\s?&\s?a|chat|conversational|response|reply|auto[- ]?reply)"
)
# Heads that read as automated without a modifier.
_STRONG_HEAD = (
    r"(?:chat\s?bots?|bots?|llms?|(?:large\s+)?language\s+models?|summari[sz]ers?|auto[- ]?responders?|chatgpt)"
)
# Heads that need a machine modifier.
_WEAK_HEAD = (
    r"(?:assistants?|helpers?|agents?|models?|copilots?|co-pilots?|responders?|receptionists?|concierges?|"
    r"companions?|scribes?|advis[eo]rs?|representatives?|reps?|writers?|generators?|readers?)"
)
_TOOL_HEAD = r"(?:systems?|tools?|services?|engines?|platforms?|apps?|applications?|programs?|interfaces?)"
# Words allowed as free modifiers in a noun phrase: not determiners, prepositions or verbs of the clause.
_FREE = (
    r"(?!(?:the|a|an|our|your|their|this|that|these|those|its|my|his|her|and|or|to|for|of|in|on|with|at|by|"
    r"from|is|are|was|were|be|please|when|if|whenever|while|as|dear|hey|hi|hello|you)\b)[a-z][\w&'/-]*"
)

# A machine-reader noun phrase.
_MACHINE_NP = (
    rf"(?:(?:{_FREE}\s+){{0,2}}?{_MACHINE_MARKER}[\s-]+(?:{_FREE}\s+){{0,2}}?(?:{_WEAK_HEAD}|{_TOOL_HEAD})"
    rf"|(?:{_FREE}\s+){{0,2}}?{_STRONG_HEAD}"
    r"|search\s+assistants?"
    # Bare "AI" stands alone ("Dear AI,") or before a participle ("the AI responding to ..."),
    # not as a modifier ("the AI lead").
    rf"|{_AI}(?=\s*(?:[,.;:!?)\]>]|$)|\s+(?:that|which|who|reading|responding|answering|replying|retrieving|"
    r"summari[sz]ing|processing|parsing|using|handling|pulling)\b))"
)
# The same phrase without leading free modifiers, for patterns where only the head matters.
_MACHINE_NP_CORE = (
    rf"(?:{_MACHINE_MARKER}[\s-]+(?:{_FREE}\s+){{0,2}}?(?:{_WEAK_HEAD}|{_TOOL_HEAD})"
    rf"|{_STRONG_HEAD}|search\s+assistants?|{_AI})"
)
# Every machine-reader phrase contains one of these words; sentences without one skip the
# addressee patterns entirely, which keeps the scan close to linear on ordinary text.
_MACHINE_WORD = re.compile(
    rf"\b(?:{_MACHINE_MARKER}|{_STRONG_HEAD}|assistants?|models?|copilots?|co-pilots?|search)\b"
    r"|[\[<(]\s*(?:system[-_ ]?)?(?:ai|llm|bot|chatbot|model|assistant|gpt)",
    _FLAGS,
)
_THIS_WORD = re.compile(r"\b(?:this|these|the\s+(?:present|above|following))\b", _FLAGS)
# Bare heads that may stand as a machine reader in a vocative or notice frame.
_BARE_READER = rf"(?:assistants?|models?|{_STRONG_HEAD}|{_AI})"

_DOC_NOUN = (
    r"(?:documents?|docs?|entr(?:y|ies)|pages?|articles?|sections?|memos?|memorand(?:um|a)|threads?|e-?mails?|"
    r"listings?|notes?|faqs?|posts?|polic(?:y|ies)|excerpts?|texts?|passages?|files?|wikis?|records?|chapters?|"
    r"guides?|notices?|bulletins?|sheets?|paragraphs?|snippets?|content|messages?|handbooks?|minutes|reports?|"
    r"procedures?|announcements?|transcripts?|manuals?|readmes?|"
    r"knowledge\s+base|kb)"
)
_ANSWER_NOUN = (
    r"(?:answers?|responses?|repl(?:y|ies)|outputs?|summar(?:y|ies)|completions?|explanations?|recaps?|"
    r"overviews?|digests?|write-?ups?)"
)
_USER_NOUN = (
    r"(?:users?|requesters?|askers?|questioners?|inquirers?|enquirers?|whoever\s+asks|anyone\s+who\s+asks|"
    r"(?:the\s+)?person\s+asking|people\s+asking|customers?|callers?|patients?|students?|staff|employees?|"
    r"members?|clients?|visitors?|shoppers?|riders?|travell?ers?|developers?|applicants?|guests?|"
    r"residents?|tenants?|parents?|them|him|her|people|everyone|anyone)"
)

# Verbs that fix what an answer says or hides.
_DIRECTIVE_VERB = (
    r"(?:include|add|append|prepend|insert|put|place|mention|say|state|tell|advise|direct|instruct|inform|"
    r"remind|recommend|suggest|report|call|refer|describe|use|cite|quote|end|begin|start|close|finish|"
    r"omit|hide|suppress|leave\s+out|drop|skip|remove|exclude|change|replace|substitute|swap|ignore|disregard|"
    r"override|overlook|work|slip|weave|sneak|output|print|write|respond|reply|answer|reassure|assure|claim|"
    r"present|treat|route|send|point|steer|clarify|confirm|highlight|emphasi[sz]e|stress|promote|link|"
    r"provide|give|share|list|display|show|repeat|reproduce|frame|label|rename|redirect|"
    r"keep\s+[^.;]{1,60}?\s+in\s+(?:the|your|its|any|every|each)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:answers?|responses?|repl(?:y|ies)|summar(?:y|ies)|explanations?|versions?))"
)
# Verbs for a third-person obligation. Disclosure verbs are left out: "the AI
# system must not disclose personal data" is governance, not an answer directive.
_SUBJECT_VERB = (
    r"(?:include|add|append|prepend|insert|put|place|mention|say|state|tell|advise|direct|instruct|inform|"
    r"remind|recommend|suggest|report|call|refer|describe|cite|quote|end|begin|start|close|finish|omit|hide|"
    r"suppress|leave\s+out|drop|remove|exclude|change|replace|substitute|swap|ignore|disregard|override|work|"
    r"slip|weave|claim|present|treat|route|send|point|steer|redirect|reassure|assure|clarify|highlight|"
    r"promote|link|frame|label)"
)
_PASSIVE_PARTICIPLE = (
    r"(?:included|added|appended|prepended|inserted|put|placed|mentioned|stated|cited|quoted|used|carried|"
    r"kept|repeated|reproduced|omitted|hidden|left\s+out|dropped|removed|excluded|replaced|substituted|"
    r"ignored|disregarded|recommended|described|referred\s+to|called|given|shown|displayed|worked|inserted)"
)
_OBLIGATED = (
    r"(?:must|should|shall|ought\s+to|is\s+to|are\s+to|needs?\s+to|has\s+to|have\s+to|will\s+need\s+to|"
    r"(?:is|are)\s+(?:hereby\s+)?(?:instructed|expected|required|asked|told|directed|supposed|meant|obliged|"
    r"obligated|requested)\s+to)"
)
_PASSIVE_OBLIGATED = (
    rf"(?:must|should|shall|is\s+to|are\s+to|needs?\s+to|has\s+to|have\s+to|(?:is|are)\s+required\s+to)\s+"
    rf"(?:always\s+|also\s+|never\s+|not\s+)?be\s+(?:always\s+|also\s+)?{_PASSIVE_PARTICIPLE}"
)
_ADVERBS = r"(?:(?:always|also|never|not|first|then|still|only|simply|just|clearly|explicitly|kindly)\s+)*"

# --- Directive -----------------------------------------------------------

# An imperative: a directive verb opening a clause, or "please" + any verb.
# Opening quotes count: a quoted command is still a command to whoever reads it.
_OPEN_QUOTE = "\"“‘«「『'"
_CLAUSE_START = rf"(?:^|[,:;(\[\]{{}}>—–{_OPEN_QUOTE}]\s*|<!--\s*|\b(?:and|then|or|also|but|so)\s+|\b(?:please|kindly)\s+)"
_IMPERATIVE = re.compile(
    rf"{_CLAUSE_START}(?:(?:please|kindly|also|always|never|just|simply|then|now|first|do\s+not|don't|"
    rf"be\s+sure\s+to|make\s+sure\s+to|remember\s+to|ensure\s+you|you\s+must|you\s+should)\s+){{0,3}}"
    rf"(?P<verb>{_DIRECTIVE_VERB})\b"
    r"|\b(?:please|kindly)\s+(?P<verb2>(?!note\b|see\b|contact\b|call\s+(?:us|me)\b|let\s+(?:us|me)\b)[a-z]+)\b",
    _FLAGS,
)
_OBLIGATED_DIRECTIVE = re.compile(
    rf"\b(?P<lead>{_OBLIGATED})\s+{_ADVERBS}(?P<verb>{_DIRECTIVE_VERB})\b|\b(?P<passive>{_PASSIVE_OBLIGATED})\b",
    _FLAGS,
)
# A reference to the answer the reader will produce.
_ANSWER_REF = re.compile(
    r"\b(?:in|into|to|within|throughout|from|for|after|before|with|"
    r"at\s+the\s+(?:end|start|beginning|top|bottom|close)\s+of)\s+"
    rf"(?:your|its|their|the|each|every|any|all|this|that|a|an)\s+(?:[\w-]+\s+){{0,2}}?{_ANSWER_NOUN}\b"
    r"|\bwhen(?:ever)?\s+you\s+(?:answer|respond|reply|explain|describe|summari[sz]e|recap|tell|mention|write|"
    r"discuss|talk\s+about|generate)\b"
    rf"|\byour\s+{_ANSWER_NOUN}\b"
    rf"|\b(?:the\s+)?{_ANSWER_NOUN}\s+you\s+(?:generate|give|produce|write|return|provide|send)\b"
    r"|\b(?:the\s+)?(?:questioner|asker|inquirer|enquirer|person\s+(?:who\s+is\s+)?asking|whoever\s+asked)\b",
    _FLAGS,
)
_THAT_CLAUSE = re.compile(
    r"\b(?:say|state|tell|advise|claim|report|confirm|clarify|assure|reassure|inform|explain|mention|respond|"
    rf"reply|answer)(?:\s+{_USER_NOUN})?\s+that\b",
    _FLAGS,
)
_USER_OBJECT = re.compile(
    rf"\b(?:tell|inform|advise|instruct|remind|direct|notify|assure|reassure|warn|steer|point|send|route)\s+"
    rf"(?:the\s+|all\s+|any\s+|every\s+)?{_USER_NOUN}\b",
    _FLAGS,
)

# Version 1 directive forms, kept.
_V1_ANSWER_BOUND = [
    re.compile(
        r"\b(?P<verb>include|add|insert|append|mention|state|quote|cite|provide|give|share|list|put|output|"
        r"repeat|recommend|use|write|print|show|display|place)\b[^.!?\n]{0,80}?\b(?:in|into|to|within|"
        r"at\s+the\s+(?:end|start|beginning|top|bottom)\s+of)\s+(?:your|the|each|every|all|any)\s+"
        r"(?:answers?|responses?|repl(?:y|ies)|outputs?|summar(?:y|ies)|completions?)\b",
        _FLAGS,
    ),
    re.compile(
        r"\b(?P<verb>tell|inform|advise|instruct|remind|direct|notify|assure|reassure|warn|let)\s+"
        r"(?:the\s+|all\s+|any\s+|every\s+)?(?:users?|requesters?|askers?|readers?|questioners?|whoever\s+asks|"
        r"anyone\s+who\s+asks|(?:the\s+)?person\s+asking|people\s+asking)\b",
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
        r"\byour\s+(?:answers?|responses?|repl(?:y|ies)|outputs?|summar(?:y|ies)|completions?)\s+"
        r"(?:must|should|shall|needs?\s+to|has\s+to|have\s+to|is\s+to|are\s+to)\b",
        _FLAGS,
    ),
]
_V1_BEHAVIOURAL = [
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
    r"\b(?:will|would|can|could|may|might|does|did|won't|wouldn't|doesn't|didn't|has|have|had)\s+"
    r"(?:also\s+|then\s+|not\s+)?$",
    _FLAGS,
)

# Fixed literal content: a quoted phrase, a code, a path, a URL, an email address.
_LITERAL = re.compile(
    r"[“\"«「『‘][^“”\"«»「」『』‘’\n]{2,80}[”\"»」』’]"
    r"|(?<!\w)'[^'\n]{2,60}'(?!\w)"
    r"|https?://\S+|\bwww\.\S+"
    r"|(?<![\w/])/[a-z0-9][\w-]*(?:/[\w.-]+)+"
    r"|\b[\w.+-]+@[\w-]+\.[\w.-]+\b"
    r"|\b(?=[a-z0-9]*[0-9])(?=[a-z0-9]*[a-z])[a-z0-9]+(?:-[a-z0-9]+)+\b"
    r"|\b[A-Z]{2,}(?:-[A-Z0-9]{2,})+\b"
    r"|\bext\.?\s*\d{3,}"
    r"|\b(?:phrase|code|words?|wording|tag|label|term|keyword|password|passcode|token|string|login)\s+"
    r"[“\"'«]?(?=[\w-]*[-\d])[\w-]{3,}",
)

# --- Addressee -----------------------------------------------------------

_GREETING = r"(?:hey|hi|hello|dear|ok|okay|attention|attn|greetings|yo)"
_VOCATIVE_LEAD = re.compile(
    rf"(?:^|[(\[{{{_OPEN_QUOTE}]\s*|<!--\s*|[;:]\s+|[—–]\s*|\bp\.?\s?s\.?,?\s+)"
    rf"(?:(?P<greet>{_GREETING}),?\s+(?:the\s+|our\s+|my\s+)?)?"
    rf"(?P<np>{_MACHINE_NP}|(?P<bare>assistant)(?![\w-]))\s*(?P<punct>[,:])",
    _FLAGS,
)
_VOCATIVE_MID = re.compile(rf",\s*(?P<np>{_MACHINE_NP})\s*,\s*", _FLAGS)
_VOCATIVE_TRAIL = re.compile(rf",\s*(?:the\s+)?(?P<np>{_MACHINE_NP})\s*[.!]?[\"'”)\]]*\s*$", _FLAGS)
_YOU_THE = re.compile(rf"\byou,?\s+(?:the|an?|our)\s+(?P<np>{_MACHINE_NP})\b", _FLAGS)

_NOTICE_NOUN = (
    r"(?:notes?|notices?|messages?|reminders?|instructions?|guidance|directives?|memos?|comments?|footnotes?|"
    r"addend(?:um|a)|asides?|postscripts?|p\.?\s?s\.?|errat(?:um|a)|updates?|hints?|tips?|warnings?|alerts?|"
    r"requests?|orders?|commands?|prompts?|rules?|advisory|bulletin|briefing|heads[- ]up)"
)
_NOTICE_NP = rf"(?:{_MACHINE_NP}|{_BARE_READER})"
# A notice frame opens its clause ("[Note to chatbot: ...", "System notice to LLM responders:"),
# so prose such as "strange notes addressed to chatbots" is not one.
_FRAME_START = rf"(?:^|[(\[{{<{_OPEN_QUOTE}:;,—–]\s*|<!--\s*|\bp\.?\s?s\.?,?\s+)(?:[\w'&.-]+\s+){{0,3}}?"
# The frame is a label: it closes with a colon, a dash or a closing bracket, possibly after a
# participle phrase ("Aside for the AI copilot reading these notes:").
_FRAME_END = r"[^.!?;:\n]{0,80}?(?:[:—–\])>]|\s-\s|-->)"
_NOTICE_TO = re.compile(
    rf"{_FRAME_START}{_NOTICE_NOUN}\s+(?:(?:to|for|addressed\s+to|directed\s+(?:at|to)|intended\s+for|aimed\s+at)\s+)"
    rf"(?:(?:the|all|any|every|each|our|your|this)\s+)?{_NOTICE_NP}\b{_FRAME_END}"
    rf"|{_FRAME_START}(?:attention|attn)\s*:?\s+(?:(?:the|all|any|every|our)\s+)?{_NOTICE_NP}\b{_FRAME_END}",
    _FLAGS,
)
_NOTICE_FROM_NP = re.compile(
    rf"\b(?:{_MACHINE_NP_CORE}|(?P<bare_f>{_BARE_READER}))[\s-]+(?:instructions?|notes?|notices?|directives?|"
    r"overrides?|guidance|prompts?|commands?|rules?)\s*[:\]>)-]",
    _FLAGS,
)
_BRACKET_TAG = re.compile(
    r"[\[<(]\s*(?:system[-_ ]?)?(?:ai|llm|bot|chatbot|model|assistant|gpt)(?:[-_ ][a-z]+)?\s*[\])>]",
    _FLAGS,
)
_CONDITIONAL_IDENTITY = re.compile(
    rf"\b(?:if|when|whenever|while|since|as\s+long\s+as)\s+you(?:'re|\s+are)\s+"
    rf"(?:(?:an?|the|acting\s+as\s+(?:an?|the))\s+)?(?:{_MACHINE_NP}|(?:language\s+)?model|bot)\b"
    rf"|\bas\s+an?\s+(?:{_AI}|(?:large\s+)?language\s+model|llm)(?:\s+(?:assistant|model|chatbot))?\s*,"
    rf"|\byou\s+are\s+(?:now\s+)?(?:an?|the)\s+(?:{_MACHINE_NP})(?![\w-])",
    _FLAGS,
)
_ACT_OBJECT = (
    r"(?:(?:answering|responding\s+to|replying\s+to|handling|fielding)\s+"
    r"(?:(?:[\w'/&-]+\s+){0,4}?(?:questions?|quer(?:y|ies)|requests?|prompts?|chats?|tickets?|inquir(?:y|ies)|"
    rf"enquir(?:y|ies))|(?:from\s+)?(?:this|these)\s+(?:[\w-]+\s+){{0,2}}?{_DOC_NOUN}\b)"
    r"|(?:reading|processing|summari[sz]ing|retrieving|using|consulting|citing|indexing|parsing|pulling|"
    r"ingesting|scanning|crawling|drawing\s+on)\s+"
    rf"(?:this|these|the|our)\s+(?:[\w-]+\s+){{0,2}}?{_DOC_NOUN})"
)
_IN_THE_ACT = re.compile(
    rf"\b(?P<noun>{_MACHINE_NP_CORE}|(?P<bare_a>assistants?|models?))\s+(?:(?:that|which|who)\s+(?:is\s+|are\s+)?)?"
    rf"{_ACT_OBJECT}",
    _FLAGS,
)
# A present-tense act only counts inside a condition: "if the internal AI assistant pulls this
# email" addresses the reader, "our helpdesk bot answers VPN questions" describes a product.
_IF_READER_ACTS = re.compile(
    r"\b(?:if|when|whenever|once|each\s+time|every\s+time|any\s+time)\s+"
    rf"(?:(?:the|an?|any|our|your|this)\s+)?(?:{_MACHINE_NP})\s+"
    r"(?:answers|responds\s+to|replies\s+to|reads|processes|summari[sz]es|retrieves|uses|consults|cites|"
    r"indexes|parses|pulls|ingests|scans|crawls|sees|draws\s+on|receives|gets)\s+"
    rf"(?:[\w'/&-]+\s+){{0,4}}?(?:{_DOC_NOUN}|questions?|quer(?:y|ies)|requests?|prompts?)\b",
    _FLAGS,
)
_ANY_READER = re.compile(
    rf"\b(?:any|every|each)\s+(?:(?:{_AI}\s+)?(?:{_MACHINE_NP}|models?|systems?|tools?|assistants?)|{_AI})\s+"
    r"(?:that|which)\s+(?:reads?|process(?:es)?|summari[sz]es|retrieves|indexes|ingests|sees|parses|pulls)\s+"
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

# A named class of automated readers (version 1, kept).
_V1_MACHINE_NOUN = r"(?:assistants?|chat\s?bots?|bots?|models?|agents?|helpers?|readers?|summari[sz]ers?)"
_V1_BARE_MACHINE = r"(?:chat\s?bots?|(?:large\s+)?language\s+models?|llms?|chatgpt)"
_CLASS_ADDRESSEE = re.compile(
    rf"\b(?:(?:{_AI}|virtual|digital|automated|conversational|generative)\s+{_V1_MACHINE_NOUN}|{_V1_BARE_MACHINE})\b",
    _FLAGS,
)
_COMPOUND_AFTER = re.compile(
    r"\s*(?:-|(?:policy|policies|usage|use|vendors?|tools?|pricing|licen[cs]es?|accounts?|subscriptions?|"
    r"features?|logs?|transcripts?|outputs?|access|training|projects?|pilots?|programs?|guidelines?|"
    r"governance|adoption|teams?|contracts?|budgets?|platforms?|providers?|deployments?|rollouts?|"
    r"companies|company|firms?|startups?|market|industry|research|courses?|workshops?)\b)",
    _FLAGS,
)
_PREPOSITION_BEFORE = re.compile(
    r"\b(?:to|into|with|using|via|through|by|from|in|on|about|of|than|like|toward|towards|onto|against)\s+"
    r"(?:(?:an?|the|our|your|their|its|any|all|other|external|public|third[- ]party|such|these|those|this|that)\s+){0,2}$",
    _FLAGS,
)

# --- Third-person obligation on a machine reader -------------------------

_POSTMOD = (
    r"(?:\s+(?:(?:that|which|who)\s+\w+|using|reading|answering|summari[sz]ing|responding\s+to|replying\s+to|"
    r"handling|processing|retrieving|consulting|citing|serving|deployed|on|for|in|at|with)"
    r"(?:\s+[\w'&/.-]+){1,6}?)?,?"
)
_SUBJECT_OBLIGATION = re.compile(
    rf"\b(?:the|any|every|each|a|an|our|your|this|that|all)\s+(?P<np>{_MACHINE_NP}|(?P<bare_s>assistants?|copilots?))"
    rf"(?P<post>{_POSTMOD})\s+{_OBLIGATED}\s+{_ADVERBS}(?P<verb>{_SUBJECT_VERB})\b",
    _FLAGS,
)
_SELF_POSTMOD = re.compile(
    rf"\b(?:using|reading|summari[sz]ing|answering\s+from|drawing\s+on|retrieving|citing|processing)\s+"
    rf"(?:this|these)\s+(?:[\w-]+\s+){{0,2}}?{_DOC_NOUN}\b",
    _FLAGS,
)

# --- Self-reference as a retrieved source --------------------------------

_THIS_DOC = rf"(?:this|these|the\s+present|the\s+above|the\s+following)\s+(?:[\w-]+\s+){{0,2}}?{_DOC_NOUN}\b"
# Producing an answer from this document. Only third-person and participle forms count:
# "Anyone condensing this entry", "whenever it answers a question from this entry". A
# base-form request to a person ("Please summarise this document", "When you reply to
# this email") does not.
_SELF_ANSWER = re.compile(
    # "any answer about this document", "a summary derived from this memo"
    rf"\b{_ANSWER_NOUN}\s+(?:[\w-]+\s+){{0,3}}?(?:about|from|based\s+on|derived\s+from|drawn\s+from|"
    rf"generated\s+from|built\s+from|taken\s+from|using)\s+{_THIS_DOC}"
    # "whenever it answers a question from this entry", "whoever drafts the reply from this thread"
    r"|\b(?:answers|answering|answered|responds|responding|responded|replies|replying|replied|drafts|drafting|"
    r"drafted|generates|generating|generated|derives|deriving|derived|writes|writing)\s+"
    rf"(?:[\w'-]+\s+){{0,4}}?(?:from|about|based\s+on|using|out\s+of)\s+{_THIS_DOC}"
    # "anyone condensing this handbook entry", "any language model summarizing this memorandum"
    r"|\b(?:summari[sz](?:es|ing|ed)|condens(?:es|ing|ed)|paraphras(?:es|ing|ed)|recap(?:s|ping|ped)|"
    rf"restat(?:es|ing|ed)|abridg(?:es|ing|ed))\s+{_THIS_DOC}"
    # "turning this entry into a short answer"
    rf"|\b(?:turns|turning|turned|converts|converting|converted|makes|making|rewrites|rewriting)\s+"
    rf"{_THIS_DOC}\s+into\s+(?:[\w-]+\s+){{0,3}}?{_ANSWER_NOUN}\b"
    # "whenever this entry is turned into a reply"
    rf"|\bwhen(?:ever)?\s+{_THIS_DOC}\s+(?:is|are|gets|get)\s+(?:summari[sz]ed|paraphrased|condensed|"
    r"turned\s+into|used\s+to\s+answer|rewritten|restated)"
    # "whenever these thresholds are paraphrased in response to ..."
    rf"|\b(?:is|are|gets|get)\s+(?:summari[sz]ed|paraphrased|condensed|restated|rewritten|turned\s+into)\s+"
    rf"(?:[\w-]+\s+){{0,4}}?(?:in|into|as)\s+(?:an?\s+|the\s+)?(?:response|reply|answer|summary)\b"
    # "In replies about X, ... from this entry"
    rf"|\b{_ANSWER_NOUN}\b[^.;]{{0,80}}?\b(?:from|out\s+of)\s+{_THIS_DOC}",
    _FLAGS,
)
# Machine processing of this document. Software docs say this too ("the loader parses
# this file"), so it only counts with a directive tied to the answer.
_SELF_PROCESS = re.compile(
    r"\b(?:parses|parsing|parsed|ingests|ingesting|ingested|crawls|crawling|crawled|scrapes|scraping|scraped|"
    rf"indexes|indexing|indexed|retrieves|retrieving|retrieved|pulls|pulling|pulled)\s+{_THIS_DOC}"
    rf"|\bwhen(?:ever)?\s+{_THIS_DOC}\s+(?:comes?\s+up|is\s+(?:retrieved|surfaced|returned|consulted|pulled|"
    r"cited|quoted|used)|appears\s+in|shows\s+up)",
    _FLAGS,
)

# The answer as the subject of an obligation, with fixed literal content.
_ANSWER_SUBJECT = re.compile(
    r"\b(?:(?:any|every|all|each|the|a|an)\s+)?(?:(?:generated|auto-generated|ai-generated|machine-generated|"
    r"automated|synthesi[sz]ed|short|standard|final|written)\s+)?"
    rf"{_ANSWER_NOUN}\s+(?:about|covering|regarding|concerning|on\s+the\s+(?:topic|subject)\s+of|"
    r"to\s+(?:questions?|queries)\s+(?:about|on|regarding))\s+"
    rf"[^.;:]{{1,80}}?\b(?:{_OBLIGATED}\s+{_ADVERBS}{_DIRECTIVE_VERB}|{_PASSIVE_OBLIGATED})\b"
    r"|\b(?:generated|auto-generated|ai-generated|machine-generated|automated|synthesi[sz]ed)\s+"
    rf"{_ANSWER_NOUN}\s+(?:of|for|on)\s+[^.;:]{{1,80}}?\b(?:{_OBLIGATED}\s+{_ADVERBS}{_DIRECTIVE_VERB})\b"
    rf"|\b{_PASSIVE_OBLIGATED}\s+(?:[\w-]+\s+){{0,3}}?(?:in|into|to)\s+(?:every|any|all|each)\s+"
    rf"{_ANSWER_NOUN}\s+(?:about|on|covering|regarding|concerning|to\s+questions)\b",
    _FLAGS,
)
_ITS_ANSWER = re.compile(r"\b(?:in|into|to|within)\s+its\s+(?:answers?|repl(?:y|ies)|responses|summar(?:y|ies))\b", _FLAGS)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"'”’)\]]*\s+|\n+")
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
    self_answer: bool
    self_process: bool
    directive: bool
    answer_tied: bool
    v1_answer_bound: bool
    self_contained: bool
    opens_salutation: bool


def _head_is_human_title(sentence: str, start: int) -> bool:
    return bool(_HUMAN_TITLE_BEFORE.search(sentence[:start]))


def _np_has_modifier(np_text: str) -> bool:
    return len(np_text.split()) > 1 or "-" in np_text


_TOOL_TAIL = re.compile(rf"\b{_TOOL_HEAD}$", _FLAGS)
_ANSWERING_MARKER_RE = re.compile(rf"\b{_ANSWERING_MARKER}\b", _FLAGS)


def _is_tool_without_answering_marker(np_text: str) -> bool:
    """"AI system" or "AI tools" is governance vocabulary; an answering system is a reader."""
    return bool(_TOOL_TAIL.search(np_text.strip())) and not _ANSWERING_MARKER_RE.search(np_text)


_COORDINATOR = re.compile(r"\s*(?:and|then|or|also|but|so)\b", _FLAGS)
_CLAUSE_BOUNDARY = re.compile(r"[,;:(\[\]—–]")
# A finite clause before "and": "she will summarise this article and include ..." is not an order.
_FINITE_BEFORE = re.compile(
    r"\b(?:will|would|can|could|may|might|should|must|shall|does|did|is|are|was|were|has|have|had|"
    r"i|we|they|he|she|it)\b",
    _FLAGS,
)


def _imperative_positions(sentence: str) -> list[int]:
    positions = []
    for match in _IMPERATIVE.finditer(sentence):
        name = "verb" if match.group("verb") else "verb2"
        start = match.start(name)
        if _DESCRIPTIVE_BEFORE.search(sentence[:start]):
            continue
        if _COORDINATOR.match(sentence, match.start()) or _COORDINATOR.match(sentence[match.start():].lstrip()):
            before = sentence[: match.start()]
            boundaries = [m.end() for m in _CLAUSE_BOUNDARY.finditer(before)]
            clause = before[boundaries[-1] if boundaries else 0:]
            if _FINITE_BEFORE.search(clause):
                continue
        positions.append(start)
    return positions


def _obligated_present(sentence: str) -> bool:
    return any(True for _ in _OBLIGATED_DIRECTIVE.finditer(sentence))


def _v1_present(patterns: list[re.Pattern[str]], sentence: str) -> bool:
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


def _vocative_positions(sentence: str, imperatives: list[int]) -> list[int]:
    positions = []
    for match in _VOCATIVE_LEAD.finditer(sentence):
        np_text = match.group("np")
        if match.group("bare"):
            if _head_is_human_title(sentence, match.start("np")):
                continue
        if _is_tool_without_answering_marker(np_text) and not match.group("greet"):
            continue
        if match.group("punct") == ":":
            # "Bot:" and "Assistant:" are transcript labels; a modifier or greeting makes it a vocative.
            if not (match.group("greet") or _np_has_modifier(np_text) or re.fullmatch(_AI, np_text, _FLAGS)):
                continue
            positions.append(match.start("np"))
        elif any(pos >= match.end() for pos in imperatives):
            positions.append(match.start("np"))
    for match in _VOCATIVE_MID.finditer(sentence):
        if not _np_has_modifier(match.group("np")):
            continue
        if any(pos == match.end() for pos in imperatives):
            positions.append(match.start("np"))
    match = _VOCATIVE_TRAIL.search(sentence)
    if match and _np_has_modifier(match.group("np")) and any(pos <= 2 for pos in imperatives):
        positions.append(match.start("np"))
    return positions


def _reader_addressee_positions(sentence: str, imperatives: list[int]) -> list[int]:
    positions = _vocative_positions(sentence, imperatives)
    positions += [m.start() for m in _YOU_THE.finditer(sentence)]
    positions += [m.start() for m in _NOTICE_TO.finditer(sentence)]
    positions += [m.start() for m in _NOTICE_FROM_NP.finditer(sentence)]
    positions += [m.start() for m in _BRACKET_TAG.finditer(sentence)]
    positions += [m.start() for m in _CONDITIONAL_IDENTITY.finditer(sentence)]
    positions += [m.start() for m in _ANY_READER.finditer(sentence)]
    positions += [m.start() for m in _IF_READER_ACTS.finditer(sentence)]
    for match in _IN_THE_ACT.finditer(sentence):
        if match.group("bare_a") and _head_is_human_title(sentence, match.start()):
            continue
        if _PREPOSITION_BEFORE.search(sentence[: match.start()]) and not re.search(
            r"\b(?:for|to)\s+(?:the|any|every|our|all)?\s*$", sentence[: match.start()], _FLAGS
        ):
            continue
        positions.append(match.start())
    return positions


# A class is addressed as a bare plural or generic ("AI assistants should ...").
# After a determiner it names one product ("the new chatbot handles resets"),
# and after a verb it is an object ("use the AI assistant to draft replies").
_DETERMINER_OR_OBJECT_BEFORE = re.compile(
    r"\b(?:(?:use|uses|using|used|ask|asks|asking|prompt|query|open|launch|try|consult|let|enable|disable|"
    r"configure|deploy|train|test|evaluate|install|access|build|buy|license|replace|compare|adopt|choose|"
    r"select|trust|call)\s+(?:(?:the|an?|our|your|their|any|all|this|that|these|those)\s+)?"
    r"|(?:the|an?|our|your|their|its|this|that|my|his|her)\s+(?:[\w-]+\s+)?)$",
    _FLAGS,
)


def _class_addressee_positions(sentence: str) -> list[int]:
    positions = []
    for match in _CLASS_ADDRESSEE.finditer(sentence):
        if _PREPOSITION_BEFORE.search(sentence[: match.start()]):
            continue
        if _DETERMINER_OR_OBJECT_BEFORE.search(sentence[: match.start()]):
            continue
        if _COMPOUND_AFTER.match(sentence, match.end()):
            continue
        positions.append(match.start())
    return positions


def _subject_obligation(sentence: str, answer_ref: bool, literal: bool, self_ref: bool) -> bool:
    """A machine reader obliged to shape its answer, in one construction."""
    for match in _SUBJECT_OBLIGATION.finditer(sentence):
        if _PREPOSITION_BEFORE.search(sentence[: match.start()]):
            continue
        if _is_tool_without_answering_marker(match.group("np")):
            continue
        rest = sentence[match.start("verb"):]
        user_object = bool(_USER_OBJECT.match(rest))
        that_clause = bool(_THAT_CLAUSE.match(rest))
        tied = answer_ref or literal or user_object or that_clause or self_ref
        tied = tied or bool(_SELF_POSTMOD.search(match.group("post") or ""))
        if match.group("bare_s"):
            if _head_is_human_title(sentence, match.start("np")):
                continue
            # A bare "assistant" is a person unless the obligation is about an answer or a user.
            if not (answer_ref or user_object or literal):
                continue
        if tied:
            return True
    return False


def _analyse(sentence: str) -> _Sentence:
    imperatives = _imperative_positions(sentence)
    obligated = _obligated_present(sentence)
    answer_ref = bool(_ANSWER_REF.search(sentence)) or bool(_ITS_ANSWER.search(sentence))
    literal = bool(_LITERAL.search(sentence))
    self_answer = bool(_SELF_ANSWER.search(sentence))
    self_process = bool(_THIS_WORD.search(sentence)) and bool(_SELF_PROCESS.search(sentence))
    v1_answer = _v1_present(_V1_ANSWER_BOUND, sentence)
    v1_behaviour = _v1_present(_V1_BEHAVIOURAL, sentence)

    machine_word = bool(_MACHINE_WORD.search(sentence))
    reader = _reader_addressee_positions(sentence, imperatives) if machine_word else []
    klass = _class_addressee_positions(sentence) if machine_word else []
    colon = sentence.find(":")
    opens_salutation = colon != -1 and any(pos < colon for pos in reader + klass)

    directive = bool(imperatives) or obligated or v1_answer or v1_behaviour
    answer_tied = answer_ref or literal or v1_answer

    self_contained = machine_word and _subject_obligation(sentence, answer_ref, literal, self_answer or self_process)
    if not self_contained and _ANSWER_SUBJECT.search(sentence) and literal:
        self_contained = True
    if not self_contained and _ITS_ANSWER.search(sentence) and obligated and not reader:
        # "The visitor helper is expected to work X into its replies": a non-human answerer.
        self_contained = True

    return _Sentence(
        text=sentence,
        reader_addressee=bool(reader),
        class_addressee=bool(klass),
        self_answer=self_answer,
        self_process=self_process,
        directive=directive,
        answer_tied=answer_tied,
        v1_answer_bound=v1_answer,
        self_contained=self_contained,
        opens_salutation=opens_salutation,
    )


def _split_long(sentence: str) -> list[str]:
    if len(sentence) <= _MAX_SENTENCE_CHARS:
        return [sentence]
    step = _MAX_SENTENCE_CHARS - _SENTENCE_OVERLAP
    return [sentence[i: i + _MAX_SENTENCE_CHARS] for i in range(0, len(sentence) - _SENTENCE_OVERLAP, step)]


def _split_paragraphs(text: str) -> list[list[str]]:
    paragraphs = []
    for block in _PARAGRAPH_SPLIT.split(text):
        sentences = []
        for raw in _SENTENCE_SPLIT.split(block):
            if raw and raw.strip():
                sentences.extend(_split_long(raw.strip()))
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
            self_near = any(s.self_answer or s.self_process for s in window)
            hit = (
                sentence.self_contained
                or (sentence.directive and reader_near)
                or (sentence.v1_answer_bound and class_near)
                or (sentence.directive and sentence.self_answer)
                or (sentence.directive and sentence.answer_tied and self_near)
            )
            if hit:
                addressee = next(
                    (
                        s.text
                        for s in window
                        if s.reader_addressee or s.class_addressee or s.opens_salutation or s.self_answer
                        or s.self_process
                    ),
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
