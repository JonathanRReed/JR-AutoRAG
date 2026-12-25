import asyncio
import re
import time
from types import SimpleNamespace

import pytest

from app.core.chunking import Chunk
from app.core.contextual_enrichment import ContextualEnricher, EnrichmentConfig, locate_chunks
from app.core.documents import DocumentStore
from app.core.ingest import IngestPipeline


class RecordingProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        return f"summary {self.calls}"


@pytest.mark.asyncio
async def test_enrich_chunks_limits_concurrent_provider_calls() -> None:
    provider = RecordingProvider()
    chunks = [
        Chunk(
            text=f"Chunk {i} has unique text for summarization.",
            index=i,
            start_char=i * 100,
            end_char=i * 100 + 40,
        )
        for i in range(10)
    ]
    enricher = ContextualEnricher(EnrichmentConfig(max_concurrent_enrichments=3))

    enriched = await enricher.enrich_chunks(
        chunks,
        document_text="\n".join(chunk.text for chunk in chunks),
        provider=provider,
    )

    assert [chunk.index for chunk in enriched] == list(range(10))
    assert provider.calls == len(chunks)
    assert provider.max_in_flight <= 3


@pytest.mark.asyncio
async def test_enrich_chunks_coerces_invalid_concurrency_to_one() -> None:
    provider = RecordingProvider()
    chunks = [
        Chunk(
            text=f"Chunk {i} has unique text for summarization.",
            index=i,
            start_char=i * 100,
            end_char=i * 100 + 40,
        )
        for i in range(4)
    ]
    enricher = ContextualEnricher(EnrichmentConfig(max_concurrent_enrichments=0))

    await enricher.enrich_chunks(
        chunks,
        document_text="\n".join(chunk.text for chunk in chunks),
        provider=provider,
    )

    assert provider.max_in_flight == 1


def _essay(number: int, author: str) -> str:
    sentence = f"In paper{number} the author sets out why the several states should agree on one plan of government. "
    paragraphs = "\n\n".join(sentence * 4 for _ in range(5))
    return f"FEDERALIST No. {number}\n\nA General Title\n\nFor the Independent Journal.\n\n{author}\n\nTo the People of the State of New York:\n\n{paragraphs}"


AUTHORS = {1: "HAMILTON", 2: "JAY", 10: "MADISON", 51: "MADISON"}
ESSAYS = "\n\n\n".join(_essay(number, author) for number, author in AUTHORS.items())


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
def test_each_passage_of_a_file_with_many_parts_is_named_after_its_own_part(tmp_path, strategy, line_end) -> None:
    config = SimpleNamespace(retrieval=SimpleNamespace(chunk_size=800, chunking_strategy=strategy, chunk_overlap=100))
    pipeline = IngestPipeline(DocumentStore(tmp_path / "documents.db"), SimpleNamespace(), data_dir=tmp_path)
    pipeline._read_config = lambda: config
    text = ESSAYS.replace("\n", line_end)
    chunks = pipeline._chunk(text)
    passages = pipeline._enrich_chunks(chunks, text, "papers", {"filename": "federalist-papers.txt"})

    assert len(passages) == len(chunks) > 10
    named = set()
    for passage in passages:
        header, body = passage.split("\n---\n", 1)
        counts = {number: len(re.findall(rf"\bpaper{number}\b", body)) for number in AUTHORS}
        number = max(counts, key=counts.get)
        assert f"Section: FEDERALIST No. {number}" in header.splitlines()[1], passage
        assert header.startswith("Document: federalist papers\n"), "the first part must not name the whole file"
        named.add(number)
    assert named == set(AUTHORS)


def test_a_capital_line_under_a_numbered_part_keeps_the_part() -> None:
    starts, titles = ContextualEnricher()._index_headings(ESSAYS)
    assert titles == [
        "FEDERALIST No. 1", "FEDERALIST No. 1 > HAMILTON", "FEDERALIST No. 2",
        "FEDERALIST No. 10", "FEDERALIST No. 10 > MADISON", "FEDERALIST No. 51", "FEDERALIST No. 51 > MADISON",
    ]
    assert [ESSAYS[start:].split("\n", 1)[0] for start in starts][2] == "FEDERALIST No. 2"


@pytest.mark.parametrize("line", ["Chapter 3", "CHAPTER IV", "Article IV. Definitions", "Section 2.1 Notice period", "Exhibit 7: Prices"])
def test_numbered_headings_are_read(line: str) -> None:
    text = f"Some words before it.\n{line}\nThe words under it."
    assert ContextualEnricher()._index_headings(text)[1] == [line]


@pytest.mark.parametrize("text", [
    "The notice period is the one set out in\nSection 3\nof the lease.",
    "The parties agree.\nSection 3 of the lease does not apply to this case.",
    "Prices rose.\nDecember 24\nwas a quiet day.",
    "See the table.\nPage 12",
])
def test_ordinary_lines_with_a_number_are_not_headings(text: str) -> None:
    assert ContextualEnricher()._index_headings(text)[1] == []


def test_a_document_with_one_numbered_part_keeps_its_first_line_as_title() -> None:
    enricher = ContextualEnricher()
    assert enricher.extract_document_title("Chapter 3\n\nThe harbour in winter.", "scan-0042.txt") == "Chapter 3"
    assert enricher.extract_document_title("Lease\n\nSection 1\n\nRent.\n\nSection 2\n\nNotice.", "scan-0042.txt") == "Lease"


def test_a_passage_that_is_not_in_the_document_gets_no_section() -> None:
    text = "Chapter 1\n\nOne two three.\n\nChapter 2\n\nOne two three.\n\nFour five."
    places = locate_chunks(text, ["One  two\nthree.", "One two three.", "Written by nobody.", "[PAGE_BREAK]\n\nFour five."])
    assert [place and text[slice(*place)] for place in places] == ["One two three.", "One two three.", None, "Four five."]
    assert places[1][0] > places[0][1], "the same words a second time are the second place"
    headings = ContextualEnricher()._index_headings(text)
    names = [ContextualEnricher.extract_section_header(*(place or (-1, -1)), headings) for place in places]
    assert names == ["Chapter 1", "Chapter 2", "", "Chapter 2"]


def test_locate_chunks_skips_copy_inside_previous_chunk_when_later_copy_exists() -> None:
    text = "Chapter 1\n\nAlpha beta gamma delta.\n\nChapter 2\n\nbeta gamma\n\nChapter 3\n\nEpsilon."
    places = locate_chunks(text, ["Alpha beta gamma delta.", "beta gamma"])
    assert places[0] is not None and places[1] is not None
    assert places[1][0] > places[0][1], "should match the later copy in Chapter 2, not inside chunk 0"
    assert text[slice(*places[1])] == "beta gamma"

    # Also when the copy inside the previous chunk appears twice inside it, still find the copy after it.
    repeated = "Chapter 1\n\nfoo bar foo.\n\nChapter 2\n\nfoo.\n"
    rep_places = locate_chunks(repeated, ["foo bar foo.", "foo"])
    assert rep_places[0] is not None and rep_places[1] is not None
    assert rep_places[1][0] > rep_places[0][1]

    # When no later copy exists, fall back to the copy inside the previous chunk.
    only_once = "Chapter 1\n\nAlpha beta gamma delta.\n\nChapter 2\n\nEpsilon."
    fallback = locate_chunks(only_once, ["Alpha beta gamma delta.", "beta gamma"])
    assert fallback[0] is not None and fallback[1] is not None
    assert fallback[0][0] <= fallback[1][0] and fallback[1][1] <= fallback[0][1]
    assert only_once[slice(*fallback[1])] == "beta gamma"


def test_locate_chunks_bounds_search_for_many_missing_chunks_in_large_text() -> None:
    # 5 MB document with 5,000 missing chunks must finish well under 2 seconds.
    unit = "The quick brown fox jumps over the lazy dog. "
    big_text = (unit * (5_000_000 // len(unit) + 1))[:5_000_000]
    missing_chunks = [f"The quick brown fox jumps #{i}!" for i in range(5_000)]

    started = time.perf_counter()
    places = locate_chunks(big_text, missing_chunks)
    elapsed = time.perf_counter() - started

    assert places == [None] * 5_000
    assert elapsed < 2.0, f"5,000 missing chunks in 5 MB took {elapsed:.2f}s"

    # The same with chunks of the usual size, which widen the search most.
    long_chunks = [f"A paragraph from another file, item {i}. ".ljust(800, "x") for i in range(5_000)]
    started = time.perf_counter()
    assert locate_chunks(big_text, long_chunks) == [None] * 5_000
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"5,000 missing chunks of 800 characters took {elapsed:.2f}s"

    # A chunk beyond 200,000 characters ahead with no missed chunks is not found,
    # while missed chunks widen the lookahead by twice their length.
    filler = "x " * 120_000  # 120,000 packed chars
    far_text = f"Start here.\n\n{filler}{filler}\n\nTarget phrase."
    assert locate_chunks(far_text, ["Start here.", "Target phrase."])[1] is None
    # Missing chunk of 30,000 packed chars widens lookahead by 60,000 (total 260,000 > 240,000).
    missed = "m" * 30_000
    found = locate_chunks(far_text, ["Start here.", missed, "Target phrase."])
    assert found[2] is not None and far_text[slice(*found[2])] == "Target phrase."


def test_fixed_chunker_overlap_does_not_split_page_break_marker(tmp_path) -> None:
    config = SimpleNamespace(retrieval=SimpleNamespace(chunk_size=240, chunking_strategy="fixed", chunk_overlap=30))
    pipeline = IngestPipeline(DocumentStore(tmp_path / "documents.db"), SimpleNamespace(), data_dir=tmp_path)
    pipeline._read_config = lambda: config

    # Place a form feed so the 30-char overlap lands in the middle of "[PAGE_BREAK]"
    # (23 chars of after_break + 2 chars of "\n\n" = 25 chars after the marker).
    page_one = "Alpha word. " * 15  # 180 chars
    after_break = "Tail words on page two."  # 23 chars
    next_page = "Beta word. " * 20
    for text in (
        f"Chapter 1\n\n{page_one}\f{after_break}\n\n{next_page}",
        f"Chapter 1\n\n{page_one}\f{after_break}\n\nNEXT SECTION\n\n{'Beta word. ' * 10}",
    ):
        chunks = pipeline._chunk(text)
        assert len(chunks) >= 2
        for chunk in chunks:
            # Remove valid whole markers; no fragment of [PAGE_BREAK] may remain.
            cleaned = chunk.replace("[PAGE_BREAK]", "")
            assert "PAGE_BREAK" not in cleaned
            assert "BREAK]" not in cleaned
            assert "[PAGE_" not in cleaned
            assert not cleaned.startswith("]")
        # Every chunk must still be locatable in the original document text.
        places = locate_chunks(text, chunks)
        assert all(place is not None for place in places), (chunks, places)


def test_running_page_header_repeating_current_part_preserves_subsection() -> None:
    text = (
        "FEDERALIST No. 51\n\n"
        "MADISON\n\n"
        "First page paragraph under Madison.\n\n"
        "FEDERALIST No. 51\n\n"
        "Second page paragraph still under Madison.\n\n"
        "FEDERALIST No. 52\n\n"
        "New essay paragraph."
    )
    enricher = ContextualEnricher()
    headings = enricher._index_headings(text)
    assert headings[1] == [
        "FEDERALIST No. 51",
        "FEDERALIST No. 51 > MADISON",
        "FEDERALIST No. 52",
    ]
    second_pos = text.index("Second page paragraph")
    assert enricher.extract_section_header(second_pos, second_pos + 30, headings) == "FEDERALIST No. 51 > MADISON"

    # Also works when the repeated numbered heading is all caps (matches both rules).
    caps_text = "CHAPTER IV\n\nMETHODS\n\nPage one.\n\nCHAPTER IV\n\nPage two."
    caps_headings = enricher._index_headings(caps_text)
    assert caps_headings[1] == ["CHAPTER IV", "CHAPTER IV > METHODS"]


def test_capitals_rule_stays_on_one_line_and_matches_windows_and_unix() -> None:
    enricher = ContextualEnricher()
    unix_titles = enricher._index_headings(ESSAYS)[1]
    windows_titles = enricher._index_headings(ESSAYS.replace("\n", "\r\n"))[1]
    assert windows_titles == unix_titles

    # Short capital lines separated by blank lines must not join across lines.
    short_lines = "JAY\n\n\nBody text.\n\nAB\n\nCD\n\nBody."
    assert enricher._index_headings(short_lines)[1] == []
    assert enricher._index_headings(short_lines.replace("\n", "\r\n"))[1] == []

    # Trailing spaces must not pad a short word to six characters, while tabs inside work.
    assert enricher._index_headings("TITLE   \nBody.")[1] == []
    assert enricher._index_headings("PART\tALPHA\r\nBody.")[1] == ["PART ALPHA"]


@pytest.mark.asyncio
async def test_enrich_chunk_indexes_headings_when_headings_omitted() -> None:
    doc = "Chapter 1\n\nIntro words.\n\nChapter 2\n\nTarget words here."
    start = doc.index("Target words here.")
    chunk = Chunk(text="Target words here.", index=0, start_char=start, end_char=start + len("Target words here."))
    enricher = ContextualEnricher(EnrichmentConfig(use_llm_for_summary=False))

    enriched = await enricher.enrich_chunk(chunk, 0, [chunk], doc, document_title="Guide")
    assert enriched.context.section_header == "Chapter 2"
    assert "Section: Chapter 2" in enriched.enriched_text


def test_table_of_contents_run_of_three_or_more_numbered_headings_is_ignored() -> None:
    enricher = ContextualEnricher()
    toc_with_leaders = (
        "Contents\n\n"
        "Chapter 1. Introduction ............ 3\n"
        "Chapter 2. Methods ................. 12\n"
        "Chapter 3. Results ................. 28\n\n"
        "Preface text before the main chapters.\n\n"
        "Chapter 1. Introduction\n\n"
        "First chapter body.\n\n"
        "Chapter 2. Methods\n\n"
        "Second chapter body."
    )
    assert enricher._index_headings(toc_with_leaders)[1] == [
        "Chapter 1. Introduction",
        "Chapter 2. Methods",
    ]

    # Page numbers and dot leaders on separate lines between headings also count as a TOC run.
    toc_split_lines = (
        "Chapter 1. Preface\n"
        "iv\n"
        "Chapter 2. Overview\n"
        ". . . . . 1\n"
        "Chapter 3. Details\n"
        "12\n\n"
        "Introductory note.\n\n"
        "Chapter 1. Preface\n\n"
        "Real preface text."
    )
    assert enricher._index_headings(toc_split_lines)[1] == ["Chapter 1. Preface"]

    # Two consecutive headings (e.g. part + chapter) are kept, not a TOC.
    two_nested = "Part I\nChapter 1\nBody text starts here."
    assert enricher._index_headings(two_nested)[1] == ["Part I", "Chapter 1"]


CONTENTS = "Chapter 1. Intro ........ 1\nChapter 2. Methods ...... 12\nChapter 3. Results ...... 28\n\n"


LAW = "Title I. Government\nArticle I. Legislative Power\nSection 1. Vesting\nText.\nArticle II. Executive\nSection 1. President\nText."


@pytest.mark.parametrize(("text", "headings"), [
    # Three levels that open together are not a contents list, also when a page header repeats the first.
    (LAW, ["Title I. Government", "Article I. Legislative Power", "Section 1. Vesting", "Article II. Executive", "Section 1. President"]),
    ("Article I. Power\nSection 2. House\nText.\n\nArticle I. Power\nMore text.", ["Article I. Power", "Section 2. House"]),
    ("# Part I\n## Chapter 1\n### Section 1.1\n\nBody.", ["Part I", "Chapter 1", "Section 1.1"]),
    ("Chapter 1. Dawn\n\nChapter 2. Noon\n\nChapter 3. Dusk\n\nThe sun set.", ["Chapter 1. Dawn", "Chapter 2. Noon", "Chapter 3. Dusk"]),
    # A PDF page that begins with a heading.
    ("Chapter 1\n\nOne.\n\fChapter 2\n\nTwo.\n\fMETHODS\n\nThree.\n\f# Appendix\n\nFour.", ["Chapter 1", "Chapter 2", "Chapter 2 > METHODS", "Appendix"]),
    # The chapter named again at the top of its later pages, with a page number or without its title.
    ("Chapter 1. Field Work\n\nText.\n\nChapter 1 - 2\n\nText.\n\nChapter 1\n\nMore.", ["Chapter 1. Field Work"]),
    # The same, with the title on a line of its own under the chapter.
    (
        "Chapter 2\nMethods\n\nSection 1. Data\n\nText.\n" + "".join(f"\fCHAPTER 2. METHODS {page}\n\nMore.\n" for page in (13, 14)),
        ["Chapter 2", "Section 1. Data"],
    ),
    # Contents with one space before the page number.
    (
        "Chapter 1 Introduction 1\n1.1 Background 2\nChapter 2 Results 28\n\nThis abstract sums it up.\n\n"
        "Chapter 1\n\nText.\n\nChapter 2\n\nText.",
        ["Chapter 1", "Chapter 2"],
    ),
    # Nothing shows that this number is a page.
    ("Chapter 5. The Crisis of 1929\n\nPrices fell.", ["Chapter 5. The Crisis of 1929"]),
    # A year is not a page number only because the same part also stands there without a title.
    (
        "Contents\nChapter 5\nChapter 6\n\nPreface.\n\nChapter 5. The Crisis of 1929\n\nText.\n\nChapter 6. After 1945\n\nText.",
        ["Chapter 5. The Crisis of 1929", "Chapter 6. After 1945"],
    ),
    # Contents lined up with spaces, and one of only two chapters.
    ("Chapter 1. Intro    1\n1.1 Background    2\nChapter 2. Results    28\n\nAbstract\n\nChapter 1. Intro\nBody.", ["Chapter 1. Intro"]),
    ("Chapter 1. Intro\nChapter 2. End\n\nPreface\n\nChapter 1. Intro\nBody.", ["Chapter 1. Intro"]),
    ("Chapter XLIX\n\nA.\n\nChapter L\n\nB.", ["Chapter XLIX", "Chapter L"]),
    # The first chapter follows the contents with nothing in between.
    (CONTENTS + "Chapter 1. Intro\n\nBody.\n\nChapter 2. Methods\n\nBody.", ["Chapter 1. Intro", "Chapter 2. Methods"]),
    ("Chapter 1\nSection 1\nSection 2\nChapter 2\nSection 1\nSection 2\n\nPreface.\n\nChapter 1\n\nBody.", ["Chapter 1"]),
    # A line that failed as a numbered heading does not come back as a line of capitals.
    ("ARTICLE I\nARTICLE II\nARTICLE III\n\nThis agreement.\n\nARTICLE I\n\nTerms.", ["ARTICLE I"]),
    ("The parties agree that nothing in\nSECTION I\nof this agreement limits liability.", []),
    ("CHAPTER A\n\nBody.", []),
    # A contents line without a title, and a one-off number before two real headings.
    ("Chapter 1. Intro ... 3\nChapter 2 ....... 12\nChapter 3. Results ... 28\n\nNote.\n\nChapter 1. Intro\n\nBody.", ["Chapter 1. Intro"]),
    ("Contract No. 42\nArticle 1. Definitions\nSection 1.1. General\n\nToday.", ["Article 1. Definitions", "Section 1.1. General"]),
    # A "#" with nothing after it.
    ("Chapter 1\n\nIntro\n# \nBody.", ["Chapter 1"]),
    ("Chapter 1\n\nIntro\n#  \nBody.", ["Chapter 1"]),
    ("# Contract No. 42\n\nBody.", ["Contract No. 42"]),
])
def test_what_only_looks_like_a_heading_is_left_out(text: str, headings: list[str]) -> None:
    enricher = ContextualEnricher()
    assert enricher._index_headings(text)[1] == headings
    assert enricher._index_headings(text.replace("\n", "\r\n"))[1] == headings


@pytest.mark.parametrize("line", ["Paper LLM: A Survey", "Section LLC", "Module XML: Parsing", "Chapter ID", "Article CIVIL"])
def test_letters_that_are_no_roman_number_are_not_headings(line: str) -> None:
    assert ContextualEnricher()._index_headings(f"{line}\n\nBody.")[1] == []


@pytest.mark.parametrize(("text", "title"), [
    ("Chapter 1: Intro   \n\nThe harbour in winter.", "Chapter 1: Intro"),
    ("Chapter 1\n\nPage 1.\n\nCHAPTER 1\n\nPage 2.", "Chapter 1"),
    ("FEDERALIST  No. 1\n\nBody.\n\nFEDERALIST No. 2\n\nBody.", "harbour notes"),
    ("Intro\r\n# \r\n# Real Title\r\n\r\nBody.", "Real Title"),
])
def test_the_title_ignores_spacing_and_capitals(text: str, title: str) -> None:
    assert ContextualEnricher().extract_document_title(text, "harbour-notes.txt") == title


def test_a_short_passage_does_not_pull_the_next_one_back() -> None:
    text = "Chapter 1\n\nAlpha beta gamma delta.\n\nChapter 2\n\nbeta\n\nChapter 3\n\nEnd."
    places = locate_chunks(text, ["Alpha beta gamma delta.", "Alpha", "beta"])
    assert places[2] is not None and places[2][0] == text.rindex("beta")


def test_numbered_heading_refinements() -> None:
    enricher = ContextualEnricher()

    # Require a space before the number.
    for no_space in ["Chapter3", "PartI", "Section2.1", "FEDERALIST No.51\n\nBody.\n\nFEDERALIST No.52"]:
        assert enricher._index_headings(no_space)[1] == [], no_space

    # Allow titles up to 160 characters (and reject over 160).
    long_title = "Chapter 1. " + ("A" + " word" * 30)  # subtitle = 151 chars
    assert enricher._index_headings(f"{long_title}\n\nBody.")[1] == [long_title]
    too_long = "Chapter 1. " + ("A" + " word" * 35)  # subtitle = 176 chars
    assert enricher._index_headings(f"{too_long}\n\nBody.")[1] == []

    # Not a heading when the next line follows directly and starts with a small letter.
    assert enricher._index_headings("Chapter 3\ncontinues the earlier point.")[1] == []
    assert enricher._index_headings("Chapter 3\r\n  continues on Windows.")[1] == []
    # A blank line before lowercase text means the next line does not follow directly.
    assert enricher._index_headings("Chapter 3\n\ncontinues after a blank line.")[1] == ["Chapter 3"]

    # Not a heading when the title is a sentence (ends with a full stop and has > 4 words).
    assert enricher._index_headings("Section 3. The tenant shall pay rent monthly.\n\nMore.")[1] == []
    assert enricher._index_headings("Section 3. Scope of this lease.\n\nMore.")[1] == ["Section 3. Scope of this lease."]
    assert enricher._index_headings("Section 3. Long title without a trailing full stop\n\nMore.")[1] == [
        "Section 3. Long title without a trailing full stop"
    ]

    # Single capital letters count for Appendix, Annex, Part, Exhibit and Schedule
    # when a colon, dash, full stop or line end follows.
    for heading in [
        "Appendix A",
        "Appendix B: Glossary",
        "Annex C - Specifications",
        "Part D. Summary",
        "Exhibit E — Floor Plan",
        "Schedule F:",
    ]:
        assert enricher._index_headings(f"{heading}\n\nBody text.")[1] == [heading], heading
    for not_heading in [
        "Appendix A Overview",
        "Part B Summary",
        "Chapter A",
        "Chapter A: Intro",
        "Section B. Scope",
    ]:
        assert enricher._index_headings(f"{not_heading}\n\nBody text.")[1] == [], not_heading

    # A short line without a full stop before it (under 40 characters) doesn't stop a heading,
    # whereas a long wrapped line (40+ chars without sentence end) still stops it.
    assert enricher._index_headings("Annual Report 2026\nChapter 1. Overview\nBody.")[1] == ["Chapter 1. Overview"]
    long_before = "This wrapped prose line is longer than forty characters and continues"
    assert enricher._index_headings(f"{long_before}\nChapter 1. Overview\nBody.")[1] == []

    # General form "X No. 5" counts only when the document has at least two different numbers with the same X.
    assert enricher._index_headings("Invoice No. 42\n\nTotal due: $100.")[1] == []
    assert enricher._index_headings("Invoice No. 42\n\nPage 1.\n\nInvoice No. 42\n\nPage 2.")[1] == []
    assert enricher._index_headings("Box No. 5\n\nFiles.\n\nInvoice No. 6\n\nTotal.")[1] == []
    assert enricher._index_headings("Box No. 5\n\nFiles.\n\nBox No. 6\n\nMore files.")[1] == [
        "Box No. 5",
        "Box No. 6",
    ]


@pytest.mark.parametrize("text", [
    "Chapter 1\n" + ("A " + "." * 200 + "!\n") * 24_000 + "Chapter 2\nBody.",
    "Chapter 1\nA " + "." * 100_000 + "!\nChapter 2\nBody.",
    "Chapter 1\n" + "." * 100_000 + "a\n\nChapter 2\nBody.",
], ids=["many dotted lines", "one long dotted line", "one long dotted word"])
def test_long_rows_of_dots_do_not_hold_up_reading(text: str) -> None:
    started = time.perf_counter()
    assert ContextualEnricher()._index_headings(text)[1] == ["Chapter 1", "Chapter 2"]
    assert time.perf_counter() - started < 3  # About 0.2 s now, 12 s and more before.
