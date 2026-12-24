import asyncio
import re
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
