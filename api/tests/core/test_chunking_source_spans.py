"""Every quoted chunk must be an exact slice of its indexed source text."""

import pytest

from app.core.chunking import get_chunker


@pytest.mark.parametrize("strategy", ["fixed", "semantic", "recursive", "late"])
@pytest.mark.parametrize("text", [
    "Alpha paragraph.\n\nBeta paragraph.\n\nGamma paragraph.",
    "  First sentence.\nSecond sentence.  Third sentence.  ",
    "Repeated paragraph.\n\nRepeated paragraph.\n\nLast paragraph.",
    "Header\r\n\r\nA paragraph with café and 東京.\r\nAnother line.",
    "abcdefghij" * 10,
    "\n\t  ",
    "",
])
def test_chunk_text_and_offsets_round_trip_to_source(strategy, text):
    chunks = get_chunker(strategy, target_size=24, overlap=0).chunk(text)

    for chunk in chunks:
        assert 0 <= chunk.start_char <= chunk.end_char <= len(text)
        assert text[chunk.start_char:chunk.end_char] == chunk.text
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("strategy", ["recursive", "late"])
def test_long_separator_free_text_is_bounded_without_duplicates(strategy):
    text = "0123456789" * 20
    chunks = get_chunker(strategy, target_size=24, overlap=0).chunk(text)

    assert all(len(chunk.text) <= 24 for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(previous.end_char == current.start_char for previous, current in zip(chunks, chunks[1:]))


@pytest.mark.parametrize("strategy", ["recursive", "late"])
def test_recursive_splitting_preserves_all_non_whitespace_characters(strategy):
    text = "First sentence.\nSecond sentence. Third sentence.\n\n" + "X" * 65
    chunks = get_chunker(strategy, target_size=20, overlap=0).chunk(text)

    assert "".join("".join(chunk.text.split()) for chunk in chunks) == "".join(text.split())
    assert all(a.end_char <= b.start_char for a, b in zip(chunks, chunks[1:]))


@pytest.mark.parametrize("strategy", ["recursive", "late"])
def test_repeated_text_offsets_remain_monotonic(strategy):
    text = "echo echo echo\n\necho echo echo\n\necho echo echo"
    chunks = get_chunker(strategy, target_size=15, overlap=0).chunk(text)

    assert len(chunks) == 3
    assert all(a.end_char <= b.start_char for a, b in zip(chunks, chunks[1:]))
    assert [text[c.start_char:c.end_char] for c in chunks] == ["echo echo echo"] * 3


def test_hard_split_overlap_does_not_add_a_contained_tail():
    text = "abcdefghijklmnopqr"
    chunks = get_chunker("recursive", target_size=10, overlap=2).chunk(text)
    assert [(chunk.start_char, chunk.end_char) for chunk in chunks] == [(0, 10), (8, 18)]


def test_trimming_whitespace_does_not_create_a_contained_overlap_chunk():
    text = "abcdefghij" + "\t" * 5 + "klmnopqrstuvwxyz"
    chunks = get_chunker("recursive", target_size=10, overlap=5).chunk(text)
    assert all(not (previous.start_char <= current.start_char
                    and current.end_char <= previous.end_char)
               for previous, current in zip(chunks, chunks[1:]))
    covered = {offset for chunk in chunks for offset in range(chunk.start_char, chunk.end_char)}
    assert all(offset in covered for offset, char in enumerate(text) if not char.isspace())


@pytest.mark.parametrize("strategy", ["fixed", "semantic", "recursive", "late"])
@pytest.mark.parametrize("size", [0])
def test_nonpositive_chunk_size_is_rejected_instead_of_losing_source(strategy, size):
    with pytest.raises(ValueError, match="positive"):
        get_chunker(strategy, target_size=size).chunk("Useful source evidence.")


@pytest.mark.parametrize("size, overlap", [(10, 10), (10, -1)])
def test_recursive_invalid_overlap_is_rejected(size, overlap):
    from app.core.chunking import RecursiveChunker

    with pytest.raises(ValueError, match="overlap"):
        RecursiveChunker(target_size=size, overlap=overlap)


@pytest.mark.parametrize("size, overlap", [(10, 10)])
def test_public_recursive_config_rejects_invalid_overlap(size, overlap):
    from pydantic import ValidationError
    from app.schemas.config import RetrievalDefaults

    with pytest.raises(ValidationError, match="chunk_overlap"):
        RetrievalDefaults(chunking_strategy="recursive", chunk_size=size, chunk_overlap=overlap)


def test_semantic_chunker_does_not_split_initials_or_abbreviations_and_breaks_at_references():
    text = (
        "[3] A. Smith and B. Jones, \"Harbour Tides,\" Journal of Ports, Vol. 12, No. 3, 2020, pp. 10-18. "
        "[http://example.org/3](http://example.org/3)\n\n"
        "[4] N. McKeown, T. Anderson, H. Balakrishnan, G. Parulkar, L. Peterson, J. Rexford, and S. Shenker, "
        "\"OpenFlow,\" Vol. 38, No. 2, pp. 69-74. "
        "[http://example.org/4](http://example.org/4) "
        "[5] F. J. Del Gomez and M. R. Palacin, \"Storage Systems,\" Journal of Energy, 2021."
    )
    chunks = get_chunker("semantic", target_size=220, overlap=0).chunk(text)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert text[chunk.start_char:chunk.end_char] == chunk.text
    # Reference [4] is kept intact without cutting after "J." or "Vol." or "No."
    assert any(
        "[4] N. McKeown, T. Anderson, H. Balakrishnan, G. Parulkar, L. Peterson, J. Rexford" in c.text
        and "Vol. 38, No. 2, pp. 69-74." in c.text
        for c in chunks
    )
    # Reference [5] starts cleanly after the markdown link without cutting after "F. J." or "M. R."
    assert any("[5] F. J. Del Gomez and M. R. Palacin" in c.text for c in chunks)


def test_sentences_that_end_in_a_single_letter_do_not_grow_into_one_long_chunk():
    grades = " ".join(f"The students in group {i} all passed with grade A. Their teacher was pleased" for i in range(60))
    names = " ".join(f"Smith{i} J. Jones{i} K. Brown{i} L." for i in range(200))
    for text in (grades, names):
        for size in (250, 400):
            chunks = get_chunker("semantic", target_size=size).chunk(text)
            assert max(len(chunk.text) for chunk in chunks) < 1.5 * size
            assert sum(len(chunk.text) for chunk in chunks) < 1.6 * len(text)
            assert all(text[chunk.start_char:chunk.end_char] == chunk.text for chunk in chunks)


def test_no_and_p_are_short_for_something_only_in_front_of_a_number():
    split = get_chunker("semantic")._split_sentences
    assert split("Is it open? No. The pier is shut.") == ["Is it open?", "No.", "The pier is shut."]
    assert split("See No. 5 and p. 12. It is shut.") == ["See No. 5 and p. 12.", "It is shut."]


def test_recursive_default_and_explicit_small_nonoverlapping_sizes_are_valid():
    from app.core.chunking import RecursiveChunker

    assert RecursiveChunker().chunk("0123456789" * 100)
    chunks = RecursiveChunker(target_size=10, overlap=0).chunk("0123456789" * 10)
    assert len(chunks) == 10
    assert "".join(chunk.text for chunk in chunks) == "0123456789" * 10
