"""Every quoted chunk must be an exact slice of its indexed source text."""

import tracemalloc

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


def test_sentences_that_end_in_a_single_letter_do_not_grow_into_one_long_chunk():
    grades = " ".join(f"The students in group {i} all passed with grade A. Their teacher was pleased" for i in range(60))
    names = " ".join(f"Smith{i} J. Jones{i} K. Brown{i} L." for i in range(200))
    for text in (grades, names):
        for size in (250, 400):
            chunks = get_chunker("semantic", target_size=size).chunk(text)
            assert max(len(chunk.text) for chunk in chunks) < 1.5 * size
            assert sum(len(chunk.text) for chunk in chunks) < 1.6 * len(text)
            assert all(text[chunk.start_char:chunk.end_char] == chunk.text for chunk in chunks)


def test_recursive_default_and_explicit_small_nonoverlapping_sizes_are_valid():
    from app.core.chunking import RecursiveChunker

    assert RecursiveChunker().chunk("0123456789" * 100)
    chunks = RecursiveChunker(target_size=10, overlap=0).chunk("0123456789" * 10)
    assert len(chunks) == 10
    assert "".join(chunk.text for chunk in chunks) == "0123456789" * 10


LIST_WITHOUT_FULL_STOPS = "\n".join(f"{n}) the tenant keeps door {n} and window {n} in good repair" for n in range(1, 200))


@pytest.mark.parametrize("strategy", ["fixed", "semantic"])
@pytest.mark.parametrize("text", [LIST_WITHOUT_FULL_STOPS, LIST_WITHOUT_FULL_STOPS.replace("\n", " "), "東京都の港" * 2000])
def test_a_text_without_full_stops_is_still_cut(strategy, text):
    """A search model refuses a passage of 21,000 letters, or reads only its beginning."""
    chunks = get_chunker(strategy, target_size=400).chunk(text)

    # Pieces of up to four passage lengths. With semantic cutting a passage begins with the last piece of the one before.
    assert max(len(chunk.text) for chunk in chunks) <= 4 * 400 * (2 if strategy == "semantic" else 1) + 1
    covered = {i for chunk in chunks for i in range(chunk.start_char, chunk.end_char)}
    assert not "".join(letter for i, letter in enumerate(text) if i not in covered).strip()


def test_a_list_is_cut_between_its_lines():
    lines = LIST_WITHOUT_FULL_STOPS.split("\n")
    for chunk in get_chunker("semantic", target_size=400).chunk(LIST_WITHOUT_FULL_STOPS):
        assert set(chunk.text.split("\n")) <= set(lines)


def test_a_sentence_a_little_over_the_length_stays_whole():
    sentence = "The harbour master writes down " + "every boat and " * 35 + "its owner."
    text = f"The day begins at six. {sentence} The day ends at ten."

    assert 400 < len(sentence) < 800
    assert any(sentence in chunk.text for chunk in get_chunker("semantic", target_size=400).chunk(text))


@pytest.mark.parametrize("text", [
    "Порт открывается в шесть. Плата составляет 130 евро. ",
    "Το λιμάνι ανοίγει στις έξι. Το τέλος είναι 130 ευρώ. ",
    "Élodie ouvre le port. Écrivez à la capitainerie. ",
    "El puerto abre a las seis. ¿Cuánto cuesta? ",
    "يفتح الميناء في الساعة السادسة. الرسم هو 130 يورو. ",
    "बंदरगाह छह बजे खुलता है। शुल्क 130 यूरो है। ",
    "港口六点开放。停泊费为一百三十欧元。",
    "港は六時に開きます。「料金は百三十ユーロです。」",
])
def test_sentences_end_in_every_alphabet(text):
    """Only a Latin capital used to start a sentence, so a whole Russian or Chinese document was one passage."""
    chunks = get_chunker("semantic", target_size=400).chunk(text * 60)

    assert len(chunks) >= 3
    assert max(len(chunk.text) for chunk in chunks) <= 400
    assert {chunk.text[-1] for chunk in chunks} <= set(".?।。」")


def test_a_full_stop_before_a_small_letter_does_not_end_a_sentence():
    text = "See approx. twelve boats, т. е. all of them. " * 20
    assert not any(chunk.text.startswith(("twelve", "е.")) for chunk in get_chunker("semantic", target_size=200).chunk(text))


@pytest.mark.parametrize("strategy", ["fixed", "semantic", "recursive", "late"])
@pytest.mark.parametrize("unit", ["\u3002A", "A. ", "a ", "a\n\n"])
def test_a_text_of_tiny_sentences_takes_little_memory(strategy, unit):
    text = unit * (300_000 // len(unit))
    chunker = get_chunker(strategy, target_size=800, overlap=0)
    tracemalloc.start()
    try:
        chunks = chunker.chunk(text)
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(chunks) > 50
    assert most < 8 * len(text)  # A list of every sentence takes 60 to 120 bytes a letter.
