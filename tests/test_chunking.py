import pytest

from rageval.chunking import Document, chunk_corpus, fixed, sections, sentences
from rageval.text import split_sentences, tokens

DOC = Document(
    "x.md",
    "# Título\n\n## Primeira\n\nFrase um aqui. Frase dois ali. Frase três lá.\n\n"
    "## Segunda\n\nOutra frase longa sobre regas. Mais uma sobre ferramentas.\n",
)


def test_tokens_remove_accents_stopwords_and_stem():
    assert tokens("As Ferramentas elétricas são do galpão") == ["ferra", "eletr", "galpa"]


def test_tokens_keep_numbers_with_decimal():
    assert "1,5" in tokens("canteiro de 2 metros por 1,5 metro")


def test_split_sentences_ignores_headings():
    assert split_sentences("# T\nA b. C d.") == ["A b.", "C d."]


def test_fixed_respects_size_and_covers_all_words():
    chunks = fixed(DOC, size=30)
    assert all(len(c) <= 30 for c in chunks)
    body_words = " ".join(chunks).split()
    assert body_words == [w for ln in DOC.text.splitlines() if ln and not ln.startswith("#") for w in ln.split()]


def test_fixed_overlap_repeats_words():
    plain = fixed(DOC, size=40)
    overlapped = fixed(DOC, size=40, overlap=15)
    assert len(overlapped) > len(plain)
    assert overlapped[0].split()[-1] in overlapped[1].split()


def test_fixed_rejects_bad_params():
    with pytest.raises(ValueError):
        fixed(DOC, size=10, overlap=10)


def test_sentences_sliding_window():
    chunks = sentences(DOC, window=2, stride=1)
    assert chunks[0] == "Frase um aqui. Frase dois ali."
    assert chunks[1] == "Frase dois ali. Frase três lá."
    assert chunks[-1].endswith("Mais uma sobre ferramentas.")


def test_sections_prefix_title_and_split_long():
    chunks = sections(DOC)
    assert chunks == [
        "Primeira. Frase um aqui. Frase dois ali. Frase três lá.",
        "Segunda. Outra frase longa sobre regas. Mais uma sobre ferramentas.",
    ]
    small = sections(DOC, max_chars=35)
    assert len(small) > 2
    assert all(c.startswith(("Primeira.", "Segunda.")) for c in small)


def test_chunk_corpus_ids_and_unknown_kind():
    chunks = chunk_corpus([DOC], "sections")
    assert [c.chunk_id for c in chunks] == ["x.md#0", "x.md#1"]
    with pytest.raises(ValueError):
        chunk_corpus([DOC], "magico")
