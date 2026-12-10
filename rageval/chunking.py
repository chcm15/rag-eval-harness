"""Estratégias de chunking comparadas pelo harness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .text import split_sentences


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def load_corpus(folder: Path) -> list[Document]:
    files = sorted(folder.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"nenhum .md em {folder}")
    return [Document(f.name, f.read_text(encoding="utf-8")) for f in files]


def _body(text: str) -> str:
    """Texto sem as linhas de título, em um parágrafo por linha."""
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln and not ln.startswith("#"))


def fixed(doc: Document, size: int, overlap: int = 0) -> list[str]:
    """Janelas de até `size` caracteres, cortadas em espaço, com sobreposição."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size > 0 e 0 <= overlap < size")
    words = _body(doc.text).split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        length, end = 0, start
        while end < len(words) and length + len(words[end]) + (1 if end > start else 0) <= size:
            length += len(words[end]) + (1 if end > start else 0)
            end += 1
        end = max(end, start + 1)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        # Recua palavras até cobrir `overlap` caracteres.
        back, covered = end, 0
        while back > start + 1 and covered < overlap:
            back -= 1
            covered += len(words[back]) + 1
        start = back if overlap else end
    return chunks


def sentences(doc: Document, window: int, stride: int | None = None) -> list[str]:
    """Janelas deslizantes de `window` frases."""
    stride = stride or window
    if window <= 0 or stride <= 0:
        raise ValueError("window e stride precisam ser positivos")
    sents = split_sentences(doc.text)
    out: list[str] = []
    for start in range(0, len(sents), stride):
        out.append(" ".join(sents[start : start + window]))
        if start + window >= len(sents):
            break
    return out


def sections(doc: Document, max_chars: int = 800) -> list[str]:
    """Uma seção markdown por trecho, com o título na frente."""
    out: list[str] = []
    title, buffer = "", []

    def flush() -> None:
        body = " ".join(buffer).strip()
        if not body:
            return
        text = f"{title}. {body}" if title else body
        if len(text) <= max_chars:
            out.append(text)
            return
        current = title + "."
        for sent in split_sentences(body):
            if len(current) + len(sent) + 1 > max_chars and current != title + ".":
                out.append(current)
                current = title + "."
            current += " " + sent
        out.append(current)

    for line in doc.text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            flush()
            title, buffer = stripped[3:].strip(), []
        elif stripped.startswith("# ") or not stripped:
            continue
        else:
            buffer.append(stripped)
    flush()
    return out


STRATEGIES: dict[str, Callable[..., list[str]]] = {
    "fixed": fixed,
    "sentences": sentences,
    "sections": sections,
}


def chunk_corpus(docs: list[Document], kind: str, **params: int) -> list[Chunk]:
    try:
        fn = STRATEGIES[kind]
    except KeyError as exc:
        raise ValueError(f"estratégia desconhecida: {kind}") from exc
    chunks: list[Chunk] = []
    for doc in docs:
        for i, text in enumerate(fn(doc, **params)):
            chunks.append(Chunk(f"{doc.doc_id}#{i}", doc.doc_id, text))
    return chunks
