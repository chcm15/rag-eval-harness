"""Índice TF-IDF com cosseno, só com a biblioteca padrão."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk
from .text import tokens


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class TfidfIndex:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("índice vazio")
        self.chunks = chunks
        docs = [Counter(tokens(c.text)) for c in chunks]
        df: Counter[str] = Counter()
        for terms in docs:
            df.update(terms.keys())
        n = len(chunks)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}
        self.vectors = [self._weigh(terms) for terms in docs]

    def _weigh(self, terms: Counter[str]) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in terms.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items() if v}

    def search(self, query: str, k: int) -> list[Hit]:
        q = self._weigh(Counter(tokens(query)))
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(w * vec.get(t, 0.0) for t, w in q.items())
            scored.append(Hit(chunk, score))
        # Empate desfeito pelo id para o ranking ser estável.
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return scored[:k]
