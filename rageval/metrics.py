"""Métricas de recuperação e de resposta."""

from __future__ import annotations

from statistics import mean

from .text import normalize, split_sentences, tokens


def coverage(evidence: str, text: str) -> float:
    """Fração dos termos de `evidence` que aparecem em `text`."""
    needed = set(tokens(evidence))
    if not needed:
        return 0.0
    return len(needed & set(tokens(text))) / len(needed)


def is_relevant(chunk_text: str, evidence: str, min_coverage: float) -> bool:
    return coverage(evidence, chunk_text) >= min_coverage


def first_relevant_rank(texts: list[str], evidence: str, min_coverage: float) -> int | None:
    """Posição (começando em 1) do primeiro trecho relevante, ou None."""
    for pos, text in enumerate(texts, start=1):
        if is_relevant(text, evidence, min_coverage):
            return pos
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Fração das perguntas com um trecho relevante entre os k primeiros."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return mean(0.0 if r is None else 1.0 / r for r in ranks)


def faithfulness(answer: str, context: str, min_support: float = 0.6) -> float:
    """Fração das frases da resposta apoiadas pelo contexto recuperado.

    Uma frase é apoiada quando pelo menos `min_support` dos seus termos
    de conteúdo aparecem no contexto. Resposta vazia vale 1,0: não afirma nada.
    """
    sents = [s for s in split_sentences(answer) if tokens(s)]
    if not sents:
        return 1.0
    ctx = set(tokens(context))
    supported = 0
    for sent in sents:
        terms = set(tokens(sent))
        if len(terms & ctx) / len(terms) >= min_support:
            supported += 1
    return supported / len(sents)


def correctness(answer: str, facts: list[str]) -> float:
    """Fração dos fatos esperados presentes na resposta. `a|b` aceita grafias."""
    if not facts:
        return 1.0
    norm = normalize(answer)
    found = sum(1 for fact in facts if any(normalize(alt) in norm for alt in fact.split("|")))
    return found / len(facts)
