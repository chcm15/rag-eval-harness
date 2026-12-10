"""Normalização de texto em pt-BR usada pela busca e pelas métricas."""

from __future__ import annotations

import re
import unicodedata

STOP_WORDS = frozenset(
    """
    a o as os um uma uns umas de da do das dos em na no nas nos por para pra
    com sem e ou que se ao aos à às é ser sao são foi era esta está estao
    isso esse essa este esta aquele aquela meu minha seu sua nosso nossa
    eu voce você ele ela eles elas me te lhe mais menos muito pouco como
    qual quais quando onde quem quanto quanta quantos quantas porque pelo
    pela pelos pelas ja já tambem também so só ate até depois antes entre
    sobre sob tem ter fica ficar pode posso preciso devo nao não sim
    """.split()
)

_WORD = re.compile(r"[0-9a-z%]+(?:[,.][0-9]+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9])")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize(text: str) -> str:
    """Minúsculas, sem acento e com espaços simples."""
    return " ".join(strip_accents(text).lower().split())


def tokens(text: str, stem: int = 5) -> list[str]:
    """Termos de conteúdo: sem stop words e cortados em `stem` letras."""
    out: list[str] = []
    for word in _WORD.findall(normalize(text)):
        if word in STOP_WORDS:
            continue
        out.append(word if word[0].isdigit() else word[:stem])
    return out


def split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts.extend(s.strip() for s in _SENTENCE_END.split(line) if s.strip())
    return parts
