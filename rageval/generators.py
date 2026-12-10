"""Geradores de resposta: simulado (padrão) e API compatível com OpenAI (opcional)."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol

from .text import split_sentences, tokens

SYSTEM_PROMPT = (
    "Responda em português do Brasil, em no máximo duas frases, usando apenas "
    "as fontes abaixo. Se as fontes não tiverem a resposta, diga que não sabe."
)

# Respostas "de memória" do gerador simulado. Imitam um modelo que responde
# com confiança sem apoio no contexto. Não têm relação com o corpus.
_MEMORY = [
    "Normalmente o prazo é de sete dias corridos a partir do pedido.",
    "Em geral isso é liberado sem restrição para qualquer pessoa.",
    "Costuma ser cobrada uma taxa única na primeira visita.",
    "A regra comum é procurar o síndico e registrar uma ocorrência.",
]


class Generator(Protocol):
    name: str

    def answer(self, question: str, contexts: list[str]) -> str: ...


@dataclass
class SimulatedGenerator:
    """Gerador extrativo e determinístico que às vezes alucina.

    Escolhe a frase do contexto que mais cobre os termos da pergunta. Se nem a
    melhor frase cobre `min_grounding` dos termos, ele responde "de memória",
    como um LLM que não achou a resposta nas fontes e inventou uma.
    """

    min_grounding: float = 0.34
    name: str = "simulado"

    def answer(self, question: str, contexts: list[str]) -> str:
        q = set(tokens(question))
        best, best_cov = "", 0.0
        for ctx in contexts:
            for sent in split_sentences(ctx):
                cov = len(q & set(tokens(sent))) / len(q) if q else 0.0
                if cov > best_cov:
                    best, best_cov = sent, cov
        if best_cov >= self.min_grounding:
            return best
        digest = hashlib.sha256(question.encode("utf-8")).digest()
        return _MEMORY[digest[0] % len(_MEMORY)]


Opener = Callable[[urllib.request.Request, float], bytes]


def _default_opener(req: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


@dataclass
class OpenAICompatGenerator:
    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 60.0
    opener: Opener = _default_opener
    name: str = "llm"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "OpenAICompatGenerator":
        env = dict(os.environ if env is None else env)
        base, model = env.get("LLM_BASE_URL", ""), env.get("LLM_MODEL", "")
        if not base or not model:
            raise RuntimeError("defina LLM_BASE_URL e LLM_MODEL para usar --generator llm")
        return cls(base_url=base, model=model, api_key=env.get("LLM_API_KEY", ""))

    def answer(self, question: str, contexts: list[str]) -> str:
        sources = "\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Fontes:\n{sources}\n\nPergunta: {question}"},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        data = json.loads(self.opener(req, self.timeout))
        return data["choices"][0]["message"]["content"].strip()
