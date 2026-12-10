"""Roda cada estratégia de chunking contra as perguntas-ouro."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from .chunking import chunk_corpus, load_corpus
from .generators import Generator
from .index import TfidfIndex
from .metrics import correctness, faithfulness, first_relevant_rank, mrr, recall_at_k


@dataclass(frozen=True)
class GoldenQuestion:
    qid: str
    question: str
    evidence: str
    facts: list[str]


@dataclass
class QuestionResult:
    qid: str
    strategy: str
    rank: int | None
    answer: str
    faithfulness: float
    correctness: float
    top_chunks: list[str]


@dataclass
class StrategyResult:
    name: str
    kind: str
    params: dict[str, int]
    n_chunks: int
    avg_chars: float
    recall: dict[int, float]
    mrr: float
    faithfulness: float
    correctness: float
    questions: list[QuestionResult] = field(default_factory=list)


def load_golden(path: Path) -> list[GoldenQuestion]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out.append(GoldenQuestion(row["id"], row["question"], row["evidence"], row["facts"]))
    return out


def load_config(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def evaluate(config: dict, base: Path, generator: Generator) -> list[StrategyResult]:
    run = config["run"]
    docs = load_corpus(base / run["corpus"])
    golden = load_golden(base / run["golden"])
    ks = sorted(run["k"])
    context_k = run["context_k"]
    min_cov = run["min_coverage"]
    min_support = run["min_support"]

    results = []
    for spec in config["strategies"]:
        params = {k: v for k, v in spec.items() if k not in ("name", "kind")}
        chunks = chunk_corpus(docs, spec["kind"], **params)
        index = TfidfIndex(chunks)
        per_q: list[QuestionResult] = []
        for q in golden:
            hits = index.search(q.question, max(max(ks), context_k))
            texts = [h.chunk.text for h in hits]
            rank = first_relevant_rank(texts, q.evidence, min_cov)
            contexts = texts[:context_k]
            answer = generator.answer(q.question, contexts)
            per_q.append(
                QuestionResult(
                    qid=q.qid,
                    strategy=spec["name"],
                    rank=rank,
                    answer=answer,
                    faithfulness=faithfulness(answer, " ".join(contexts), min_support),
                    correctness=correctness(answer, q.facts),
                    top_chunks=[h.chunk.chunk_id for h in hits[:context_k]],
                )
            )
        ranks = [r.rank for r in per_q]
        results.append(
            StrategyResult(
                name=spec["name"],
                kind=spec["kind"],
                params=params,
                n_chunks=len(chunks),
                avg_chars=mean(len(c.text) for c in chunks),
                recall={k: recall_at_k(ranks, k) for k in ks},
                mrr=mrr(ranks),
                faithfulness=mean(r.faithfulness for r in per_q),
                correctness=mean(r.correctness for r in per_q),
                questions=per_q,
            )
        )
    return results
