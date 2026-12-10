"""Relatório markdown e CSV por pergunta."""

from __future__ import annotations

import csv
from pathlib import Path

from .runner import StrategyResult


def _num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def render_markdown(results: list[StrategyResult], generator: str, n_questions: int) -> str:
    ks = sorted(results[0].recall) if results else []
    head = ["Estratégia", "Trechos", "Tamanho médio (car.)"]
    head += [f"Recall@{k}" for k in ks] + ["MRR", "Fidelidade", "Acerto"]
    lines = [
        "# Avaliação de RAG por estratégia de chunking",
        "",
        f"Gerador: `{generator}`. Perguntas-ouro: {n_questions}.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for r in results:
        row = [f"`{r.name}`", str(r.n_chunks), _num(r.avg_chars, 0)]
        row += [_num(r.recall[k]) for k in ks]
        row += [_num(r.mrr), _num(r.faithfulness), _num(r.correctness)]
        lines.append("| " + " | ".join(row) + " |")

    if results:
        best = max(results, key=lambda r: (r.mrr, r.faithfulness, -r.n_chunks))
        lines += ["", f"Melhor MRR: `{best.name}` ({_num(best.mrr)})."]

    lines += ["", "## Perguntas sem trecho relevante no top-k", ""]
    any_miss = False
    for r in results:
        misses = [q.qid for q in r.questions if q.rank is None]
        if misses:
            any_miss = True
            lines.append(f"- `{r.name}`: {', '.join(misses)}")
    if not any_miss:
        lines.append("Nenhuma.")
    return "\n".join(lines) + "\n"


def write_outputs(results: list[StrategyResult], out: Path, generator: str, n_questions: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(render_markdown(results, generator, n_questions), encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["strategy", "question", "rank", "faithfulness", "correctness", "top_chunks", "answer"])
        for r in results:
            for q in r.questions:
                w.writerow([q.strategy, q.qid, q.rank or "", q.faithfulness, q.correctness, " ".join(q.top_chunks), q.answer])
