import csv
from pathlib import Path

from rageval.__main__ import main
from rageval.chunking import load_corpus
from rageval.runner import load_golden

ROOT = Path(__file__).resolve().parents[1]


def test_every_evidence_is_a_sentence_of_the_corpus():
    corpus = " ".join(d.text for d in load_corpus(ROOT / "data" / "corpus"))
    for q in load_golden(ROOT / "data" / "golden.jsonl"):
        assert q.evidence in corpus, q.qid


def test_run_writes_report_and_is_deterministic(tmp_path):
    out1, out2 = tmp_path / "a", tmp_path / "b"
    assert main(["run", "--config", str(ROOT / "config.toml"), "--out", str(out1)]) == 0
    assert main(["run", "--config", str(ROOT / "config.toml"), "--out", str(out2)]) == 0
    report = (out1 / "report.md").read_text(encoding="utf-8")
    assert report == (out2 / "report.md").read_text(encoding="utf-8")
    assert "`secoes`" in report and "Recall@3" in report

    rows = list(csv.DictReader((out1 / "results.csv").open(encoding="utf-8")))
    golden = load_golden(ROOT / "data" / "golden.jsonl")
    assert len(rows) == 5 * len(golden)


def test_section_chunking_finds_every_answer_in_top3(tmp_path):
    main(["run", "--config", str(ROOT / "config.toml"), "--out", str(tmp_path)])
    rows = [r for r in csv.DictReader((tmp_path / "results.csv").open(encoding="utf-8")) if r["strategy"] == "secoes"]
    assert all(r["rank"] and int(r["rank"]) <= 3 for r in rows)
