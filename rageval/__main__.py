"""CLI: python -m rageval run --config config.toml"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .generators import OpenAICompatGenerator, SimulatedGenerator
from .report import render_markdown, write_outputs
from .runner import evaluate, load_config, load_golden


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rageval")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="avalia todas as estratégias do config")
    run.add_argument("--config", default="config.toml")
    run.add_argument("--out", default="out")
    run.add_argument("--generator", choices=["simulado", "llm"], default="simulado")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    config_path = Path(args.config)
    config = load_config(config_path)
    base = config_path.resolve().parent
    if args.generator == "llm":
        generator = OpenAICompatGenerator.from_env()
    else:
        generator = SimulatedGenerator(min_grounding=config["run"].get("min_grounding", 0.34))

    results = evaluate(config, base, generator)
    n = len(load_golden(base / config["run"]["golden"]))
    write_outputs(results, Path(args.out), generator.name, n)
    sys.stdout.write(render_markdown(results, generator.name, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
