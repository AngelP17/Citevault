"""Time questions against a vault, the way a one-shot CLI call and a long-running server see it.

    uv run python scripts/make_bench_vault.py tmp/bench-vault --notes 2000
    uv run python scripts/bench_ask.py tmp/bench-vault
"""

from __future__ import annotations

import argparse
import os
import statistics
import tempfile
import time
from pathlib import Path

from citevault.runtime import ObsidianRuntime, clear_shared_indexers

QUESTIONS = [
    "Which breaker feeds the oven?",
    "When is the compost delivery?",
    "What is the wholesale price of butter?",
    "How do I fix the trellis?",
    "Who won the 1998 World Cup?",
]


def run(vault: Path, reuse: bool, rounds: int) -> list[float]:
    clear_shared_indexers()
    timings = []
    for _ in range(rounds):
        for question in QUESTIONS:
            start = time.perf_counter()
            ObsidianRuntime(vault, reuse_index=reuse).query(question)
            timings.append((time.perf_counter() - start) * 1000)
    return timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("vault", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as home:
        os.environ["CITEVAULT_HOME"] = home
        notes = sum(1 for _ in args.vault.rglob("*.md"))
        print(f"{notes} notes, {len(QUESTIONS) * args.rounds} questions\n")
        print("| Mode | First question | Median after that |")
        print("| --- | ---: | ---: |")
        for label, reuse in [("New index every question (CLI)", False), ("Index kept between questions (server)", True)]:
            timings = run(args.vault, reuse, args.rounds)
            print(f"| {label} | {timings[0]:.0f} ms | {statistics.median(timings[1:]):.0f} ms |")


if __name__ == "__main__":
    main()
