"""Write a made-up vault of N notes for timing runs.

    uv run python scripts/make_bench_vault.py tmp/bench-vault --notes 2000

The notes are generated from a fixed seed, so every run gets the same vault.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

FOLDERS = ["Kitchen", "Business", "Personal", "Projects", "Reading", "Garden"]
WORDS = (
    "oven dough starter flour supplier invoice budget holiday garden tomato basil compost shelf ledger "
    "proofer rack loaves croissant butter delivery wholesale price rent schedule recipe sketch draft review "
    "meeting outline chapter quote margin bucket seedling trellis mulch harvest pantry freezer label"
).split()


def sentence(rng: random.Random) -> str:
    words = rng.sample(WORDS, rng.randint(8, 16))
    return " ".join(words).capitalize() + "."


def note(rng: random.Random, index: int, titles: list[str]) -> str:
    lines = [f"# {titles[index]}", ""]
    for _ in range(rng.randint(3, 6)):
        lines.append(" ".join(sentence(rng) for _ in range(rng.randint(2, 5))))
        lines.append("")
    links = rng.sample(titles, 2)
    lines.append(f"See [[{links[0]}]] and [[{links[1]}]].")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--notes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    rng = random.Random(args.seed)
    titles = [f"Note {i:05d} {rng.choice(WORDS)}" for i in range(args.notes)]
    for index, title in enumerate(titles):
        folder = args.out / FOLDERS[index % len(FOLDERS)]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{title}.md").write_text(note(rng, index, titles), encoding="utf-8")
    # One note with a known answer, so a timing run can check it still finds things.
    (args.out / "Kitchen" / "Breaker Panel.md").write_text(
        "# Breaker Panel\n\nBreaker 14 feeds the deck oven.\n", encoding="utf-8"
    )
    print(f"wrote {args.notes + 1} notes to {args.out}")


if __name__ == "__main__":
    main()
