"""Pick the passages of the retrieved notes that answer the question."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .schema import SearchHit
from .text import content_terms, coverage, plain

MAX_QUOTE_CHARS = 600
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


@dataclass(frozen=True)
class Citation:
    number: int
    source: str
    heading: str
    quote: str

    def to_dict(self) -> dict:
        return asdict(self)


def _blocks(text: str) -> list[tuple[str, str]]:
    """Split a note into (heading, passage). A list stays with the line that introduces it."""
    heading = ""
    blocks: list[tuple[str, str]] = []
    for raw in re.split(r"\n\s*\n", text.strip()):
        lines = raw.strip().splitlines()
        while lines and lines[0].lstrip().startswith("#"):
            heading = lines.pop(0).lstrip("# ").strip()
        block = "\n".join(lines).strip()
        if not block:
            continue
        if blocks and blocks[-1][0] == heading and blocks[-1][1].endswith(":") and _LIST_RE.match(block):
            blocks[-1] = (heading, f"{blocks[-1][1]}\n{block}")
        else:
            blocks.append((heading, block))
    return blocks


def _trim(text: str) -> str:
    if len(text) <= MAX_QUOTE_CHARS:
        return text
    cut = text[:MAX_QUOTE_CHARS]
    return cut[: max(cut.rfind("\n"), cut.rfind(" "), MAX_QUOTE_CHARS // 2)].rstrip() + " …"


def pick_quotes(query: str, hits: list[SearchHit], limit: int = 3) -> list[Citation]:
    """The best passage of each note, best first. Notes that match nothing are left out."""
    terms = content_terms(query)
    best: dict[str, tuple[float, str, str]] = {}
    for rank, hit in enumerate(hits):
        for heading, passage in _blocks(hit.chunk.text):
            body = coverage(terms, passage)
            context = coverage(terms, f"{hit.chunk.title} {heading}")
            if body + context == 0:
                continue
            score = body + 0.5 * context - 0.02 * rank
            if score > best.get(hit.chunk.path, (0.0, "", ""))[0]:
                best[hit.chunk.path] = (score, heading, passage)
    ranked = sorted(best.items(), key=lambda item: item[1][0], reverse=True)
    if not ranked:
        return []
    floor = ranked[0][1][0] * 0.5
    kept = [(path, heading, passage) for path, (score, heading, passage) in ranked if score >= floor][:limit]
    return [Citation(index, path, heading, _trim(plain(passage))) for index, (path, heading, passage) in enumerate(kept, start=1)]
