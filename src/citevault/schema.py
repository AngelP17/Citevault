from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    path: str
    title: str
    text: str
    frontmatter: dict[str, Any] = field(default_factory=dict)
    links_out: list[str] = field(default_factory=list)
    updated: str | None = None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    path: str
    title: str
    text: str
    metadata: dict[str, Any]
    embedding: list[float] | None = None


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    source: str
    reason: str = ""


@dataclass(frozen=True)
class IndexedVault:
    chunks: list[Chunk]
    collections: dict[str, list[Chunk]]
    graph_nodes: dict[str, dict[str, Any]]


def normalize_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()
