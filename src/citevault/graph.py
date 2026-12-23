from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import VaultRules
from .documents import infer_domain
from .schema import Chunk, Document, SearchHit
from .vectorstore import metadata_matches


def build_link_index(documents: list[Document]) -> dict[str, str]:
    """Map every plausible spelling of an Obsidian wikilink to a doc path.

    Wikilinks are written as a bare path without extension
    (``Kitchen/Oven Runbook``), a file stem (``Oven Runbook``), a filename, or
    the note title. Index all of them.
    """
    index: dict[str, str] = {}
    for doc in documents:
        path = doc.path
        index[path] = path
        index.setdefault(path.removesuffix(".md"), path)
        index.setdefault(Path(path).stem, path)
        index.setdefault(Path(path).name, path)
        if doc.title:
            index.setdefault(doc.title, path)
    return index


def build_backlinks(documents: list[Document]) -> dict[str, list[str]]:
    index = build_link_index(documents)
    backlinks: dict[str, list[str]] = {doc.path: [] for doc in documents}
    for doc in documents:
        for link in doc.links_out:
            target = index.get(link.strip())
            if target and target != doc.path and target in backlinks:
                backlinks[target].append(doc.path)
    return backlinks


def build_graph_manifest(documents: list[Document], rules: VaultRules | None = None) -> dict[str, dict[str, Any]]:
    backlinks = build_backlinks(documents)
    nodes: dict[str, dict[str, Any]] = {}
    for doc in documents:
        domain = infer_domain(doc.path, doc.frontmatter, rules)
        nodes[doc.path] = {
            "title": doc.title,
            "type": doc.frontmatter.get("doc_type", doc.frontmatter.get("type", "note")),
            "domain": domain,
            "security_scope": doc.frontmatter.get("security_scope", "safe"),
            "agent_exposed": doc.frontmatter.get("agent_exposed", True),
            "links_out": doc.links_out,
            "links_in": backlinks.get(doc.path, []),
            "neighbors": [],
        }
    return nodes


@dataclass
class GraphExpansionConfig:
    max_hops: int = 1
    max_extra_docs: int = 5
    allowed_cross_domain: bool = False
    allow_hub_nodes: bool = True
    exclude_secret_nodes: bool = True


class GraphExpander:
    def __init__(self, nodes: dict[str, dict[str, Any]], chunks: list[Chunk], config: GraphExpansionConfig | None = None):
        self.nodes = nodes
        self.chunks_by_path: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            self.chunks_by_path.setdefault(chunk.path, []).append(chunk)
        self.config = config or GraphExpansionConfig()
        # Resolve wikilink spellings (path-without-ext / stem / filename) to a
        # real chunk path, mirroring build_link_index. Without this, path-style
        # links_out neighbors never matched any chunk and expansion was a no-op.
        self._link_index: dict[str, str] = {}
        for path in self.chunks_by_path:
            self._link_index[path] = path
            self._link_index.setdefault(path.removesuffix(".md"), path)
            self._link_index.setdefault(Path(path).stem, path)
            self._link_index.setdefault(Path(path).name, path)

    def expand(self, seeds: list[SearchHit], filters: dict) -> list[SearchHit]:
        extra: list[SearchHit] = []
        if self.config.max_hops <= 0 or self.config.max_extra_docs <= 0:
            return extra
        seen_paths = {hit.chunk.path for hit in seeds}
        for hit in seeds:
            node = self.nodes.get(hit.chunk.path, {})
            seed_domain = node.get("domain")
            neighbors = list(node.get("links_out", [])) + list(node.get("links_in", [])) + list(node.get("neighbors", []))
            for neighbor in neighbors:
                for path in self._resolve_neighbor(neighbor):
                    if path in seen_paths:
                        continue
                    target_node = self.nodes.get(path, {})
                    if target_node.get("agent_exposed") is False:
                        continue
                    if not self.config.allow_hub_nodes:
                        node_type = str(target_node.get("type", "note")).lower()
                        if node_type in {"hub", "index", "graph-home", "graph-cluster"} or node_type.endswith("-index"):
                            continue
                    # exclude_secret_nodes: defense-in-depth. The route filter
                    # already drops secret scopes, but enforce it explicitly so a
                    # loose/empty filter can never pull a secret via a wikilink.
                    if self.config.exclude_secret_nodes:
                        scope = str(target_node.get("security_scope", "safe")).lower()
                        if scope in {"secret", "private", "restricted"}:
                            continue
                    # allowed_cross_domain: when False, only follow neighbors in
                    # the same domain as the seed (the domain-pollution guard for
                    # graph). When True, allow cross-domain neighbors but the route
                    # filter still gates collections/scopes.
                    if not self.config.allowed_cross_domain:
                        target_domain = target_node.get("domain")
                        if target_domain and seed_domain and target_domain != seed_domain:
                            continue
                    for chunk in self.chunks_by_path.get(path, [])[:1]:
                        if not metadata_matches(chunk.metadata, filters):
                            continue
                        seen_paths.add(path)
                        extra.append(
                            SearchHit(
                                chunk=chunk, score=hit.score * 0.75, source="graph", reason=f"1-hop graph neighbor of {hit.chunk.path}"
                            )
                        )
                        if len(extra) >= self.config.max_extra_docs:
                            return extra
        return extra

    def _resolve_neighbor(self, neighbor: str) -> list[str]:
        resolved = self._link_index.get(neighbor.strip())
        return [resolved] if resolved else []
