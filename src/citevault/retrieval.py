from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from .embeddings import EmbeddingModel
from .routing import Route, filter_for_route
from .schema import Chunk, SearchHit
from .text import STOPWORDS, stem, tokenize
from .vectorstore import VectorStore, metadata_matches


@dataclass
class RetrievalConfig:
    dense_top_k: int = 20
    sparse_top_k: int = 20
    merge_top_k: int = 20
    graph_hops: int = 1
    rerank_input_cap: int = 15
    final_context_chunks: int = 6


def search_terms(text: str) -> list[str]:
    return [stem(token) for token in tokenize(text) if token not in STOPWORDS]


class SparseIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.term_freqs = [Counter(search_terms(chunk.text + " " + chunk.title + " " + chunk.path)) for chunk in chunks]
        self.doc_freq: Counter[str] = Counter()
        self.postings: dict[str, set[int]] = defaultdict(set)
        self.collection_indexes: dict[str, set[int]] = defaultdict(set)
        for index, chunk in enumerate(chunks):
            collection = chunk.metadata.get("collection", "")
            self.collection_indexes[collection].add(index)
            tf = self.term_freqs[index]
            self.doc_freq.update(tf.keys())
            for term in tf:
                self.postings[term].add(index)
        self.avg_len = sum(sum(tf.values()) for tf in self.term_freqs) / max(1, len(self.term_freqs))

    def search(self, query: str, filters: dict, collections: list[str], top_k: int = 20) -> list[SearchHit]:
        query_terms = list(dict.fromkeys(search_terms(query)))
        if not query_terms:
            return []
        candidate_indexes: set[int] = set()
        for term in query_terms:
            candidate_indexes.update(self.postings.get(term, set()))
        allowed_indexes: set[int] = set()
        for collection in collections:
            allowed_indexes.update(self.collection_indexes.get(collection, set()))
        candidate_indexes &= allowed_indexes
        if not candidate_indexes:
            return []
        total_docs = max(1, len(self.chunks))
        scored: list[SearchHit] = []
        for index in candidate_indexes:
            chunk = self.chunks[index]
            tf = self.term_freqs[index]
            if not metadata_matches(chunk.metadata, filters):
                continue
            doc_len = sum(tf.values()) or 1
            score = 0.0
            for term in query_terms:
                if not tf[term]:
                    continue
                idf = math.log(1 + (total_docs - self.doc_freq[term] + 0.5) / (self.doc_freq[term] + 0.5))
                denom = tf[term] + 1.5 * (1 - 0.75 + 0.75 * doc_len / max(1.0, self.avg_len))
                score += idf * (tf[term] * 2.5) / denom
            if score > 0:
                scored.append(SearchHit(chunk=chunk, score=score, source="sparse", reason="BM25 lexical match"))
        return heapq.nlargest(top_k, scored, key=lambda hit: hit.score)


def merge_hits(dense: list[SearchHit], sparse: list[SearchHit], top_k: int) -> list[SearchHit]:
    merged: dict[str, tuple[Chunk, float, set[str], list[str]]] = {}
    for rank, hit in enumerate(dense):
        current = merged.setdefault(hit.chunk.chunk_id, (hit.chunk, 0.0, set(), []))
        current[2].add("dense")
        current[3].append(hit.reason or "dense semantic match")
        merged[hit.chunk.chunk_id] = (current[0], current[1] + 1 / (60 + rank + 1), current[2], current[3])
    for rank, hit in enumerate(sparse):
        current = merged.setdefault(hit.chunk.chunk_id, (hit.chunk, 0.0, set(), []))
        current[2].add("sparse")
        current[3].append(hit.reason or "sparse lexical match")
        merged[hit.chunk.chunk_id] = (current[0], current[1] + 1 / (60 + rank + 1), current[2], current[3])
    hits = [
        SearchHit(chunk=chunk, score=score, source="+".join(sorted(sources)), reason="; ".join(reasons[:2]))
        for chunk, score, sources, reasons in merged.values()
    ]
    return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


def dedupe_hits(hits: list[SearchHit]) -> list[SearchHit]:
    seen: set[str] = set()
    deduped: list[SearchHit] = []
    for hit in hits:
        if hit.chunk.chunk_id in seen:
            continue
        seen.add(hit.chunk.chunk_id)
        deduped.append(hit)
    return deduped


def preferred_skill_hits(chunks: list[Chunk], preferred_skills: list[str], filters: dict) -> list[SearchHit]:
    preferred = {skill.lower() for skill in preferred_skills}
    hits: list[SearchHit] = []
    for chunk in chunks:
        if chunk.metadata.get("collection") != "obsidian_skills" or not metadata_matches(chunk.metadata, filters):
            continue
        identity = f"{chunk.title} {chunk.path}".lower()
        if any(skill in identity for skill in preferred):
            hits.append(SearchHit(chunk=chunk, score=0.0, source="router", reason="router preferred skill"))
    return hits


def rerank(query: str, hits: list[SearchHit], top_k: int, preferred_skills: list[str] | None = None) -> list[SearchHit]:
    query_terms = set(search_terms(query))
    preferred = {skill.lower() for skill in (preferred_skills or [])}
    reranked: list[SearchHit] = []
    for hit in hits:
        chunk_terms = set(search_terms(hit.chunk.text + " " + hit.chunk.title + " " + hit.chunk.path))
        lexical = len(query_terms & chunk_terms) / max(1, len(query_terms))
        title_terms = set(search_terms(hit.chunk.title + " " + hit.chunk.path))
        title_match = len(query_terms & title_terms) / max(1, len(query_terms))
        skill_name = hit.chunk.title.lower()
        path_name = hit.chunk.path.lower()
        # A nudge between close matches. Anything larger puts the skill first on every question.
        skill_bonus = 0.15 if any(skill in skill_name or skill in path_name for skill in preferred) else 0.0
        fusion_bonus = 0.15 if "+" in hit.source else 0.0
        score = hit.score + lexical + (0.4 * title_match) + skill_bonus + fusion_bonus
        reason = hit.reason
        if title_match and "title/path query match" not in reason:
            reason = f"{reason}; title/path query match".strip("; ")
        reranked.append(SearchHit(chunk=hit.chunk, score=score, source=hit.source, reason=reason))
    return diversify_hits(sorted(reranked, key=lambda hit: hit.score, reverse=True), top_k)


def diversify_hits(hits: list[SearchHit], top_k: int) -> list[SearchHit]:
    """Lightweight MMR-style source diversification.

    Keep relevance dominant, but avoid filling the final context with near-duplicate
    chunks from the same note when similarly relevant alternatives exist.
    """
    selected: list[SearchHit] = []
    remaining = list(hits)
    selected_paths: Counter[str] = Counter()
    while remaining and len(selected) < top_k:
        best_index = 0
        best_score = float("-inf")
        for index, hit in enumerate(remaining):
            same_path_penalty = 0.25 * selected_paths[hit.chunk.path]
            adjusted = hit.score - same_path_penalty
            if adjusted > best_score:
                best_score = adjusted
                best_index = index
        chosen = remaining.pop(best_index)
        selected.append(chosen)
        selected_paths[chosen.chunk.path] += 1
    return selected


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: EmbeddingModel, config: RetrievalConfig | None = None, reranker=None):
        self.store = store
        self.embedder = embedder
        self.config = config or RetrievalConfig()
        if reranker is None:
            from .rerankers import reranker_from_env

            reranker = reranker_from_env()
        self.reranker = reranker

    def retrieve(self, query: str, route: Route) -> tuple[list[SearchHit], dict]:
        filters = filter_for_route(route)
        chunks = self.store.all_chunks()
        query_embedding = self.embedder.embed(query)
        dense_hits = self.store.search_dense(query_embedding, route.allowed_collections, filters, self.config.dense_top_k)
        sparse_hits = self.store.sparse_index().search(query, filters, route.allowed_collections, self.config.sparse_top_k)
        router_hits = preferred_skill_hits(chunks, route.preferred_skills, filters)
        merged = merge_hits(dense_hits, sparse_hits, self.config.merge_top_k)
        candidates = dedupe_hits(router_hits + merged)[: self.config.rerank_input_cap + len(router_hits)]
        reranked = self.reranker.rerank(query, candidates, self.config.final_context_chunks, route.preferred_skills)
        trace = {
            "filters": filters,
            "dense_hits": [hit.chunk.chunk_id for hit in dense_hits],
            "sparse_hits": [hit.chunk.chunk_id for hit in sparse_hits],
            "router_hits": [hit.chunk.chunk_id for hit in router_hits],
            "merged": [hit.chunk.chunk_id for hit in merged],
            "reranked": [{"chunk_id": hit.chunk.chunk_id, "score": hit.score} for hit in reranked],
            "reranker": self.reranker.name,
        }
        return reranked, trace
