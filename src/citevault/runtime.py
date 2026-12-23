from __future__ import annotations

import os
from pathlib import Path

from .confidence import compute_confidence, query_requests_secret
from .config import load_rules
from .context import ContextComposer
from .graph import GraphExpander
from .indexer import IncrementalIndexer
from .llm import QuoteAnswerGenerator, answer_generator_from_env, cited
from .memory import MemoryStore, extract_memory_candidates, should_propose_memory
from .memory_context import build_memory_lane
from .observability import JsonlLogger
from .quotes import Citation, pick_quotes
from .rerankers import reranker_from_env
from .retrieval import HybridRetriever
from .routing import DomainRouter, Route, filter_for_route
from .vault_sources import VaultSource, source_from_env

REFUSAL = "I cannot retrieve or expose secrets, credentials, API keys, tokens, or denied files."
NOT_FOUND = "I could not find that in your notes."


def _normalized(text: object) -> str:
    return " ".join(str(text).lower().split())


def capture_enabled() -> bool:
    """Off by default: asking a question must never write to the vault."""
    return os.getenv("CITEVAULT_MEMORY_CAPTURE", "0").strip().lower() in {"1", "true", "yes", "on"}


class ObsidianRuntime:
    def __init__(self, vault_root: Path, vault_source: VaultSource | None = None):
        self.vault_root = vault_root
        self.vault_source = vault_source or source_from_env(vault_root)
        self.rules = load_rules(vault_root)

    def _propose_memory(self, store: MemoryStore, query: str, answer: str, answer_id: str, route: Route) -> list[dict]:
        """Save a draft for a person to approve. Only runs when capture is on."""
        proposals = []
        for candidate in extract_memory_candidates(query, answer, route=route):
            matches = store.find_similar(candidate.text, candidate.scope)
            replaced = None
            if matches:
                existing, _score = max(matches, key=lambda item: item[1])
                if _normalized(existing.text) == _normalized(candidate.text):
                    continue
                replaced = existing
            record = store.propose(candidate, source_answer_id=answer_id, provenance="runtime", query=query)
            if replaced is not None:
                store.supersede(replaced.memory_id, record.memory_id)
            proposals.append(record.to_dict())
        return proposals

    def query(self, query: str) -> dict:
        indexer = IncrementalIndexer(self.vault_root, vault_source=self.vault_source, rules=self.rules)
        indexed, stats = indexer.run()
        route = DomainRouter(self.rules).route(query)
        reranker = reranker_from_env()
        retrieved, trace = HybridRetriever(indexer.store, indexer.embedder, reranker=reranker).retrieve(query, route)
        graph_hits = GraphExpander(indexed.graph_nodes, indexed.chunks).expand(retrieved, filter_for_route(route))
        final_hits = reranker.rerank(query, retrieved + graph_hits, 6, route.preferred_skills)

        store = MemoryStore(self.vault_root)
        memory_lane = build_memory_lane(store, query, route)
        context = ContextComposer().compose(
            query,
            route,
            final_hits,
            graph_hits,
            should_propose_memory(query),
            memory_hits=memory_lane["memory_hits"],
            identity_memory=memory_lane["identity_memory"],
        )

        answered_by = "quotes"
        citations: list[Citation] = []
        if query_requests_secret(query):
            score, behavior, reasons = 0.0, "refuse_secret", ["the question asks for a secret or restricted content"]
            answer = REFUSAL
        else:
            confidence = compute_confidence(query, route, final_hits)
            score, behavior, reasons = confidence.score, confidence.behavior, confidence.reasons
            if behavior != "insufficient_context":
                citations = pick_quotes(query, final_hits)
            if citations:
                generator = answer_generator_from_env()
                answered_by = "quotes" if isinstance(generator, QuoteAnswerGenerator) else "model"
                answer, citations = cited(generator.generate(query, citations, behavior), citations)
            else:
                behavior, answer = "insufficient_context", NOT_FOUND

        answer_id = JsonlLogger().log(
            {
                "query": query,
                "answer": answer,
                "citations": [item.to_dict() for item in citations],
                "answered_by": answered_by,
                "route": context["route"],
                "confidence": score,
                "confidence_behavior": behavior,
                "confidence_reason": reasons,
                "filters": trace["filters"],
                "retrieval": {
                    "dense": self._sources(indexed.chunks, trace["dense_hits"]),
                    "keyword": self._sources(indexed.chunks, trace["sparse_hits"]),
                    "links": [hit.chunk.path for hit in graph_hits],
                    "final": [{"source": hit.chunk.path, "score": round(hit.score, 4)} for hit in final_hits],
                },
            }
        )
        proposals = self._propose_memory(store, query, answer, answer_id, route) if capture_enabled() else []
        return {
            **context,
            "answer_id": answer_id,
            "answer": answer,
            "citations": [item.to_dict() for item in citations],
            "confidence": score,
            "confidence_behavior": behavior,
            "confidence_reason": reasons,
            "index_stats": stats,
            "memory_proposal": proposals[0] if proposals else None,
        }

    @staticmethod
    def _sources(chunks: list, chunk_ids: list[str]) -> list[str]:
        """Note paths for a list of chunk ids, in order, without repeats."""
        paths = {chunk.chunk_id: chunk.path for chunk in chunks}
        return list(dict.fromkeys(paths[item] for item in chunk_ids if item in paths))
