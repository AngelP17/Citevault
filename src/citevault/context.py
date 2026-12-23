from __future__ import annotations

from dataclasses import dataclass

from .routing import Route
from .schema import SearchHit


@dataclass
class ContextBudget:
    identity_memory_tokens: int = 400
    selected_skills_tokens: int = 600
    retrieved_context_tokens: int = 3500
    graph_context_tokens: int = 1200
    max_total_tokens: int = 6500
    memory_context_tokens: int = 900


def rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ContextComposer:
    def __init__(self, budget: ContextBudget | None = None):
        self.budget = budget or ContextBudget()

    def compose(
        self,
        query: str,
        route: Route,
        retrieved: list[SearchHit],
        graph_hits: list[SearchHit],
        memory_proposal_needed: bool,
        *,
        memory_hits: list[dict] | None = None,
        identity_memory: list[dict] | None = None,
    ) -> dict:
        retrieved_context = self._pack_hits(retrieved, self.budget.retrieved_context_tokens)
        graph_context = self._pack_hits(graph_hits, self.budget.graph_context_tokens)
        base_tokens = sum(rough_tokens(item["text"]) for item in retrieved_context + graph_context)
        base_tokens += rough_tokens(" ".join(str(skill) for skill in route.preferred_skills))
        remaining = max(0, self.budget.max_total_tokens - base_tokens)
        identity_context, identity_used = self._pack_memory(identity_memory, min(self.budget.identity_memory_tokens, remaining))
        remaining = max(0, remaining - identity_used)
        memory_context, _ = self._pack_memory(memory_hits, min(self.budget.memory_context_tokens, remaining))
        memory_contexts = identity_context + memory_context
        return {
            "query": query,
            "route": {
                "domain": route.domain,
                "confidence": route.confidence,
                "reason": route.reason,
            },
            "selected_skills": route.preferred_skills,
            "retrieved_context": retrieved_context,
            "graph_context": graph_context,
            "identity_memory": identity_context,
            "memory_context": memory_context,
            "constraints": [
                "Do not use secret notes.",
                "Cite source paths.",
                "If retrieval confidence is low, say so.",
            ],
            "memory_proposal_candidate": {"needed": memory_proposal_needed},
            "debug": {
                "sources_used": [item["source"] for item in retrieved_context + graph_context]
                + [item["source"] for item in memory_contexts],
                "chunks_used": [item["chunk_id"] for item in retrieved_context + graph_context]
                + [item["source"] for item in memory_contexts],
            },
        }

    def _pack_hits(self, hits: list[SearchHit], budget: int) -> list[dict]:
        used = 0
        packed: list[dict] = []
        for hit in hits:
            cost = rough_tokens(hit.chunk.text)
            if used + cost > budget and packed:
                break
            used += cost
            packed.append(
                {
                    "source": hit.chunk.path,
                    "chunk_id": hit.chunk.chunk_id,
                    "score": round(hit.score, 4),
                    "breadcrumb": hit.chunk.metadata.get("breadcrumb"),
                    "reason": hit.reason,
                    "text": hit.chunk.text,
                }
            )
        return packed

    def _pack_memory(self, items: list[dict] | None, budget: int) -> tuple[list[dict], int]:
        used = 0
        packed: list[dict] = []
        for item in items or []:
            text = str(item.get("text", ""))
            cost = rough_tokens(text)
            if used + cost > budget and packed:
                break
            used += cost
            entry = {"source": item.get("source"), "memory_id": item.get("memory_id")}
            if "score" in item:
                entry["score"] = item.get("score")
            entry["text"] = text
            packed.append(entry)
        return packed, used
