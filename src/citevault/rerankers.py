from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from .provider_http import post_json
from .schema import SearchHit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[SearchHit], top_k: int, preferred_skills: list[str] | None = None) -> list[SearchHit]: ...


@dataclass
class HeuristicReranker:
    name: str = "heuristic-v1"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int, preferred_skills: list[str] | None = None) -> list[SearchHit]:
        from .retrieval import rerank

        return rerank(query, hits, top_k, preferred_skills)


@dataclass
class OpenAICompatibleReranker:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 30.0
    name: str = "provider-reranker"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int, preferred_skills: list[str] | None = None) -> list[SearchHit]:
        if not hits:
            return []
        body = post_json(
            f"{self.base_url.rstrip('/')}/rerank",
            {"model": self.model, "query": query, "documents": [hit.chunk.text for hit in hits], "top_n": min(top_k, len(hits))},
            self.api_key,
            self.timeout_seconds,
        )
        ranked = []
        for row in body.get("results", []):
            index = int(row["index"])
            if 0 <= index < len(hits):
                hit = hits[index]
                ranked.append(
                    SearchHit(
                        chunk=hit.chunk,
                        score=float(row.get("relevance_score", row.get("score", hit.score))),
                        source=hit.source,
                        reason=f"provider_rerank:{self.model}",
                    )
                )
        if not ranked:
            raise ValueError("rerank provider returned no usable results")
        return ranked[:top_k]


def reranker_from_env() -> Reranker:
    provider = os.getenv("CITEVAULT_RERANK_PROVIDER", "heuristic").strip().lower()
    if provider in {"", "heuristic", "local"}:
        return HeuristicReranker()
    if provider in {"openai-compatible", "cohere-compatible", "provider"}:
        key = os.getenv("CITEVAULT_RERANK_API_KEY", "")
        if not key:
            raise ValueError("CITEVAULT_RERANK_API_KEY is required for provider reranking")
        return OpenAICompatibleReranker(
            base_url=os.getenv("CITEVAULT_RERANK_BASE_URL", ""),
            api_key=key,
            model=os.getenv("CITEVAULT_RERANK_MODEL", ""),
            timeout_seconds=float(os.getenv("CITEVAULT_RERANK_TIMEOUT_SECONDS", "30")),
        )
    raise ValueError(f"unsupported CITEVAULT_RERANK_PROVIDER={provider!r}")
