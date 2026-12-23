from __future__ import annotations

import re
from dataclasses import dataclass

from .config import VaultRules

ALL_COLLECTIONS = ["obsidian_skills", "obsidian_knowledge", "obsidian_memory"]


@dataclass(frozen=True)
class Route:
    domain: str
    context_pack: str
    allowed_collections: list[str]
    required_filters: dict
    preferred_skills: list[str]
    confidence: float
    reason: str


def _mentions(keyword: str, query: str) -> bool:
    # Whole words only: "rag" must not match "storage".
    return re.search(rf"(?<!\w){re.escape(keyword.lower())}(?!\w)", query) is not None


class DomainRouter:
    """Pick at most one domain for a question. With no rules, search everything."""

    def __init__(self, rules: VaultRules | None = None):
        self.rules = rules or VaultRules()

    def route(self, query: str) -> Route:
        lowered = query.lower()
        scored = {
            name: matches
            for name, domain in self.rules.domains.items()
            if (matches := [keyword for keyword in domain.keywords if _mentions(keyword, lowered)])
        }
        most = max((len(matches) for matches in scored.values()), default=0)
        best = [(name, matches) for name, matches in scored.items() if len(matches) == most]

        filters: dict = {"agent_exposed": True, "security_scope": "safe"}
        if len(best) != 1:
            if best:
                reason = f"tied between {' and '.join(name for name, _ in best)}; searching every note"
            elif self.rules.domains:
                reason = "no domain keyword matched; searching every note"
            else:
                reason = "no domains configured; searching every note"
            return Route("unknown", "All notes", list(ALL_COLLECTIONS), filters, [], 0.0, reason)

        name, matches = best[0]
        filters["domain"] = name
        return Route(
            domain=name,
            context_pack=name,
            allowed_collections=list(ALL_COLLECTIONS),
            required_filters=filters,
            preferred_skills=list(self.rules.domains[name].preferred_skills),
            confidence=min(0.98, 0.55 + 0.12 * len(matches)),
            reason=f"matched keywords: {', '.join(matches[:5])}",
        )


def filter_for_route(route: Route) -> dict:
    return dict(route.required_filters)
