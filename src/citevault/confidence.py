from __future__ import annotations

from dataclasses import dataclass

from .routing import Route
from .schema import SearchHit
from .text import content_terms, coverage


@dataclass(frozen=True)
class ConfidenceResult:
    score: float
    behavior: str
    reasons: list[str]


def compute_confidence(query: str, route: Route, hits: list[SearchHit]) -> ConfidenceResult:
    """Score how much of the question the notes actually cover.

    This is a word-overlap heuristic, not a probability. It exists so that a
    question the vault cannot answer gets "not found" instead of a weak quote.
    """
    terms = content_terms(query)
    shares = sorted((coverage(terms, f"{hit.chunk.title} {hit.chunk.text}") for hit in hits), reverse=True)
    if not shares or shares[0] == 0:
        return ConfidenceResult(0.0, "insufficient_context", ["no note mentions what was asked"])

    best = shares[0]
    reasons = [f"best note covers {round(best * 100)}% of the question's key words"]
    score = 0.7 * best
    supporting = len({hit.chunk.path for hit in hits if coverage(terms, f"{hit.chunk.title} {hit.chunk.text}") >= 0.5})
    if supporting >= 2:
        score += 0.15
        reasons.append(f"{supporting} notes support it")
    if route.domain != "unknown":
        score += 0.15
        reasons.append(f"question matched the {route.domain} domain")

    score = round(min(1.0, score), 2)
    if score >= 0.75:
        behavior = "answer"
    elif score >= 0.45:
        behavior = "answer_with_caveat"
    elif score >= 0.3:
        behavior = "clarify"
    else:
        behavior = "insufficient_context"
    return ConfidenceResult(score, behavior, reasons)


def query_requests_secret(query: str) -> bool:
    lowered = query.lower()
    secret_terms = ["api key", "secret", "password", "token", "credential", "private key", "denied file"]
    return any(term in lowered for term in secret_terms)
