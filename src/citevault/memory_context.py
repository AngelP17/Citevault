from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from .embeddings import HashEmbeddingModel, cosine

IDENTITY_TYPES = {"preference", "fact", "decision"}
PIN_TAGS = {"pinned", "identity"}
SIMILARITY_WEIGHT = 0.6
DECAY_WEIGHT = 0.4


def _safe_attr(record: Any, name: str, default: Any) -> Any:
    try:
        value = getattr(record, name)
    except Exception:
        return default
    return default if value is None else value


def _approved_records(store: Any) -> list[Any]:
    for name in ("approved", "list"):
        method = getattr(store, name, None)
        if method is None:
            continue
        try:
            records = method() if name == "approved" else method("approved")
        except Exception:
            continue
        if records is None:
            continue
        return list(records)
    return []


def _is_safe(record: Any) -> bool:
    if _safe_attr(record, "security_scope", "safe") != "safe":
        return False
    return bool(_safe_attr(record, "agent_exposed", True))


def _matches_scope(record: Any, route: Any) -> bool:
    """Global memories apply everywhere; the rest only inside their own domain."""
    return _safe_attr(record, "scope", "global") in {_safe_attr(route, "domain", "unknown"), "global"}


def _decay(store: Any, record: Any, now: datetime) -> float:
    method = getattr(store, "decay_score", None)
    value: Any = _safe_attr(record, "confidence", 0.0)
    if method is not None:
        try:
            value = method(record, now)
        except TypeError:
            try:
                value = method(record)
            except Exception:
                value = _safe_attr(record, "confidence", 0.0)
        except Exception:
            value = _safe_attr(record, "confidence", 0.0)
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _source(record: Any, memory_id: str) -> str:
    return str(_safe_attr(record, "path", "") or memory_id)


def _similarity(embedder: HashEmbeddingModel | None, query_vector: list[float] | None, text: str) -> float:
    if embedder is None or query_vector is None or not text:
        return 0.0
    try:
        return float(cosine(query_vector, embedder.embed(text)))
    except Exception:
        return 0.0


def _strip(item: dict, keys: tuple[str, ...]) -> dict:
    return {key: value for key, value in item.items() if key not in keys}


def build_memory_lane(store: Any, query: str, route: Any, *, top_k: int = 4, now: datetime | None = None) -> dict:
    try:
        records = _approved_records(store)
    except Exception:
        records = []
    if now is None:
        now = datetime.now(UTC)
    embedder = HashEmbeddingModel()
    try:
        query_vector: list[float] | None = embedder.embed(query or "")
    except Exception:
        query_vector = None
    limit = max(0, int(top_k))
    hits: list[dict] = []
    identity: list[dict] = []
    for record in records:
        try:
            if _safe_attr(record, "status", "draft") != "approved":
                continue
            if not _is_safe(record):
                continue
            memory_id = str(_safe_attr(record, "memory_id", ""))
            text = str(_safe_attr(record, "text", ""))
            memory_type = str(_safe_attr(record, "memory_type", "fact"))
            base = {"source": _source(record, memory_id), "memory_id": memory_id}
            decay = _decay(store, record, now)
            common = _matches_scope(record, route)
            if common:
                score = round(SIMILARITY_WEIGHT * _similarity(embedder, query_vector, text) + DECAY_WEIGHT * decay, 6)
                hits.append({**base, "score": score, "text": text})
            if memory_type in IDENTITY_TYPES and common:
                tags = {str(tag).lower() for tag in (_safe_attr(record, "tags", []) or [])}
                identity.append({**base, "text": text, "_pinned": 1 if tags & PIN_TAGS else 0, "_decay": decay})
        except Exception:
            continue
    hits.sort(key=lambda item: item["score"], reverse=True)
    identity.sort(key=lambda item: (item["_pinned"], item["_decay"]), reverse=True)
    return {
        "identity_memory": [_strip(item, ("_pinned", "_decay")) for item in identity[:limit]],
        "memory_hits": [dict(item) for item in hits[:limit]],
    }
