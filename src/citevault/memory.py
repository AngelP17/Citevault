from __future__ import annotations

import builtins
import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .embeddings import EmbeddingModel, HashEmbeddingModel, cosine

if TYPE_CHECKING:
    from .routing import Route


DEFAULT_MEMORY_DIR = "Agent Memory"
ALLOWED_DECISION_STATUSES = {"approved", "rejected", "forgotten"}
_ELIGIBLE_SIMILARITY_STATUSES = {"draft", "approved"}
_DEFAULT_HALF_LIFE_DAYS = 90

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_SAFE_SCALAR_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_. /-]*$")
_RESERVED_SCALARS = {"null", "true", "false", "~"}
_MEMORY_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_SECRET_PATTERNS = [
    re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|private[_-]?key)\b\s*[:=]\s*['\"]?[^'\"\s]{6,}"),
    re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s:@/]+:[^\s:@/]+@[^\s]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
]

_FILLER_PREFIX_RE = re.compile(
    r"(?i)^(?:please|pls|can you|could you|would you|i want you to|make sure to|make sure|"
    r"remember to|remember that|remember this|note that|keep in mind|bear in mind|"
    r"from now on|we decided|we've decided|we have decided|i decided|i've decided|i have decided|"
    r"decision)\b[\s:,-]*"
)
_MEMORY_INTENT_RE = re.compile(
    r"(?i)(?:\bremember\b|\bnote\s+(?:that|this)\b|\bkeep\s+in\s+mind\b|\bbear\s+in\s+mind\b|"
    r"\bfrom\s+now\s+on\b|\b(?:i|we)\s+(?:always|never)\b|\b(?:my|our)\s+preferred\b|"
    r"\b(?:i|we)\s+prefer\b|\b(?:we|i)\s+(?:have\s+)?decided\b|\bdecision\s*:)"
)

_DURABLE_SIGNALS: list[tuple[tuple[str, ...], str, float, str]] = [
    (("decision:", "we decided", "we've decided", "we have decided", "i decided"), "explicit decision", 0.55, "decision"),
    (("remember this", "remember that", "please remember", "remember to"), "explicit remember request", 0.5, "fact"),
    (("from now on",), "standing instruction", 0.5, "preference"),
    (("my preferred", "i prefer", "we prefer", "my preference"), "stated preference", 0.5, "preference"),
    (("keep in mind", "bear in mind", "note that"), "durable note", 0.45, "fact"),
    (("never ", "always "), "unconditional rule", 0.45, "preference"),
    (("follow up", "follow-up", "action item", "todo:", "to do:"), "open follow-up", 0.4, "follow_up"),
]


@dataclass
class MemoryRecord:
    memory_id: str
    text: str
    status: str = "draft"
    memory_type: str = "fact"
    scope: str = "global"
    context_pack: str = "All notes"
    confidence: float = 0.5
    created: str = ""
    updated: str = ""
    ttl_days: int | None = None
    supersedes: str | None = None
    superseded_by: str | None = None
    source_answer_id: str | None = None
    source_paths: list[str] = field(default_factory=list)
    provenance: str = "runtime"
    target_note: str | None = None
    rationale: str = ""
    tags: list[str] = field(default_factory=list)
    path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict, *, path: str = "") -> MemoryRecord:
        return cls(
            memory_id=str(data.get("memory_id") or (_path_stem(path) if path else "")),
            text=str(data.get("text") or ""),
            status=str(data.get("status") or "draft"),
            memory_type=str(data.get("memory_type") or "fact"),
            scope=str(data.get("scope") or "global"),
            context_pack=str(data.get("context_pack") or "All notes"),
            confidence=_coerce_float(data.get("confidence"), 0.5),
            created=str(data.get("created") or ""),
            updated=str(data.get("updated") or ""),
            ttl_days=_coerce_optional_int(data.get("ttl_days")),
            supersedes=_coerce_optional_str(data.get("supersedes")),
            superseded_by=_coerce_optional_str(data.get("superseded_by")),
            source_answer_id=_coerce_optional_str(data.get("source_answer_id")),
            source_paths=_coerce_str_list(data.get("source_paths")),
            provenance=str(data.get("provenance") or "runtime"),
            target_note=_coerce_optional_str(data.get("target_note")),
            rationale=str(data.get("rationale") or ""),
            tags=_coerce_str_list(data.get("tags")),
            path=str(data.get("path") or path),
        )


@dataclass
class MemoryCandidate:
    text: str
    memory_type: str = "fact"
    scope: str = "global"
    context_pack: str = "All notes"
    confidence: float = 0.4
    rationale: str = ""
    target_note: str | None = None
    tags: list[str] = field(default_factory=list)
    ttl_days: int | None = None


class MemoryStore:
    def __init__(
        self,
        vault_root: Path | str,
        memory_dir: str | None = None,
        embedder: EmbeddingModel | None = None,
    ):
        self.vault_root = Path(vault_root)
        resolved = memory_dir if memory_dir is not None else os.getenv("MEMORY_STORE_PATH")
        resolved = resolved or DEFAULT_MEMORY_DIR
        memory_path = Path(resolved)
        if not memory_path.is_absolute():
            memory_path = self.vault_root / memory_path
        self.memory_dir = memory_path
        self._embedder = embedder

    @property
    def embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = HashEmbeddingModel()
        return self._embedder

    def propose(
        self,
        candidate: MemoryCandidate,
        *,
        source_answer_id: str | None = None,
        source_paths: list[str] | None = None,
        provenance: str = "runtime",
        query: str = "",
    ) -> MemoryRecord:
        text = _clean_statement(candidate.text) or _clean_statement(query)
        if not text:
            raise ValueError("memory text is required")
        now = _utcnow()
        record = MemoryRecord(
            memory_id=_new_memory_id(now),
            text=text,
            status="draft",
            memory_type=candidate.memory_type,
            scope=candidate.scope,
            context_pack=candidate.context_pack,
            confidence=_coerce_float(candidate.confidence, 0.4),
            created=now.isoformat(),
            updated=now.isoformat(),
            ttl_days=candidate.ttl_days,
            source_answer_id=source_answer_id,
            source_paths=list(source_paths or []),
            provenance=provenance,
            target_note=candidate.target_note,
            rationale=candidate.rationale,
            tags=list(candidate.tags),
        )
        return self._write(record)

    def list(self, status: str | None = None) -> list[MemoryRecord]:
        if not self.memory_dir.exists():
            return []
        records: list[MemoryRecord] = []
        for path in sorted(self.memory_dir.glob("*.md")):
            record = self._read(path)
            if record is None:
                continue
            if status is not None and record.status != status:
                continue
            records.append(record)
        records.sort(key=lambda item: (item.created, item.memory_id))
        return records

    def get(self, memory_id: str) -> MemoryRecord | None:
        path = self._record_path(memory_id)
        if path is None or not path.exists():
            return None
        return self._read(path)

    def decide(self, memory_id: str, status: str) -> MemoryRecord:
        if status not in ALLOWED_DECISION_STATUSES:
            raise ValueError("status must be approved, rejected, or forgotten")
        record = self.get(memory_id)
        if record is None:
            raise KeyError(f"unknown memory_id: {memory_id}")
        record.status = status
        if status == "approved" and record.target_note:
            marker = "Approval recorded; apply to target note via `memory apply`."
            if marker not in record.rationale:
                record.rationale = f"{record.rationale} {marker}".strip()
        record.updated = _utcnow().isoformat()
        self._write(record)
        return record

    def forget(self, memory_id: str) -> MemoryRecord:
        return self.decide(memory_id, "forgotten")

    def supersede(self, old_id: str, new_id: str) -> None:
        old = self.get(old_id)
        new = self.get(new_id)
        if old is None or new is None:
            raise KeyError("both memory records must exist to supersede")
        now = _utcnow().isoformat()
        old.status = "superseded"
        old.superseded_by = new.memory_id
        old.updated = now
        new.supersedes = old.memory_id
        new.updated = now
        self._write(old)
        self._write(new)

    # `MemoryStore.list` shadows the builtin inside the class body, so annotations
    # declared after it must use `builtins.list` for type checkers to resolve them.
    def approved(self) -> builtins.list[MemoryRecord]:
        return self.list(status="approved")

    def find_similar(self, text: str, scope: str, threshold: float = 0.9) -> builtins.list[tuple[MemoryRecord, float]]:
        target = self.embedder.embed(text)
        matches: list[tuple[MemoryRecord, float]] = []
        for record in self.list():
            if record.scope != scope or record.status not in _ELIGIBLE_SIMILARITY_STATUSES or not record.text:
                continue
            score = cosine(target, self.embedder.embed(record.text))
            if score >= threshold:
                matches.append((record, score))
        matches.sort(key=lambda item: item[1], reverse=True)
        return matches

    def decay_score(self, record: MemoryRecord, now: datetime | None = None) -> float:
        reference = now or _utcnow()
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=UTC)
        confidence = _coerce_float(record.confidence, 0.0)
        created = _parse_timestamp(record.created)
        age_days = 0.0
        if created is not None:
            age_days = max(0.0, (reference - created).total_seconds() / 86400.0)
        half_life = record.ttl_days if record.ttl_days and record.ttl_days > 0 else _DEFAULT_HALF_LIFE_DAYS
        return max(0.0, min(1.0, confidence * (0.5 ** (age_days / half_life))))

    def stats(self) -> dict:
        records = self.list()
        by_status: dict[str, int] = {}
        by_type: dict[str, int] = {}
        for record in records:
            by_status[record.status] = by_status.get(record.status, 0) + 1
            by_type[record.memory_type] = by_type.get(record.memory_type, 0) + 1
        return {"total": len(records), "by_status": by_status, "by_type": by_type}

    def _record_path(self, memory_id: str) -> Path | None:
        if not memory_id or _MEMORY_ID_RE.match(memory_id) is None:
            return None
        return self.memory_dir / f"{memory_id}.md"

    def _read(self, path: Path) -> MemoryRecord | None:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
        frontmatter, body = _parse_frontmatter(raw)
        if not _is_memory_record(frontmatter):
            return None
        data = dict(frontmatter)
        data["memory_id"] = path.stem
        data["text"] = _extract_body_text(body)
        return MemoryRecord.from_dict(data, path=_relative_path(path, self.vault_root))

    def _write(self, record: MemoryRecord) -> MemoryRecord:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        path = self.memory_dir / f"{record.memory_id}.md"
        path.write_text(_render_note(record), encoding="utf-8")
        record.path = _relative_path(path, self.vault_root)
        return record


def extract_memory_candidates(
    query: str,
    answer: str = "",
    *,
    route: Route | None = None,
    llm: Any = None,
) -> list[MemoryCandidate]:
    source = (query or "").strip()
    if not source:
        return []
    lowered = source.lower()
    for phrases, rationale, confidence, memory_type in _DURABLE_SIGNALS:
        if any(phrase in lowered for phrase in phrases):
            text = _clean_statement(source) or _redact(source)
            if not text:
                continue
            scope, context_pack = _scope_from_route(route)
            return [
                MemoryCandidate(
                    text=text,
                    memory_type=memory_type,
                    scope=scope,
                    context_pack=context_pack,
                    confidence=confidence,
                    rationale=rationale,
                )
            ]
    return []


def should_propose_memory(query: str) -> bool:
    text = (query or "").strip()
    if not text or _redact(text) != text:
        return False
    return _MEMORY_INTENT_RE.search(text) is not None


def _new_memory_id(when: datetime) -> str:
    return f"mem-{when.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _parse_timestamp(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _path_stem(path: str) -> str:
    return Path(path).stem


def _relative_path(path: Path, root: Path | str) -> str:
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.name


def _scope_from_route(route: Route | None) -> tuple[str, str]:
    if route is None:
        return "global", "All notes"
    domain = str(getattr(route, "domain", "") or "").strip()
    context_pack = str(getattr(route, "context_pack", "") or "").strip()
    if not domain or domain == "unknown":
        domain = "global"
    if not context_pack:
        context_pack = "All notes" if domain == "global" else domain
    return domain, context_pack


def _redact(text: str) -> str:
    redacted = str(text or "")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[redacted]", redacted)
    return redacted


def _clean_statement(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    for _ in range(4):
        stripped = _FILLER_PREFIX_RE.sub("", cleaned).strip()
        if stripped == cleaned:
            break
        cleaned = stripped
    cleaned = _redact(cleaned).strip(" .;:-\t")
    return cleaned[:400].strip()


def _short_text(text: str, limit: int = 80) -> str:
    flat = re.sub(r"\s+", " ", text or "").strip()
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"


def _render_note(record: MemoryRecord) -> str:
    frontmatter = {
        "type": "memory-proposal",
        "doc_type": "memory",
        "collection_role": "memory",
        "status": record.status,
        "memory_type": record.memory_type,
        "scope": record.scope,
        **({"domain": record.scope} if record.scope != "global" else {}),
        "context_pack": record.context_pack,
        "confidence": record.confidence,
        "created": record.created,
        "updated": record.updated,
        "ttl_days": record.ttl_days,
        "supersedes": record.supersedes,
        "superseded_by": record.superseded_by,
        "source_answer_id": record.source_answer_id,
        "source_paths": list(record.source_paths),
        "provenance": record.provenance,
        "target_note": record.target_note,
        "rationale": record.rationale,
        "tags": list(record.tags),
        "security_scope": "safe",
        "agent_exposed": record.status == "approved",
    }
    lines = ["---"]
    lines.extend(f"{key}: {_encode_scalar(value)}" for key, value in frontmatter.items())
    lines.append("---")
    lines.append("")
    lines.append(f"# {record.memory_type} — {_short_text(record.text)}")
    lines.append("")
    if record.text:
        lines.append(record.text)
        lines.append("")
    lines.append("## Provenance")
    if record.source_paths:
        lines.extend(f"- [[{source}]]" for source in record.source_paths)
    else:
        lines.append(f"- provenance: {record.provenance}")
    return "\n".join(lines).rstrip() + "\n"


def _extract_body_text(body: str) -> str:
    lines = body.splitlines()
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index < len(lines) and lines[index].startswith("# "):
        index += 1
    collected: list[str] = []
    for line in lines[index:]:
        if line.startswith("## "):
            break
        collected.append(line)
    return "\n".join(collected).strip()


def _encode_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return _encode_list(list(value))
    text = str(value)
    if not text:
        return '""'
    if text.lower() in _RESERVED_SCALARS or _SAFE_SCALAR_RE.match(text) is None:
        return json.dumps(text)
    return text


def _encode_list(items: list[Any]) -> str:
    if not items:
        return "[]"
    if all(_is_simple_scalar(item) for item in items):
        return "[" + ", ".join(_encode_scalar(item) for item in items) + "]"
    return json.dumps(list(items), default=str)


def _is_simple_scalar(value: Any) -> bool:
    if value is None or isinstance(value, bool) or isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        return bool(value) and value.lower() not in _RESERVED_SCALARS and _SAFE_SCALAR_RE.match(value) is not None
    return False


def _is_memory_record(frontmatter: dict[str, Any]) -> bool:
    marker = str(frontmatter.get("type") or "").strip().lower()
    if marker == "memory-proposal":
        return True
    if marker and marker not in {"memory", "memory-record"}:
        return False
    doc_type = str(frontmatter.get("doc_type") or frontmatter.get("collection_role") or "").strip().lower()
    return doc_type == "memory"


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    frontmatter: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split(":", 1)
        frontmatter[key.strip()] = _parse_value(value)
    return frontmatter, raw[match.end() :]


def _parse_value(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return ""
    if text.startswith("[") and text.endswith("]"):
        return _parse_list(text)
    if text[0] in "\"'":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text.strip("\"'")
    lowered = text.lower()
    if lowered in _RESERVED_SCALARS:
        return None if lowered in {"null", "~"} else lowered == "true"
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text):
        return float(text)
    return text


def _parse_list(text: str) -> list[Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_value(item) for item in inner.split(",")]
    return list(parsed) if isinstance(parsed, list) else []


def _coerce_float(value: Any, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return default
    return default


def _coerce_optional_int(value: Any) -> int | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _coerce_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            value = _parse_list(text)
        else:
            return [text]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    return []


__all__ = [
    "MemoryCandidate",
    "MemoryRecord",
    "MemoryStore",
    "extract_memory_candidates",
    "should_propose_memory",
]
