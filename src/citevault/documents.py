from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import Any

from .config import VaultRules
from .schema import Document, normalize_path

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")


def parse_scalar(value: str) -> Any:
    cleaned = value.strip().strip('"').strip("'")
    if cleaned.lower() == "true":
        return True
    if cleaned.lower() == "false":
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return [item.strip().strip('"').strip("'") for item in cleaned[1:-1].split(",") if item.strip()]
    return cleaned


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    frontmatter: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split(":", 1)
        frontmatter[key.strip()] = parse_scalar(value)
    return frontmatter, text[match.end() :]


def extract_wikilinks(text: str) -> list[str]:
    seen: set[str] = set()
    links: list[str] = []
    for raw in WIKILINK_RE.findall(text):
        target = raw.strip()
        if target and target not in seen:
            seen.add(target)
            links.append(target)
    return links


def doc_id_for_path(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]


def infer_domain(path: str, frontmatter: dict[str, Any], rules: VaultRules | None = None) -> str:
    """A note's own ``domain:`` wins, then the folder it sits in."""
    explicit = frontmatter.get("domain")
    if explicit:
        return str(explicit)
    return rules.domain_for_path(path) if rules else "unknown"


def infer_doc_type(path: str, frontmatter: dict[str, Any]) -> str:
    explicit = frontmatter.get("doc_type") or frontmatter.get("type")
    if explicit:
        return str(explicit)
    lowered = path.lower()
    if lowered.startswith("agent skills/"):
        return "skill"
    # Only Citevault's own folder. A note called "Memory palace.md" is an ordinary note.
    if lowered.startswith("agent memory/") or frontmatter.get("collection_role") == "memory":
        return "memory"
    return "knowledge"


def collection_for_doc_type(doc_type: str) -> str:
    if doc_type == "skill":
        return "obsidian_skills"
    if doc_type == "memory":
        return "obsidian_memory"
    return "obsidian_knowledge"


def agent_exposed_for(doc_type: str, frontmatter: dict[str, Any]) -> bool:
    if "agent_exposed" in frontmatter:
        value = frontmatter["agent_exposed"]
        if isinstance(value, str):
            return value.strip().lower() == "true"
        return bool(value)
    return doc_type != "memory"


def load_markdown(path: Path, root: Path) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return load_markdown_text(raw, normalize_path(path, root))


def load_markdown_text(raw: str, relative_path: str) -> Document:
    frontmatter, body = parse_frontmatter(raw)
    path = Path(relative_path)
    title = str(frontmatter.get("title") or path.stem)
    return Document(
        doc_id=doc_id_for_path(relative_path),
        path=relative_path,
        title=title,
        text=body,
        frontmatter=frontmatter,
        links_out=extract_wikilinks(body),
        updated=str(frontmatter.get("updated") or date.today().isoformat()),
    )
