"""Optional per-vault rules, read from ``citevault.yaml`` at the vault root.

A vault without that file works fine: every note is searchable from every
question. The file is only needed to keep topics apart ("domains"), so that a
question about one of them never pulls notes from another.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RULES_FILENAME = "citevault.yaml"


class RulesError(ValueError):
    """Raised when a rules file exists but cannot be used."""


@dataclass(frozen=True)
class Domain:
    name: str
    folders: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    preferred_skills: tuple[str, ...] = ()


@dataclass(frozen=True)
class VaultRules:
    domains: dict[str, Domain] = field(default_factory=dict)

    def domain_for_path(self, path: str) -> str:
        """The domain whose folder contains the note. The longest folder wins."""
        lowered = path.lower()
        best, best_length = "unknown", 0
        for domain in self.domains.values():
            for folder in domain.folders:
                prefix = folder.strip("/").lower() + "/"
                if lowered.startswith(prefix) and len(prefix) > best_length:
                    best, best_length = domain.name, len(prefix)
        return best


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, (str, int, float)) for item in value):
        raise RulesError(f"{where} must be a list of words")
    return tuple(str(item) for item in value)


def rules_path(vault_root: Path | None) -> Path | None:
    override = os.getenv("CITEVAULT_RULES", "").strip()
    if override:
        return Path(override)
    return vault_root / RULES_FILENAME if vault_root is not None else None


def load_rules(vault_root: Path | None) -> VaultRules:
    path = rules_path(vault_root)
    if path is None or not path.exists():
        return VaultRules()
    import yaml  # type: ignore[import-untyped]

    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise RulesError(f"{path} is not valid YAML: {exc}") from exc
    raw = payload.get("domains", {}) if isinstance(payload, dict) else None
    if not isinstance(raw, dict):
        raise RulesError(f"{path}: 'domains' must be a mapping of domain name to settings")
    domains = {}
    for name, settings in raw.items():
        if not isinstance(settings, dict):
            raise RulesError(f"{path}: domain '{name}' must be a mapping")
        domains[str(name)] = Domain(
            name=str(name),
            folders=_strings(settings.get("folders"), f"{path}: {name}.folders"),
            keywords=_strings(settings.get("keywords"), f"{path}: {name}.keywords"),
            preferred_skills=_strings(settings.get("preferred_skills"), f"{path}: {name}.preferred_skills"),
        )
    return VaultRules(domains)
