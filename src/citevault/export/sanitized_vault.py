from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..documents import load_markdown_text
from ..security import SecretGate
from ..vault_sources import FilesystemVaultSource, VaultSource


@dataclass
class ExportStats:
    copied: int = 0
    skipped: int = 0


def export_sanitized_vault(vault: Path, out: Path, gate: SecretGate | None = None, source: VaultSource | None = None) -> ExportStats:
    gate = gate or SecretGate()
    source = source or FilesystemVaultSource(vault)
    stats = ExportStats()
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new folder")
    out.mkdir(parents=True)
    for vault_file in source.list_markdown():
        relative = vault_file.path
        doc = load_markdown_text(vault_file.text, relative)
        decision = gate.check(relative, doc.text, doc.frontmatter)
        if not decision.allowed:
            stats.skipped += 1
            continue
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(vault_file.text, encoding="utf-8")
        stats.copied += 1
    return stats
