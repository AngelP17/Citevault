from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "demo_vault"


@pytest.fixture(autouse=True)
def isolated(tmp_path_factory, monkeypatch) -> Path:
    """No test may read this machine's settings or write outside its own folder."""
    home = tmp_path_factory.mktemp("citevault-home")
    for name in list(os.environ):
        if name.startswith(("CITEVAULT_", "OBSIDIAN_", "MCPORTER_", "MEMORY_STORE")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("CITEVAULT_HOME", str(home))
    return home


@pytest.fixture
def make_vault(tmp_path):
    def build(notes: dict[str, str]) -> Path:
        root = tmp_path / "vault"
        for name, text in notes.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    return build
