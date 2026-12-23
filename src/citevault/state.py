"""Where Citevault keeps its own files. Nothing here lives inside the vault."""

from __future__ import annotations

import os
from pathlib import Path


def state_dir() -> Path:
    return Path(os.getenv("CITEVAULT_HOME") or ".citevault")


def manifest_path() -> Path:
    return state_dir() / "manifest.json"


def trace_dir() -> Path:
    return state_dir() / "traces"


def report_dir() -> Path:
    return state_dir() / "reports"


def demo_vault() -> Path | None:
    """The fictional vault that ships with a source checkout."""
    candidate = Path(__file__).resolve().parents[2] / "demo_vault"
    return candidate if candidate.is_dir() else None
