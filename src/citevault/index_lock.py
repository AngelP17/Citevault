from __future__ import annotations

import os
import time
from pathlib import Path

from .state import state_dir


class IndexLock:
    def __init__(self, path: Path | None = None):
        self.path = path or state_dir() / "index.lock"
        self.acquired = False

    def __enter__(self) -> IndexLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stale_seconds = max(30, int(os.getenv("CITEVAULT_INDEX_LOCK_STALE_SECONDS", "900")))
        if self.path.exists() and time.time() - self.path.stat().st_mtime > stale_seconds:
            self.path.unlink(missing_ok=True)
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            owner = self.path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"index writer is already active ({owner or 'unknown owner'})") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(f"pid={os.getpid()}\n")
        self.acquired = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.acquired:
            self.path.unlink(missing_ok=True)
            self.acquired = False
