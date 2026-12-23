from __future__ import annotations

import json
import uuid
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path

from .state import trace_dir


class JsonlLogger:
    """Append one line per question, so any answer can be inspected later."""

    def __init__(self, log_dir: Path | None = None):
        self.log_dir = log_dir or trace_dir()

    def log(self, payload: dict) -> str:
        answer_id = payload.get("answer_id") or str(uuid.uuid4())
        timestamp = datetime.now(UTC)
        row = {"timestamp": timestamp.isoformat(), "answer_id": answer_id, **payload}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{timestamp.date().isoformat()}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=self._default, sort_keys=True) + "\n")
        return answer_id

    @staticmethod
    def _default(value):
        if is_dataclass(value) and not isinstance(value, type):
            return asdict(value)
        return str(value)


def read_traces(log_dir: Path | None = None, limit: int | None = None) -> list[dict]:
    """Newest first."""
    rows: list[dict] = []
    for path in sorted((log_dir or trace_dir()).glob("*.jsonl"), reverse=True):
        for line in reversed(path.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    return rows
    return rows
