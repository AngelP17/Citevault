from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Manifest:
    path: Path
    files: dict[str, dict] = field(default_factory=dict)
    fingerprint: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Manifest:
        if not path.exists():
            return cls(path=path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(path=path, files=payload.get("files", {}), fingerprint=payload.get("fingerprint", {}))

    def reset_for_fingerprint(self, fingerprint: dict) -> list[str]:
        if self.fingerprint == fingerprint:
            return []
        old_chunk_ids = [chunk_id for item in self.files.values() for chunk_id in item.get("chunk_ids", [])]
        self.files.clear()
        self.fingerprint = fingerprint
        return old_chunk_ids

    def changed(self, relative_path: str, file_hash: str) -> bool:
        return self.files.get(relative_path, {}).get("hash") != file_hash

    def record(self, relative_path: str, file_hash: str, chunk_ids: list[str]) -> None:
        self.files[relative_path] = {"hash": file_hash, "chunk_ids": chunk_ids}

    def remove_missing(self, existing_paths: set[str]) -> list[str]:
        deleted_chunk_ids: list[str] = []
        for relative_path in list(self.files):
            if relative_path not in existing_paths:
                deleted_chunk_ids.extend(self.files[relative_path].get("chunk_ids", []))
                del self.files[relative_path]
        return deleted_chunk_ids

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"fingerprint": self.fingerprint, "files": self.files}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
