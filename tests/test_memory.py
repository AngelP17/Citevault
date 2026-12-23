from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from citevault.memory import MemoryCandidate, MemoryRecord, MemoryStore
from citevault.memory_context import build_memory_lane
from citevault.routing import DomainRouter
from citevault.runtime import ObsidianRuntime


def test_capture_is_opt_in_and_only_ever_a_draft(make_vault, monkeypatch):
    vault = make_vault({"a.md": "# A\nCroissants bake on Saturday."})
    query = "From now on, list croissants first"
    assert ObsidianRuntime(vault).query(query)["memory_proposal"] is None
    monkeypatch.setenv("CITEVAULT_MEMORY_CAPTURE", "1")
    proposal = ObsidianRuntime(vault).query(query)["memory_proposal"]
    assert proposal["status"] == "draft"
    assert build_memory_lane(MemoryStore(vault), "croissants", DomainRouter().route(query))["memory_hits"] == []
    MemoryStore(vault).decide(proposal["memory_id"], "approved")
    assert build_memory_lane(MemoryStore(vault), "croissants", DomainRouter().route(query))["memory_hits"]


def test_secrets_are_redacted_before_a_memory_is_saved(tmp_path):
    record = MemoryStore(tmp_path).propose(MemoryCandidate(text="the password: hunter2hunter2 is old"))
    assert "hunter2" not in (tmp_path / record.path).read_text(encoding="utf-8")


def test_a_memory_id_cannot_leave_the_memory_folder(tmp_path):
    (tmp_path / "outside.md").write_text("---\ndoc_type: memory\n---\nx", encoding="utf-8")
    assert MemoryStore(tmp_path).get("../outside") is None


def test_newer_memory_replaces_a_near_duplicate(tmp_path):
    store = MemoryStore(tmp_path)
    old = store.propose(MemoryCandidate(text="Order flour before noon on Friday"))
    new = store.propose(MemoryCandidate(text="Order flour before noon on Friday always"))
    assert old.memory_id in {record.memory_id for record, _ in store.find_similar(new.text, "global", threshold=0.8)}
    store.supersede(old.memory_id, new.memory_id)
    assert store.get(old.memory_id).status == "superseded"
    assert store.get(new.memory_id).supersedes == old.memory_id


def test_old_memories_fade(tmp_path):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    store = MemoryStore(tmp_path)
    fresh, aged = (
        store.decay_score(MemoryRecord("m", "x", confidence=1.0, created=(now - timedelta(days=days)).isoformat()), now=now)
        for days in (0, 90)
    )
    assert (fresh, aged) == (1.0, pytest.approx(0.5))
