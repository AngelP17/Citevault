from __future__ import annotations

import pytest

from citevault.runtime import NOT_FOUND, ObsidianRuntime, clear_shared_indexers


@pytest.fixture(autouse=True)
def fresh_cache():
    clear_shared_indexers()
    yield
    clear_shared_indexers()


def ask(vault, query):
    return ObsidianRuntime(vault, reuse_index=True).query(query)


def sources(result):
    return [item["source"] for item in result["citations"]]


def test_second_question_reads_no_unchanged_note(make_vault):
    vault = make_vault({"Kitchen/Oven.md": "Breaker 14 feeds the oven.", "Garden/Beds.md": "Water the tomato beds at dawn."})
    first = ask(vault, "Which breaker feeds the oven?")
    second = ask(vault, "When do I water the tomato beds?")
    assert first["index_stats"].indexed_files == 2
    assert second["index_stats"].indexed_files == 0
    assert sources(second) == ["Garden/Beds.md"]


def test_edits_new_notes_and_deletions_are_seen(make_vault):
    vault = make_vault({"Kitchen/Oven.md": "Breaker 14 feeds the oven."})
    assert "Breaker 14" in ask(vault, "Which breaker feeds the oven?")["answer"]

    (vault / "Kitchen/Oven.md").write_text("Breaker 22 feeds the oven since the rewiring.", encoding="utf-8")
    edited = ask(vault, "Which breaker feeds the oven?")
    assert edited["index_stats"].changed_files == 1
    assert "Breaker 22" in edited["answer"] and "Breaker 14" not in edited["answer"]

    (vault / "Garden").mkdir()
    (vault / "Garden/Beds.md").write_text("Water the tomato beds at dawn.", encoding="utf-8")
    assert sources(ask(vault, "When do I water the tomato beds?")) == ["Garden/Beds.md"]

    (vault / "Garden/Beds.md").unlink()
    assert ask(vault, "When do I water the tomato beds?")["answer"] == NOT_FOUND


def test_a_note_that_gains_a_secret_is_held_back(make_vault):
    vault = make_vault({"Ops/Deploy.md": "Deploy from the release branch on Fridays."})
    assert sources(ask(vault, "When do we deploy?")) == ["Ops/Deploy.md"]
    (vault / "Ops/Deploy.md").write_text("Deploy on Fridays.\napi_key = abcdefghijklmnop", encoding="utf-8")
    assert ask(vault, "When do we deploy?")["answer"] == NOT_FOUND


def test_a_settings_change_starts_a_new_index(make_vault, monkeypatch):
    vault = make_vault({"a.md": "The proofer runs at 27 degrees."})
    assert ask(vault, "How warm is the proofer?")["index_stats"].indexed_files == 1
    monkeypatch.setenv("CITEVAULT_EMBEDDING_DIMENSIONS", "64")
    assert ask(vault, "How warm is the proofer?")["index_stats"].indexed_files == 1


def test_a_persistent_store_drops_a_note_that_gains_a_secret(make_vault, monkeypatch):
    monkeypatch.setenv("CITEVAULT_VECTOR_STORE", "sqlite")
    vault = make_vault({"Ops/Deploy.md": "Deploy from the release branch on Fridays."})
    assert sources(ObsidianRuntime(vault).query("When do we deploy?")) == ["Ops/Deploy.md"]
    (vault / "Ops/Deploy.md").write_text("Deploy on Fridays.\napi_key = abcdefghijklmnop", encoding="utf-8")
    assert ObsidianRuntime(vault).query("When do we deploy?")["answer"] == NOT_FOUND
