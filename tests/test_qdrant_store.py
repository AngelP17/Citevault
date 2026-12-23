from __future__ import annotations

import pytest

from citevault.schema import Chunk
from citevault.vectorstore import QdrantStore

qdrant_client = pytest.importorskip("qdrant_client")


def test_round_trip(monkeypatch):
    monkeypatch.setenv("CITEVAULT_EMBEDDING_DIMENSIONS", "3")
    store = QdrantStore(url=":memory:", collection_name="contract", client=qdrant_client.QdrantClient(":memory:"))
    metadata = {"domain": "kitchen", "security_scope": "safe", "agent_exposed": True}
    store.upsert("obsidian_knowledge", [Chunk("c1", "d1", "Kitchen/Oven.md", "Oven", "deck oven", metadata, [1.0, 0.0, 0.0])])
    hits = store.search_dense([1.0, 0.0, 0.0], ["obsidian_knowledge"], {"domain": "kitchen"}, top_k=1)
    assert [hit.chunk.path for hit in hits] == ["Kitchen/Oven.md"]
    assert store.search_dense([1.0, 0.0, 0.0], ["obsidian_knowledge"], {"domain": "business"}, top_k=1) == []
    store.delete(["c1"])
    assert not store.has_any(["c1"])
