from __future__ import annotations

from citevault.config import load_rules
from citevault.graph import GraphExpander, GraphExpansionConfig
from citevault.indexer import IncrementalIndexer
from citevault.retrieval import HybridRetriever, SparseIndex, rerank
from citevault.routing import DomainRouter, filter_for_route
from citevault.schema import Chunk, SearchHit
from citevault.vectorstore import MemoryStore, SQLiteStore

from .conftest import DEMO, REPO

SAFE = {"agent_exposed": True, "security_scope": "safe"}


def chunk(name: str, path: str, title: str, text: str) -> Chunk:
    return Chunk(name, path, path, title, text, {"collection": "obsidian_knowledge", **SAFE})


CHUNKS = [
    chunk("a", "Kitchen/Oven.md", "Oven Runbook", "deck oven breaker reset"),
    chunk("b", "Kitchen/Oven.md", "Oven Details", "deck oven breaker thermometer"),
    chunk("c", "Kitchen/Panel.md", "Electrical Panel", "oven breaker location by the back door"),
    chunk("d", "Personal/Travel.md", "Travel", "two weeks at the coast"),
]


def test_router_uses_whole_words(make_vault):
    vault = make_vault({"citevault.yaml": "domains:\n  ai:\n    folders: [AI]\n    keywords: [rag]\n"})
    router = DomainRouter(load_rules(vault))
    assert router.route("How does RAG work?").domain == "ai"
    assert router.route("Where is the storage unit?").domain == "unknown"


def test_a_tie_between_domains_searches_everything(make_vault):
    vault = make_vault({"citevault.yaml": "domains:\n  a:\n    keywords: [oven]\n  b:\n    keywords: [budget]\n"})
    assert DomainRouter(load_rules(vault)).route("oven budget").domain == "unknown"


def test_a_preferred_skill_does_not_outrank_the_note_that_answers():
    """The skill used to come first on every routed question, whatever was asked."""
    rules = load_rules(DEMO)
    indexer = IncrementalIndexer(DEMO, rules=rules)
    indexer.run()
    query = "Which breaker feeds the oven?"
    hits, _ = HybridRetriever(indexer.store, indexer.embedder).retrieve(query, DomainRouter(rules).route(query))
    assert hits[0].chunk.path == "Kitchen/Oven Runbook.md"


def test_without_rules_every_note_is_searched():
    route = DomainRouter().route("anything")
    assert route.domain == "unknown"
    assert "domain" not in route.required_filters


def test_a_routed_question_never_returns_another_domain():
    rules = load_rules(DEMO)
    indexer = IncrementalIndexer(DEMO, rules=rules)
    indexed, _ = indexer.run()
    query = "The oven is not reaching temperature"
    route = DomainRouter(rules).route(query)
    hits, _ = HybridRetriever(indexer.store, indexer.embedder).retrieve(query, route)
    hits += GraphExpander(indexed.graph_nodes, indexed.chunks).expand(hits, filter_for_route(route))
    assert route.domain == "kitchen"
    assert {hit.chunk.metadata["domain"] for hit in hits} == {"kitchen"}


def test_keyword_search_skips_unrelated_notes():
    names = [hit.chunk.chunk_id for hit in SparseIndex(CHUNKS).search("oven breaker", SAFE, ["obsidian_knowledge"])]
    assert set(names) == {"a", "b", "c"}


def test_rerank_prefers_a_second_note_over_a_repeat():
    hits = [SearchHit(CHUNKS[0], 3.0, "dense+sparse"), SearchHit(CHUNKS[1], 2.95, "sparse"), SearchHit(CHUNKS[2], 3.2, "sparse")]
    assert [hit.chunk.path for hit in rerank("oven breaker", hits, 2)] == ["Kitchen/Oven.md", "Kitchen/Panel.md"]


def links_vault(make_vault):
    return make_vault(
        {
            "Kitchen/Hub.md": "---\ndomain: kitchen\n---\nSee [[Kitchen/Spoke]] and [[Business/Cross]] and [[Kitchen/Hidden]].",
            "Kitchen/Spoke.md": "---\ndomain: kitchen\n---\nReached by a link that includes the folder.",
            "Business/Cross.md": "---\ndomain: business\n---\nAnother domain.",
            "Kitchen/Hidden.md": "---\ndomain: kitchen\nsecurity_scope: secret\n---\nNot for agents.",
        }
    )


def test_links_resolve_but_respect_domains_and_secrets(make_vault):
    indexed, _ = IncrementalIndexer(links_vault(make_vault)).run()
    seed = [SearchHit(next(item for item in indexed.chunks if item.path == "Kitchen/Hub.md"), 1.0, "seed")]

    def reach(config=None):
        return {hit.chunk.path for hit in GraphExpander(indexed.graph_nodes, indexed.chunks, config).expand(seed, {})}

    assert reach() == {"Kitchen/Spoke.md"}
    assert reach(GraphExpansionConfig(allowed_cross_domain=True)) == {"Kitchen/Spoke.md", "Business/Cross.md"}


def test_only_changed_notes_are_indexed_again(make_vault):
    vault = make_vault({"a.md": "# A\nfirst", "b.md": "# B\nsecond"})
    store = MemoryStore()
    assert IncrementalIndexer(vault, store=store).run()[1].changed_files == 2
    assert IncrementalIndexer(vault, store=store).run()[1].changed_files == 0
    (vault / "a.md").write_text("# A\nedited", encoding="utf-8")
    (vault / "b.md").unlink()
    indexed, stats = IncrementalIndexer(vault, store=store).run()
    assert (stats.changed_files, stats.chunks_deleted) == (1, 1)
    assert [item.path for item in indexed.chunks] == ["a.md"]


def test_moving_a_folder_to_another_domain_rebuilds_the_index(make_vault):
    vault = make_vault({"Shop/a.md": "text"})
    store = MemoryStore()
    IncrementalIndexer(vault, store=store).run()
    (vault / "citevault.yaml").write_text("domains:\n  shop:\n    folders: [Shop]\n", encoding="utf-8")
    indexed, _ = IncrementalIndexer(vault, store=store).run()
    assert [item.metadata["domain"] for item in indexed.chunks] == ["shop"]


def test_sqlite_store_survives_a_restart(tmp_path):
    path = tmp_path / "vectors.sqlite"
    item = CHUNKS[0]
    SQLiteStore(path).upsert(
        "obsidian_knowledge", [Chunk(item.chunk_id, item.doc_id, item.path, item.title, item.text, item.metadata, [1.0, 0.0])]
    )
    assert SQLiteStore(path).search_dense([1.0, 0.0], ["obsidian_knowledge"], SAFE, 1)[0].chunk.path == item.path


def test_pointing_at_the_source_checkout_skips_fixtures():
    paths = [doc.path for doc in IncrementalIndexer(REPO).vault_source.list_markdown()]
    assert "README.md" in paths
    assert not any(path.startswith(("demo_vault/", "frontend/")) for path in paths)
