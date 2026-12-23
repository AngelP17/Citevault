from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunker
from .config import VaultRules, load_rules
from .documents import load_markdown_text
from .embeddings import EmbeddingModel, embedding_fingerprint, embedding_model_from_env
from .graph import build_graph_manifest
from .index_lock import IndexLock
from .manifest import Manifest
from .schema import Document, IndexedVault
from .security import GateDecision, SecretGate
from .state import manifest_path as default_manifest_path
from .vault_sources import FilesystemVaultSource, VaultSource
from .vectorstore import MemoryStore, QdrantStore, SQLiteStore, store_from_env


@dataclass
class IndexStats:
    scanned: int = 0
    indexed_files: int = 0
    skipped_files: int = 0
    changed_files: int = 0
    chunks_upserted: int = 0
    chunks_deleted: int = 0


class IncrementalIndexer:
    def __init__(
        self,
        vault_root: Path,
        manifest_path: Path | None = None,
        gate: SecretGate | None = None,
        chunker: Chunker | None = None,
        embedder: EmbeddingModel | None = None,
        store: MemoryStore | SQLiteStore | QdrantStore | None = None,
        vault_source: VaultSource | None = None,
        rules: VaultRules | None = None,
    ):
        self.vault_root = vault_root
        self.rules = rules or load_rules(vault_root)
        self.manifest = Manifest.load(manifest_path or default_manifest_path())
        self.gate = gate or SecretGate()
        self.chunker = chunker or Chunker(rules=self.rules)
        self.embedder = embedder or embedding_model_from_env()
        self.store = store or store_from_env()
        self.vault_source = vault_source or FilesystemVaultSource(vault_root)
        # Parsed note and secret-gate decision, by path and content hash, so an
        # unchanged note is not parsed or scanned again on the next run.
        self._checked: dict[tuple[str, str], tuple[Document, GateDecision]] = {}

    def run(self) -> tuple[IndexedVault, IndexStats]:
        with IndexLock():
            return self._run_locked()

    def _run_locked(self) -> tuple[IndexedVault, IndexStats]:
        stats = IndexStats()
        fingerprint = {"embedding": embedding_fingerprint(self.embedder), "chunking": self.chunker.fingerprint()}
        stale_chunks = self.manifest.reset_for_fingerprint(fingerprint)
        if stale_chunks:
            self.store.delete(stale_chunks)
            stats.chunks_deleted += len(stale_chunks)
        documents = []
        current_paths: set[str] = set()
        checked: dict[tuple[str, str], tuple[Document, GateDecision]] = {}
        for vault_file in self.vault_source.list_markdown():
            stats.scanned += 1
            relative = vault_file.path
            current_paths.add(relative)
            key = (relative, vault_file.content_hash)
            cached = self._checked.get(key)
            if cached is None:
                doc = load_markdown_text(vault_file.text, relative)
                cached = (doc, self.gate.check(relative, doc.text, doc.frontmatter))
            checked[key] = cached
            doc, decision = cached
            if not decision.allowed:
                stats.skipped_files += 1
                # A note that was allowed before and is held back now must leave the index.
                held_back = self.manifest.files.pop(relative, {}).get("chunk_ids", [])
                if held_back:
                    self.store.delete(held_back)
                    stats.chunks_deleted += len(held_back)
                continue
            documents.append(doc)
            file_hash = vault_file.content_hash
            old_chunk_ids = self.manifest.files.get(relative, {}).get("chunk_ids", [])
            if not self.manifest.changed(relative, file_hash) and self.store.has_any(old_chunk_ids):
                continue
            changed = self.manifest.changed(relative, file_hash)
            if changed:
                stats.changed_files += 1
            chunks = self.chunker.chunk_document(doc)
            vectors = self.embedder.embed_many([chunk.text for chunk in chunks])
            embedded = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                embedded.append(
                    type(chunk)(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        path=chunk.path,
                        title=chunk.title,
                        text=chunk.text,
                        metadata=chunk.metadata,
                        embedding=vector,
                    )
                )
            by_collection: dict[str, list] = {}
            for chunk in embedded:
                by_collection.setdefault(chunk.metadata["collection"], []).append(chunk)
            if changed and old_chunk_ids:
                self.store.delete(old_chunk_ids)
            for collection, collection_chunks in by_collection.items():
                self.store.upsert(collection, collection_chunks)
            self.manifest.record(relative, file_hash, [chunk.chunk_id for chunk in embedded])
            stats.indexed_files += 1
            stats.chunks_upserted += len(embedded)
        deleted = self.manifest.remove_missing(current_paths)
        self.store.delete(deleted)
        stats.chunks_deleted += len(deleted)
        self._checked = checked
        self.manifest.save()
        graph_nodes = build_graph_manifest(documents, self.rules)
        indexed = IndexedVault(
            self.store.all_chunks(), {name: list(bucket.values()) for name, bucket in self.store.collections.items()}, graph_nodes
        )
        return indexed, stats
