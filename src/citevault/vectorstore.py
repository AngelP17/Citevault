from __future__ import annotations

import heapq
import json
import os
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid5

from .embeddings import cosine
from .schema import Chunk, SearchHit
from .state import state_dir


class VectorStore(Protocol):
    def all_chunks(self) -> list[Chunk]: ...
    def sparse_index(self): ...
    def search_dense(
        self, query_embedding: list[float], collections: list[str], filters: dict | None = None, top_k: int = 20
    ) -> list[SearchHit]: ...


def metadata_matches(metadata: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


@dataclass
class MemoryStore:
    collections: dict[str, dict[str, Chunk]] = field(default_factory=dict)
    _chunk_generation: int = field(default=0, init=False, repr=False)
    _sparse_index: object | None = field(default=None, init=False, repr=False)

    def _touch_chunks(self) -> None:
        self._chunk_generation += 1
        self._sparse_index = None

    def upsert(self, collection: str, chunks: Iterable[Chunk]) -> None:
        bucket = self.collections.setdefault(collection, {})
        for chunk in chunks:
            bucket[chunk.chunk_id] = chunk
        self._touch_chunks()

    def delete(self, chunk_ids: Iterable[str]) -> None:
        remove = set(chunk_ids)
        for bucket in self.collections.values():
            for chunk_id in list(bucket):
                if chunk_id in remove:
                    del bucket[chunk_id]
        if remove:
            self._touch_chunks()

    def all_chunks(self) -> list[Chunk]:
        return [chunk for bucket in self.collections.values() for chunk in bucket.values()]

    def sparse_index(self):
        from .retrieval import SparseIndex

        if self._sparse_index is None:
            self._sparse_index = SparseIndex(self.all_chunks())
        return self._sparse_index

    def has_any(self, chunk_ids: Iterable[str]) -> bool:
        wanted = set(chunk_ids)
        if not wanted:
            return False
        return any(chunk_id in bucket for bucket in self.collections.values() for chunk_id in wanted)

    def search_dense(
        self,
        query_embedding: list[float],
        collections: list[str],
        filters: dict | None = None,
        top_k: int = 20,
    ) -> list[SearchHit]:
        def candidates():
            for collection in collections:
                for chunk in self.collections.get(collection, {}).values():
                    if chunk.embedding is None or not metadata_matches(chunk.metadata, filters):
                        continue
                    yield SearchHit(chunk=chunk, score=cosine(query_embedding, chunk.embedding), source="dense")

        return heapq.nlargest(top_k, candidates(), key=lambda hit: hit.score)


class SQLiteStore:
    """Persistent local vector store using SQLite.

    If the optional sqlite-vec extension is unavailable, this still provides a
    durable exact-scan store over JSON vectors. That keeps local/private runs
    persistent without adding a mandatory binary dependency to CI.
    """

    def __init__(self, path: Path | str = ".citevault/vectors.sqlite"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._chunk_generation = 0
        self._sparse_index: object | None = None
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _touch_chunks(self) -> None:
        self._chunk_generation += 1
        self._sparse_index = None

    def _init_schema(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")
            connection.commit()

    def upsert(self, collection: str, chunks: Iterable[Chunk]) -> None:
        rows = [
            (
                chunk.chunk_id,
                collection,
                chunk.doc_id,
                chunk.path,
                chunk.title,
                chunk.text,
                json.dumps(chunk.metadata, sort_keys=True),
                json.dumps(chunk.embedding) if chunk.embedding is not None else None,
            )
            for chunk in chunks
        ]
        with closing(self._connect()) as connection:
            connection.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, collection, doc_id, path, title, text, metadata_json, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    collection=excluded.collection,
                    doc_id=excluded.doc_id,
                    path=excluded.path,
                    title=excluded.title,
                    text=excluded.text,
                    metadata_json=excluded.metadata_json,
                    embedding_json=excluded.embedding_json
                """,
                rows,
            )
            connection.commit()
        self._touch_chunks()

    def delete(self, chunk_ids: Iterable[str]) -> None:
        remove = list(set(chunk_ids))
        if not remove:
            return
        with closing(self._connect()) as connection:
            connection.executemany("DELETE FROM chunks WHERE chunk_id = ?", [(chunk_id,) for chunk_id in remove])
            connection.commit()
        self._touch_chunks()

    def all_chunks(self) -> list[Chunk]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT chunk_id, doc_id, path, title, text, metadata_json, embedding_json
                FROM chunks
                ORDER BY collection, path, chunk_id
                """
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def sparse_index(self):
        from .retrieval import SparseIndex

        if self._sparse_index is None:
            self._sparse_index = SparseIndex(self.all_chunks())
        return self._sparse_index

    @property
    def collections(self) -> dict[str, dict[str, Chunk]]:
        grouped: dict[str, dict[str, Chunk]] = {}
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT collection, chunk_id, doc_id, path, title, text, metadata_json, embedding_json
                FROM chunks
                ORDER BY collection, path, chunk_id
                """
            ).fetchall()
        for row in rows:
            grouped.setdefault(row["collection"], {})[row["chunk_id"]] = self._row_to_chunk(row)
        return grouped

    def has_any(self, chunk_ids: Iterable[str]) -> bool:
        wanted = list(set(chunk_ids))
        if not wanted:
            return False
        placeholders = ",".join("?" for _ in wanted)
        with closing(self._connect()) as connection:
            row = connection.execute(f"SELECT 1 FROM chunks WHERE chunk_id IN ({placeholders}) LIMIT 1", wanted).fetchone()
        return row is not None

    def search_dense(
        self,
        query_embedding: list[float],
        collections: list[str],
        filters: dict | None = None,
        top_k: int = 20,
    ) -> list[SearchHit]:
        if not collections:
            return []
        placeholders = ",".join("?" for _ in collections)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT chunk_id, doc_id, path, title, text, metadata_json, embedding_json
                FROM chunks
                WHERE collection IN ({placeholders})
                """,
                collections,
            ).fetchall()

        def candidates():
            for row in rows:
                chunk = self._row_to_chunk(row)
                if chunk.embedding is None or not metadata_matches(chunk.metadata, filters):
                    continue
                yield SearchHit(chunk=chunk, score=cosine(query_embedding, chunk.embedding), source="dense")

        return heapq.nlargest(top_k, candidates(), key=lambda hit: hit.score)

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        embedding_json = row["embedding_json"]
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            path=row["path"],
            title=row["title"],
            text=row["text"],
            metadata=json.loads(row["metadata_json"]),
            embedding=json.loads(embedding_json) if embedding_json else None,
        )


def store_from_env() -> MemoryStore | SQLiteStore | QdrantStore:
    backend = os.getenv("CITEVAULT_VECTOR_STORE", "memory").strip().lower()
    if backend in {"", "memory", "in-memory"}:
        return MemoryStore()
    if backend in {"sqlite", "sqlite-vec", "sqlite_vec"}:
        return SQLiteStore(os.getenv("CITEVAULT_SQLITE_PATH") or state_dir() / "vectors.sqlite")
    if backend == "qdrant":
        return QdrantStore.from_env()
    raise ValueError(f"unsupported CITEVAULT_VECTOR_STORE={backend!r}")


class QdrantStore:
    """Qdrant-backed store with the same contract as local vector stores."""

    def __init__(self, url: str, collection_name: str, api_key: str = "", client: Any | None = None):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Install the project prod dependencies to use Qdrant.") from exc
        self.models = models
        self.client = client or QdrantClient(url=url, api_key=api_key or None, timeout=30)
        self.collection_name = collection_name
        self._sparse_index: object | None = None
        self._chunk_generation = 0

    @classmethod
    def from_env(cls) -> QdrantStore:
        return cls(
            url=os.getenv("CITEVAULT_QDRANT_URL", "http://127.0.0.1:6333"),
            collection_name=os.getenv("CITEVAULT_QDRANT_COLLECTION", "citevault_chunks_v1"),
            api_key=os.getenv("CITEVAULT_QDRANT_API_KEY", ""),
        )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"citevault:{chunk_id}"))

    def _exists(self) -> bool:
        if hasattr(self.client, "collection_exists"):
            return bool(self.client.collection_exists(self.collection_name))
        try:
            self.client.get_collection(self.collection_name)
            return True
        except Exception:
            return False

    def _ensure_collection(self, dimensions: int) -> None:
        if self._exists():
            info = self.client.get_collection(self.collection_name)
            configured = getattr(getattr(info, "config", None), "params", None)
            vectors = getattr(configured, "vectors", None)
            size = getattr(vectors, "size", dimensions)
            if int(size) != dimensions:
                raise ValueError(f"Qdrant dimension mismatch: collection={size}, embedding={dimensions}")
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=self.models.VectorParams(size=dimensions, distance=self.models.Distance.COSINE),
        )
        for payload_field in ("collection", "metadata.domain", "metadata.security_scope", "metadata.agent_exposed", "path"):
            try:
                schema = (
                    self.models.PayloadSchemaType.BOOL if payload_field.endswith("agent_exposed") else self.models.PayloadSchemaType.KEYWORD
                )
                self.client.create_payload_index(self.collection_name, field_name=payload_field, field_schema=schema, wait=True)
            except Exception:
                pass

    def _touch_chunks(self) -> None:
        self._chunk_generation += 1
        self._sparse_index = None

    def upsert(self, collection: str, chunks: Iterable[Chunk]) -> None:
        items = list(chunks)
        if not items:
            return
        dimensions = len(items[0].embedding or [])
        if dimensions <= 0:
            raise ValueError("Qdrant upsert requires non-empty embeddings")
        self._ensure_collection(dimensions)
        points = []
        for chunk in items:
            if len(chunk.embedding or []) != dimensions:
                raise ValueError("Qdrant batch contains inconsistent embedding dimensions")
            payload = {
                "chunk_id": chunk.chunk_id,
                "collection": collection,
                "doc_id": chunk.doc_id,
                "path": chunk.path,
                "title": chunk.title,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            points.append(self.models.PointStruct(id=self._point_id(chunk.chunk_id), vector=list(chunk.embedding or []), payload=payload))
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        self._touch_chunks()

    def delete(self, chunk_ids: Iterable[str]) -> None:
        ids: list[Any] = [self._point_id(chunk_id) for chunk_id in set(chunk_ids)]
        if not ids or not self._exists():
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=self.models.PointIdsList(points=list(ids)),
            wait=True,
        )
        self._touch_chunks()

    def _scroll(self) -> list[Any]:
        if not self._exists():
            return []
        records: list[Any] = []
        offset = None
        while True:
            page, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            records.extend(page)
            if offset is None:
                return records

    def all_chunks(self) -> list[Chunk]:
        return [self._record_to_chunk(record) for record in self._scroll()]

    @property
    def collections(self) -> dict[str, dict[str, Chunk]]:
        grouped: dict[str, dict[str, Chunk]] = {}
        for record in self._scroll():
            chunk = self._record_to_chunk(record)
            logical = str((record.payload or {}).get("collection", chunk.metadata.get("collection", "obsidian_knowledge")))
            grouped.setdefault(logical, {})[chunk.chunk_id] = chunk
        return grouped

    def sparse_index(self):
        from .retrieval import SparseIndex

        if self._sparse_index is None:
            self._sparse_index = SparseIndex(self.all_chunks())
        return self._sparse_index

    def has_any(self, chunk_ids: Iterable[str]) -> bool:
        ids = [self._point_id(chunk_id) for chunk_id in set(chunk_ids)]
        if not ids or not self._exists():
            return False
        return bool(self.client.retrieve(self.collection_name, ids=ids, with_payload=False, with_vectors=False))

    def _filter(self, collections: list[str], filters: dict | None):
        conditions: list[Any] = [self.models.FieldCondition(key="collection", match=self.models.MatchAny(any=collections))]
        for key, expected in (filters or {}).items():
            match = (
                self.models.MatchAny(any=list(expected))
                if isinstance(expected, (list, tuple, set))
                else self.models.MatchValue(value=expected)
            )
            conditions.append(self.models.FieldCondition(key=f"metadata.{key}", match=match))
        return self.models.Filter(must=conditions)

    def search_dense(
        self,
        query_embedding: list[float],
        collections: list[str],
        filters: dict | None = None,
        top_k: int = 20,
    ) -> list[SearchHit]:
        if not collections or not self._exists():
            return []
        query_filter = self._filter(collections, filters)
        records = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=True,
        ).points
        return [SearchHit(chunk=self._record_to_chunk(record), score=float(record.score), source="dense") for record in records]

    def health(self) -> dict[str, Any]:
        info = self.client.get_collection(self.collection_name)
        return {
            "collection": self.collection_name,
            "status": str(getattr(info, "status", "unknown")),
            "points_count": int(getattr(info, "points_count", 0) or 0),
            "indexed_vectors_count": int(getattr(info, "indexed_vectors_count", 0) or 0),
        }

    def create_snapshot(self) -> str:
        result = self.client.create_snapshot(self.collection_name)
        return str(getattr(result, "name", result))

    @staticmethod
    def _vector(record: Any) -> list[float] | None:
        vector = getattr(record, "vector", None)
        if isinstance(vector, dict):
            vector = vector.get("dense") or next(iter(vector.values()), None)
        return list(vector) if vector is not None else None

    def _record_to_chunk(self, record: Any) -> Chunk:
        payload = record.payload or {}
        return Chunk(
            chunk_id=str(payload.get("chunk_id", record.id)),
            doc_id=str(payload.get("doc_id", "")),
            path=str(payload.get("path", "")),
            title=str(payload.get("title", "")),
            text=str(payload.get("text", "")),
            metadata=dict(payload.get("metadata") or {}),
            embedding=self._vector(record),
        )
