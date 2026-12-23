from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from typing import Protocol

from .provider_http import post_json
from .text import tokenize


class EmbeddingModel(Protocol):
    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class HashEmbeddingModel:
    dimensions: int = 128

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


@dataclass
class OpenAICompatibleEmbeddingModel:
    """Provider-agnostic embedding client for OpenAI-compatible APIs."""

    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 30.0

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = post_json(
            f"{self.base_url.rstrip('/')}/embeddings",
            {"model": self.model, "input": texts},
            self.api_key,
            self.timeout_seconds,
        )
        rows = body.get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise ValueError("embedding provider returned an invalid batch")
        if any(not isinstance(row, dict) or type(row.get("index")) is not int for row in rows):
            raise ValueError("embedding provider returned invalid row indices")
        rows = sorted(rows, key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("embedding provider returned duplicate or missing indices")
        vectors = []
        expected = int(os.getenv("CITEVAULT_EMBEDDING_DIMENSIONS", "0"))
        for row in rows:
            vector = row.get("embedding")
            if not isinstance(vector, list) or not vector:
                raise ValueError("embedding provider returned an empty or invalid vector")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
                raise ValueError("embedding provider returned invalid numeric values")
            if not any(vector) or not math.isfinite(sum(value * value for value in vector)):
                raise ValueError("embedding provider returned a degenerate vector")
            if expected and len(vector) != expected:
                raise ValueError("embedding dimensions differ from the configured index fingerprint")
            expected = len(vector)
            vectors.append(vector)
        return [normalize(vector) for vector in vectors]


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def embedding_fingerprint(model: EmbeddingModel) -> dict[str, object]:
    if isinstance(model, HashEmbeddingModel):
        return {"provider": "hash", "model": "sha256-token-hash", "dimensions": model.dimensions, "normalized": True}
    if isinstance(model, OpenAICompatibleEmbeddingModel):
        return {
            "provider": "openai-compatible",
            "model": model.model,
            "base_url": model.base_url.rstrip("/"),
            "dimensions": int(os.getenv("CITEVAULT_EMBEDDING_DIMENSIONS", "0")),
            "normalized": True,
        }
    return {"provider": type(model).__name__, "normalized": True}


def embedding_model_from_env() -> EmbeddingModel:
    provider = os.getenv("CITEVAULT_EMBEDDING_PROVIDER", "hash").strip().lower()
    if provider in {"", "hash", "local"}:
        dimensions = int(os.getenv("CITEVAULT_HASH_EMBEDDING_DIMENSIONS", "128"))
        return HashEmbeddingModel(dimensions=dimensions)
    if provider in {"openai", "openai-compatible", "openai_compatible"}:
        api_key = os.getenv("CITEVAULT_EMBEDDING_API_KEY", "")
        if not api_key:
            raise ValueError("CITEVAULT_EMBEDDING_API_KEY is required for OpenAI-compatible embeddings")
        return OpenAICompatibleEmbeddingModel(
            base_url=os.getenv("CITEVAULT_EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
            api_key=api_key,
            model=os.getenv("CITEVAULT_EMBEDDING_MODEL", "text-embedding-3-small"),
            timeout_seconds=float(os.getenv("CITEVAULT_EMBEDDING_TIMEOUT_SECONDS", "30")),
        )
    raise ValueError(f"unsupported CITEVAULT_EMBEDDING_PROVIDER={provider!r}")


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))
