"""Embedding backends: Sentence Transformer (dense) with deterministic fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List

from cep_rag.config import CONFIG
from cep_rag.exceptions import EmbeddingUnavailableError


class BaseEmbedder:
    """Abstract embedding backend."""

    name = "base"

    def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        vectors = self.embed([text])
        return vectors[0]


class HashingEmbedder(BaseEmbedder):
    """Deterministic hashing-based fallback embedder (offline / reproducible)."""

    name = "hashing"

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def _token_vector(self, text: str) -> List[float]:
        tokens = [t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 2]
        vec = [0.0] * self.dimensions
        tf: Dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token, count in tf.items():
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            h = int(digest[:16], 16)
            idx = h % self.dimensions
            vec[idx] += min(count, 5)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._token_vector(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._token_vector(text)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Sentence Transformer embedder with lazy model load and offline fallback."""

    name = "sentence_transformer"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._fallback = HashingEmbedder(384)

    def _load(self):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        try:
            model = self._load()
            vectors = model.encode(texts, normalize_embeddings=True)
            return [list(map(float, v)) for v in vectors.tolist()]
        except Exception:
            return self._fallback.embed(texts)

    def embed_query(self, text: str) -> List[float]:
        try:
            model = self._load()
            vector = model.encode([text], normalize_embeddings=True)
            return list(map(float, vector[0].tolist()))
        except Exception:
            return self._fallback.embed_query(text)


def get_embedder() -> BaseEmbedder:
    """Factory returning the configured embedder (Sentence Transformer or fallback)."""
    provider = CONFIG.embedding.provider
    if provider == "sentence_transformer":
        try:
            return SentenceTransformerEmbedder(CONFIG.embedding.model_name)
        except Exception:
            return HashingEmbedder(CONFIG.embedding.dimensions)
    if provider == "hashing":
        return HashingEmbedder(CONFIG.embedding.dimensions)
    return HashingEmbedder(CONFIG.embedding.dimensions)
