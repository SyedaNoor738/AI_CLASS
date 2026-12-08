"""Hybrid retrieval: dense + sparse BM25 + RRF fusion + cross-encoder reranking."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from cep_rag.config import CONFIG
from cep_rag.exceptions import RetrievalError
from cep_rag.models import Chunk, RetrievalResult


class BaseRetriever:
    """Abstract retriever producing scored chunk lists."""

    name = "base"

    def retrieve(self, query: str, top_k: int = 5, metadata_filter: Optional[Dict[str, Any]] = None) -> List[tuple]:
        """Return list of (chunk, score) sorted by descending relevance."""
        raise NotImplementedError


class DenseRetriever(BaseRetriever):
    """Dense semantic retrieval via embedding similarity."""

    name = "dense"

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: List[Chunk] = []
        self.index: Dict[str, List[float]] = {}

    def add_chunks(self, chunks: List[Chunk]) -> None:
        self.chunks = list(chunks)
        self.index = {c.chunk_id: self.embedder.embed([c.content])[0] for c in chunks}

    def _cosine(self, a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def retrieve(self, query: str, top_k: int = 5, metadata_filter: Optional[Dict[str, Any]] = None) -> List[tuple]:
        query_vector = self.embedder.embed_query(query)
        scored: List[tuple] = []
        for chunk in self.chunks:
            if metadata_filter and not self._matches(chunk, metadata_filter):
                continue
            score = self._cosine(query_vector, self.index[chunk.chunk_id])
            scored.append((chunk, float(score)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _matches(chunk: Chunk, metadata_filter: Dict[str, Any]) -> bool:
        meta = chunk.metadata
        for key, expected in metadata_filter.items():
            value = meta.get(key)
            if isinstance(expected, list):
                if value not in expected:
                    return False
            elif value != expected:
                return False
        return True


class BM25Retriever(BaseRetriever):
    """Sparse exact-keyword retrieval via BM25."""

    name = "bm25"

    def __init__(self, chunks: List[Chunk]):
        self.chunks = list(chunks)
        self._index: Optional[BM25Okapi] = None
        self._doc_tokens: List[List[str]] = []

    def add_chunks(self, chunks: List[Chunk]) -> None:
        self.chunks = list(chunks)
        self._doc_tokens = [self._tokenize(c.content) for c in self.chunks]
        self._index = BM25Okapi(self._doc_tokens)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        import re

        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        return tokens if tokens else ["empty"]

    def retrieve(self, query: str, top_k: int = 5, metadata_filter: Optional[Dict[str, Any]] = None) -> List[tuple]:
        if self._index is None:
            self.add_chunks(self.chunks)
        query_tokens = self._tokenize(query)
        scores = self._index.get_scores(query_tokens)
        scored: List[tuple] = []
        for chunk, score in zip(self.chunks, scores):
            if score <= 0:
                continue
            if metadata_filter and not self._matches(chunk, metadata_filter):
                continue
            scored.append((chunk, float(score)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _matches(chunk: Chunk, metadata_filter: Dict[str, Any]) -> bool:
        meta = chunk.metadata
        for key, expected in metadata_filter.items():
            value = meta.get(key)
            if isinstance(expected, list):
                if value not in expected:
                    return False
            elif value != expected:
                return False
        return True


class HybridRetriever(BaseRetriever):
    """Dense + sparse retrieval fused with Reciprocal Rank Fusion."""

    name = "hybrid"

    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever, config=None):
        self.dense = dense
        self.sparse = sparse
        self.config = config or CONFIG.retrieval

    def retrieve(self, query: str, top_k: int = 5, metadata_filter: Optional[Dict[str, Any]] = None) -> List[tuple]:
        dense_hits = self.dense.retrieve(query, top_k=self.config.dense_top_k, metadata_filter=metadata_filter)
        sparse_hits = self.sparse.retrieve(query, top_k=self.config.bm25_top_k, metadata_filter=metadata_filter)
        k = self.config.rrf_k
        fused: Dict[str, List] = {}
        for rank, (chunk, score) in enumerate(dense_hits, start=1):
            entry = fused.setdefault(chunk.chunk_id, [chunk, 0.0])
            entry[1] += 1.0 / (k + rank)
        for rank, (chunk, score) in enumerate(sparse_hits, start=1):
            entry = fused.setdefault(chunk.chunk_id, [chunk, 0.0])
            entry[1] += 1.0 / (k + rank)
        results = sorted(fused.values(), key=lambda pair: pair[1], reverse=True)
        return results[:top_k]


class CrossEncoderReranker:
    """Cross-encoder reranking of retrieved chunks."""

    name = "cross_encoder"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, chunks: List[Chunk]) -> List[Chunk]:
        if not chunks:
            return []
        if self._model is None:
            try:
                self._load()
            except Exception:
                # Cross-encoder backend unavailable: keep deterministic candidate order.
                return chunks
        pairs = [(query, c.content) for c in chunks]
        scores = self._model.predict(pairs)
        scored = sorted(zip(chunks, list(map(float, scores))), key=lambda p: p[1], reverse=True)
        return [c for c, _ in scored]


def reciprocal_rank_fusion(dense_results, sparse_results, k: int = 60) -> List[tuple]:
    """Pure RRF fusion helper (used when no hybrid retriever instance is configured)."""
    fused: Dict[str, List] = {}
    for rank, (chunk, score) in enumerate(dense_results, start=1):
        entry = fused.setdefault(chunk.chunk_id, [chunk, 0.0])
        entry[1] += 1.0 / (k + rank)
    for rank, (chunk, score) in enumerate(sparse_results, start=1):
        entry = fused.setdefault(chunk.chunk_id, [chunk, 0.0])
        entry[1] += 1.0 / (k + rank)
    return sorted(fused.values(), key=lambda pair: pair[1], reverse=True)


def get_reranker() -> CrossEncoderReranker:
    """Factory for cross-encoder reranker (graceful offline fallback)."""
    return CrossEncoderReranker()
