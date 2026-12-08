"""Persistent vector store (FAISS when available, in-memory numpy fallback)."""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np

from cep_rag.exceptions import RetrievalError
from cep_rag.models import Chunk


class InMemoryVectorStore:
    """Simple cosine-similarity vector store with numpy backend."""

    def __init__(self, dimensions: int = 384):
        self.chunks: List[Chunk] = []
        self.embeddings: List[np.ndarray] = []
        self.ids: List[str] = []
        self._dim = dimensions

    def add(self, chunks: List[Chunk], embeddings: List[np.ndarray]) -> None:
        for chunk, vector in zip(chunks, embeddings):
            self.chunks.append(chunk)
            self.embeddings.append(np.asarray(vector, dtype=np.float32))
            self.ids.append(chunk.chunk_id)

    def similarity_search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if not self.embeddings:
            return []
        vectors = np.stack(self.embeddings)
        query = np.asarray(query_vector, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1) * (np.linalg.norm(query) or 1.0)
        norms[norms == 0] = 1.0
        sims = (vectors @ query) / norms
        order = sorted(range(len(self.chunks)), key=lambda i: sims[i], reverse=True)[:top_k]
        return [(self.chunks[i], float(sims[i])) for i in order]

    def count(self) -> int:
        return len(self.chunks)


class FAISSVectorStore:
    """FAISS backed vector store (optional)."""

    def __init__(self, dimensions: int = 384):
        import faiss

        self.faiss = faiss
        self.index = faiss.IndexFlatIP(dimensions)
        self.chunks: List[Chunk] = []
        self.id_to_index: dict = {}

    def add(self, chunks: List[Chunk], embeddings) -> None:
        vectors = []
        for chunk in chunks:
            vector = embeddings[chunk.chunk_id]
            vec = np.asarray(vector, dtype=np.float32)
            self.index.add(vec.reshape(1, -1))
            self.id_to_index[chunk.chunk_id] = len(self.chunks)
            self.chunks.append(chunk)
            vectors.append(vec)
        return vectors

    def similarity_search(self, query_vector, top_k: int = 5):
        import numpy as np

        vec = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, indices = self.index.search(vec, top_k)
        return [(self.chunks[i], float(scores[0][j])) for j, i in enumerate(indices[0]) if i != -1]


def get_vector_store(dimensions: int = 384):
    """Factory: prefer FAISS when importable, else in-memory numpy store."""
    try:
        return FAISSVectorStore(dimensions)
    except Exception:
        return InMemoryVectorStore(dimensions)
