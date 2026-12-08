"""Shared pytest fixtures for the CEP test suite."""

from __future__ import annotations

import pytest

from cep_rag.data.synthetic_documents import build_synthetic_documents
from cep_rag.embeddings.embeddings import HashingEmbedder
from cep_rag.indexing.chunker import StructureAwareChunker
from cep_rag.indexing.document_store import SQLiteDocumentStore
from cep_rag.indexing.vector_store import InMemoryVectorStore
from cep_rag.llm.llm import FakeLLM
from cep_rag.models import Chunk, Document
from cep_rag.retrieval.retrieval import BM25Retriever, CrossEncoderReranker, DenseRetriever, HybridRetriever
from cep_rag.temporal.temporal import TemporalConflictResolver


@pytest.fixture(scope="module")
def documents() -> list:
    return build_synthetic_documents()


@pytest.fixture(scope="module")
def chunks() -> list:
    documents = build_synthetic_documents()
    chunker = StructureAwareChunker()
    collected: list = []
    for document in documents:
        collected.extend(chunker.chunk(document))
    return collected


@pytest.fixture(scope="module")
def retrievers():
    embedder = HashingEmbedder()
    dense = DenseRetriever(embedder)
    dense.add_chunks([])
    # attach real chunks through a fresh dense instance
    dense = DenseRetriever(HashingEmbedder())
    bm25 = BM25Retriever([])
    hybrid = HybridRetriever(dense, bm25)
    return dense, bm25, hybrid


@pytest.fixture(scope="module")
def hybrid_system():
    from cep_rag.orchestrator import HybridRAGSystem

    documents = build_synthetic_documents()
    system = HybridRAGSystem(documents=documents, llm=FakeLLM())
    system.ingest(documents)
    return system


@pytest.fixture
def conflict_resolver() -> TemporalConflictResolver:
    return TemporalConflictResolver()
