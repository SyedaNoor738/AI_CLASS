"""Tests for the Hybrid Information Retrieval subsystem."""

from __future__ import annotations

from cep_rag.config import CONFIG
from cep_rag.data.synthetic_documents import build_synthetic_documents
from cep_rag.embeddings.embeddings import HashingEmbedder
from cep_rag.indexing.chunker import StructureAwareChunker
from cep_rag.retrieval.retrieval import BM25Retriever, DenseRetriever, HybridRetriever


def _retrievers():
    documents = build_synthetic_documents()
    chunks = []
    for document in documents:
        chunks.extend(StructureAwareChunker().chunk(document))
    dense = DenseRetriever(HashingEmbedder())
    dense.add_chunks(chunks)
    sparse = BM25Retriever(chunks)
    sparse.add_chunks(chunks)
    hybrid = HybridRetriever(dense, sparse, CONFIG.retrieval)
    return dense, sparse, hybrid, chunks


def test_dense_retrieval_finds_relevant_document():
    dense, _, _, _ = _retrievers()
    results = dense.retrieve("chest X-ray classifier area under the curve", top_k=3)
    assert results[0][0].doc_id == "DOC-0006" or results[0][0].doc_id == "DOC-0007"


def test_bm25_retrieval_finds_keyword_match():
    _, sparse, _, _ = _retrievers()
    results = sparse.retrieve("intravenous antibiotics sepsis", top_k=3)
    assert results[0][0].doc_id in ("DOC-0004", "DOC-0005")


def test_hybrid_rrf_returns_fused_results():
    _, _, hybrid, _ = _retrievers()
    results = hybrid.retrieve("cardiac monitoring protocol weekly review", top_k=3)
    assert len(results) > 0
    best_score = max(score for _, score in results)
    assert best_score > 0.0


def test_metadata_filtering():
    _, _, hybrid, _ = _retrievers()
    results = hybrid.retrieve("cardiac monitoring", top_k=3, metadata_filter={"doc_type": "clinical_protocol"})
    assert all(chunk.metadata.get("doc_type") == "clinical_protocol" for chunk, _ in results)
