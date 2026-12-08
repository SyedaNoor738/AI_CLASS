"""Retrieval Router Agent: dynamic tool selection and evidence retrieval."""

from __future__ import annotations

from typing import Any, Dict, List

from cep_rag.config import CONFIG
from cep_rag.models import AgentState, RetrievalResult
from cep_rag.retrieval.retrieval import HybridRetriever, BM25Retriever, DenseRetriever, CrossEncoderReranker

from cep_rag.embeddings.embeddings import BaseEmbedder, get_embedder


class RetrievalRouterAgent:
    """Selects retrieval tools dynamically and executes evidence retrieval."""

    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever, hybrid: HybridRetriever, reranker=None, embedder: BaseEmbedder | None = None):
        self.dense = dense
        self.sparse = sparse
        self.hybrid = hybrid
        self.reranker = reranker
        self.embedder = embedder or get_embedder()

    def select_tools(self, classification: str) -> Dict[str, Any]:
        temporal = classification in ("temporal", "conflict")
        return {
            "dense": True,
            "bm25": True,
            "hybrid": True,
            "cross_encoder": True,
            "metadata_filter": {"doc_type": "clinical_protocol"} if temporal else None,
            "strategy": "agentic_hybrid",
        }

    def retrieve_for(self, query: str, selected_tools: Dict[str, Any]):
        metadata_filter = selected_tools.get("metadata_filter")
        results = self.hybrid.retrieve(query, top_k=CONFIG.retrieval.final_top_k, metadata_filter=metadata_filter)
        chunks = [c for c, _ in results]
        if self.reranker is not None and selected_tools.get("cross_encoder"):
            ranked = self.reranker.rerank(query, chunks)
            ranked_ids = {c.chunk_id for c in ranked}
            chunks = [c for c in chunks if c.chunk_id in ranked_ids]
        scores = [float(s) for _, s in results]
        return RetrievalResult(
            query=query,
            doc_ids=[c.doc_id for c in chunks],
            chunk_ids=[c.chunk_id for c in chunks],
            scores=scores,
            sources=["dense", "bm25", "rrf", "rerank"],
            strategy="agentic_hybrid",
            chunks=chunks,
        )

    def run(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("current_sub_query") or state.get("query") or ""
        tools = self.select_tools(state.get("classification") or "single_hop")
        result = self.retrieve_for(query, tools)
        updates: Dict[str, Any] = {
            "selected_tools": tools,
            "retrieval_scores": [{"chunk_id": cid, "doc_id": doc_id, "score": score} for cid, doc_id, score in zip(result.chunk_ids, result.doc_ids, result.scores)],
            "retrieved_doc_ids": list(result.doc_ids),
            "retrieval_latency_ms": result.latency_ms,
        }
        # keep the best evidence across sub-queries
        existing = list(state.get("retrieved_chunks") or [])
        by_id = {c.chunk_id: c for c in existing}
        for chunk in result.chunks:
            by_id.setdefault(chunk.chunk_id, chunk)
        updates["retrieved_chunks"] = list(by_id.values())
        return updates
