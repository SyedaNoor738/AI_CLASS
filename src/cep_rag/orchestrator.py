"""Top level orchestrator: Autonomous Multi-Agent Hybrid RAG system facade."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from cep_rag.agents.evidence_grader import EvidenceGraderAgent
from cep_rag.agents.planner import PlannerAgent
from cep_rag.agents.retrieval_router import RetrievalRouterAgent
from cep_rag.agents.synthesis import GroundedSynthesisAgent
from cep_rag.agents.workflow import build_workflow
from cep_rag.config import CONFIG
from cep_rag.embeddings.embeddings import BaseEmbedder, get_embedder
from cep_rag.evidence.evidence import ABSTAIN_MESSAGE
from cep_rag.exceptions import AgentError
from cep_rag.indexing.chunker import StructureAwareChunker
from cep_rag.indexing.document_store import SQLiteDocumentStore
from cep_rag.indexing.vector_store import InMemoryVectorStore
from cep_rag.llm.llm import get_llm
from cep_rag.models import Answer, AgentState, Chunk, Citation, Document
from cep_rag.monitoring.monitoring import ExecutionTracer, LatencyMetrics
from cep_rag.retrieval.retrieval import BM25Retriever, CrossEncoderReranker, DenseRetriever, HybridRetriever
from cep_rag.temporal.temporal import TemporalConflictResolver


class HybridRAGSystem:
    """Complete autonomous multi-agent hybrid RAG system."""

    def __init__(
        self,
        documents: Optional[List[Document]] = None,
        llm=None,
        embedder: Optional[BaseEmbedder] = None,
        store_path: Optional[str] = None,
    ):
        self.documents: List[Document] = list(documents or [])
        self.llm = llm or get_llm()
        self.embedder = embedder or get_embedder()
        self.store_path = store_path or CONFIG.database_path
        self.store = SQLiteDocumentStore(self.store_path)
        self.tracer = ExecutionTracer()
        self.latency = LatencyMetrics()
        self._build_retrieval()
        self._build_agents()

    # -- construction helpers ---------------------------------------------
    def _build_retrieval(self) -> None:
        self.chunker = StructureAwareChunker()
        self.dense = DenseRetriever(self.embedder)
        self.sparse = BM25Retriever([])
        self.hybrid = HybridRetriever(self.dense, self.sparse, CONFIG.retrieval)
        self.reranker = CrossEncoderReranker() if CONFIG.retrieval.use_cross_encoder else None
        self.vector_store = InMemoryVectorStore(CONFIG.embedding.dimensions)

    def ingest(self, documents: List[Document]) -> Dict[str, Any]:
        self.documents = list(documents)
        chunks: List[Chunk] = []
        for document in documents:
            chunks.extend(self.chunker.chunk(document))
            self.store.upsert_document(document)
        for document in documents:
            self.store.upsert_chunks(self.chunker.chunk(document))
        # re-chunk once for chunk store consistency
        all_chunks: List[Chunk] = []
        for document in documents:
            all_chunks.extend(self.chunker.chunk(document))
        self.store.upsert_chunks(all_chunks)
        self.sparse.add_chunks(all_chunks)
        self.dense.add_chunks(all_chunks)
        self.vector_store.add(all_chunks, [self.embedder.embed([c.content])[0] for c in all_chunks])
        self.documents = documents
        return {"documents": len(documents), "chunks": len(all_chunks)}

    # -- agents -------------------------------------------------------------
    def _build_agents(self) -> None:
        self.planner = PlannerAgent(llm=self.llm)
        self.router = RetrievalRouterAgent(self.dense, self.sparse, self.hybrid, reranker=self.reranker, embedder=self.embedder)
        self.grader = EvidenceGraderAgent()
        self.synthesis = GroundedSynthesisAgent(llm=self.llm)
        self.resolver = TemporalConflictResolver()
        self.workflow = build_workflow(self.planner, self.router, self.grader, self.synthesis)

    # -- query --------------------------------------------------------------
    def query(self, query: str) -> Answer:
        start = time.monotonic()
        state: AgentState = {
            "query": query,
            "classification": "single_hop",
            "sub_queries": [query],
            "sub_query_index": 0,
            "current_sub_query": query,
            "selected_tools": None,
            "retrieval_plan": [],
            "retrieved_chunks": [],
            "retrieved_doc_ids": [],
            "retrieval_scores": [],
            "retrieval_latency_ms": 0.0,
            "grader_decision": "insufficient",
            "conflict": None,
            "evidence": [],
            "reflection_count": 0,
            "max_reflections": CONFIG.agent.max_reflections,
            "draft_answer": "",
            "final_answer": "",
            "citations": [],
            "verification_status": "failed",
            "iterations": 0,
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "model": ""},
            "trace": None,
            "error": None,
            "should_abstain": False,
        }
        self.tracer.start(query)
        self.tracer.execution_trace.query = query
        try:
            result_state = self.workflow.invoke(state)
        except Exception as exc:  # pragma: no cover
            raise AgentError(f"Agent workflow failed: {exc}") from exc
        latency_ms = (time.monotonic() - start) * 1000

        final_answer = result_state.get("final_answer") or ABSTAIN_MESSAGE
        status = result_state.get("status") or "insufficient"
        citations = list(result_state.get("citations") or [])
        answer = Answer(
            query=query,
            answer=final_answer,
            citations=citations,
            status=status,
            abstention_reason=None if status == "answered" else "insufficient evidence",
            conflicts=list(result_state.get("conflict") and [result_state["conflict"]] or []),
            trace=self.tracer.execution_trace,
            latency_ms=latency_ms,
        )
        self.latency.record_sample(latency_ms)
        return answer
