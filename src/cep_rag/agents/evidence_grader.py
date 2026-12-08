"""Evidence Grader Agent: relevance evaluation, conflict detection, self-reflection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from cep_rag.config import CONFIG
from cep_rag.models import AgentState, Conflict
from cep_rag.temporal.temporal import TemporalConflictResolver


class EvidenceGraderAgent:
    """Evaluates retrieved evidence relevance, detects conflicts and reflects."""

    def __init__(self, resolver: TemporalConflictResolver | None = None):
        self.resolver = resolver or TemporalConflictResolver()

    def detect(self, state: AgentState) -> List[Conflict]:
        chunks = list(state.get("retrieved_chunks") or [])
        docs = []
        for chunk in chunks:
            if chunk.doc_id not in {d.doc_id for d in docs}:
                doc = self._doc_from_chunk(chunk)
                if doc is not None:
                    docs.append(doc)
        conflicts = self.resolver.detect_conflicts(docs)
        # mark conflicts relevant to the current sub-query
        relevant = []
        for conflict in conflicts:
            if conflict.doc_id_a in {c.doc_id for c in chunks} or conflict.doc_id_b in {c.doc_id for c in chunks}:
                relevant.append(conflict)
        return relevant

    def _doc_from_chunk(self, chunk):
        from cep_rag.indexing.document_store import SQLiteDocumentStore

        store = getattr(self, "_store", None)
        if store is None:
            return None
        return store.get_document(chunk.doc_id)

    def evaluate(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("current_sub_query") or state.get("query") or ""
        evidence = list(state.get("retrieved_chunks") or [])
        conflicts = self.detect(state) if state.get("classification") in ("temporal", "conflict") else []

        sufficient = len(evidence) > 0
        blocking_conflict: Optional[Conflict] = None
        if conflicts:
            blocking_conflict = conflicts[0]
            sufficient = False

        decision = "sufficient" if sufficient and not blocking_conflict else "insufficient"
        if blocking_conflict is not None:
            decision = "conflict"

        max_reflections = int(state.get("max_reflections") or CONFIG.agent.max_reflections)
        reflecting = decision in ("insufficient", "conflict") and not state.get("should_abstain") and int(state.get("reflection_count") or 0) < max_reflections
        reflection_count = int(state.get("reflection_count") or 0) + (1 if reflecting else 0)

        updates: Dict[str, Any] = {
            "grader_decision": decision,
            "reflection_count": reflection_count,
            "conflict": blocking_conflict,
            "iterations": int(state.get("iterations") or 0) + 1,
            "evidence": list(state.get("retrieved_chunks") or []),
        }
        # bounded self-reflection: reformulate the sub-query before re-retrieval
        if reflecting:
            original = state.get("current_sub_query") or state.get("query") or ""
            updates["sub_queries"] = [f"{original} Report the exact value and authoritative source."]
            updates["sub_query_index"] = 0
            updates["current_sub_query"] = updates["sub_queries"][0]
        return updates

    def maybe_reflect(self, state: AgentState) -> bool:
        """Bounded self-reflection: at most CONFIG.agent.max_reflections iterations."""
        return (
            state.get("grader_decision") in ("insufficient", "conflict")
            and int(state.get("reflection_count") or 0) < int(state.get("max_reflections") or CONFIG.agent.max_reflections)
        )
