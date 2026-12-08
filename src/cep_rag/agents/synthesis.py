"""Grounded Synthesis Agent: answer generation and citation verification."""

from __future__ import annotations

from typing import Any, Dict, List

from cep_rag.config import CONFIG
from cep_rag.evidence.evidence import ABSTAIN_MESSAGE, extract_claims, verify_claims
from cep_rag.models import AgentState, Citation


def _format_citation(citation) -> str:
    return f"[{citation.doc_id}, {citation.section}, {citation.date}]"


class GroundedSynthesisAgent:
    """Generates a grounded answer from retrieved evidence and verifies citations."""

    def __init__(self, llm=None):
        from cep_rag.llm.llm import get_llm

        self.llm = llm or get_llm()

    def generate(self, state: AgentState) -> Dict[str, Any]:
        evidence = list(state.get("retrieved_chunks") or [])
        query = state.get("current_sub_query") or state.get("query") or ""
        draft = self._ground(query, evidence)
        claims = extract_claims(draft)
        verified_claims = verify_claims(claims, evidence)
        supported_chunks = []
        citations: List[Citation] = []
        for claim in verified_claims:
            if not claim.supported:
                continue
            for chunk in evidence:
                if chunk.chunk_id in claim.evidence_chunk_ids:
                    supported_chunks.append(chunk)
                    citations.append(
                        Citation(
                            doc_id=chunk.doc_id,
                            section=chunk.section_heading,
                            date=str(chunk.metadata.get("effective_date") or chunk.metadata.get("publication_date") or ""),
                            claim=claim.text,
                            supported=True,
                            chunk_id=chunk.chunk_id,
                        )
                    )
        verification = {"supported_claims": sum(1 for c in verified_claims if c.supported), "total_claims": len(verified_claims)}
        answer_ok = bool(evidence) and bool(citations) and all(c.supported for c in verified_claims) and len(citations) > 0

        max_reflections = int(state.get("max_reflections") or CONFIG.agent.max_reflections)
        within_budget = bool(evidence) and not answer_ok and int(state.get("reflection_count") or 0) < max_reflections
        should_abstain = not answer_ok and not within_budget

        final_answer = draft if answer_ok else ABSTAIN_MESSAGE
        status = "answered" if answer_ok else "insufficient"

        updates: Dict[str, Any] = {
            "draft_answer": draft,
            "final_answer": final_answer,
            "citations": citations,
            "should_abstain": should_abstain,
            "status": status,
            "verification_status": "verified" if answer_ok else "failed",
            "claims": verified_claims,
        }
        if not answer_ok and within_budget:
            updates["reflection_count"] = int(state.get("reflection_count") or 0) + 1
        return updates

    def _ground(self, query: str, evidence) -> str:
        parts: List[str] = []
        for chunk in list(evidence)[:3]:
            content = chunk.content
            if chunk.table_data and str(content or "").strip().upper().startswith("TABLE"):
                table = chunk.table_data or {}
                rows = [list(row) for row in table.get("rows") or [] if row]
                content = f"Table {table.get('title')}: " + " ; ".join(" | ".join(str(c) for c in row) for row in rows)
            parts.append(content.strip())
        if not parts:
            return ABSTAIN_MESSAGE
        return " ".join(parts)
