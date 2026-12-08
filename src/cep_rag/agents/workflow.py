"""LangGraph StateGraph workflow for the autonomous multi-agent hybrid RAG system."""

from __future__ import annotations

from typing import Any, Dict, List

from langgraph.graph import END, START, StateGraph

from cep_rag.config import CONFIG
from cep_rag.evidence.evidence import ABSTAIN_MESSAGE
from cep_rag.models import AgentState

from .evidence_grader import EvidenceGraderAgent
from .planner import PlannerAgent
from .retrieval_router import RetrievalRouterAgent
from .synthesis import GroundedSynthesisAgent


def _should_reflect(state: AgentState) -> bool:
    """Bounded self-reflection: at most max_reflections iterations."""
    if state.get("should_abstain"):
        return False
    if state.get("grader_decision") not in ("insufficient", "conflict"):
        return False
    return int(state.get("reflection_count") or 0) < int(state.get("max_reflections") or CONFIG.agent.max_reflections)


def build_workflow(
    planner: PlannerAgent,
    router: RetrievalRouterAgent,
    grader: EvidenceGraderAgent,
    synthesis: GroundedSynthesisAgent,
):
    """Assemble the autonomous agent state machine.

    Flow:
        START -> planner -> retrieval_router -> evidence_grader
        evidence_grader --sufficient--> synthesis -> finalize -> END
        evidence_grader --reflect (bounded)--> retrieval_router
        evidence_grader --abstain/budget exhausted--> END
        synthesis --citations ok--> finalize -> END
        synthesis --citations failed & budget--> retrieval_router
    """

    def planner_node(state: AgentState) -> Dict[str, Any]:
        return planner.plan(state)

    def retrieval_router_node(state: AgentState) -> Dict[str, Any]:
        sub_queries = list(state.get("sub_queries") or [state.get("query") or ""])
        tools = router.select_tools(state.get("classification") or "single_hop")
        results = [router.retrieve_for(sq, tools) for sq in sub_queries]
        merged: Dict[str, Any] = {}
        order: List[str] = []
        scores_by_id: Dict[str, float] = {}
        for result in results:
            pairs = list(zip(result.chunks, result.scores))
            for chunk, score in pairs:
                if chunk.chunk_id not in merged:
                    merged[chunk.chunk_id] = chunk
                    order.append(chunk.chunk_id)
                scores_by_id[chunk.chunk_id] = float(score)
        chunks = [merged[cid] for cid in order]
        return {
            "selected_tools": tools,
            "retrieval_plan": [{"sub_query": sq, "tools": tools} for sq in sub_queries],
            "retrieved_chunks": chunks,
            "retrieved_doc_ids": list({c.doc_id for c in chunks}),
            "retrieval_scores": [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "score": scores_by_id.get(c.chunk_id, 0.0)} for c in chunks],
            "retrieval_latency_ms": 0.0,
        }

    def evidence_grader_node(state: AgentState) -> Dict[str, Any]:
        updates = grader.evaluate(state)
        updates["evidence"] = list(state.get("retrieved_chunks") or [])
        return updates

    def synthesis_node(state: AgentState) -> Dict[str, Any]:
        return synthesis.generate(state)

    def finalize_node(state: AgentState) -> Dict[str, Any]:
        if state.get("should_abstain") or not state.get("final_answer"):
            return {
                "should_abstain": True,
                "status": "insufficient",
                "final_answer": ABSTAIN_MESSAGE,
                "citations": [],
            }
        return {"status": "answered"}

    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("retrieval_router", retrieval_router_node)
    workflow.add_node("evidence_grader", evidence_grader_node)
    workflow.add_node("synthesis", synthesis_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "retrieval_router")
    workflow.add_edge("retrieval_router", "evidence_grader")
    workflow.add_conditional_edges("evidence_grader", grader_condition)
    workflow.add_conditional_edges("synthesis", synthesis_condition)
    workflow.add_edge("finalize", END)

    return workflow.compile()


def grader_condition(state: AgentState) -> str:
    if state.get("should_abstain"):
        return "END"
    if state.get("grader_decision") == "sufficient":
        return "synthesis"
    if _should_reflect(state):
        return "retrieval_router"
    return "END"


def synthesis_condition(state: AgentState) -> str:
    if state.get("should_abstain") or state.get("verification_status") == "verified":
        return "finalize"
    if int(state.get("reflection_count") or 0) < int(state.get("max_reflections") or CONFIG.agent.max_reflections):
        return "retrieval_router"
    return "END"
