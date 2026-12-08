"""Planner Agent: query classification and autonomous sub-query decomposition."""

from __future__ import annotations

from typing import Any, Dict

from cep_rag.config import CONFIG
from cep_rag.llm.llm import BaseLLM, get_llm
from cep_rag.models import AgentState, QueryPlan


class PlannerAgent:
    """Classifies the user query and decomposes it into autonomous sub-queries."""

    def __init__(self, llm: BaseLLM | None = None):
        self.llm = llm or get_llm()

    def _prompt(self, query: str) -> str:
        return (
            "You are the Planner Agent of a hybrid RAG system. Decompose the user query into "
            "autonomous sub-queries for evidence retrieval. "
            f"User query: {query}. "
            "Return JSON with keys: classification (single_hop | multi_hop | temporal | conflict), "
            "sub_queries (array of strings), reasoning (string)."
        )

    def plan(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("query") or state.get("current_sub_query") or ""
        response = self.llm.generate_json(self._prompt(query))
        plan: QueryPlan = QueryPlan(
            classification=response.get("classification") or "single_hop",
            sub_queries=list(response.get("sub_queries") or [query]),
            reasoning=response.get("reasoning") or "",
            confidence=float(response.get("confidence") or 0.5),
        )
        updates: Dict[str, Any] = {
            "classification": plan.classification,
            "sub_queries": plan.sub_queries,
            "sub_query_index": 0,
            "current_sub_query": plan.sub_queries[0] if plan.sub_queries else query,
        }
        return updates
