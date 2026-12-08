"""Streamlit web interface for the Autonomous Multi-Agent Hybrid RAG system."""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import streamlit as st

from cep_rag.config import CONFIG
from cep_rag.data.synthetic_documents import build_synthetic_documents
from cep_rag.evaluation.dataset import build_evaluation_dataset
from cep_rag.experiments.experiments import run_full_evaluation
from cep_rag.orchestrator import HybridRAGSystem

st.set_page_config(page_title="CEP - Autonomous Multi-Agent Hybrid RAG", page_icon="🧠", layout="wide")


@st.cache_resource
def get_system() -> HybridRAGSystem:
    documents = build_synthetic_documents()
    system = HybridRAGSystem(documents=documents)
    system.ingest(documents)
    return system


def render_answer(answer) -> None:
    st.subheader("Final Answer")
    if answer.status == "answered":
        st.success("Answer generated with verified evidence.")
    else:
        st.warning("Abstention: insufficient verified evidence.")
    st.write(answer.answer)
    st.write("**Citations:**")
    for citation in answer.citations:
        st.write(f"- [{citation.doc_id}, {citation.section}, {citation.date}] {citation.claim}")
    st.write(f"**Status:** {answer.status} | **Latency (ms):** {answer.latency_ms:.1f}")


def main() -> None:
    st.title("🧠 Autonomous Multi-Agent Hybrid RAG for Document Analysis")
    st.caption(
        "Complex Engineering Activity (CEP) - Design and Development of an Autonomous "
        "Multi-Agent Hybrid RAG System for Intelligent Document Analysis, Temporal Conflict "
        "Detection, and Evidence Verification."
    )

    with st.sidebar:
        st.header("System Status")
        st.write(f"LLM provider: {CONFIG.llm.provider} ({CONFIG.llm.model})")
        st.write(f"Embedding provider: {CONFIG.embedding.provider}")
        st.write(f"Retrieval config: dense_top_k={CONFIG.retrieval.dense_top_k}, bm25_top_k={CONFIG.retrieval.bm25_top_k}")
        st.write(f"RRF k: {CONFIG.retrieval.rrf_k}, final_top_k: {CONFIG.retrieval.final_top_k}")
        st.write(f"Max reflections: {CONFIG.agent.max_reflections}")
        st.write(f"Token budget / query: {CONFIG.agent.token_budget_per_query}")
        st.button("Re-ingest synthetic corpus")

    query = st.text_area("Enter a complex engineering question", height=120)
    run_button = st.button("Run Autonomous RAG Pipeline")

    if run_button and query.strip():
        start = time.monotonic()
        answer = get_system().query(query.strip())
        elapsed = (time.monotonic() - start) * 1000
        render_answer(answer)

        trace = answer.trace
        if trace is not None:
            st.subheader("Execution Trace")
            st.json(
                {
                    "query": trace.query,
                    "classification": trace.classification,
                    "sub_queries": trace.sub_queries,
                    "retrieved_doc_ids": trace.retrieved_doc_ids,
                    "retrieval_scores": trace.retrieval_scores,
                    "reflection_iterations": trace.reflection_iterations,
                    "conflict_detection": trace.conflict_detection,
                    "citation_verification": trace.citation_verification,
                    "token_usage": trace.token_usage.model_dump() if trace.token_usage else None,
                    "latency_ms": trace.latency_ms,
                    "steps": trace.steps,
                }
            )

    st.divider()
    st.header("Experiments")
    if st.button("Run Full Evaluation Suite"):
        with st.spinner("Running experiments..."):
            evaluation = run_full_evaluation()
        st.json(evaluation)

    st.header("Evaluation Dataset")
    items = build_evaluation_dataset()
    st.write(f"Total items: {len(items)}")
    st.write(f"Single-hop: {sum(1 for i in items if i.question_type == 'single_hop')}")
    st.write(f"Multi-hop: {sum(1 for i in items if i.question_type == 'multi_hop')}")
    st.write(f"Temporal/conflict: {sum(1 for i in items if i.question_type in ('temporal', 'conflict'))}")
    st.write(f"Unanswerable: {sum(1 for i in items if i.question_type == 'unanswerable')}")


if __name__ == "__main__":
    main()
