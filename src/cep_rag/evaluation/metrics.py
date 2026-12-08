"""Evaluation metrics: retrieval, faithfulness, correctness, abstention."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

from cep_rag.evaluation.dataset import QAItem


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int = 5) -> float:
    if not relevant_ids:
        return 0.0
    retrieved = set(retrieved_ids[:k])
    hits = len(retrieved & set(relevant_ids))
    return hits / len(set(relevant_ids))


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int = 5) -> float:
    relevant = set(relevant_ids)
    for index, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int = 5) -> float:
    relevant = set(relevant_ids)
    retrieved = retrieved_ids[:k]
    gains = [1.0 if d in relevant else 0.0 for d in retrieved]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains, start=1))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def faithfulness(answer: str, claims: List, supported_claims: List) -> float:
    """Fraction of extracted claims supported by retrieved evidence."""
    if not claims:
        return 0.0
    supported_ids = {id(c) for c in supported_claims}
    supported_ratio = sum(1 for c in claims if id(c) in supported_ids) / len(claims)
    return supported_ratio


def answer_correct(answer: str, expected_answer: str, expected_status: str, predicted_status: str) -> float:
    """Heuristic correctness: abstention behaviour + keyword overlap with ground truth."""
    if expected_status == "abstained" or expected_status == "abstained":
        return 1.0 if predicted_status == "insufficient" else 0.0
    if predicted_status != "answered":
        return 0.0
    answer_lower = (answer or "").lower()
    expected_lower = (expected_answer or "").lower()
    if not expected_lower:
        return 1.0
    keywords = [w for w in expected_lower.replace(".", "").split() if len(w) > 2]
    if not keywords:
        return 1.0
    hits = sum(1 for w in keywords if w in answer_lower)
    return min(1.0, hits / len(keywords))


def abstention_accuracy(predicted_status: str, expected_status: str) -> float:
    expected_abstained = expected_status in ("abstained", "abstain", "insufficient")
    predicted_abstained = predicted_status in ("insufficient", "abstained", "abstain", "insufficient")
    return 1.0 if predicted_abstained == expected_abstained else 0.0


def evaluate_item(item: QAItem, retrieved_ids: List[str], supported: bool, predicted_status: str) -> Dict[str, float]:
    """Per-item metric bundle."""
    correct = answer_correct("", item.answer, item.expected_status, predicted_status)
    return {
        "question_type": item.question_type,
        "expected_status": item.expected_status,
        "predicted_status": predicted_status,
        "answer_correct": correct,
        "abstention_accuracy": abstention_accuracy(predicted_status, item.expected_status),
        "retrieved_count": len(retrieved_ids),
        "evidence_doc_count": len(item.evidence_doc_ids),
        "faithfulness": 1.0 if supported else 0.0,
    }


def aggregate_metrics(results: List[Dict[str, float]]) -> Dict[str, Any]:
    """Aggregate evaluation results into headline metrics."""

    def _rate(key: str) -> float:
        values = [r.get(key, 0.0) for r in results]
        return sum(values) / len(values) if values else 0.0

    answered = [r for r in results if r.get("expected_status") == "answered"]
    abstained = [r for r in results if r.get("expected_status") != "answered"]
    per_type: Dict[str, Any] = {}
    for qtype in ("single_hop", "multi_hop", "temporal", "conflict", "unanswerable"):
        group = [r for r in results if r.get("question_type") == qtype]
        if not group:
            continue
        per_type[qtype] = {
            "count": len(group),
            "answer_correct": sum(1 for r in group if r.get("answer_correct", 0.0) > 0.5) / len(group),
            "abstention_accuracy": sum(1 for r in group if r.get("abstention_accuracy", 0.0) > 0.5) / len(group),
        }
    return {
        "answer_correctness": _rate("answer_correct"),
        "abstention_accuracy": _rate("abstention_accuracy"),
        "faithfulness": _rate("faithfulness"),
        "mean_retrieval_hit_rate": sum(r.get("retrieved_count", 0) for r in results) / max(1, len(results)) / max(1, max((r.get("evidence_doc_count") or 1) for r in results)),
        "per_question_type": per_type,
        "coverage": {
            "answered_items": len(answered),
            "abstained_items": len(abstained),
        },
    }
