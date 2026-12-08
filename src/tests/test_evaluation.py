"""Tests for the Evaluation subsystem."""

from __future__ import annotations

from cep_rag.evaluation.dataset import build_evaluation_dataset
from cep_rag.evaluation.metrics import abstention_accuracy, answer_correct, faithfulness, ndcg_at_k, recall_at_k, reciprocal_rank


def test_evaluation_dataset_size_and_composition():
    items = build_evaluation_dataset()
    assert len(items) == 50
    types = {item.question_type for item in items}
    assert types == {"single_hop", "multi_hop", "temporal", "unanswerable"}
    assert sum(1 for i in items if i.question_type == "single_hop") == 15
    assert sum(1 for i in items if i.question_type == "multi_hop") == 15
    assert sum(1 for i in items if i.question_type == "temporal") == 10
    assert sum(1 for i in items if i.question_type == "unanswerable") == 10


def test_retrieval_metrics_recall_mrr_ndcg():
    assert recall_at_k(["DOC-0001", "DOC-0002"], ["DOC-0001"], k=5) == 1.0
    assert recall_at_k(["DOC-0009"], ["DOC-0001"], k=5) == 0.0
    assert reciprocal_rank(["DOC-0001", "DOC-0002"], ["DOC-0002"]) == 0.5
    assert ndcg_at_k(["DOC-0001", "DOC-0002"], ["DOC-0002"]) > 0.0


def test_answer_correct_and_abstention():
    assert answer_correct("The protocol requires daily review.", "daily", "answered", "answered") >= 0.5
    assert answer_correct("The capital is Paris.", "", "abstained", "insufficient") == 1.0
    assert abstention_accuracy("insufficient", "abstained") == 1.0
    assert abstention_accuracy("answered", "abstained") == 0.0


def test_faithfulness_flag():
    assert faithfulness("some answer", [], []) == 0.0
    assert faithfulness("some answer", [object()], [object()]) == 0.0
