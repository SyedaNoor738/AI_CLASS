"""Tests for the Temporal Conflict Detection subsystem."""

from __future__ import annotations

from cep_rag.data.synthetic_documents import build_synthetic_documents
from cep_rag.temporal.temporal import TemporalConflictResolver


def _docs_by_id(documents, doc_id):
    return [d for d in documents if d.doc_id == doc_id]


def test_conflict_detected_between_cardiac_protocol_versions():
    resolver = TemporalConflictResolver()
    documents = build_synthetic_documents()
    pair = _docs_by_id(documents, "DOC-0001") + _docs_by_id(documents, "DOC-0002")
    conflicts = resolver.detect_conflicts(pair)
    assert len(conflicts) >= 1
    assert conflicts[0].doc_id_a != conflicts[0].doc_id_b


def test_superseding_version_resolved():
    resolver = TemporalConflictResolver()
    documents = build_synthetic_documents()
    pair = _docs_by_id(documents, "DOC-0001") + _docs_by_id(documents, "DOC-0002")
    conflicts = resolver.detect_conflicts(pair)
    resolved = resolver.resolve(conflicts[0], pair)
    assert resolved.resolution_doc_id is not None
    newer = _docs_by_id(documents, resolved.resolution_doc_id)
    assert str(newer[0].version) == "2.0"


def test_unresolvable_conflict_abstains():
    resolver = TemporalConflictResolver()
    documents = build_synthetic_documents()
    pair = _docs_by_id(documents, "DOC-0007") + _docs_by_id(documents, "DOC-0006")
    conflicts = resolver.detect_conflicts(pair)
    resolved = resolver.resolve(conflicts[0], pair)
    assert resolved.resolution_doc_id is None
