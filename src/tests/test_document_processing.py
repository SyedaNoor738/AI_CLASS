"""Tests for the Intelligent Document Processing subsystem."""

from __future__ import annotations

from cep_rag.data.synthetic_documents import build_synthetic_documents
from cep_rag.indexing.chunker import StructureAwareChunker
from cep_rag.indexing.metadata import build_document, extract_metadata_from_source
from cep_rag.models import Document


def test_synthetic_corpus_has_multiple_documents():
    documents = build_synthetic_documents()
    assert len(documents) > 20


def test_chunker_produces_chunks_with_metadata():
    documents = build_synthetic_documents()
    document = documents[0]
    chunks = StructureAwareChunker().chunk(document)
    assert len(chunks) > 0
    first = chunks[0]
    assert first.doc_id == document.doc_id
    assert first.metadata["version"] == document.version
    assert first.metadata["effective_date"] is not None
    assert first.metadata["authority"] == document.authority


def test_document_metadata_preserved():
    document = build_document(
        doc_id="DOC-TEST-1",
        title="Test Protocol",
        version="2.0",
        doc_type="clinical_protocol",
        authority="clinical",
        publication_date="2025-01-01",
        effective_date="2025-02-01",
        supersedes="DOC-TEST-0",
    )
    assert document.version == "2.0"
    assert document.supersedes == "DOC-TEST-0"
    assert document.effective_date is not None


def test_metadata_extraction_from_source():
    metadata = extract_metadata_from_source("cardiac_monitoring_protocol_v3.pdf", "Cardiac")
    assert metadata["doc_type"] == "clinical_protocol"
