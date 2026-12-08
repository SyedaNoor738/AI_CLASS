"""Claim extraction, claim-to-evidence support checking and citation verification."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from cep_rag.models import Citation, Claim, Conflict, Document

ABSTAIN_MESSAGE = "Insufficient verified evidence."


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_claims(answer_text: str, llm=None) -> List[Claim]:
    """Extract atomic claims from a draft answer. Uses LLM when available, else heuristics."""
    sentences = re.split(r"(?<=[.!?])\s+", answer_text or "")
    claims: List[Claim] = []
    for sentence in sentences:
        cleaned = sentence.strip()
        if len(cleaned) < 12:
            continue
        if cleaned.lower().startswith(("based on", "the answer", "i am", "we are", "sorry")):
            continue
        claims.append(Claim(text=cleaned, supported=False))
    if not claims:
        claims.append(Claim(text=(answer_text or "").strip()[:80] or "No claim extracted.", supported=False))
    return claims


def verify_claims(claims: List[Claim], evidence: List) -> List[Claim]:
    """Mark claims supported when evidence chunks contain the key content."""
    verified: List[Claim] = []
    for claim in claims:
        supported_chunks = [
            c for c in evidence if c is not None and _claim_in_evidence(claim.text, c)
        ]
        verified.append(
            Claim(
                text=claim.text,
                supported=bool(supported_chunks),
                evidence_chunk_ids=[c.chunk_id for c in supported_chunks if c is not None],
            )
        )
    return verified


def _claim_in_evidence(claim_text: str, chunk) -> bool:
    key_terms = [t for t in re.split(r"[^a-z0-9]+", claim_text.lower()) if len(t) > 3]
    content = _norm(chunk.content or "")
    if not content:
        return False
    hits = sum(1 for term in key_terms if term in content)
    return hits >= max(1, len(key_terms) // 2)


def verify_citations(citations: List[Citation], documents: List[Document], evidence: List) -> Dict[str, Any]:
    """Verify citations: existence, relevance, support and correctness."""
    doc_ids = {d.doc_id for d in documents}
    evidence_ids = {c.doc_id for c in evidence if c is not None}
    report: Dict[str, Any] = {"verified": True, "issues": [], "citations": []}
    for citation in citations:
        issues: List[str] = []
        doc_exists = citation.doc_id in doc_ids
        if not doc_exists:
            issues.append(f"Document {citation.doc_id} not found.")
        chunk_ok = any(
            (c is not None and c.doc_id == citation.doc_id and citation.section in (c.section_heading or "") and citation.supported)
            for c in evidence
        )
        if not chunk_ok:
            issues.append(f"Citation [{citation.doc_id}, {citation.section}, {citation.date}] lacks matching supported evidence.")
        if citation.date:
            dates = [
                d.effective_date or d.publication_date
                for d in documents
                if d.doc_id == citation.doc_id
            ]
            if dates and any(_norm(str(d)) != _norm(citation.date) for d in dates if d):
                issues.append(f"Citation date '{citation.date}' does not match document dates.")
        citation_supported = any(
            (c is not None and c.doc_id == citation.doc_id) for c in evidence
        )
        if not citation_supported:
            issues.append("Citation target absent from retrieved evidence.")
        if issues:
            report["verified"] = False
        report["citations"].append(
            {
                "doc_id": citation.doc_id,
                "section": citation.section,
                "date": citation.date,
                "claim": citation.claim,
                "supported": citation.supported and not issues,
            }
        )
        for issue in issues:
            report["issues"].append(f"{citation.doc_id}: {issue}")
    report["citation_count"] = len(citations)
    return report


def abstain_response(query: str, reason: str, trace=None) -> str:
    return f"Insufficient verified evidence. Reason: {reason}"
