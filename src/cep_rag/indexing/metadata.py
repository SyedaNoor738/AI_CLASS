"""Document metadata extraction helpers."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from cep_rag.models import Document


def extract_metadata_from_source(source: str, title_hint: str = "") -> Dict[str, Any]:
    """Best-effort metadata extraction from a filename / source path."""
    meta: Dict[str, Any] = {
        "source": source,
        "doc_type": "unknown",
        "authority": "other",
    }
    stem = source.replace("\\", "/").split("/")[-1]
    if stem.lower().endswith((".pdf", ".docx")):
        stem = stem.rsplit(".", 1)[0]
    tokens = re.findall(r"[a-z0-9]+", stem.lower())
    joined = " ".join(tokens)
    doc_type_map = {
        "clinical": "clinical_protocol",
        "protocol": "clinical_protocol",
        "guideline": "guideline",
        "safety": "safety_framework",
        "model": "model_card",
        "card": "model_card",
        "privacy": "privacy_policy",
        "incident": "incident_playbook",
        "release": "release_note",
        "regulatory": "regulatory",
        "fda": "regulatory",
        "iso": "regulatory",
        "hipaa": "regulatory",
    }
    for key, value in doc_type_map.items():
        if key in joined:
            meta["doc_type"] = value
            break
    authority_map = {
        "fda": "regulatory",
        "iso": "regulatory",
        "hipaa": "regulatory",
        "who": "regulatory",
        "nih": "regulatory",
        "internal": "internal",
        "hospital": "internal",
        "clinical": "clinical",
        "guideline": "guideline",
    }
    for key, value in authority_map.items():
        if key in joined:
            meta["authority"] = value
            break
    return meta


def build_document(
    doc_id: str,
    title: str,
    doc_type: str = "unknown",
    authority: str = "other",
    version: str = "1.0",
    publication_date: Optional[str] = None,
    effective_date: Optional[str] = None,
    applicability: Optional[str] = None,
    supersedes: Optional[str] = None,
    status: str = "active",
    source: str = "",
) -> Document:
    """Construct a Document from structured metadata."""
    from datetime import date

    def _to_date(value: Optional[str]):
        if not value:
            return None
        try:
            return date.fromisoformat(str(value)[:10])
        except ValueError:
            return None

    return Document(
        doc_id=doc_id,
        title=title,
        version=version,
        doc_type=doc_type,
        source=source or f"{title}.pdf",
        publication_date=_to_date(publication_date),
        effective_date=_to_date(effective_date),
        authority=authority,
        applicability=applicability,
        supersedes=supersedes,
        status=status,
        sections=[],
    )
