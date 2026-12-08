"""Temporal conflict detection and supersession resolution."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional

from cep_rag.config import CONFIG
from cep_rag.exceptions import TemporalError
from cep_rag.models import Conflict, Document


def _to_date(value) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


class TemporalConflictResolver:
    """Detects and resolves temporal / version conflicts between documents."""

    def __init__(self, config=None):
        self.config = config or CONFIG.temporal

    # -- conflict detection -------------------------------------------------
    def detect_conflicts(self, documents: List[Document], field: str = "value") -> List[Conflict]:
        conflicts: List[Conflict] = []
        groups: Dict[str, List[Document]] = {}
        for doc in documents:
            for section in doc.sections:
                key = self._norm(section.heading)
                groups.setdefault(key, []).append(doc)
        for heading, group in groups.items():
            if len(group) < 2:
                continue
            distinct: List[tuple] = []
            for doc in sorted(group, key=self._authority_sort_key, reverse=True):
                for section in doc.sections:
                    if self._norm(section.heading) != heading:
                        continue
                    for para in section.content:
                        value = (para or "").strip()
                        if not value:
                            continue
                        if any(self._same_value(value, existing) for _, existing in distinct):
                            continue
                        distinct.append((doc, value))
            if len(distinct) >= 2:
                (doc_a, value_a), (doc_b, value_b) = distinct[0], distinct[1]
                conflicts.append(
                    Conflict(
                        doc_id_a=doc_a.doc_id,
                        doc_id_b=doc_b.doc_id,
                        field=field,
                        severity=self._severity(doc_a, doc_b),
                        description=(
                            f"Conflicting {field} for section '{heading}' between "
                            f"{doc_a.doc_id} (v{doc_a.version}) and {doc_b.doc_id} (v{doc_b.version})."
                        ),
                        value_a=value_a,
                        value_b=value_b,
                        abstention_required=True,
                    )
                )
        return conflicts

    @staticmethod
    def _norm(heading: str) -> str:
        return " ".join(re.sub(r"[^a-z0-9 ]", "", heading.lower()).split())

    @staticmethod
    def _same_value(a: Any, b: Any) -> bool:
        return str(a).strip().lower() == str(b).strip().lower()

    @staticmethod
    def _severity(a: Document, b: Document) -> str:
        if (a.authority_weight or 0) > (b.authority_weight or 0):
            return "major"
        return "minor"

    @staticmethod
    def _authority_sort_key(doc: Document) -> float:
        return doc.authority_weight or 0.0

    # -- supersession --------------------------------------------------------
    def resolve(self, conflict: Conflict, documents: List[Document]) -> Conflict:
        """Resolve a conflict using supersession chains; abstains when unresolvable."""
        by_id = {d.doc_id: d for d in documents}
        winner: Optional[Document] = None
        loser: Optional[Document] = None
        if conflict.doc_id_a in by_id and conflict.doc_id_b in by_id:
            doc_a, doc_b = by_id[conflict.doc_id_a], by_id[conflict.doc_id_b]
            if doc_a.supersedes == conflict.doc_id_b:
                winner, loser = doc_a, doc_b
            elif doc_b.supersedes == conflict.doc_id_a:
                winner, loser = doc_b, doc_a
        if winner is None:
            candidates = [d for d in (by_id.get(conflict.doc_id_a), by_id.get(conflict.doc_id_b)) if d]
            if len(candidates) == 2:
                candidates.sort(key=lambda d: d.authority_weight, reverse=True)
                winner, loser = candidates[0], candidates[1]
        if winner is None:
            conflict.abstention_required = True
            conflict.resolution_doc_id = None
            return conflict
        conflict.resolution_doc_id = winner.doc_id
        conflict.abstention_required = False
        return conflict

    def resolve_all(self, conflicts: List[Conflict], documents: List[Document]) -> List[Conflict]:
        resolved: List[Conflict] = []
        for conflict in conflicts:
            resolved.append(self.resolve(conflict, documents))
        return resolved
