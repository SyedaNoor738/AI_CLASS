"""SQLite backed document / chunk persistence."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import List

from cep_rag.exceptions import DocumentProcessingError
from cep_rag.models import Chunk, Document, Section


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT,
    version TEXT,
    doc_type TEXT,
    source TEXT,
    publication_date TEXT,
    effective_date TEXT,
    authority TEXT,
    applicability TEXT,
    supersedes TEXT,
    status TEXT,
    sections_json TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT,
    section_heading TEXT,
    content TEXT,
    table_json TEXT,
    metadata_json TEXT,
    token_count INTEGER
);
"""


class SQLiteDocumentStore:
    """SQLite persistence for documents and chunks."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        directory = os.path.dirname(os.path.abspath(db_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._connection = sqlite3.connect(db_path)
        self._connection.row_factory = sqlite3.Row
        self._connection.executescript(SCHEMA)
        self._connection.commit()

    # -- documents ---------------------------------------------------------
    def upsert_document(self, document: Document) -> None:
        sections_json = json.dumps(
            [
                {"heading": s.heading, "content": list(s.content), "table": s.table.model_dump() if s.table else None}
                for s in document.sections
            ]
        )
        self._connection.execute(
            """
            INSERT OR REPLACE INTO documents (
                doc_id, title, version, doc_type, source, publication_date, effective_date,
                authority, applicability, supersedes, status, sections_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document.doc_id,
                document.title,
                document.version,
                document.doc_type,
                document.source,
                document.publication_date.isoformat() if document.publication_date else None,
                document.effective_date.isoformat() if document.effective_date else None,
                document.authority,
                document.applicability,
                document.supersedes,
                document.status,
                sections_json,
            ),
        )
        self._connection.commit()

    def get_document(self, doc_id: str):
        row = self._connection.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return None
        import json as _json

        sections = _json.loads(row["sections_json"] or "[]")
        from datetime import date

        def _d(value):
            if not value:
                return None
            try:
                return date.fromisoformat(str(value)[:10])
            except ValueError:
                return None

        return Document(
            doc_id=row["doc_id"],
            title=row["title"],
            version=row["version"],
            doc_type=row["doc_type"],
            source=row["source"],
            publication_date=_d(row["publication_date"]),
            effective_date=_d(row["effective_date"]),
            authority=row["authority"],
            applicability=row["applicability"],
            supersedes=row["supersedes"],
            status=row["status"],
            sections=[Section(**s) for s in sections if s.get("heading")],
        )

    def all_documents(self) -> List[Document]:
        rows = self._connection.execute("SELECT * FROM documents").fetchall()
        return [self.get_document(r["doc_id"]) for r in rows]

    # -- chunks -------------------------------------------------------------
    def upsert_chunks(self, chunks: List[Chunk]) -> None:
        self._connection.executemany(
            """
            INSERT OR REPLACE INTO chunks (
                chunk_id, doc_id, section_heading, content, table_json, metadata_json, token_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.section_heading,
                    c.content,
                    json.dumps(c.table_data) if c.table_data else None,
                    json.dumps(c.metadata),
                    c.token_count,
                )
                for c in chunks
            ],
        )
        self._connection.commit()

    def get_chunks_for_doc(self, doc_id: str) -> List[Chunk]:
        rows = self._connection.execute(
            "SELECT * FROM chunks WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    @staticmethod
    def _row_to_chunk(row) -> Chunk:
        import json as _json

        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            section_heading=row["section_heading"],
            content=row["content"],
            table_data=_json.loads(row["table_json"]) if row["table_json"] else None,
            metadata=_json.loads(row["metadata_json"] or "{}"),
            token_count=row["token_count"] or 0,
        )

    def close(self) -> None:
        self._connection.close()
