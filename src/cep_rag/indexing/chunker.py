"""Structure-aware document chunking."""

from __future__ import annotations

import re
from typing import List

from cep_rag.config import CONFIG
from cep_rag.models import Chunk, Document, Section, Table


MAX_CHUNK_TOKENS = 512


def _approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"[a-z0-9_]+", text.lower())))


class StructureAwareChunker:
    """Chunks documents by section heading hierarchy with size limits."""

    def __init__(self, max_tokens: int = MAX_CHUNK_TOKENS):
        self.max_tokens = max_tokens

    def chunk(self, document: Document) -> List[Chunk]:
        chunks: List[Chunk] = []
        counter = 0
        for section in document.sections:
            blocks: List[str] = list(section.content)
            table = section.table
            if table is not None:
                table_text = self._format_table(table)
                blocks.append(table_text)
            for block in blocks:
                counter += 1
                chunk_id = f"{document.doc_id}::sec::{counter}"
                tokens = _approx_tokens(block)
                if tokens > self.max_tokens and len(blocks) > 1:
                    # split oversized blocks on sentence boundaries
                    parts = self._split_sentences(block)
                    for part in parts:
                        chunks.append(
                            Chunk(
                                chunk_id=f"{document.doc_id}::sec::{counter}::p{len(chunks) + 1}",
                                doc_id=document.doc_id,
                                section_heading=section.heading,
                                content=part,
                                metadata=dict(document.metadata_dict()),
                                token_count=_approx_tokens(part),
                            )
                        )
                else:
                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            doc_id=document.doc_id,
                            section_heading=section.heading,
                            content=block,
                            table_data=self._table_payload(table) if table is not None else None,
                            metadata=dict(document.metadata_dict()),
                            token_count=_approx_tokens(block),
                        )
                    )
        return chunks

    @staticmethod
    def _format_table(table: Table) -> str:
        lines = [f"TABLE: {table.title or 'Untitled table'}"]
        if table.headers:
            lines.append(" | ".join(str(h) for h in table.headers))
            lines.append(" | ".join(["---"] * len(table.headers)))
        for row in table.rows:
            lines.append(" | ".join(str(c) for c in row))
        return "\n".join(lines)

    @staticmethod
    def _table_payload(table: Table) -> dict:
        return {
            "table": True,
            "title": table.title,
            "headers": list(table.headers),
            "rows": [list(r) for r in table.rows],
        }

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p for p in parts if len(p) > 20]

    # -- convenience --------------------------------------------------------
    def chunk_document(self, document: Document) -> List[Chunk]:
        return self.chunk(document)


def chunk_document(document: Document, max_tokens: int = MAX_CHUNK_TOKENS) -> List[Chunk]:
    return StructureAwareChunker(max_tokens=max_tokens).chunk(document)
