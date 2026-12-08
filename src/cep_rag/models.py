"""Core domain models for the Autonomous Multi-Agent Hybrid RAG system."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    """A single section (heading + prose + optional table) of a document."""

    heading: str
    content: List[str] = Field(default_factory=list)
    table: Optional["Table"] = None

    model_config = ConfigDict(extra="allow")


class Table(BaseModel):
    """Tabular evidence block extracted from a document."""

    title: Optional[str] = None
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)

    model_config = ConfigDict(extra="allow")


class Document(BaseModel):
    """Ingested source document with temporal / authority metadata."""

    doc_id: str
    title: str
    version: str = "1.0"
    doc_type: str = "unknown"
    source: str = ""
    publication_date: Optional[date] = None
    effective_date: Optional[date] = None
    authority: str = "other"
    applicability: Optional[str] = None
    supersedes: Optional[str] = None
    status: str = "active"  # active | superseded | draft
    sections: List[Section] = Field(default_factory=list)

    @property
    def authority_weight(self) -> float:
        from cep_rag.config import CONFIG

        return CONFIG.temporal.authority_rank.get(self.authority, 0.8)

    def metadata_dict(self) -> Dict[str, Any]:
        """Normalized metadata used for filtering, temporal reasoning and citations."""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "version": self.version,
            "doc_type": self.doc_type,
            "publication_date": self.publication_date.isoformat() if self.publication_date else None,
            "effective_date": self.effective_date.isoformat() if self.effective_date else None,
            "authority": self.authority,
            "applicability": self.applicability,
            "supersedes": self.supersedes,
            "status": self.status,
        }


class Chunk(BaseModel):
    """Structure-aware retrieval unit produced from a document."""

    chunk_id: str
    doc_id: str
    section_heading: str
    content: str
    table_data: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    token_count: int = 0

    def citation(self) -> "Citation":
        return Citation(
            doc_id=self.doc_id,
            section=self.section_heading,
            date=str(self.metadata.get("effective_date") or self.metadata.get("publication_date") or ""),
        )


class RetrievalResult(BaseModel):
    """Outcome of a retrieval / fusion / reranking pipeline."""

    query: str = ""
    doc_ids: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    scores: List[float] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)  # dense, bm25, rrf, reranked
    strategy: str = "hybrid"  # dense | bm25 | hybrid | agentic_hybrid
    latency_ms: float = 0.0
    chunks: List[Chunk] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """Query classification + decomposition produced by the Planner Agent."""

    classification: str = "single_hop"
    sub_queries: List[str] = Field(default_factory=list)
    reasoning: str = ""
    confidence: float = 0.5


class Conflict(BaseModel):
    """Detected conflicting information between document versions."""

    doc_id_a: str
    doc_id_b: str
    field: str = "value"
    severity: str = "major"  # minor | major
    description: str = ""
    value_a: Optional[str] = None
    value_b: Optional[str] = None
    resolution_doc_id: Optional[str] = None
    abstention_required: bool = True

    @property
    def resolved(self) -> bool:
        return self.resolution_doc_id is not None and not self.abstention_required


class Claim(BaseModel):
    """A single factual claim extracted from a draft answer."""

    text: str
    supported: bool = False
    evidence_chunk_ids: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    """Claim level citation: [Document ID, Section, Date]."""

    doc_id: str
    section: str
    date: str
    claim: str = ""
    supported: bool = True
    chunk_id: Optional[str] = None

    model_config = ConfigDict(extra="allow")


class TokenUsage(BaseModel):
    """Token accounting for a single agent step / query."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""


class AgentStepTrace(BaseModel):
    """Single step record inside the execution trace."""

    agent: str
    action: str
    detail: str = ""
    timestamp: str = ""
    token_usage: Optional[TokenUsage] = None


class ExecutionTrace(BaseModel):
    """Complete execution trace required by the performance monitoring subsystem."""

    query: str = ""
    classification: Optional[str] = None
    sub_queries: List[str] = Field(default_factory=list)
    planned_sub_queries: List[str] = Field(default_factory=list)
    agent_transitions: List[Dict[str, Any]] = Field(default_factory=list)
    tool_selection: Optional[Dict[str, Any]] = None
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    retrieved_chunks: List[str] = Field(default_factory=list)
    retrieval_scores: List[Dict[str, Any]] = Field(default_factory=list)
    reflection_iterations: int = 0
    conflict_detection: Optional[Dict[str, Any]] = None
    citation_verification: Optional[Dict[str, Any]] = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    steps: List[AgentStepTrace] = Field(default_factory=list)


class Answer(BaseModel):
    """Final grounded answer returned to the user."""

    query: str = ""
    answer: str = ""
    citations: List[Citation] = Field(default_factory=list)
    status: str = "insufficient"  # answered | insufficient | abstained
    abstention_reason: Optional[str] = None
    conflicts: List[Conflict] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    verification: Optional[Dict[str, Any]] = None
    trace: Optional[ExecutionTrace] = None
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# LangGraph agent state (TypedDict - required by LangGraph StateGraph)
# ---------------------------------------------------------------------------

from typing import TypedDict  # noqa: E402


class AgentState(TypedDict, total=False):
    """Mutable state flowing through the autonomous agent graph."""

    query: str
    classification: str
    sub_queries: List[str]
    sub_query_index: int
    current_sub_query: str
    selected_tools: Dict[str, Any]
    retrieval_plan: List[Dict[str, Any]]
    retrieved_chunks: List[Chunk]
    retrieved_doc_ids: List[str]
    retrieval_scores: List[Dict[str, Any]]
    retrieval_latency_ms: float
    grader_decision: str
    conflict: Optional[Conflict]
    evidence: List[Chunk]
    reflection_count: int
    max_reflections: int
    draft_answer: str
    final_answer: str
    citations: List[Citation]
    verification_status: str
    iterations: int
    token_usage: TokenUsage
    trace: ExecutionTrace
    error: Optional[str]
    should_abstain: bool
