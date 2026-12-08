"""Shared exception hierarchy for the CEP RAG system."""


class CEPError(Exception):
    """Base error for all CEP components."""


class DocumentProcessingError(CEPError):
    """Raised when PDF ingestion / parsing fails."""


class RetrievalError(CEPError):
    """Raised when retrieval or fusion fails."""


class TemporalError(CEPError):
    """Raised when temporal conflict analysis fails."""


class EvidenceError(CEPError):
    """Raised when evidence verification fails."""


class AgentError(CEPError):
    """Raised when agent workflow execution fails."""


class EvaluationError(CEPError):
    """Raised when evaluation experiments fail."""


class LLMUnavailableError(CEPError):
    """Raised when no LLM backend is reachable."""


class EmbeddingUnavailableError(CEPError):
    """Raised when no embedding backend is available."""
