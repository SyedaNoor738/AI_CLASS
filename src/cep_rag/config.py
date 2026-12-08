"""Central configuration for the Autonomous Multi-Agent Hybrid RAG system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class RetrievalConfig:
    """Hybrid retrieval tuning knobs."""

    dense_top_k: int = 5
    bm25_top_k: int = 5
    rrf_k: int = 60
    final_top_k: int = 3
    metadata_filtering: bool = True
    use_cross_encoder: bool = True


@dataclass
class TemporalConfig:
    """Temporal conflict resolution configuration."""

    # Higher value == more authoritative source.
    authority_rank: Dict[str, float] = field(
        default_factory=lambda: {
            "regulatory": 3.0,
            "standard": 3.0,
            "guideline": 2.5,
            "clinical": 2.5,
            "internal": 1.5,
            "journal": 1.2,
            "other": 0.8,
        }
    )
    abstain_on_unresolvable: bool = True


@dataclass
class AgentConfig:
    """Autonomous agent workflow limits."""

    max_reflections: int = 3
    token_budget_per_query: int = 4500
    single_pass_max_hops: int = 2


@dataclass
class LLMConfig:
    """LLM backend configuration (Ollama by default)."""

    provider: str = "ollama"
    model: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.1
    max_tokens: int = 1024


@dataclass
class EmbeddingConfig:
    """Embedding backend configuration."""

    provider: str = "sentence_transformer"
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimensions: int = 384


@dataclass
class SystemConfig:
    """Top level runtime configuration."""

    data_dir: str = "data"
    raw_documents_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    index_dir: str = "data/index"
    database_path: str = "data/cep_index.sqlite"
    vector_store_dir: str = "data/vectorstore"
    collection_name: str = "cep_documents"

    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)

    # Experiment settings
    evaluation_dataset_size: int = 50


CONFIG = SystemConfig()
