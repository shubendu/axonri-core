"""
axonri_core — Domain-agnostic RAG engine.

Usage:
    from axonri_core import RAGEngine, DomainConfig, IngestPipeline

The core knows nothing about banking, pharma, or any domain.
All domain knowledge lives in DomainConfig instances passed at runtime.
"""

from axonri_core.config import DomainConfig
from axonri_core.engine import RAGEngine
from axonri_core.ingestion import IngestPipeline
from axonri_core.models import QueryResult, Chunk, Source, IngestionResult
from axonri_core.exceptions import LLMError, RetrievalError, IngestionError

__version__ = "1.0.0"
__all__ = [
    "RAGEngine",
    "DomainConfig",
    "IngestPipeline",
    "QueryResult",
    "Chunk",
    "Source",
    "IngestionResult",
    "LLMError",
    "RetrievalError",
    "IngestionError",
]
