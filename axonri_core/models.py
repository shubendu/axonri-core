"""
Data models shared across axonri_core.
All models are Pydantic v2 for validation + serialisation.
"""

from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field
import uuid


# ── Ingestion models ──────────────────────────────────────────────────────────

class Chunk(BaseModel):
    """A single chunk of text extracted from a document."""

    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str
    doc_name: str
    source_url: Optional[str] = None
    corpus_type: str = "regulatory"   # "regulatory" | "bank_upload"
    page_number: int
    chunk_index: int
    text: str
    token_count: int = 0
    ingested_at: datetime = Field(default_factory=datetime.utcnow)

    def to_qdrant_payload(self) -> dict:
        """Serialise to Qdrant point payload (stored alongside vector)."""
        return {
            "chunk_id":    self.chunk_id,
            "doc_id":      self.doc_id,
            "doc_name":    self.doc_name,
            "source_url":  self.source_url,
            "corpus_type": self.corpus_type,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "text":        self.text,
            "ingested_at": self.ingested_at.isoformat(),
        }

    @classmethod
    def from_qdrant_payload(cls, payload: dict) -> "Chunk":
        """Reconstruct from Qdrant point payload."""
        return cls(**payload)


class IngestionResult(BaseModel):
    """Result returned after ingesting one document."""

    doc_id: str
    doc_name: str
    file_path: str
    file_hash: str
    status: str                     # "success" | "error" | "skipped"
    skipped_reason: Optional[str] = None
    pages_parsed: int = 0
    chunk_count: int = 0
    vector_count: int = 0
    duration_ms: int = 0
    error: Optional[str] = None


# ── Query models ─────────────────────────────────────────────────────────────

class Source(BaseModel):
    """A source citation appended to an answer."""

    doc_name: str
    page: int
    chunk_id: Optional[str] = None
    reranker_score: Optional[float] = None


class QueryResult(BaseModel):
    """Full result of one query (used in logs and API responses)."""

    query_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query_text: str
    answer_text: str
    sources: list[Source] = Field(default_factory=list)
    input_method: str = "text"      # "text" | "voice"
    model_used: str = ""
    tokens_generated: int = 0
    retrieved_count: int = 0
    duration_ms: int = 0
    status: str = "success"         # "success" | "error" | "no_context"
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── API request/response models ───────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Validated request body for POST /api/query (non-streaming)."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Question in Hindi, English, or Hinglish",
        examples=["NPA kab banta hai?", "What is the KYC update frequency?"],
    )
    input_method: str = Field(
        default="text",
        pattern="^(text|voice)$",
    )


class HealthCheck(BaseModel):
    """Response model for GET /api/health."""

    status: str                     # "ok" | "degraded" | "error"
    checks: dict
    timestamp: datetime = Field(default_factory=datetime.utcnow)
