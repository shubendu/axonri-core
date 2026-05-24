"""
Document ingestion pipeline.

PDF parsing: PyMuPDF (fitz) — fast, clean, zero torch dependency.
Works perfectly for RBI digital PDFs. No OCR needed in Phase 1.

Steps:
    1. Parse PDF pages with PyMuPDF
    2. Chunk text (512 words, 50-word overlap)
    3. Redact PII (Aadhaar, PAN, mobile, IFSC)
    4. Embed chunks with BGE-M3 via onnxruntime
    5. Upsert to Qdrant
    6. Update BM25 index
"""

from __future__ import annotations
import time
import uuid
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, OptimizersConfigDiff
)

from axonri_core.config import DomainConfig
from axonri_core.models import Chunk, IngestionResult
from axonri_core.embeddings import embed_texts
from axonri_core.bm25 import BM25Manager
from axonri_core.exceptions import IngestionError
from axonri_core.utils.hash import sha256_file
from axonri_core.utils.chunker import chunk_text
from axonri_core.utils.pii import redact_pii

VECTOR_DIM = 1024  # BGE-M3 output dimension


class IngestPipeline:

    def __init__(self, config: DomainConfig, qdrant: QdrantClient, bm25: BM25Manager):
        self.config = config
        self.qdrant = qdrant
        self.bm25   = bm25
        self._ensure_collection()

    def ingest(
        self,
        file_path: str,
        doc_name: str,
        corpus_type: str = "regulatory",
        source_url: Optional[str] = None,
        file_hash: Optional[str] = None,
    ) -> IngestionResult:
        t_start  = time.monotonic()
        doc_id   = Path(file_path).stem.lower().replace(" ", "_").replace("-", "_")
        file_hash = file_hash or sha256_file(file_path)

        # Step 1: Parse PDF
        try:
            pages = self._parse_pdf(file_path)
        except Exception as e:
            raise IngestionError(f"PDF parse failed: {e}", file_path=file_path, stage="parse")

        # Step 2 + 3: Chunk + PII redact
        try:
            chunks = self._build_chunks(pages, doc_id, doc_name, corpus_type, source_url)
        except Exception as e:
            raise IngestionError(f"Chunking failed: {e}", file_path=file_path, stage="chunk")

        if not chunks:
            raise IngestionError("No chunks produced — document may be empty", file_path=file_path, stage="chunk")

        # Step 4: Embed
        try:
            vectors = embed_texts([c.text for c in chunks])
        except Exception as e:
            raise IngestionError(f"Embedding failed: {e}", file_path=file_path, stage="embed")

        # Step 5: Upsert to Qdrant
        try:
            self._delete_doc_vectors(doc_id)
            points = [
                PointStruct(id=i, vector=vectors[i], payload=chunks[i].to_qdrant_payload())
                for i in range(len(chunks))
            ]
            self.qdrant.upsert(collection_name=self.config.collection_name, points=points, wait=True)
        except Exception as e:
            raise IngestionError(f"Qdrant upsert failed: {e}", file_path=file_path, stage="store")

        # Step 6: Update BM25
        self.bm25.remove_document(doc_id)
        self.bm25.add_chunks([c.chunk_id for c in chunks], [c.text for c in chunks])

        duration_ms = int((time.monotonic() - t_start) * 1000)
        return IngestionResult(
            doc_id=doc_id, doc_name=doc_name, file_path=file_path,
            file_hash=file_hash, status="success",
            pages_parsed=len(pages), chunk_count=len(chunks),
            vector_count=len(chunks), duration_ms=duration_ms,
        )

    def _parse_pdf(self, file_path: str) -> list[dict]:
        """Parse PDF with PyMuPDF. Returns [{page_number, text}]."""
        doc = fitz.open(file_path)
        pages = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")   # extracts text preserving layout
            if text and text.strip():
                pages.append({
                    "page_number": page_num + 1,   # 1-indexed
                    "text": text.strip(),
                })
        doc.close()
        return pages

    def _build_chunks(self, pages, doc_id, doc_name, corpus_type, source_url):
        chunks = []
        global_idx = 0
        for page in pages:
            for chunk_str in chunk_text(page["text"], self.config.chunk_size, self.config.chunk_overlap):
                clean = redact_pii(chunk_str)
                chunks.append(Chunk(
                    chunk_id=f"{doc_id}_{global_idx}",
                    doc_id=doc_id, doc_name=doc_name,
                    source_url=source_url, corpus_type=corpus_type,
                    page_number=page["page_number"], chunk_index=global_idx,
                    text=clean, token_count=len(clean.split()),
                ))
                global_idx += 1
        return chunks

    def _ensure_collection(self):
        existing = {c.name for c in self.qdrant.get_collections().collections}
        if self.config.collection_name not in existing:
            self.qdrant.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
                optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
            )
            print(f"[ingestion] Created Qdrant collection: {self.config.collection_name}")

    def _delete_doc_vectors(self, doc_id: str):
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        try:
            self.qdrant.delete(
                collection_name=self.config.collection_name,
                points_selector=Filter(must=[
                    FieldCondition(key="doc_id", match=MatchValue(value=doc_id))
                ]),
            )
        except Exception:
            pass