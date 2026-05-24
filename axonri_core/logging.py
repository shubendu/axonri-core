"""
Structured logging for axonri_core.

Four log files, all NDJSON (newline-delimited JSON):
    queries.ndjson    — every query in/out with sources and latency
    ingestion.ndjson  — every ingestion job result
    health.ndjson     — system health snapshot every 60 seconds
    errors.ndjson     — all unhandled exceptions with stack traces

Why NDJSON?
    - grep-friendly: grep '"status":"error"' logs/queries.ndjson
    - append-only: no locking issues
    - compatible with any log analysis tool (later)
    - readable by humans with python -m json.tool
"""

from __future__ import annotations
import json
import os
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Optional


class _NDJSONWriter:
    """Thread-safe append-only NDJSON file writer."""

    def __init__(self, path: Path):
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def write(self, record: dict) -> None:
        record.setdefault("timestamp", datetime.utcnow().isoformat() + "Z")
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


class QueryLogger:
    """Logs query lifecycle — start, completion, and errors."""

    def __init__(self, log_dir: str = "/data/logs"):
        self._writer = _NDJSONWriter(Path(log_dir) / "queries.ndjson")
        self._err_writer = _NDJSONWriter(Path(log_dir) / "errors.ndjson")
        self._pending: dict[str, dict] = {}
        self._lock = Lock()

    def start_query(
        self,
        query_text: str,
        user_id: str,
        input_method: str = "text",
    ) -> str:
        """
        Record query start. Returns query_id for tracking.
        Call this before retrieval.
        """
        query_id = str(uuid.uuid4())
        with self._lock:
            self._pending[query_id] = {
                "query_id":    query_id,
                "user_id":     user_id,
                "query_text":  query_text,
                "input_method":input_method,
                "started_at":  datetime.utcnow().isoformat() + "Z",
            }
        return query_id

    def end_query(
        self,
        query_id: str,
        answer: str = "",
        sources: Optional[list] = None,
        tokens_generated: int = 0,
        model_used: str = "",
        status: str = "success",
        error: Optional[str] = None,
        duration_ms: int = 0,
    ) -> None:
        """
        Record query completion. Call after LLM stream ends.
        Computes duration from start_query call.
        """
        with self._lock:
            pending = self._pending.pop(query_id, {})

        started_str = pending.get("started_at", datetime.utcnow().isoformat() + "Z")
        started = datetime.fromisoformat(started_str.rstrip("Z"))
        duration_ms = int((datetime.utcnow() - started).total_seconds() * 1000)

        record = {
            **pending,
            "answer_text":     answer[:500] if answer else "",  # truncate for log
            "sources":         sources or [],
            "tokens_generated":tokens_generated,
            "model_used":      model_used or os.environ.get("LLM_MODEL", ""),
            "duration_ms":     duration_ms,
            "status":          status,
            "error":           error,
        }
        self._writer.write(record)

    def log_error(
        self,
        context: str,
        exception: Exception,
        query_id: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> None:
        """Log an unhandled exception to errors.ndjson."""
        self._err_writer.write({
            "error_id":   str(uuid.uuid4()),
            "level":      "ERROR",
            "context":    context,
            "message":    str(exception),
            "exception":  type(exception).__name__,
            "stack_trace":traceback.format_exc(),
            "query_id":   query_id,
            "doc_id":     doc_id,
        })


class IngestionLogger:
    """Logs ingestion job results."""

    def __init__(self, log_dir: str = "/data/logs"):
        self._writer = _NDJSONWriter(Path(log_dir) / "ingestion.ndjson")

    def log(
        self,
        doc_id: str,
        doc_name: str,
        file_path: str,
        file_hash: str,
        trigger: str,
        status: str,
        pages_parsed: int = 0,
        chunks_created: int = 0,
        vectors_upserted: int = 0,
        duration_ms: int = 0,
        skipped_reason: Optional[str] = None,
        errors: Optional[list[str]] = None,
    ) -> None:
        self._writer.write({
            "job_id":          str(uuid.uuid4()),
            "doc_id":          doc_id,
            "doc_name":        doc_name,
            "file_path":       file_path,
            "file_hash":       file_hash,
            "trigger":         trigger,       # "admin_manual"|"scheduler"|"upload"|"script"
            "status":          status,        # "success"|"error"|"skipped"
            "skipped_reason":  skipped_reason,
            "pages_parsed":    pages_parsed,
            "chunks_created":  chunks_created,
            "vectors_upserted":vectors_upserted,
            "duration_ms":     duration_ms,
            "errors":          errors or [],
        })


class HealthLogger:
    """Writes system health snapshots. Called by a background task every 60s."""

    def __init__(self, log_dir: str = "/data/logs"):
        self._writer = _NDJSONWriter(Path(log_dir) / "health.ndjson")

    def log(
        self,
        cpu_percent: float,
        ram_used_gb: float,
        ram_total_gb: float,
        disk_used_gb: float,
        disk_total_gb: float,
        ollama_status: str,
        qdrant_status: str,
        model_loaded: str,
        qdrant_vectors: int,
        extra: Optional[dict] = None,
    ) -> None:
        record = {
            "cpu_percent":    cpu_percent,
            "ram_used_gb":    ram_used_gb,
            "ram_total_gb":   ram_total_gb,
            "disk_used_gb":   disk_used_gb,
            "disk_total_gb":  disk_total_gb,
            "ollama_status":  ollama_status,
            "qdrant_status":  qdrant_status,
            "model_loaded":   model_loaded,
            "qdrant_vectors": qdrant_vectors,
        }
        if extra:
            record.update(extra)
        self._writer.write(record)
