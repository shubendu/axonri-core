"""
BM25 keyword index manager.

Maintains an in-memory BM25 index over all chunk texts.
Serialises to disk after each ingestion so it survives restarts.

BM25 is the keyword half of hybrid retrieval. It catches exact
term matches (regulation numbers, clause IDs, Hindi words) that
dense vectors sometimes miss.

Uses rank_bm25 library — pure Python, no external dependencies.
"""

from __future__ import annotations
import json
import os
import pickle
import threading
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi


class BM25Manager:
    """
    Thread-safe BM25 index over document chunks.

    State:
        _corpus_texts: list of raw chunk texts (parallel to _chunk_ids)
        _chunk_ids: list of chunk_id strings (for mapping scores back to chunks)
        _index: BM25Okapi instance (rebuilt when corpus changes)
    """

    def __init__(self, persist_path: str):
        """
        Args:
            persist_path: path to the .pkl file for serialisation
                          e.g. '/data/vectors/bm25_index.pkl'
        """
        self._persist_path = Path(persist_path)
        self._lock = threading.Lock()
        self._corpus_texts: list[str] = []
        self._chunk_ids: list[str] = []
        self._index: Optional[BM25Okapi] = None
        self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def add_chunks(self, chunk_ids: list[str], texts: list[str]) -> None:
        """
        Add new chunks to the index. Rebuilds BM25 index.
        Call after Qdrant upsert during ingestion.

        Args:
            chunk_ids: list of UUID strings
            texts: list of chunk text strings (parallel to chunk_ids)
        """
        with self._lock:
            self._corpus_texts.extend(texts)
            self._chunk_ids.extend(chunk_ids)
            self._rebuild_index()
            self._save()

    def remove_document(self, doc_id_prefix: str) -> int:
        """
        Remove all chunks for a document from the index.
        Used when re-ingesting or deleting a document.

        Args:
            doc_id_prefix: doc_id to remove (chunk_ids start with this prefix)

        Returns:
            number of chunks removed
        """
        with self._lock:
            before = len(self._chunk_ids)
            pairs = [
                (cid, txt)
                for cid, txt in zip(self._chunk_ids, self._corpus_texts)
                if not cid.startswith(doc_id_prefix)
            ]
            if pairs:
                self._chunk_ids, self._corpus_texts = map(list, zip(*pairs))
            else:
                self._chunk_ids, self._corpus_texts = [], []

            removed = before - len(self._chunk_ids)
            if removed > 0:
                self._rebuild_index()
                self._save()
            return removed

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """
        Search the BM25 index.

        Args:
            query: user query (tokenised by whitespace + lowercase)
            top_k: number of results to return

        Returns:
            list of (chunk_id, bm25_score) sorted by score descending
            Returns empty list if index is empty.
        """
        with self._lock:
            if self._index is None or not self._chunk_ids:
                return []

            tokenised = self._tokenise(query)
            scores = self._index.get_scores(tokenised)

            # Get top_k indices by score
            indexed = sorted(
                enumerate(scores), key=lambda x: x[1], reverse=True
            )[:top_k]

            return [
                (self._chunk_ids[i], float(score))
                for i, score in indexed
                if score > 0   # skip zero-score results
            ]

    @property
    def size(self) -> int:
        """Number of chunks currently in the index."""
        return len(self._chunk_ids)

    def clear(self) -> None:
        """Remove all chunks. Used for testing or full re-index."""
        with self._lock:
            self._corpus_texts = []
            self._chunk_ids = []
            self._index = None
            if self._persist_path.exists():
                self._persist_path.unlink()

    # ── Private ───────────────────────────────────────────────────────────────

    def _rebuild_index(self) -> None:
        """Rebuild BM25Okapi from current corpus. Must be called under lock."""
        if not self._corpus_texts:
            self._index = None
            return
        tokenised_corpus = [self._tokenise(t) for t in self._corpus_texts]
        self._index = BM25Okapi(tokenised_corpus)

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        """
        Simple whitespace tokeniser with lowercasing.
        Works for Hindi (Devanagari) + English + Hinglish.
        Devanagari words are naturally space-separated.
        """
        return text.lower().split()

    def _save(self) -> None:
        """Serialise index to disk. Must be called under lock."""
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._persist_path, "wb") as f:
            pickle.dump(
                {
                    "chunk_ids":    self._chunk_ids,
                    "corpus_texts": self._corpus_texts,
                },
                f,
            )

    def _load(self) -> None:
        """Load index from disk on startup. Safe if file does not exist."""
        if not self._persist_path.exists():
            return
        try:
            with open(self._persist_path, "rb") as f:
                data = pickle.load(f)
            self._chunk_ids = data["chunk_ids"]
            self._corpus_texts = data["corpus_texts"]
            if self._corpus_texts:
                self._rebuild_index()
            print(
                f"[bm25] Loaded index: {len(self._chunk_ids)} chunks "
                f"from {self._persist_path}"
            )
        except Exception as e:
            print(f"[bm25] Could not load index from {self._persist_path}: {e}")
            print("[bm25] Starting with empty index — will rebuild on next ingest")
