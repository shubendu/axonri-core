"""
Tests for axonri_core.bm25.BM25Manager

Run: pytest tests/test_bm25.py -v

Uses a temporary directory for persistence — no permanent files created.
"""

import pytest
import tempfile
import os
from pathlib import Path

from axonri_core.bm25 import BM25Manager


@pytest.fixture
def manager(tmp_path):
    """BM25Manager backed by a temp file."""
    return BM25Manager(persist_path=str(tmp_path / "bm25.pkl"))


@pytest.fixture
def populated_manager(manager):
    """Manager pre-loaded with 5 RBI-style chunks."""
    chunks = [
        ("doc1_0", "NPA non-performing asset 90 days overdue EMI default"),
        ("doc1_1", "KYC know your customer Aadhaar PAN verification update"),
        ("doc1_2", "Capital adequacy ratio CRAR minimum 9 percent UCB bank"),
        ("doc1_3", "Priority sector lending PSL agriculture MSME target limit"),
        ("doc1_4", "Fraud reporting STR suspicious transaction FMR RBI deadline"),
    ]
    manager.add_chunks(
        chunk_ids=[c[0] for c in chunks],
        texts=[c[1] for c in chunks],
    )
    return manager


# ── add_chunks ────────────────────────────────────────────────────────────────

class TestAddChunks:

    def test_add_single_chunk(self, manager):
        manager.add_chunks(["id1"], ["test text for banking compliance"])
        assert manager.size == 1

    def test_add_multiple_chunks(self, manager):
        manager.add_chunks(
            ["id1", "id2", "id3"],
            ["first chunk", "second chunk", "third chunk"]
        )
        assert manager.size == 3

    def test_add_preserves_existing(self, manager):
        manager.add_chunks(["id1"], ["existing chunk"])
        manager.add_chunks(["id2"], ["new chunk"])
        assert manager.size == 2


# ── search ────────────────────────────────────────────────────────────────────

class TestSearch:

    def test_empty_index_returns_empty(self, manager):
        results = manager.search("NPA default")
        assert results == []

    def test_relevant_query_returns_results(self, populated_manager):
        results = populated_manager.search("NPA 90 days overdue")
        assert len(results) > 0
        # First result should be the NPA chunk
        top_id, top_score = results[0]
        assert top_id == "doc1_0"
        assert top_score > 0

    def test_kyc_query_returns_kyc_chunk(self, populated_manager):
        results = populated_manager.search("KYC verification customer")
        assert len(results) > 0
        assert results[0][0] == "doc1_1"

    def test_hindi_query_works(self, populated_manager):
        """Hinglish query should retrieve relevant chunks."""
        results = populated_manager.search("NPA kya hota hai default")
        assert len(results) > 0

    def test_irrelevant_query_returns_low_scores(self, populated_manager):
        results = populated_manager.search("cricket match score India")
        # Either empty or very low scores
        if results:
            assert results[0][1] < 1.0

    def test_top_k_respected(self, populated_manager):
        results = populated_manager.search("bank", top_k=2)
        assert len(results) <= 2

    def test_zero_score_results_excluded(self, populated_manager):
        results = populated_manager.search("completely unrelated zxqwerty")
        for _, score in results:
            assert score > 0


# ── remove_document ───────────────────────────────────────────────────────────

class TestRemoveDocument:

    def test_remove_existing_document(self, populated_manager):
        before = populated_manager.size
        removed = populated_manager.remove_document("doc1")
        assert removed == 5   # all doc1_x chunks removed
        assert populated_manager.size == 0

    def test_remove_nonexistent_document(self, populated_manager):
        removed = populated_manager.remove_document("doc99")
        assert removed == 0
        assert populated_manager.size == 5   # unchanged

    def test_remove_partial_prefix(self, populated_manager):
        """Only remove chunks matching the prefix."""
        populated_manager.add_chunks(["doc2_0"], ["extra chunk for doc2"])
        removed = populated_manager.remove_document("doc1")
        assert removed == 5
        assert populated_manager.size == 1   # doc2 chunk remains


# ── persistence ───────────────────────────────────────────────────────────────

class TestPersistence:

    def test_save_and_reload(self, tmp_path):
        path = str(tmp_path / "bm25.pkl")
        m1 = BM25Manager(persist_path=path)
        m1.add_chunks(["id1", "id2"], ["NPA default", "KYC verification"])

        # Create a new manager — should load from disk
        m2 = BM25Manager(persist_path=path)
        assert m2.size == 2
        results = m2.search("NPA")
        assert len(results) > 0

    def test_clear_removes_persisted_file(self, tmp_path):
        path = str(tmp_path / "bm25.pkl")
        m = BM25Manager(persist_path=path)
        m.add_chunks(["id1"], ["test"])
        assert Path(path).exists()

        m.clear()
        assert not Path(path).exists()
        assert m.size == 0

    def test_missing_file_starts_empty(self, tmp_path):
        path = str(tmp_path / "nonexistent.pkl")
        m = BM25Manager(persist_path=path)
        assert m.size == 0
        results = m.search("anything")
        assert results == []
