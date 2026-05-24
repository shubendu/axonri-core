"""
Tests for axonri_core.utils.chunker

Run: pytest tests/test_chunker.py -v
"""

import pytest
from axonri_core.utils.chunker import chunk_text, _split_sentences


# ── chunk_text ────────────────────────────────────────────────────────────────

class TestChunkText:

    def test_empty_string_returns_empty(self):
        assert chunk_text("") == []

    def test_whitespace_only_returns_empty(self):
        assert chunk_text("   \n\n   ") == []

    def test_short_text_returns_single_chunk(self):
        text = "This is a short regulatory clause about KYC requirements."
        result = chunk_text(text, chunk_size=512, overlap=50)
        assert len(result) == 1
        assert "KYC" in result[0]

    def test_long_text_splits_into_multiple_chunks(self):
        # 600 words — should split at ~512
        words = ["word"] * 600
        text = " ".join(words)
        result = chunk_text(text, chunk_size=100, overlap=10)
        assert len(result) > 1

    def test_overlap_carries_words(self):
        # First chunk ends with marker words; second chunk should start with them
        words_a = ["alpha"] * 90
        words_b = ["beta"] * 90
        text = " ".join(words_a) + "\n\n" + " ".join(words_b)
        result = chunk_text(text, chunk_size=100, overlap=20)
        # Second chunk should contain some alpha words from overlap
        assert len(result) >= 2
        assert "alpha" in result[1]   # overlap carries from end of chunk 1

    def test_chunks_not_too_short(self):
        text = "A. B. C. D. E. F."   # very short sentences
        result = chunk_text(text, chunk_size=512, overlap=50)
        # All chunks should have at least 5 words
        for chunk in result:
            assert len(chunk.split()) >= 5 or len(result) == 0

    def test_paragraph_breaks_respected(self):
        para1 = " ".join(["first"] * 50)
        para2 = " ".join(["second"] * 50)
        text = para1 + "\n\n" + para2
        result = chunk_text(text, chunk_size=200, overlap=10)
        # Should handle paragraph boundary cleanly
        assert result is not None
        full_text = " ".join(result)
        assert "first" in full_text
        assert "second" in full_text

    def test_hindi_text_chunks_correctly(self):
        hindi = "यह एक परीक्षण पाठ है। " * 100
        result = chunk_text(hindi, chunk_size=50, overlap=5)
        assert len(result) > 0
        for chunk in result:
            assert len(chunk.strip()) > 0

    def test_hinglish_text_chunks_correctly(self):
        hinglish = "KYC update karna hai. Account verification required hai. " * 50
        result = chunk_text(hinglish, chunk_size=30, overlap=5)
        assert len(result) > 0

    def test_chunk_size_respected_approximately(self):
        words = ["word"] * 1000
        text = " ".join(words)
        chunk_size = 100
        result = chunk_text(text, chunk_size=chunk_size, overlap=0)
        # Each chunk should be within 2x of target (never exact due to boundaries)
        for chunk in result[:-1]:  # last chunk can be shorter
            word_count = len(chunk.split())
            assert word_count <= chunk_size * 2

    def test_rbi_style_numbered_clause(self):
        """RBI documents have numbered clauses — chunker should not split mid-clause."""
        clause = (
            "7.3 Penalty clause: In case of default in repayment of EMI, "
            "the bank shall levy a penal interest at the rate of 2% per month "
            "on the outstanding principal amount for the period of default. "
            "The penal interest shall be applied from the date of default "
            "till the date of regularisation of the account. "
            "No compounding of penal interest shall be done."
        )
        result = chunk_text(clause, chunk_size=512, overlap=50)
        assert len(result) >= 1
        full = " ".join(result)
        assert "7.3" in full
        assert "2%" in full


# ── _split_sentences ──────────────────────────────────────────────────────────

class TestSplitSentences:

    def test_english_sentences(self):
        text = "First sentence. Second sentence. Third sentence."
        result = _split_sentences(text)
        assert len(result) == 3

    def test_hindi_purnaviram(self):
        text = "पहला वाक्य। दूसरा वाक्य। तीसरा वाक्य।"
        result = _split_sentences(text)
        assert len(result) == 3

    def test_mixed_hinglish(self):
        text = "KYC update required hai. Account block ho jayega. Please contact branch."
        result = _split_sentences(text)
        assert len(result) == 3

    def test_question_marks(self):
        text = "What is NPA? How is it calculated?"
        result = _split_sentences(text)
        assert len(result) == 2

    def test_single_sentence(self):
        text = "This is a single sentence with no ending punctuation"
        result = _split_sentences(text)
        assert len(result) == 1
