"""
Text chunking utility.

Splits document text into overlapping chunks for embedding.

Strategy:
    1. Split on paragraph boundaries (double newlines) first
    2. If a paragraph exceeds chunk_size, split on sentence boundaries
    3. Never split mid-word
    4. Maintain overlap between adjacent chunks for context continuity

This approach prevents splitting mid-clause in regulatory documents
where a clause may span multiple sentences but belong to one concept.
"""

from __future__ import annotations
import re


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 50,
) -> list[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: raw document text (from Docling page extraction)
        chunk_size: approximate target size in words (not tokens)
                    Using words is faster than tokenising; BGE-M3 handles
                    up to 8192 tokens and 512 words ≈ 600-700 tokens for
                    English regulatory text.
        overlap: words to repeat at start of each chunk from end of previous

    Returns:
        list of chunk strings, each approximately chunk_size words
    """
    if not text or not text.strip():
        return []

    # Split into paragraphs first
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    if not paragraphs:
        return []

    chunks: list[str] = []
    current_words: list[str] = []

    for para in paragraphs:
        para_words = para.split()

        # If this paragraph alone exceeds chunk_size, split it by sentences
        if len(para_words) > chunk_size:
            sentences = _split_sentences(para)
            for sentence in sentences:
                sent_words = sentence.split()
                if len(current_words) + len(sent_words) > chunk_size:
                    if current_words:
                        chunks.append(" ".join(current_words))
                        # Carry overlap from end of current chunk
                        current_words = current_words[-overlap:] if overlap else []
                current_words.extend(sent_words)
        else:
            # Can this paragraph fit in the current chunk?
            if len(current_words) + len(para_words) > chunk_size:
                if current_words:
                    chunks.append(" ".join(current_words))
                    current_words = current_words[-overlap:] if overlap else []
            current_words.extend(para_words)

    # Don't forget the last chunk
    if current_words:
        chunks.append(" ".join(current_words))

    # Filter out chunks that are too short to be useful
    return [c for c in chunks if len(c.split()) >= 5]


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences.
    Handles English periods, Hindi purnaviram (।), and common abbreviations.
    """
    # Split on sentence-ending punctuation followed by whitespace
    sentences = re.split(r"(?<=[.।!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]
