#!/usr/bin/env python3
"""
Experiment dev_001 — PDF Parsing + Chunking Quality

Can run in two ways:
  1. Inside Docker: docker compose exec app python3 /axonri-core/experiments/dev_001/run.py
  2. On host: python3 experiments/dev_001/run.py --pdf-dir /path/to/pdfs

Usage:
    # From inside Docker container:
    docker compose exec app python3 /axonri-core/experiments/dev_001/run.py

    # From host with explicit path:
    python3 experiments/dev_001/run.py --pdf-dir /data/docker/volumes/axonri-banking_axonri_data/_data/corpus/rbi/ucb

Results: experiments/dev_001/results/summary.json
"""

from __future__ import annotations   # fixes list[dict] on Python 3.8/3.9

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

try:
    import fitz  # PyMuPDF
except ImportError:
    print("PyMuPDF not installed.")
    print("  Inside Docker: it is already installed")
    print("  On host: pip3 install PyMuPDF")
    sys.exit(1)

# ── Configuration ──────────────────────────────────────────────────────────────

# Default PDF directory — works when running inside Docker container
DEFAULT_PDF_DIR = "/data/corpus/rbi/ucb"

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

EXTRACTION_METHODS = ["text", "blocks", "words"]

CHUNK_CONFIGS = [
    {"name": "current_512_50",  "chunk_size": 512, "overlap": 50},
    {"name": "smaller_256_25",  "chunk_size": 256, "overlap": 25},
    {"name": "larger_768_100",  "chunk_size": 768, "overlap": 100},
    {"name": "tiny_128_10",     "chunk_size": 128, "overlap": 10},
]


# ── Extraction ─────────────────────────────────────────────────────────────────

def extract_text_method(pdf_path: str, method: str) -> List[Dict]:
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        if method == "text":
            text = page.get_text("text")
        elif method == "blocks":
            blocks = page.get_text("blocks")
            text_blocks = [b[4] for b in blocks if b[6] == 0 and b[4].strip()]
            text = "\n".join(text_blocks)
        elif method == "words":
            words = page.get_text("words")
            sorted_words = sorted(words, key=lambda w: (round(w[1] / 10), w[0]))
            text = " ".join(w[4] for w in sorted_words)
        else:
            text = page.get_text("text")

        if text and text.strip():
            pages.append({
                "page_number": page_num + 1,
                "text":        text.strip(),
                "char_count":  len(text.strip()),
                "word_count":  len(text.split()),
            })
    doc.close()
    return pages


# ── Chunking ───────────────────────────────────────────────────────────────────

def simple_chunk(text: str, chunk_size: int, overlap: int) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    current_words: List[str] = []
    for para in paragraphs:
        para_words = para.split()
        if len(current_words) + len(para_words) > chunk_size:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = current_words[-overlap:] if overlap else []
        current_words.extend(para_words)
    if current_words:
        chunks.append(" ".join(current_words))
    return [c for c in chunks if len(c.split()) >= 10]


# ── Analysis ───────────────────────────────────────────────────────────────────

def analyze_chunks(chunks: List[str]) -> Dict:
    if not chunks:
        return {"count": 0}
    lengths = sorted(len(c.split()) for c in chunks)
    return {
        "count":       len(chunks),
        "min_words":   min(lengths),
        "max_words":   max(lengths),
        "avg_words":   round(sum(lengths) / len(lengths)),
        "under_50":    sum(1 for l in lengths if l < 50),
        "50_to_200":   sum(1 for l in lengths if 50 <= l < 200),
        "200_to_400":  sum(1 for l in lengths if 200 <= l < 400),
        "over_400":    sum(1 for l in lengths if l >= 400),
        "sample":      chunks[len(chunks) // 2][:300] if chunks else "",
    }


def check_quality(chunks: List[str]) -> Dict:
    regulatory = [
        r"\d+\.\d+", r"\d+\s*percent|%", r"RBI|Reserve Bank",
        r"Section|Clause|Para", r"shall|must|may not",
    ]
    header_pats = [r"^Page \d+", r"^Reserve Bank of India$", r"^\d+$"]
    reg_count = sum(
        1 for c in chunks
        if any(re.search(p, c, re.IGNORECASE) for p in regulatory)
    )
    hdr_count = sum(
        1 for c in chunks
        if any(re.search(p, c.strip(), re.IGNORECASE) for p in header_pats)
    )
    n = max(len(chunks), 1)
    return {
        "regulatory_content_pct": round(reg_count / n * 100, 1),
        "likely_headers_pct":     round(hdr_count / n * 100, 1),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdf-dir",
        default=DEFAULT_PDF_DIR,
        help=f"Directory containing RBI PDFs (default: {DEFAULT_PDF_DIR})",
    )
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir)
    pdfs = list(pdf_dir.glob("*.pdf"))

    if not pdfs:
        print(f"\n[error] No PDFs found in: {pdf_dir}")
        print("\nOptions:")
        print("  1. Run inside Docker:")
        print("     docker compose exec app python3 /axonri-core/experiments/dev_001/run.py")
        print("\n  2. Find your Docker volume path:")
        print("     docker volume inspect axonri-banking_axonri_data")
        print("     Then: python3 run.py --pdf-dir /var/lib/docker/volumes/.../corpus/rbi/ucb")
        print("\n  3. Download PDFs first:")
        print("     docker compose exec app python scripts/download_corpus.py --priority critical")
        sys.exit(1)

    print(f"\nFound {len(pdfs)} PDFs in {pdf_dir}")
    print("=" * 60)

    results = {
        "timestamp":  datetime.now().isoformat(),
        "pdf_dir":    str(pdf_dir),
        "python_version": sys.version,
        "documents":  [],
    }

    for pdf_path in sorted(pdfs):
        print(f"\n{'='*60}")
        print(f"Document: {pdf_path.name}")
        print(f"Size: {pdf_path.stat().st_size // 1024}KB")

        doc_result: Dict = {
            "filename":            pdf_path.name,
            "size_kb":             pdf_path.stat().st_size // 1024,
            "extraction_methods":  {},
            "chunking_configs":    {},
        }

        # Test each extraction method
        best_method = "text"
        best_word_count = 0
        best_pages: List[Dict] = []

        for method in EXTRACTION_METHODS:
            pages = extract_text_method(str(pdf_path), method)
            total_words = sum(p["word_count"] for p in pages)
            total_chars = sum(p["char_count"] for p in pages)

            print(f"\n  Method '{method}': {len(pages)} pages, "
                  f"{total_words:,} words, {total_chars:,} chars")

            # Show page 5 sample (skip front matter)
            if len(pages) >= 5:
                sample = pages[4]
                preview = sample["text"][:200].replace("\n", " ")
                print(f"  Sample p{sample['page_number']}: {preview}")

            doc_result["extraction_methods"][method] = {
                "pages":       len(pages),
                "total_chars": total_chars,
                "total_words": total_words,
            }

            if total_words > best_word_count:
                best_word_count = total_words
                best_method = method
                best_pages = pages

        print(f"\n  → Best method: '{best_method}' ({best_word_count:,} words)")
        doc_result["best_extraction_method"] = best_method

        # Test chunking configs on best extraction
        all_text = "\n\n".join(p["text"] for p in best_pages)

        print(f"\n  Chunking configs (using '{best_method}' extraction):")
        for cfg in CHUNK_CONFIGS:
            chunks = simple_chunk(all_text, cfg["chunk_size"], cfg["overlap"])
            stats   = analyze_chunks(chunks)
            quality = check_quality(chunks)

            print(f"    [{cfg['name']}] "
                  f"chunks={stats['count']} "
                  f"avg={stats.get('avg_words',0)}w "
                  f"regulatory={quality['regulatory_content_pct']}% "
                  f"headers={quality['likely_headers_pct']}%")

            doc_result["chunking_configs"][cfg["name"]] = {**stats, **quality}

        results["documents"].append(doc_result)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"\n{'Document':<40} {'Best method':<10} {'Chunks(512)':<12} {'Avg words'}")
    print("-" * 70)

    total_chunks = 0
    for doc in results["documents"]:
        best_m = doc["best_extraction_method"]
        cur = doc["chunking_configs"].get("current_512_50", {})
        cnt = cur.get("count", 0)
        total_chunks += cnt
        print(f"{doc['filename'][:39]:<40} {best_m:<10} {cnt:<12} {cur.get('avg_words',0)}")

    print(f"\nTotal chunks (current config): {total_chunks}")
    expected = len(results["documents"]) * 300
    print(f"Expected minimum:              {expected}")

    if total_chunks < expected:
        print(f"\n⚠️  PROBLEM: Only {total_chunks} chunks, expected {expected}+")
        print("   Check the output above:")
        print("   - Is 'best method' different from 'text'? → switch parser")
        print("   - Is avg words per chunk < 100? → chunker too aggressive")
        print("   - Is regulatory_content_pct < 50%? → headers polluting")
    else:
        print(f"\n✓ Chunk count looks good ({total_chunks} >= {expected})")

    results["total_chunks_current_config"] = total_chunks
    results["expected_minimum"] = expected
    results["problem_detected"] = total_chunks < expected

    out = RESULTS_DIR / "summary.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nResults saved: {out}")
    print("Update experiments/dev_001/README.md with your findings.")


if __name__ == "__main__":
    main()