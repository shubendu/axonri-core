# Experiment dev_001 — PDF Parsing + Chunking

**Developer:** [assign when hired]
**Date:** May 2026
**Status:** Not started — CRITICAL priority

---

## Hypothesis

PyMuPDF's default `page.get_text("text")` extraction is producing
very little usable text from RBI PDFs. We believe either:

A) Most text is being lost during extraction (headers/footers only extracted)
B) The chunker is filtering out too many short chunks
C) The ingestion pipeline has a silent error partway through large documents

Evidence: 3 documents → 94 total chunks. Expected: 900+.

---

## Method

Run the parsing experiment script which:
1. Extracts text using multiple PyMuPDF methods
2. Measures text volume per page per method
3. Runs the chunker on extracted text and measures output
4. Compares chunk count and quality across methods
5. Records everything in results/summary.json

---

## Baseline

Current production state:
- Parser: PyMuPDF `page.get_text("text")`
- Chunker: paragraph-first, 512-word target, 50-word overlap
- Result: ~31 chunks per document (94 / 3 docs)
- Target: 300+ chunks per document

---

## Results

[Fill in after running experiment]

---

## Decision

[Fill in after running experiment]

---

## Next experiment suggested

[Fill in after running experiment]
