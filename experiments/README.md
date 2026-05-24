# axonri-core — Experiments

This directory is the research workspace for axonri-core.
Every experiment is isolated, reproducible, and recorded.

---

## Directory structure

```
experiments/
├── README.md              ← This file — rules and conventions
├── shared/
│   ├── config.py          ← Shared constants (model, seed, thresholds)
│   ├── benchmark_pdfs.py  ← Download benchmark PDFs
│   └── metrics.py         ← Shared scoring functions
├── dev_001/               ← Developer 1: parsing + chunking
│   ├── README.md          ← Hypothesis, method, results, decision
│   ├── run.py             ← Runnable experiment script
│   └── results/           ← Output files (gitignored except summary.json)
├── dev_002/               ← Developer 2: reranking
├── dev_003/               ← Developer 3: retrieval methods
├── dev_004/               ← Developer 4: LLM + prompts
└── dev_005/               ← Developer 5: embeddings comparison
```

---

## Shared configuration (DO NOT CHANGE without team discussion)

```python
# experiments/shared/config.py

# Model — all experiments use the same LLM
LLM_MODEL    = "qwen3-1.7b-q8"
LLM_ENDPOINT = "http://localhost:8080"

# Reproducibility seed
RANDOM_SEED  = 42

# Embedding model — do not change (Hindi + English + Hinglish support)
EMBED_MODEL  = "Teradata/bge-m3 (int8 ONNX)"

# Eval thresholds
DEMO_THRESHOLD = 75.0   # citation accuracy % to show customers
SELL_THRESHOLD = 85.0   # citation accuracy % to charge money

# Benchmark documents — same for all experiments
BENCHMARK_PDFS = [
    "ucb_credit_facilities_directions_2025.pdf",
    "ucb_prudential_norms_on_capital_adequacy_2025.pdf",
    "ucb_credit_risk_management_directions_2025.pdf",
]
```

---

## Rules — read before starting an experiment

**Rule 1: One variable at a time.**
Change one thing per experiment run. If you change chunk size AND parser,
you do not know which change caused the improvement.

**Rule 2: Record everything.**
Every run must produce a `results/summary.json` with:
- What you changed
- Input: which documents
- Output: chunk count, chunk length distribution, or eval accuracy
- Timestamp and your dev ID

**Rule 3: Commit results, not data.**
The `results/summary.json` is committed. Large output files go in
`results/` which is gitignored except for `summary.json`.

**Rule 4: Write your README before running.**
State your hypothesis before you see the results. This prevents
confirmation bias and makes the experiment useful for others.

**Rule 5: Use the shared benchmark PDFs.**
Do not invent your own test documents. Everyone uses the same 3 RBI PDFs.
This makes results comparable across experiments.

---

## Experiment README template

Every `dev_XXX/README.md` must follow this structure:

```markdown
# Experiment dev_XXX — [Topic]

**Developer:** [name or ID]
**Date:** [date]
**Status:** [In progress / Complete / Abandoned]

## Hypothesis
What do you believe is true? What are you trying to prove or disprove?

## Method
What exactly are you changing? What are you measuring?

## Baseline
What was the metric before your change?

## Results
What happened? Include the summary.json numbers.

## Decision
What should the codebase use based on this experiment?
If abandoned — why?

## Next experiment suggested
What should someone try next based on what you learned?
```

---

## How to run experiments

Each experiment is a standalone Python script. No Docker needed —
experiments run directly on the host machine where the RBI PDFs are.

```bash
# 1. Make sure you have the benchmark PDFs
python experiments/shared/benchmark_pdfs.py

# 2. Run your experiment
python experiments/dev_001/run.py

# 3. Results saved to experiments/dev_001/results/summary.json
# 4. Update experiments/dev_001/README.md with findings
# 5. Commit both files
```

---

## Current experiment assignments

| Developer | Folder | Topic | Status |
|---|---|---|---|
| TBD | dev_001 | PDF parsing + chunking | ⚠️ CRITICAL — start here |
| TBD | dev_002 | Reranker (BGE vs alternatives) | Waiting for dev_001 |
| TBD | dev_003 | Retrieval (top-k tuning, BM25 weight) | Waiting for dev_001 |
| TBD | dev_004 | LLM prompts + citation reliability | Waiting for dev_001 |
| TBD | dev_005 | Embedding model comparison | Independent |

---

## Experiment 001 — Parsing (MOST URGENT)

**Problem:**
3 RBI PDFs → 94 total chunks. Should be 900+.
This is blocking all other work.

**What to investigate:**

1. What does raw PyMuPDF text extraction look like?
   - Run `page.get_text("text")` on 5 pages and read the output
   - Does it look like regulatory text or garbage?

2. What does the chunker do with that text?
   - How many chunks does one page produce?
   - What is the average chunk length in words?

3. Are there better extraction methods?
   - `page.get_text("blocks")` preserves block structure
   - `page.get_text("dict")` gives full layout information
   - `page.get_text("html")` preserves formatting

4. Are headers/footers polluting chunks?
   - RBI documents have repeating page headers ("Reserve Bank of India")
   - These create tiny useless chunks

**Success metric:**
300+ chunks per document, average 150-400 words per chunk,
chunks contain actual regulatory clauses not headers.

**Start here:**
```bash
cd /data/axonri-workspace/axonri-core
python experiments/dev_001/run.py
```
