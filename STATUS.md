# axonri-core — Current Status

**Last updated:** May 2026
**Written for:** New developers and Claude instances picking up this work

This document is brutally honest. Do not rely on ARCHITECTURE.md alone —
read this first to understand what actually works today.

---

## TL;DR for a new Claude instance

```
The pipeline runs end-to-end. Docker starts. Health check is green.
But eval accuracy is 0%. The pipeline produces answers but they are
wrong — wrong document cited, wrong content retrieved.

Root cause: almost certainly parsing/chunking.
3 RBI documents ingested → only 94 total vectors in Qdrant.
A 100-page PDF should produce 300-400 chunks. We got ~30 per doc.
Something in parse → chunk → store is losing 90% of the content.

Do not work on LLM, prompts, or eval until parsing is fixed.
Everything is downstream of chunks.
```

---

## System state as of last update

### What is running

| Component | Status | Details |
|---|---|---|
| Docker Compose | ✅ Running | axonri_app + axonri_qdrant |
| llama.cpp | ✅ Running | Host port 8080, Qwen3 1.7B Q8 |
| Qdrant | ✅ Running | Docker, port 6333, v1.9.0 |
| FastAPI app | ✅ Running | Port 8000, --reload dev mode |
| BGE-M3 embeddings | ✅ Loaded | Teradata int8 ONNX, 542MB |
| Whisper STT | ✅ Loaded | faster-whisper small |
| BGE reranker | ⚠️ Passthrough | ONNX load failing, returns top-5 unchanged |

### Health check output

```json
{
  "status": "ok",
  "checks": {
    "llm":    {"status": "ok", "host": "host.docker.internal", "port": "8080"},
    "qdrant": {"status": "ok", "collection": "axonri_banking_v1", "vector_count": 94},
    "bm25":   {"status": "ok", "chunk_count": 94},
    "stt":    {"status": "ok", "model": "whisper-small"}
  }
}
```

### Eval results (latest run)

```
Model:    qwen3-1.7b-q8-cpu
Date:     2026-05-24

Doc citation accuracy:  0.0%   ← target: 75% to demo, 85% to sell
Correct refusal:        0.0%
Latency P50:            33s
Latency P90:            58s

Per-step breakdown:
  Retrieval:      1575ms
  LLM first tok:  16098ms
  LLM total:      28463ms
  Speed:          353ms/token
  Retrieval = 5% of total time
  LLM = 95% of total time
```

**Why 0% accuracy:**
All 20 credit questions retrieved chunks from `UCB Prudential Norms`
instead of `UCB Credit Facilities`. The Credit Facilities document
has very few chunks in Qdrant, so the Prudential Norms document
dominates every search. The LLM correctly identifies the retrieved
passages do not answer the question and says "information not available"
— but that counts as a wrong answer.

---

## Ingested documents

```
/data/corpus/rbi/ucb/
  ucb_credit_facilities_directions_2025.pdf       ← downloaded ✓
  ucb_credit_risk_management_directions_2025.pdf  ← downloaded ✓
  ucb_prudential_norms_on_capital_adequacy_2025.pdf ← downloaded ✓

/data/corpus/rbi/crosscutting/
  (empty — manual download required from rbi.org.in)

Missing (need manual download):
  master_direction_kyc_2016.pdf
  master_direction_priority_sector_lending.pdf
  irac_master_circular.pdf
```

**Chunk distribution in Qdrant (94 total):**

Unknown exact split — not yet measured per-document.
Run this to check:

```bash
curl -s "http://localhost:6333/collections/axonri_banking_v1/points/scroll" \
  -H "Content-Type: application/json" \
  -d '{"limit": 100, "with_payload": true}' \
  | python3 -c "
import json, sys
from collections import Counter
data = json.load(sys.stdin)
docs = Counter(p['payload']['doc_name'] for p in data['result']['points'])
for doc, count in docs.most_common():
    print(f'{count:4d}  {doc}')
"
```

---

## Known bugs (unresolved)

### Bug 1 — Think tags leaking into answers (MEDIUM)

**Symptom:** Answers start with `<think>\n\n</think>\n\n`
**Root cause:** The assistant prefill trick suppresses reasoning but the
empty think block echoes back in the content stream.
**Location:** `axonri_core/llm.py` `_stream_once()`
**Fix needed:** Strip `<think>...</think>` from streamed content
**Impact:** Cosmetic — answers are correct but polluted with XML tags

### Bug 2 — Reranker passthrough (HIGH for accuracy)

**Symptom:** `[reranker] No ONNX reranker loaded — will use retrieval order as ranking`
**Root cause:** BGE-reranker-v2-m3 ONNX model could not be loaded.
The reranker falls back to returning candidates in retrieval order.
**Location:** `axonri_core/reranker.py`
**Impact:** Without reranking, wrong chunks rank high. Estimated 15-20%
accuracy improvement when fixed.
**Experiment:** See `experiments/dev_002_reranking/`

### Bug 3 — Chunk count too low (CRITICAL — blocks everything)

**Symptom:** 94 chunks from 3 documents. Should be 900+.
**Root cause:** Unknown. Candidates:
  - PyMuPDF extracting very little text (headers/footers only?)
  - Chunker filtering out short chunks aggressively
  - Ingestion silently failing mid-document
**Location:** `axonri_core/ingestion.py` + `axonri_core/utils/chunker.py`
**Impact:** 0% eval accuracy. Blocks all other improvement work.
**Experiment:** See `experiments/dev_001_parsing/`

### Bug 4 — qdrant-client version mismatch warning (LOW)

**Symptom:** `UserWarning: Qdrant client version 1.18.0 is incompatible with server version 1.9.0`
**Root cause:** requirements.txt pins qdrant-client==1.9.2 but the installed
version is 1.18.0 because pip resolved a newer version.
**Fix:** Pin strictly in Dockerfile before requirements.txt install:
`pip install qdrant-client==1.9.2 --force-reinstall`
**Impact:** Warnings only — functionality works.

---

## Environment details

```
Machine:    CN532 (Ubuntu 20.04)
CPU:        8 cores
RAM:        16.5GB (11.8GB used — tight)
GPU:        None
Storage:    248GB total, 76GB free

Docker root: /data/docker
Workspace:   /data/axonri-workspace/

Models:
  /data/axonri-workspace/models/qwen3-1.7b-q8.gguf     (1.9GB)
  /data/axonri-workspace/models/qwen3-8b-q4_k_m.gguf   (5GB)
  /data/axonri-workspace/models/qwen3-1.7b-q4_k_m.gguf (empty - bad download)

llama.cpp:
  Binary:  /data/axonri-workspace/llama-server
  Source:  /data/axonri-workspace/llama.cpp-build/
  Running: ./llama-server --model models/qwen3-1.7b-q8.gguf --host 0.0.0.0 --port 8080 --ctx-size 4096 --threads 8

Docker volumes:
  axonri-banking_axonri_data  → /data (corpus, models, logs, db, vectors)
  axonri-banking_qdrant_data  → Qdrant storage
```

---

## Performance baseline

With Qwen3 1.7B Q8 on 8-core CPU, no GPU:

| Metric | Measured | Target |
|---|---|---|
| Tokens/second | 16.7 | — |
| Time to first token | ~16s | < 5s |
| Full answer (150 tok) | ~25s | < 10s |
| Retrieval time | ~1.5s | < 1s |
| Total query latency P50 | ~33s | < 15s |

**Path to faster responses:**
1. GPU inference — 10x improvement (Qwen3 8B would do 15+ tok/s)
2. Qwen3 1.7B is workable for development but too slow for production demo
3. Gemma4 with native audio is the target model — test after fixing parsing

---

## Priority order for next developer

```
Priority 1 (BLOCKING): Fix parsing → chunking
  → Experiment: experiments/dev_001_parsing/
  → Success metric: 300+ chunks per RBI document

Priority 2 (HIGH): Fix reranker
  → Experiment: experiments/dev_002_reranking/
  → Success metric: rerank() returns scored results, not passthrough

Priority 3 (MEDIUM): Fix think tag leakage in LLM responses
  → File: axonri_core/llm.py
  → Quick fix — 30 minutes

Priority 4 (MEDIUM): Get eval to 75% citation accuracy
  → Depends on Priority 1 and 2 being done first

DO NOT WORK ON:
  - Frontend improvements
  - New document categories
  - Finetuning
  - TTS
  Until eval accuracy > 75%
```

---

## How to invoke another Claude instance on this repo

If handing off to a Claude instance, paste this context:

```
You are working on axonri-core, the RAG engine package for Axonri — 
an on-premise document intelligence product for Indian banks.

Current state: Pipeline runs but eval accuracy is 0%.
Root cause: PDF parsing produces only 94 chunks from 3 documents
(should be 300+ per document).

Your task: Fix the parsing/chunking pipeline.
Start by reading:
  1. experiments/README.md
  2. experiments/dev_001_parsing/README.md
  3. axonri_core/ingestion.py
  4. axonri_core/utils/chunker.py

Do not modify the domain config, LLM client, or eval framework.
Only fix parsing and chunking.
Measure results using the experiment harness in experiments/dev_001_parsing/run.py
```
