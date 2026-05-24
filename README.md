# axonri-core

**Domain-agnostic RAG engine for on-premise document intelligence.**

This is the core Python package used by all Axonri domain applications
(banking, pharma, insurance). It contains the full pipeline from PDF → chunks →
vectors → retrieval → LLM response.

> **Current status: UNDER ACTIVE RESEARCH**
> The pipeline runs end-to-end but accuracy is 0% on eval.
> Root cause is almost certainly in parsing/chunking.
> See [STATUS.md](STATUS.md) for the full honest picture.

---

## Repository layout

```
axonri-core/
├── axonri_core/           # The Python package (pip installable)
│   ├── config.py          # DomainConfig — the domain boundary
│   ├── engine.py          # RAGEngine — main orchestrator
│   ├── ingestion.py       # PDF → chunks → vectors
│   ├── retrieval.py       # Hybrid BM25 + dense + rerank
│   ├── embeddings.py      # BGE-M3 via onnxruntime
│   ├── reranker.py        # BGE-reranker-v2-m3 (currently passthrough)
│   ├── bm25.py            # BM25 keyword index
│   ├── llm.py             # LLM client (llama.cpp + Ollama)
│   ├── logging.py         # Structured NDJSON logging
│   ├── models.py          # Pydantic models (Chunk, QueryResult etc)
│   ├── exceptions.py      # LLMError, RetrievalError, IngestionError
│   └── utils/
│       ├── network.py     # Docker LLM host auto-detection
│       ├── chunker.py     # Text → overlapping chunks
│       ├── pii.py         # Aadhaar/PAN/mobile redaction
│       └── hash.py        # SHA-256 file fingerprinting
├── tests/                 # Unit tests (pytest)
├── experiments/           # Research directory — see experiments/README.md
├── pyproject.toml         # Package definition
├── README.md              # This file
├── ARCHITECTURE.md        # Every design decision + why
└── STATUS.md              # Current state, what works, what is broken
```

---

## Quick start (development)

### Prerequisites

- Docker + Docker Compose
- Python 3.10+
- llama.cpp server running on host (port 8080)

### Install as editable package

```bash
git clone https://github.com/YOUR_ORG/axonri-core.git
cd axonri-core
pip install -e ".[dev]"
```

### Run tests

```bash
pytest tests/ -v
```

Tests use mocks — no Qdrant or LLM needed.

### Run experiments

See [experiments/README.md](experiments/README.md).

---

## How this package is used

axonri-core is **not a runnable application**. It is a library.

The banking application (`axonri-banking`) imports it:

```python
from axonri_core.engine import RAGEngine
from axonri_core.config import DomainConfig
from axonri_core.ingestion import IngestPipeline
```

To add a new domain (e.g. pharma), create a new app repo and write a
`DomainConfig` instance. Zero changes to axonri-core.

---

## Architecture in one diagram

```mermaid
flowchart TD
    PDF[PDF File] --> PARSE[PyMuPDF Parser]
    PARSE --> CHUNK[Text Chunker\n512 words, 50 overlap]
    CHUNK --> PII[PII Redaction\nAadhaar, PAN, mobile]
    PII --> EMBED[BGE-M3 Embedder\n1024-dim vectors]
    EMBED --> QDRANT[(Qdrant\nVector Store)]
    CHUNK --> BM25[(BM25\nKeyword Index)]

    QUERY[User Query] --> QEMBED[Embed Query\nBGE-M3]
    QUERY --> QBATCH[BM25 Search]
    QEMBED --> DENSE[Dense Search\nQdrant top-20]
    QBATCH --> KEYWORD[Keyword Search\ntop-20]
    DENSE --> UNION[Union + Dedup\nup to 30 candidates]
    KEYWORD --> UNION
    UNION --> RERANK[BGE-reranker\ntop-5]
    RERANK --> PROMPT[Build Prompt\nsystem + passages + query]
    PROMPT --> LLM[LLM\nllama.cpp / Ollama]
    LLM --> SSE[SSE Stream\ntoken by token]
    SSE --> BROWSER[Browser]

    style PARSE fill:#fef3c7
    style CHUNK fill:#fef3c7
    style RERANK fill:#fce7f3
    note1[⚠️ Known issue:\nOnly 94 chunks across\n3 docs. Should be 900+]
    CHUNK --- note1
```

---

## Key design decisions

Full explanation in [ARCHITECTURE.md](ARCHITECTURE.md).

| Decision | Choice | Why |
|---|---|---|
| No LangChain | Pure Python | Debuggability on customer hardware |
| Domain separation | DomainConfig dataclass | Zero code change to add new domain |
| PDF parser | PyMuPDF | Zero torch dependency |
| Embeddings | BGE-M3 via onnxruntime | Handles Hindi+English+Hinglish |
| Vector DB | Qdrant | Metadata filtering for Phase 2 routing |
| LLM runtime | llama.cpp + Ollama | Air-gap compatible |

---

## Who owns what

| Component | Status | Owner |
|---|---|---|
| PDF parsing | ⚠️ Broken — too few chunks | Needs experiment dev_001 |
| Chunking | ⚠️ Untested on RBI docs | Needs experiment dev_001 |
| Embeddings | ✅ Working (BGE-M3 int8) | Stable |
| BM25 | ✅ Working | Stable |
| Reranker | ⚠️ Passthrough mode | Needs experiment dev_002 |
| LLM client | ✅ Working (Qwen3 1.7B) | Stable |
| Engine/orchestration | ✅ Working | Stable |
| Logging | ✅ Working | Stable |
