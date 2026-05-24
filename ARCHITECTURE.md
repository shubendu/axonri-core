# axonri-core — Architecture & Design Decisions

Every non-obvious decision in this codebase is documented here with the
reasoning. If you disagree with a decision, change it here first before
changing the code, so the reasoning is preserved.

---

## System architecture

```mermaid
flowchart LR
    subgraph HOST["Host Machine (Ubuntu 20.04)"]
        LLM["llama.cpp server\nport 8080\nQwen3 1.7B Q8"]
    end

    subgraph DOCKER["Docker Compose Network: axonri_net"]
        APP["axonri_app\nFastAPI :8000\nPython 3.11"]
        QDRANT["axonri_qdrant\nQdrant v1.9.0\n:6333"]
    end

    BROWSER["Browser"] -->|"GET /api/query/stream\nSSE"| APP
    APP -->|"HTTP :8080/v1/chat/completions"| LLM
    APP -->|"HTTP :6333"| QDRANT
    APP -->|"in-process"| BGE["BGE-M3\nonnxruntime CPU"]
    APP -->|"in-process"| WHISPER["faster-whisper\nsmall model"]

    style LLM fill:#dbeafe
    style BGE fill:#f0fdf4
    style WHISPER fill:#f0fdf4
```

**Why LLM runs outside Docker:**
GPU passthrough in Docker on Windows is unreliable. By running llama.cpp
natively on the host, it accesses GPU automatically. The app container
reaches it via `host.docker.internal` (works on Windows/Mac; Linux uses
the `extra_hosts: host-gateway` compose directive).

---

## The domain boundary — DomainConfig

This is the most important architectural decision in the codebase.

```mermaid
flowchart TD
    subgraph CORE["axonri-core (generic)"]
        ENGINE["RAGEngine"]
        RETRIEVAL["HybridRetriever"]
        LLM_CLIENT["LLMClient"]
        INGEST["IngestPipeline"]
    end

    subgraph BANKING["axonri-banking (specific)"]
        CONFIG["banking_config\nDomainConfig instance"]
        PROMPT["BANKING_SYSTEM_PROMPT\n'Answer ONLY from passages...'"]
        CORPUS["RBI_DOCUMENT_CORPUS\n19 document URLs"]
    end

    subgraph PHARMA["axonri-pharma (future)"]
        CONFIG2["pharma_config\nDomainConfig instance"]
    end

    CONFIG --> ENGINE
    CONFIG2 --> ENGINE
    PROMPT --> CONFIG
    CORPUS --> CONFIG

    note["Zero changes to axonri-core\nwhen adding pharma domain"]
    CONFIG2 --- note
```

**Rule:** axonri-core must never import from axonri-banking.
The dependency flows one way: banking → core.

**What lives in DomainConfig:**
- `system_prompt` — the LLM instruction (only thing that changes LLM behaviour)
- `collection_name` — Qdrant collection (each domain isolated)
- `refusal_message` — what to say when answer not found
- `citation_format` — `[Source: {doc_name}, Page {page}]`
- `top_k_retrieve` / `top_k_rerank` — retrieval tuning
- `chunk_size` / `chunk_overlap` — ingestion tuning
- `document_categories` — Phase 2 query routing map

**What does NOT live in DomainConfig:**
- Model names (set via environment variables)
- Infrastructure (Qdrant host, LLM host)
- User auth or UI config

---

## Ingestion pipeline

```mermaid
flowchart TD
    PDF["PDF file\n/data/corpus/rbi/ucb/*.pdf"] --> PYMUPDF
    
    subgraph PARSE["Step 1: Parse — PyMuPDF"]
        PYMUPDF["fitz.open()\npage.get_text('text')"]
        PAGES["List of\n{page_number, text} dicts"]
        PYMUPDF --> PAGES
    end

    PAGES --> CHUNK_STEP

    subgraph CHUNK_STEP["Step 2: Chunk — utils/chunker.py"]
        SPLIT["Split on paragraph\nboundaries first"]
        SENT["Then sentence\nboundaries if needed"]
        OVERLAP["50-word overlap\nbetween chunks"]
        SPLIT --> SENT --> OVERLAP
        CHUNKS["List of\ntext strings"]
        OVERLAP --> CHUNKS
    end

    CHUNKS --> PII_STEP

    subgraph PII_STEP["Step 3: PII Redaction — utils/pii.py"]
        REGEX["Regex patterns:\nAadhaar, PAN, IFSC\nmobile, account numbers"]
        CLEAN["Clean chunk texts"]
        REGEX --> CLEAN
    end

    CLEAN --> EMBED_STEP

    subgraph EMBED_STEP["Step 4: Embed — embeddings.py"]
        BATCHEM["BGE-M3 via onnxruntime\nbatch_size=32\n1024-dim vectors"]
    end

    BATCHEM --> STORE

    subgraph STORE["Step 5: Store"]
        QDRANT_UP["Qdrant upsert\nwith full metadata payload"]
        BM25_UP["BM25 index update\npersisted to disk"]
        QDRANT_UP
        BM25_UP
    end

    HASH["SHA-256 hash check\nskip if unchanged"] --> PDF

    style PARSE fill:#fef3c7
    style CHUNK_STEP fill:#fef3c7
    note["⚠️ KNOWN PROBLEM:\nOnly 94 chunks from 3 docs.\nShould be 300+ per doc.\nSee STATUS.md"]
    CHUNK_STEP --- note
```

**Why PyMuPDF over Docling:**
Docling pulls `docling-ibm-models` which depends on PyTorch. PyTorch 2.12+
on Linux bundles CUDA, causing 20+ minute Docker builds downloading NVIDIA
libraries. PyMuPDF installs as a single wheel with no ML dependencies.

**Trade-off:** Docling handles scanned documents and complex layouts better.
Phase 1 uses only clean digital PDFs (all RBI documents are clean digital).
OCR support is explicitly deferred to Phase 2.

---

## Query pipeline

```mermaid
sequenceDiagram
    participant B as Browser
    participant F as FastAPI
    participant E as RAGEngine
    participant R as HybridRetriever
    participant Q as Qdrant
    participant BM as BM25
    participant RR as Reranker
    participant L as LLMClient

    B->>F: GET /api/query/stream?q=NPA+kab+banta+hai
    F->>E: query_stream(query, user_id)
    
    E->>R: retrieve(query)
    
    par Dense search
        R->>Q: embed_query() → search top-20
        Q-->>R: 20 chunks by cosine similarity
    and BM25 search
        R->>BM: search(query, top_k=20)
        BM-->>R: 20 chunk IDs by keyword match
    end
    
    R->>Q: fetch BM25 hits not in dense results
    R->>RR: rerank(query, 30 candidates, top_n=5)
    Note over RR: Currently PASSTHROUGH MODE
    RR-->>R: top 5 chunks
    R-->>E: 5 Chunk objects
    
    E->>E: build_prompt(query, chunks)
    Note over E: system_prompt from DomainConfig
    
    E->>L: stream(prompt, config)
    L->>L: POST /v1/chat/completions\n(llama.cpp on host)
    
    loop token by token
        L-->>E: token
        E-->>F: SSE event: token
        F-->>B: data: {"text": "..."}
    end
    
    E-->>F: SSE event: sources
    E-->>F: SSE event: done + timings
```

**Why no LangChain/LlamaIndex:**
Both frameworks add abstraction layers that make debugging on customer
hardware extremely difficult. When something fails at a bank branch, you
want to read 100 lines of your own Python, not trace through 3 layers
of framework internals. The retrieval loop is ~100 lines. Keep it.

**Why hybrid retrieval (BM25 + dense):**
Dense search (BGE-M3) finds semantically similar content but misses exact
keyword matches — especially for regulation numbers (Section 7.3, RBI/2025/UCB/001),
Hindi words, and clause IDs. BM25 catches those. Union-then-rerank is
simpler to debug than Reciprocal Rank Fusion.

**Why BGE-M3 specifically:**
It is the only freely available embedding model that handles Hindi, English,
and Hinglish in a single forward pass without language detection or routing.
Do not replace this without testing Hindi retrieval quality.

---

## LLM client — thinking mode handling

```mermaid
flowchart TD
    PROMPT["Build prompt\n{system, user}"] --> CHECK

    CHECK{"Is thinking model?\nQwen3, QwQ,\nDeepSeek-R, Gemma4"}

    CHECK -->|Yes| PREFILL["Add assistant prefill:\n'<think>\\n\\n</think>\\n\\n'\nForces skip reasoning"]
    CHECK -->|No| DIRECT["Send as-is"]

    PREFILL --> POST["POST /v1/chat/completions\nstream: true"]
    DIRECT --> POST

    POST --> STREAM["Stream response lines"]
    STREAM --> FILTER{"Filter tokens"}

    FILTER -->|"delta.reasoning_content\nexists"| SKIP["Skip — thinking token"]
    FILTER -->|"'<think>' in text"| SKIPBLOCK["Skip until </think>"]
    FILTER -->|"clean content"| YIELD["yield token to caller"]

    style PREFILL fill:#dbeafe
    style SKIP fill:#fee2e2
    style SKIPBLOCK fill:#fee2e2
    style YIELD fill:#f0fdf4
```

**Qwen3 thinking mode problem:**
Qwen3 8B and 1.7B run in "thinking" mode by default. They spend tokens
on internal reasoning before answering. This has two bad effects:
1. `content` field is empty, `reasoning_content` has the actual tokens
2. Response time 3-4x slower as the model reasons before answering

The assistant prefill trick (`<think>\n\n</think>`) tells the model
"I already thought about this" — it skips reasoning and answers directly.
This is the official Qwen3 recommendation, not a hack.

---

## Docker networking — cross-platform solution

```mermaid
flowchart TD
    subgraph WIN["Windows / Mac"]
        A1["host.docker.internal\n✓ Works natively\nin Docker Desktop"]
    end

    subgraph LINUX["Linux Docker Engine"]
        A2["host.docker.internal\n✗ NOT available by default"]
        FIX["Fix: add to docker-compose.yml\nextra_hosts:\n  - 'host.docker.internal:host-gateway'\nRequires Docker Engine 20.10+"]
        A2 --> FIX
    end

    WIN --> WORKS["Container can reach\nllama.cpp at\nhost.docker.internal:8080"]
    FIX --> WORKS

    FALLBACK["startup auto-detection\ndetect_llm_host() in utils/network.py\nReads /proc/net/route\nTries candidates in order"]
    WORKS --> FALLBACK
```

The `utils/network.py` module runs at startup and probes candidate
hostnames. It updates `os.environ['LLM_HOST']` so all subsequent LLM
calls use the discovered address. This means the same docker-compose.yml
works on all three OSes without modification.

---

## Qdrant metadata schema

Every vector stored in Qdrant carries this payload:

```json
{
  "chunk_id":    "ucb_credit_facilities_2025_42",
  "doc_id":      "ucb_credit_facilities_2025",
  "doc_name":    "UCB Credit Facilities Directions 2025",
  "source_url":  "https://rbidocs.rbi.org.in/...",
  "corpus_type": "regulatory",
  "page_number": 48,
  "chunk_index": 42,
  "text":        "7.3 Penalty clause...",
  "ingested_at": "2026-05-24T14:33:59Z"
}
```

**Why store text in Qdrant payload:**
The reranker and BM25 index both need the raw chunk text at query time.
Storing it in the payload avoids a separate database lookup. At ~300 bytes
per chunk and 1000 chunks, total payload size is ~300KB — negligible.

**Why `doc_id` is the filename stem:**
`IngestPipeline._make_doc_id()` uses `Path(file_path).stem.lower()`.
This makes it deterministic and stable across re-ingests. The BM25
`remove_document()` method uses this as a prefix to remove all chunks
for a document before re-indexing.

---

## SQLite WAL mode

```python
@event.listens_for(engine, "connect")
def set_sqlite_pragmas(dbapi_conn, connection_record):
    dbapi_conn.execute("PRAGMA journal_mode=WAL")
    dbapi_conn.execute("PRAGMA synchronous=NORMAL")
```

**Why WAL mode:**
V1 is single-user but ingestion runs as a background task while queries
are being served. Without WAL mode, a write lock during ingestion blocks
all reads. WAL mode allows concurrent reads during writes — critical for
the ingestion + query concurrency pattern.

---

## What is explicitly NOT built yet (Phase 2)

| Feature | Why deferred |
|---|---|
| Real BGE reranker | Currently passthrough — ONNX loading issues |
| OCR for scanned docs | PyMuPDF handles clean PDFs only |
| Multi-document cross-query | Requires session-scoped vector isolation |
| Query routing by category | Requires classifier + metadata filter |
| TTS | Not critical for Phase 1 |
| Finetuning | Need eval score > 75% first |
| Concurrent users | Single worker intentional for SQLite |
| Licence management | After first paying customer |
