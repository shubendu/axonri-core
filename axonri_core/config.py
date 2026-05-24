"""
DomainConfig — the single boundary between core and domain.

Everything that changes between domains lives here.
The RAGEngine never imports domain-specific code directly.
It receives a DomainConfig instance at construction time.

To add a new domain:
    1. Create a new DomainConfig instance in your domain repo
    2. Pass it to RAGEngine.__init__()
    3. Zero changes to axonri_core
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DomainConfig:
    """
    All domain-specific configuration.

    Fields are ordered: identity → storage → prompts → tuning → routing → llm
    """

    # ── Identity ──────────────────────────────────────────────────────────────
    domain_id: str
    """Unique identifier. e.g. 'banking', 'pharma', 'insurance'"""

    domain_name: str
    """Human-readable name. e.g. 'UCB Banking Compliance'"""

    # ── Storage ───────────────────────────────────────────────────────────────
    collection_name: str
    """
    Qdrant collection name. Each domain gets its own — zero cross-contamination.
    e.g. 'axonri_banking_v1', 'axonri_pharma_v1'
    Use versioned names so you can migrate collections without downtime.
    """

    # ── Prompts ───────────────────────────────────────────────────────────────
    system_prompt: str
    """
    System prompt sent to the LLM with every query.
    Must instruct the model to:
      1. Answer ONLY from provided passages
      2. Cite source and page
      3. Use the refusal_message if answer not found
    """

    refusal_message: str = (
        "Yeh information mere paas available documents mein nahi hai. "
        "Kripya apne compliance officer se poochein."
    )
    """
    Exact string to return when answer is not found in corpus.
    Triggered when retrieval returns no chunks above threshold.
    """

    citation_format: str = "[Source: {doc_name}, Page {page}]"
    """
    Format string for citations appended to answers.
    Variables available: {doc_name}, {page}
    Referenced in system prompt — keep consistent.
    """

    # ── Language ──────────────────────────────────────────────────────────────
    primary_language: str = "hi-en"
    """
    Hint passed to LLM and STT. Not enforced — just guidance.
    Options: 'hi' (Hindi), 'en' (English), 'hi-en' (Hinglish)
    """

    stt_language_code: str = "hi-IN"
    """
    BCP-47 language code for Web Speech API and Whisper.
    e.g. 'hi-IN', 'en-IN', 'mr-IN' (Marathi)
    """

    # ── Retrieval tuning ──────────────────────────────────────────────────────
    top_k_retrieve: int = 20
    """
    Number of candidates fetched from Qdrant (dense) and BM25 each.
    Total candidates before reranking = up to top_k_retrieve * 2 (after dedup).
    Increase if citation accuracy is low on long documents.
    """

    top_k_rerank: int = 5
    """
    Final passages sent to LLM after reranking.
    Increasing beyond 5 rarely helps and increases LLM latency.
    """

    chunk_size: int = 512
    """
    Tokens per chunk during ingestion.
    Try 256 if tables/clauses are being split; try 768 for very dense legal text.
    """

    chunk_overlap: int = 50
    """
    Overlap tokens between adjacent chunks.
    Prevents losing context at chunk boundaries.
    """

    similarity_threshold: float = 0.0
    """
    Minimum cosine similarity for Qdrant results (0.0 = no filter).
    Set to 0.3-0.5 to discard very weak matches. Test before setting.
    """

    # ── Document categories (Phase 2: query routing) ─────────────────────────
    document_categories: dict = field(default_factory=dict)
    """
    Maps category names to lists of document IDs in that category.
    Used in Phase 2 for query routing — classify the query, filter Qdrant
    to only search the relevant category.

    Example for banking:
    {
        'credit':     ['ucb_credit_facilities', 'irac_npa'],
        'kyc':        ['kyc_direction', 'pmla'],
        'governance': ['ucb_governance', 'ucb_prudential_norms'],
        'general':    []   # empty = search all
    }
    Leave empty dict for Phase 1 — searches all documents.
    """

    # ── LLM parameters ────────────────────────────────────────────────────────
    max_tokens: int = 512
    """Max tokens for LLM answer. 512 is sufficient for most compliance answers."""

    temperature: float = 0.1
    """
    Low temperature = more deterministic = better for factual citation answers.
    Do not increase above 0.3 for compliance use cases.
    """

    stop_sequences: list = field(default_factory=lambda: ["</answer>", "\n\n\n"])
    """Sequences that stop LLM generation."""

    # ── UI / UX ───────────────────────────────────────────────────────────────
    ui_placeholder: str = "RBI ke baare mein kuch poochein..."
    """Placeholder text shown in the query input box."""

    ui_app_name: str = "Axonri"
    """Displayed in the browser tab and header."""

    def validate(self) -> None:
        """
        Validate required fields. Call during app startup.
        Raises ValueError with descriptive message on first failure.
        """
        if not self.domain_id or not self.domain_id.isidentifier():
            raise ValueError(
                f"domain_id must be a valid Python identifier, got: {self.domain_id!r}"
            )
        if not self.collection_name:
            raise ValueError("collection_name cannot be empty")
        if not self.system_prompt or len(self.system_prompt) < 50:
            raise ValueError(
                "system_prompt too short — must clearly instruct citation behaviour"
            )
        if "{doc_name}" not in self.citation_format or "{page}" not in self.citation_format:
            raise ValueError(
                "citation_format must contain {doc_name} and {page} placeholders"
            )
        if not 0.0 <= self.temperature <= 1.0:
            raise ValueError(f"temperature must be 0.0-1.0, got {self.temperature}")
        if self.top_k_rerank > self.top_k_retrieve:
            raise ValueError(
                f"top_k_rerank ({self.top_k_rerank}) cannot exceed "
                f"top_k_retrieve ({self.top_k_retrieve})"
            )
