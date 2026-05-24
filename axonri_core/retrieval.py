"""
Hybrid retrieval: BM25 + BGE-M3 dense + BGE-reranker.

Pipeline:
    1. Dense search  → Qdrant top_k candidates (semantic)
    2. BM25 search   → BM25Manager top_k candidates (keyword)
    3. Union + dedup → up to top_k*2 unique candidates
    4. Rerank        → BGE-reranker picks top_k_rerank best passages
    5. Return        → list[Chunk] in reranker score order

Why not RRF (Reciprocal Rank Fusion)?
    Union-then-rerank is simpler to debug and the reranker compensates
    for any ranking noise from the merge step.

Why no LangChain/LlamaIndex?
    This is 100 lines of pure Python. When it breaks at a branch at 5pm
    you want to read this file, not debug framework internals.
"""

from __future__ import annotations
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny

from axonri_core.config import DomainConfig
from axonri_core.models import Chunk
from axonri_core.embeddings import embed_query
from axonri_core.reranker import rerank
from axonri_core.bm25 import BM25Manager
from axonri_core.exceptions import RetrievalError


class HybridRetriever:
    """
    Domain-aware retriever. Uses config.collection_name + config.top_k_*.
    Stateless between queries — safe to share across coroutines.
    """

    def __init__(
        self,
        config: DomainConfig,
        qdrant: QdrantClient,
        bm25: BM25Manager,
    ):
        self.config = config
        self.qdrant = qdrant
        self.bm25 = bm25

    def retrieve(
        self,
        query: str,
        category_filter: Optional[list[str]] = None,
    ) -> list[Chunk]:
        """
        Run hybrid retrieval for a query.

        Args:
            query: user query in any language
            category_filter: optional list of doc_ids to restrict search to
                             (Phase 2 query routing). None = search all.

        Returns:
            list of Chunk objects in reranker score order (best first)
            Empty list if no relevant passages found.

        Raises:
            RetrievalError: if Qdrant or BM25 fails
        """
        try:
            # Step 1: Dense retrieval
            dense_chunks = self._dense_search(query, category_filter)

            # Step 2: BM25 keyword retrieval
            bm25_chunk_ids = {
                cid for cid, _ in self.bm25.search(query, top_k=self.config.top_k_retrieve)
            }

            # Step 3: Union — add BM25 hits not in dense results
            seen_ids = {c.chunk_id for c in dense_chunks}
            all_candidates = list(dense_chunks)

            if bm25_chunk_ids - seen_ids:
                bm25_extra = self._fetch_by_ids(
                    list(bm25_chunk_ids - seen_ids),
                    category_filter,
                )
                all_candidates.extend(bm25_extra)

            if not all_candidates:
                return []

            # Step 4: Rerank
            texts = [c.text for c in all_candidates]
            ranked = rerank(query, texts, top_n=self.config.top_k_rerank)

            # Step 5: Return top_k_rerank chunks in order
            return [all_candidates[i] for i, _score in ranked]

        except RetrievalError:
            raise
        except Exception as e:
            raise RetrievalError(f"Retrieval failed: {e}") from e

    # ── Private ───────────────────────────────────────────────────────────────

    def _dense_search(
        self,
        query: str,
        category_filter: Optional[list[str]],
    ) -> list[Chunk]:
        """Run BGE-M3 dense search in Qdrant."""
        vector = embed_query(query)

        qdrant_filter = None
        if category_filter:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key="doc_id",
                        match=MatchAny(any=category_filter),
                    )
                ]
            )

        hits = self.qdrant.search(
            collection_name=self.config.collection_name,
            query_vector=vector,
            limit=self.config.top_k_retrieve,
            query_filter=qdrant_filter,
            with_payload=True,
            score_threshold=self.config.similarity_threshold or None,
        )

        return [Chunk.from_qdrant_payload(h.payload) for h in hits if h.payload]

    def _fetch_by_ids(
        self,
        chunk_ids: list[str],
        category_filter: Optional[list[str]],
    ) -> list[Chunk]:
        """Fetch specific chunks from Qdrant by chunk_id (for BM25 hits)."""
        if not chunk_ids:
            return []

        must_conditions = [
            FieldCondition(key="chunk_id", match=MatchAny(any=chunk_ids))
        ]
        if category_filter:
            must_conditions.append(
                FieldCondition(key="doc_id", match=MatchAny(any=category_filter))
            )

        results = self.qdrant.scroll(
            collection_name=self.config.collection_name,
            scroll_filter=Filter(must=must_conditions),
            limit=len(chunk_ids),
            with_payload=True,
        )
        points, _ = results
        return [Chunk.from_qdrant_payload(p.payload) for p in points if p.payload]
