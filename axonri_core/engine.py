"""
RAGEngine with per-step timing instrumentation.
Domain-agnostic — all domain knowledge comes via DomainConfig.
"""
from __future__ import annotations
import json
import time
from typing import AsyncIterator, Optional

from axonri_core.config import DomainConfig
from axonri_core.retrieval import HybridRetriever
from axonri_core.llm import LLMClient
from axonri_core.logging import QueryLogger
from axonri_core.models import Chunk
from axonri_core.exceptions import LLMError, RetrievalError


class RAGEngine:

    def __init__(
        self,
        config: DomainConfig,
        retriever: HybridRetriever,
        llm: LLMClient,
        logger: QueryLogger,
    ):
        self.config    = config
        self.retriever = retriever
        self.llm       = llm
        self.logger    = logger
        self.config.validate()

    async def query_stream(
        self,
        query: str,
        user_id: str,
        input_method: str = "text",
        category_filter: Optional[list[str]] = None,
    ) -> AsyncIterator[str]:

        t_total_start = time.monotonic()
        timings       = {}
        query_id      = self.logger.start_query(query, user_id, input_method)

        # ── Step 1: Retrieval ──────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            chunks = self.retriever.retrieve(query, category_filter)
        except RetrievalError as e:
            yield self._sse("error", {"message": "Retrieval failed. Please try again."})
            self.logger.end_query(query_id, status="error", error=str(e))
            return
        timings["retrieval_ms"] = self._ms(t0)

        yield self._sse("timing", {
            "step": "retrieval",
            "ms": timings["retrieval_ms"],
            "chunks_found": len(chunks),
        })

        # ── Step 2: No context ─────────────────────────────────────────────────
        if not chunks:
            refusal = self.config.refusal_message
            yield self._sse("token",   {"text": refusal})
            yield self._sse("sources", {"sources": []})
            yield self._sse("done",    {
                "query_id":   query_id,
                "duration_ms": self._ms(t_total_start),
                "timings":    timings,
            })
            self.logger.end_query(
                query_id, answer=refusal, sources=[],
                status="no_context", duration_ms=self._ms(t_total_start)
            )
            return

        # ── Step 3: Build prompt ───────────────────────────────────────────────
        prompt  = self._build_prompt(query, chunks)
        sources = [
            {"doc_name": c.doc_name, "page": c.page_number, "chunk_id": c.chunk_id}
            for c in chunks
        ]

        # ── Step 4: LLM stream ─────────────────────────────────────────────────
        full_answer      = ""
        tokens_generated = 0
        first_token_sent = False
        t_llm            = time.monotonic()

        try:
            async for token in self.llm.stream(prompt, self.config):
                if not first_token_sent:
                    timings["llm_first_token_ms"] = self._ms(t_llm)
                    first_token_sent = True
                full_answer      += token
                tokens_generated += 1
                yield self._sse("token", {"text": token})

        except LLMError as e:
            yield self._sse("error", {"message": "Model not responding. Please try again."})
            self.logger.end_query(query_id, status="error", error=str(e),
                                  duration_ms=self._ms(t_total_start))
            self.logger.log_error("llm", e, query_id=query_id)
            return

        timings["llm_total_ms"]    = self._ms(t_llm)
        timings["tokens_generated"] = tokens_generated
        if tokens_generated > 0:
            timings["ms_per_token"] = round(timings["llm_total_ms"] / tokens_generated, 1)
        timings["total_ms"] = self._ms(t_total_start)

        # ── Step 5: Done ───────────────────────────────────────────────────────
        yield self._sse("sources", {"sources": sources})
        yield self._sse("done", {
            "query_id":    query_id,
            "duration_ms": timings["total_ms"],
            "timings":     timings,
        })

        self.logger.end_query(
            query_id=query_id,
            answer=full_answer,
            sources=sources,
            tokens_generated=tokens_generated,
            duration_ms=timings["total_ms"],
            status="success",
        )

        print(
            f"[query] ret={timings.get('retrieval_ms')}ms | "
            f"1st={timings.get('llm_first_token_ms')}ms | "
            f"llm={timings.get('llm_total_ms')}ms | "
            f"total={timings.get('total_ms')}ms | "
            f"tok={tokens_generated} | "
            f"{timings.get('ms_per_token')}ms/tok"
        )

    def _build_prompt(self, query: str, chunks: list[Chunk]) -> dict:
        passages = "\n\n".join(
            f"[{i+1}] {c.doc_name}, Page {c.page_number}:\n{c.text}"
            for i, c in enumerate(chunks)
        )
        return {
            "system": self.config.system_prompt,
            "user":   f"PASSAGES:\n{passages}\n\nQUESTION: {query}",
        }

    @staticmethod
    def _sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    @staticmethod
    def _ms(t_start: float) -> int:
        return int((time.monotonic() - t_start) * 1000)