"""
Tests for axonri_core.engine.RAGEngine

Uses mocks for retriever, LLM, and logger — no external services needed.
Run: pytest tests/test_engine.py -v
"""

import pytest
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch
from axonri_core.engine import RAGEngine
from axonri_core.config import DomainConfig
from axonri_core.models import Chunk
from axonri_core.exceptions import LLMError, RetrievalError


# ── Fixtures ──────────────────────────────────────────────────────────────────

VALID_PROMPT = (
    "You are a test assistant. Answer ONLY from passages. "
    "Cite [Source: {doc_name}, Page {page}]. "
    "If not found, say 'Information not available'."
)


@pytest.fixture
def config():
    return DomainConfig(
        domain_id="test",
        domain_name="Test Domain",
        collection_name="test_col",
        system_prompt=VALID_PROMPT,
        refusal_message="Information not available in corpus.",
        temperature=0.1,
        max_tokens=100,
    )


@pytest.fixture
def sample_chunk():
    return Chunk(
        chunk_id="doc1_0",
        doc_id="doc1",
        doc_name="UCB Credit Facilities 2025",
        page_number=48,
        chunk_index=0,
        text=(
            "7.3 Penalty clause: In case of default in repayment of EMI, "
            "the bank shall levy penal interest at 2% per month on outstanding principal."
        ),
    )


@pytest.fixture
def mock_retriever(sample_chunk):
    retriever = MagicMock()
    retriever.retrieve.return_value = [sample_chunk]
    return retriever


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    async def fake_stream(prompt, config):
        tokens = ["Clause", " 7.3", ":", " Penalty", " 2%", " per", " month."]
        for t in tokens:
            yield t
    llm.stream = fake_stream
    return llm


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.start_query.return_value = "test-query-id-123"
    return logger


@pytest.fixture
def engine(config, mock_retriever, mock_llm, mock_logger):
    return RAGEngine(
        config=config,
        retriever=mock_retriever,
        llm=mock_llm,
        logger=mock_logger,
    )


# ── Helper ────────────────────────────────────────────────────────────────────

async def collect_events(engine, query, user_id="user1") -> list[dict]:
    """Collect all SSE events from query_stream into a list."""
    events = []
    async for sse in engine.query_stream(query, user_id):
        # Parse SSE format: "event: X\ndata: {...}\n\n"
        lines = sse.strip().split("\n")
        event_type = lines[0].replace("event: ", "")
        data = json.loads(lines[1].replace("data: ", ""))
        events.append({"type": event_type, "data": data})
    return events


# ── Successful query ──────────────────────────────────────────────────────────

class TestSuccessfulQuery:

    @pytest.mark.asyncio
    async def test_emits_token_events(self, engine):
        events = await collect_events(engine, "NPA kab banta hai?")
        token_events = [e for e in events if e["type"] == "token"]
        assert len(token_events) > 0

    @pytest.mark.asyncio
    async def test_emits_sources_event(self, engine):
        events = await collect_events(engine, "EMI default penalty kya hai?")
        source_events = [e for e in events if e["type"] == "sources"]
        assert len(source_events) == 1
        sources = source_events[0]["data"]["sources"]
        assert len(sources) > 0
        assert sources[0]["doc_name"] == "UCB Credit Facilities 2025"
        assert sources[0]["page"] == 48

    @pytest.mark.asyncio
    async def test_emits_done_event(self, engine):
        events = await collect_events(engine, "test query")
        done_events = [e for e in events if e["type"] == "done"]
        assert len(done_events) == 1
        assert "query_id" in done_events[0]["data"]
        assert "duration_ms" in done_events[0]["data"]

    @pytest.mark.asyncio
    async def test_event_order_token_sources_done(self, engine):
        events = await collect_events(engine, "test query")
        types = [e["type"] for e in events]
        # tokens first, then sources, then done
        assert "token" in types
        last_token_idx = max(i for i, t in enumerate(types) if t == "token")
        sources_idx = types.index("sources")
        done_idx = types.index("done")
        assert last_token_idx < sources_idx < done_idx

    @pytest.mark.asyncio
    async def test_logger_called_start_and_end(self, engine, mock_logger):
        await collect_events(engine, "test query")
        mock_logger.start_query.assert_called_once()
        mock_logger.end_query.assert_called_once()

    @pytest.mark.asyncio
    async def test_full_answer_assembles_from_tokens(self, engine):
        events = await collect_events(engine, "penalty kya hai?")
        tokens = [e["data"]["text"] for e in events if e["type"] == "token"]
        full = "".join(tokens)
        assert "2%" in full   # from our fake_stream


# ── No context (refusal) ──────────────────────────────────────────────────────

class TestNoContextRefusal:

    @pytest.fixture
    def engine_no_results(self, config, mock_llm, mock_logger):
        retriever = MagicMock()
        retriever.retrieve.return_value = []   # empty retrieval
        return RAGEngine(config=config, retriever=retriever, llm=mock_llm, logger=mock_logger)

    @pytest.mark.asyncio
    async def test_refusal_message_emitted(self, engine_no_results):
        events = await collect_events(engine_no_results, "crypto trading rules?")
        token_events = [e for e in events if e["type"] == "token"]
        assert len(token_events) > 0
        full = "".join(e["data"]["text"] for e in token_events)
        assert "Information not available" in full

    @pytest.mark.asyncio
    async def test_sources_empty_on_refusal(self, engine_no_results):
        events = await collect_events(engine_no_results, "out of scope query")
        source_events = [e for e in events if e["type"] == "sources"]
        assert source_events[0]["data"]["sources"] == []

    @pytest.mark.asyncio
    async def test_logger_records_no_context_status(self, engine_no_results, mock_logger):
        await collect_events(engine_no_results, "out of scope query")
        call_kwargs = mock_logger.end_query.call_args.kwargs
        assert call_kwargs.get("status") == "no_context"


# ── Retrieval failure ─────────────────────────────────────────────────────────

class TestRetrievalFailure:

    @pytest.fixture
    def engine_retrieval_error(self, config, mock_llm, mock_logger):
        retriever = MagicMock()
        retriever.retrieve.side_effect = RetrievalError("Qdrant connection failed")
        return RAGEngine(config=config, retriever=retriever, llm=mock_llm, logger=mock_logger)

    @pytest.mark.asyncio
    async def test_emits_error_event(self, engine_retrieval_error):
        events = await collect_events(engine_retrieval_error, "any query")
        error_events = [e for e in events if e["type"] == "error"]
        assert len(error_events) == 1
        assert "Retrieval failed" in error_events[0]["data"]["message"]

    @pytest.mark.asyncio
    async def test_no_token_events_on_retrieval_error(self, engine_retrieval_error):
        events = await collect_events(engine_retrieval_error, "any query")
        assert not any(e["type"] == "token" for e in events)


# ── LLM failure ───────────────────────────────────────────────────────────────

class TestLLMFailure:

    @pytest.fixture
    def engine_llm_error(self, config, sample_chunk, mock_logger):
        retriever = MagicMock()
        retriever.retrieve.return_value = [sample_chunk]

        llm = MagicMock()
        async def error_stream(prompt, config):
            raise LLMError("Model not responding")
            yield   # make it a generator
        llm.stream = error_stream

        return RAGEngine(config=config, retriever=retriever, llm=llm, logger=mock_logger)

    @pytest.mark.asyncio
    async def test_emits_error_event_on_llm_failure(self, engine_llm_error):
        events = await collect_events(engine_llm_error, "any query")
        error_events = [e for e in events if e["type"] == "error"]
        assert len(error_events) == 1
        assert "Model not responding" in error_events[0]["data"]["message"]

    @pytest.mark.asyncio
    async def test_logger_records_error_status(self, engine_llm_error, mock_logger):
        await collect_events(engine_llm_error, "any query")
        call_kwargs = mock_logger.end_query.call_args.kwargs
        assert call_kwargs.get("status") == "error"


# ── Prompt building ───────────────────────────────────────────────────────────

class TestPromptBuilding:

    def test_build_prompt_includes_query(self, engine, sample_chunk):
        prompt = engine._build_prompt("What is EMI penalty?", [sample_chunk])
        assert "What is EMI penalty?" in prompt["user"]

    def test_build_prompt_includes_chunk_text(self, engine, sample_chunk):
        prompt = engine._build_prompt("test", [sample_chunk])
        assert "7.3 Penalty clause" in prompt["user"]

    def test_build_prompt_includes_page_number(self, engine, sample_chunk):
        prompt = engine._build_prompt("test", [sample_chunk])
        assert "48" in prompt["user"]

    def test_build_prompt_uses_domain_system_prompt(self, engine):
        prompt = engine._build_prompt("test", [])
        assert "Answer ONLY from passages" in prompt["system"]

    def test_build_prompt_numbers_passages(self, engine, sample_chunk):
        chunk2 = sample_chunk.model_copy(update={"chunk_id": "doc1_1", "page_number": 49})
        prompt = engine._build_prompt("test", [sample_chunk, chunk2])
        assert "[1]" in prompt["user"]
        assert "[2]" in prompt["user"]


# ── SSE formatting ────────────────────────────────────────────────────────────

class TestSSEFormatting:

    def test_sse_token_format(self, engine):
        sse = engine._sse("token", {"text": "hello"})
        assert sse.startswith("event: token\n")
        assert '"text": "hello"' in sse
        assert sse.endswith("\n\n")

    def test_sse_error_format(self, engine):
        sse = engine._sse("error", {"message": "something went wrong"})
        assert "event: error" in sse
        assert "something went wrong" in sse

    def test_sse_handles_unicode(self, engine):
        sse = engine._sse("token", {"text": "NPA कब बनता है"})
        assert "NPA" in sse
        assert "कब" in sse
