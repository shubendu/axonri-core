"""
LLM client — works with llama.cpp and Ollama.
Both expose OpenAI-compatible /v1/chat/completions.

Key fixes for Qwen3:
    1. Assistant prefill trick disables thinking mode reliably
    2. Reads both 'content' and 'reasoning_content' from delta
    3. Skips reasoning tokens — only yields actual answer tokens
"""

from __future__ import annotations
import asyncio
import json
import os
from typing import AsyncIterator

import httpx

from axonri_core.config import DomainConfig
from axonri_core.exceptions import LLMError


def _get_base_url() -> str:
    host = os.environ.get("LLM_HOST", "localhost")
    port = os.environ.get("LLM_PORT", "8080")
    return f"http://{host}:{port}/v1"


def _get_model() -> str:
    return os.environ.get("LLM_MODEL", "qwen3")


def _is_thinking_model() -> bool:
    """Qwen3 and other thinking models need special handling."""
    model = _get_model().lower()
    return any(m in model for m in ["qwen3", "qwq", "deepseek-r", "gemma4"])


class LLMClient:

    MAX_RETRIES      = 2
    RETRY_BASE_DELAY = 1.0

    async def stream(
        self,
        prompt: dict,
        config: DomainConfig,
    ) -> AsyncIterator[str]:
        """Stream tokens. Handles thinking models correctly."""

        messages = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user",   "content": prompt["user"]},
        ]

        # Prefill assistant with empty think block — forces Qwen3 to skip reasoning
        # This is the official recommended approach from Qwen3 docs
        # Works better than /no_think suffix
        if _is_thinking_model():
            messages.append({
                "role":    "assistant",
                "content": "<think>\n\n</think>\n\n"
            })

        payload = {
            "model":      _get_model(),
            "messages":   messages,
            "max_tokens": config.max_tokens,
            "temperature":config.temperature,
            "stop":       config.stop_sequences,
            "stream":     True,
        }

        last_error: Exception | None = None

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                async for token in self._stream_once(payload):
                    yield token
                return

            except LLMError as e:
                last_error = e
                if attempt < self.MAX_RETRIES:
                    delay = self.RETRY_BASE_DELAY * (2 ** attempt)
                    print(f"[llm] Attempt {attempt+1} failed: {e}. Retry in {delay}s...")
                    await asyncio.sleep(delay)

        raise LLMError(
            f"LLM failed after {self.MAX_RETRIES+1} attempts: {last_error}",
            attempt_count=self.MAX_RETRIES + 1,
        )

    async def _stream_once(self, payload: dict) -> AsyncIterator[str]:
        base_url = _get_base_url()
        in_thinking = False   # track if we are inside <think>...</think>

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST",
                    f"{base_url}/chat/completions",
                    json=payload,
                ) as response:

                    if response.status_code != 200:
                        body = await response.aread()
                        raise LLMError(
                            f"LLM HTTP {response.status_code}: "
                            f"{body[:200].decode('utf-8', errors='replace')}"
                        )

                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data: "):
                            continue

                        chunk_str = line[6:]
                        if chunk_str == "[DONE]":
                            return

                        try:
                            chunk = json.loads(chunk_str)
                            delta = chunk["choices"][0]["delta"]

                            # Some models put thinking in reasoning_content
                            # We skip those entirely
                            if delta.get("reasoning_content"):
                                continue   # skip thinking tokens

                            text = delta.get("content", "")
                            if not text:
                                continue

                            # Strip any  \n\n... \n\n that leaked through
                            # Buffer approach: accumulate until we know we're past thinking
                            if text.startswith(" \n\n") or in_thinking:
                                if " \n\n" in text:
                                    in_thinking = True
                                if " \n\n" in text:
                                    in_thinking = False
                                    after = text.split(" \n\n")[-1]
                                    if after.strip():
                                        yield after
                                continue

                            yield text

                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue

        except LLMError:
            raise
        except httpx.ConnectError as e:
            raise LLMError(f"Cannot connect to LLM at {base_url}: {e}")
        except httpx.TimeoutException:
            raise LLMError("LLM request timed out after 120s")
        except Exception as e:
            raise LLMError(f"Unexpected LLM error: {e}")

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                r = await client.get(f"{_get_base_url()}/models")
                return r.status_code == 200
        except Exception:
            return False

    async def generate(self, prompt: dict, config: DomainConfig) -> str:
        """Non-streaming. Returns full answer string."""
        full = ""
        async for token in self.stream(prompt, config):
            full += token
        return full