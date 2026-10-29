"""One OpenAI-compatible client for Ollama and free hosted tiers, with cache and backoff."""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable

import openai

from ragbench.config import LLMConfig
from ragbench.llm.cache import ResponseCache, cache_key
from ragbench.types import LLMResult

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL)
_RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,  # includes APITimeoutError
    openai.InternalServerError,
)


def strip_reasoning(text: str) -> str:
    """Remove ``<think>`` blocks emitted by reasoning models (also an unterminated one)."""
    text = _THINK_CLOSED.sub("", text or "")
    return _THINK_OPEN.sub("", text).strip()


def _retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class LLMClient:
    def __init__(
        self,
        cfg: LLMConfig,
        cache: ResponseCache | None = None,
        transport: Callable | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cfg = cfg
        self.cache = cache
        self._sleep = sleep
        if transport is None:
            api_key = os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else "ollama"
            client = openai.OpenAI(
                base_url=cfg.base_url, api_key=api_key, timeout=cfg.timeout_s, max_retries=0
            )
            transport = client.chat.completions.create
        self._transport = transport
        self._lock = threading.Lock()
        self.calls = 0
        self.cached_calls = 0
        self.llm_seconds = 0.0  # original latency, also for cache hits
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _request(self, messages: list[dict], params: dict):
        kwargs = {
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "seed": self.cfg.seed,
            **params,
        }
        for attempt in range(self.cfg.max_retries + 1):
            try:
                return self._transport(model=self.cfg.model, messages=messages, **kwargs)
            except _RETRYABLE as exc:
                if attempt == self.cfg.max_retries:
                    raise
                delay = _retry_after(exc)
                self._sleep(delay if delay is not None else min(60, 2 * 2**attempt))
        raise AssertionError("unreachable")

    def complete(self, messages: list[dict], **params) -> LLMResult:
        key = cache_key(self.cfg, messages, **params)
        hit = self.cache.get(key) if self.cache else None
        start = time.perf_counter()
        if hit is None:
            resp = self._request(messages, params)
            usage = getattr(resp, "usage", None)
            hit = {
                "raw": resp.choices[0].message.content or "",
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "latency_s": time.perf_counter() - start,
            }
            if self.cache:
                self.cache.put(key, hit)
            cached = False
        else:
            cached = True
        with self._lock:
            self.calls += 1
            self.cached_calls += int(cached)
            self.llm_seconds += hit["latency_s"]
            self.prompt_tokens += hit["prompt_tokens"]
            self.completion_tokens += hit["completion_tokens"]
        return LLMResult(
            text=strip_reasoning(hit["raw"]),
            prompt_tokens=hit["prompt_tokens"],
            completion_tokens=hit["completion_tokens"],
            latency_s=time.perf_counter() - start if cached else hit["latency_s"],
            cached=cached,
        )
