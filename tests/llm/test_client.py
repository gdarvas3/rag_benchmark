from types import SimpleNamespace

import httpx2
import openai
import pytest

from ragbench.config import LLMConfig
from ragbench.llm.cache import ResponseCache
from ragbench.llm.client import LLMClient, strip_reasoning

CFG = LLMConfig(base_url="http://localhost:11434/v1", model="m", max_retries=3)
MSGS = [{"role": "user", "content": "Capital of France?"}]


def _resp(text, pt=10, ct=2):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


def _rate_limit(retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    req = httpx2.Request("POST", "http://localhost/v1/chat/completions")
    return openai.RateLimitError(
        "slow down", response=httpx2.Response(429, request=req, headers=headers), body=None
    )


class Transport:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_cache_hit_skips_transport(tmp_path):
    t = Transport([_resp("Paris")])
    c = LLMClient(CFG, ResponseCache(tmp_path / "c.sqlite"), transport=t)
    r1 = c.complete(MSGS)
    r2 = c.complete(MSGS)
    assert len(t.calls) == 1
    assert r1.cached is False and r2.cached is True
    assert r2.text == "Paris"
    # a different base_url hits the same cache entry
    c2 = LLMClient(CFG.model_copy(update={"base_url": "http://other/v1"}),
                   ResponseCache(tmp_path / "c.sqlite"), transport=Transport([]))
    assert c2.complete(MSGS).text == "Paris"


def test_retry_then_success():
    sleeps = []
    t = Transport([_rate_limit(), _rate_limit(retry_after=7), _resp("Paris")])
    c = LLMClient(CFG, transport=t, sleep=sleeps.append)
    assert c.complete(MSGS).text == "Paris"
    assert sleeps == [2, 7]


def test_retry_exhausted_raises():
    t = Transport([_rate_limit()] * 4)
    c = LLMClient(CFG, transport=t, sleep=lambda s: None)
    with pytest.raises(openai.RateLimitError):
        c.complete(MSGS)
    assert len(t.calls) == 4  # first try + max_retries


def test_strip_think():
    assert strip_reasoning("<think>x\ny</think>\n Paris ") == "Paris"
    assert strip_reasoning("<think>unterminated") == ""
    assert strip_reasoning("plain") == "plain"


def test_usage_counted():
    c = LLMClient(CFG, transport=Transport([_resp("<think>hm</think>A", 11, 3), _resp("B", 5, 1)]))
    r = c.complete(MSGS)
    c.complete([{"role": "user", "content": "other"}])
    assert r.text == "A"
    assert (c.calls, c.prompt_tokens, c.completion_tokens) == (2, 16, 4)


def test_params_override_defaults():
    t = Transport([_resp("x")])
    LLMClient(CFG, transport=t).complete(MSGS, max_tokens=4096)
    assert t.calls[0]["max_tokens"] == 4096
    assert t.calls[0]["temperature"] == 0.0
