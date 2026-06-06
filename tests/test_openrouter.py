"""OpenRouter provider: JSON-mode payload + content/reasoning capture (no network).

The network call is monkeypatched, so these run offline. They pin the two fixes
from the agent-layer tune-up: ``response_format`` forces the content channel to be
JSON, and the model's raw chain-of-thought (``message.reasoning``) is captured
separately from the envelope.
"""

from __future__ import annotations

import httpx
import pytest
from snake_eyes.agents.providers.base import ProviderError
from snake_eyes.agents.providers.openrouter import OpenRouterProvider, build_payload


def test_build_payload_forces_json_object_by_default():
    payload = build_payload("x/y", "SYS", "USER", 0.7, 10000)
    assert payload["response_format"] == {"type": "json_object"}
    # cache_control still sits only on the static system block; messages unchanged.
    sys_msg, user_msg = payload["messages"]
    assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert user_msg == {"role": "user", "content": "USER"}


def test_build_payload_json_mode_can_be_disabled():
    assert "response_format" not in build_payload("x/y", "S", "U", 0.7, 512, json_mode=False)


def test_build_payload_reasoning_cap_is_opt_in():
    # Default: no reasoning cap unless explicitly requested.
    assert "reasoning" not in build_payload("x/y", "S", "U", 0.7, 10000)
    p = build_payload("x/y", "S", "U", 0.7, 10000, reasoning_max_tokens=8000)
    assert p["reasoning"] == {"max_tokens": 8000}


def test_build_payload_provider_pin_is_opt_in():
    # No provider -> OpenRouter routes freely (no provider block).
    assert "provider" not in build_payload("x/y", "S", "U", 0.7, 10000)
    # A pin -> hard-pinned to the named backend(s), no fallbacks outside the list.
    # (No require_parameters: it 404'd OpenAI, whose reasoning is an effort tier.)
    p = build_payload("x/y", "S", "U", 0.7, 10000, provider="fireworks")
    assert p["provider"] == {"order": ["fireworks"], "allow_fallbacks": False}
    assert "require_parameters" not in p["provider"]
    # A comma-separated list becomes an ordered allow-list (full-precision-only set).
    pl = build_payload("x/y", "S", "U", 0.7, 10000, provider="digitalocean, together , novita")
    assert pl["provider"]["order"] == ["digitalocean", "together", "novita"]
    assert pl["provider"]["allow_fallbacks"] is False


class _FakeResponse:
    def __init__(self, data: dict) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._data


def _patch_post(monkeypatch, data: dict) -> dict:
    """Capture the outgoing request and reply with a canned body."""
    captured: dict = {}

    def fake_post(url, *, json, headers, timeout):
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse(data)

    monkeypatch.setattr(httpx, "post", fake_post)
    return captured


def test_complete_returns_envelope_and_captures_reasoning(monkeypatch):
    body = {
        "choices": [
            {"message": {"content": '{"action":{"type":"EndTurn"}}', "reasoning": "deep CoT"}}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    captured = _patch_post(monkeypatch, body)
    provider = OpenRouterProvider("x/y", "key")
    text, usage = provider.complete("SYS", "USER", temperature=0.7, max_tokens=10000)

    assert text == '{"action":{"type":"EndTurn"}}'  # the envelope is the content channel
    assert provider.last_reasoning == "deep CoT"  # raw CoT captured separately
    assert usage["completion_tokens"] == 5
    # JSON mode + the generous reasoning-friendly timeout actually go on the wire.
    assert captured["json"]["response_format"] == {"type": "json_object"}
    assert captured["timeout"] == 180.0


def test_complete_resets_stale_reasoning_when_channel_absent(monkeypatch):
    _patch_post(monkeypatch, {"choices": [{"message": {"content": "{}"}}], "usage": {}})
    provider = OpenRouterProvider("x/y", "key")
    provider.last_reasoning = "stale"  # a previous call's CoT must not leak forward
    provider.complete("SYS", "USER", temperature=0.7, max_tokens=512)
    assert provider.last_reasoning is None


def test_complete_empty_content_raises_provider_error(monkeypatch):
    body = {"choices": [{"message": {"content": "", "reasoning": "thought, no answer"}}]}
    _patch_post(monkeypatch, body)
    provider = OpenRouterProvider("x/y", "key")
    with pytest.raises(ProviderError):
        provider.complete("SYS", "USER", temperature=0.7, max_tokens=512)
    # The CoT is stashed before the empty-content failure (discarded on the retry).
    assert provider.last_reasoning == "thought, no answer"


def _payload_for(monkeypatch, *, max_tokens, **kw) -> dict:
    cap = _patch_post(monkeypatch, {"choices": [{"message": {"content": "{}"}}], "usage": {}})
    OpenRouterProvider("x/y", "key", **kw).complete(
        "SYS", "USER", temperature=0.7, max_tokens=max_tokens
    )
    return cap["json"]


def test_reserve_caps_reasoning_below_the_budget(monkeypatch):
    # 10K budget, default 2K reserve -> reasoning capped at 8K (envelope always fits).
    assert _payload_for(monkeypatch, max_tokens=10000)["reasoning"] == {"max_tokens": 8000}
    # A smaller (judge-sized) budget keeps the same 2K reserve.
    assert _payload_for(monkeypatch, max_tokens=4000)["reasoning"] == {"max_tokens": 2000}


def test_reserve_skipped_when_budget_too_small_or_disabled(monkeypatch):
    # 512 - 2000 < MIN_REASONING_BUDGET: leave reasoning unbounded rather than cap absurdly.
    assert "reasoning" not in _payload_for(monkeypatch, max_tokens=512)
    # envelope_reserve=0 disables the guardrail entirely.
    assert "reasoning" not in _payload_for(monkeypatch, max_tokens=10000, envelope_reserve=0)


def test_pinned_provider_goes_on_the_wire(monkeypatch):
    payload = _payload_for(monkeypatch, max_tokens=10000, provider="fireworks")
    assert payload["provider"]["order"] == ["fireworks"]
    assert payload["provider"]["allow_fallbacks"] is False
    # Default (no provider arg) sends no provider block.
    assert "provider" not in _payload_for(monkeypatch, max_tokens=10000)
