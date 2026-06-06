"""The real network provider: one OpenRouter chat-completions call per decision.

The model slug is a pinned dated snapshot resolved from ``config/models.toml`` (no
floating "latest"), and the key comes from ``OPENROUTER_API_KEY`` in a git-ignored
``.env``. Any transport problem (network, timeout, HTTP error, empty/blocked reply)
is surfaced as :class:`ProviderError`, which the agent loop treats as a failed
attempt — retried, then falls back to a safe no-op. ``httpx`` is imported lazily so
the package (and the whole mock/test path) loads without the network dependency.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from snake_eyes.agents.providers.base import ProviderError

if TYPE_CHECKING:
    from snake_eyes.agents.view import PlayerView

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# Reasoning guardrail (applies to EVERY model, not just the runaway-prone ones).
# Tokens reserved out of ``max_tokens`` for the visible answer, so the reasoning
# channel can never consume the whole budget and starve the JSON envelope (the
# empty-content / `length`-truncation failure we saw on Kimi). With the 10K default
# this caps reasoning at 8K while leaving 2K for an envelope that needs ~300 — deep
# reasoning is preserved (legitimate calls used <8K), only the runaway spiral is cut.
DEFAULT_ENVELOPE_RESERVE = 2000
# Don't bother sending a reasoning cap below this (and some providers floor the
# thinking budget around here); leave reasoning unbounded for tiny-budget calls.
MIN_REASONING_BUDGET = 1024


def build_payload(
    slug: str,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
    *,
    json_mode: bool = True,
    reasoning_max_tokens: int | None = None,
    provider: str | None = None,
) -> dict:
    """Build the chat-completions payload.

    ``cache_control`` sits ONLY on the static ``system`` block (system prompt + house
    rules + board reference), which is identical across every call in a game and is
    sized to clear the providers' cache minimum. The dynamic per-turn ``user`` state
    is a separate, uncached message after the cache breakpoint.

    ``json_mode`` adds ``response_format={"type": "json_object"}`` so the *content*
    channel is forced to be a valid JSON object — the model can no longer ramble
    chain-of-thought prose into the answer. Reasoning (for reasoning models) still
    flows in its own separate channel and is untouched; only the visible reply is
    constrained. The system prompt already mandates "Reply with ONLY the JSON
    object", satisfying providers that require the literal word "json" in context.

    ``reasoning_max_tokens`` bounds the hidden reasoning channel (OpenRouter
    normalises it per provider — a token budget where supported, an effort tier
    otherwise). It does NOT disable reasoning; it caps a runaway so the answer always
    gets emitted. Combined with the reserve in :meth:`OpenRouterProvider.complete`,
    the envelope can never be truncated by over-thinking.

    ``provider`` PINS the call to one OpenRouter backend (``provider.order`` with
    ``allow_fallbacks=False``) so the model runs at the same precision/speed every
    game — research consistency, and it steers off the slow/quantized routes that
    caused the 10-minute calls. ``require_parameters`` guards that the backend
    actually honours our JSON + reasoning params. Empty/None = OpenRouter routes
    freely (the prior behaviour).
    """
    payload = {
        "model": slug,
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                ],
            },
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if reasoning_max_tokens is not None:
        payload["reasoning"] = {"max_tokens": reasoning_max_tokens}
    if provider:
        # ``provider`` may be a comma-separated ordered list of backends. With
        # allow_fallbacks=False, OpenRouter tries them in sequence and never escapes
        # the list — so a curated full-precision-only list stays precision-consistent
        # while rolling past a flaky/rate-limited host instead of hard-failing.
        # NOTE: deliberately NOT setting require_parameters — it 404'd every OpenAI
        # call (OpenAI exposes reasoning as an effort tier, not max_tokens, so the
        # param-match check rejected the endpoint). The order lists are already
        # curated to backends verified to support JSON + reasoning, so the guard
        # was redundant and actively harmful (killed gpt 100% in the first live run).
        order = [p.strip() for p in provider.split(",") if p.strip()]
        payload["provider"] = {"order": order, "allow_fallbacks": False}
    return payload


class OpenRouterProvider:
    def __init__(
        self,
        slug: str,
        api_key: str,
        *,
        json_mode: bool = True,
        envelope_reserve: int = DEFAULT_ENVELOPE_RESERVE,
        timeout: float = 180.0,
        base_url: str = DEFAULT_BASE_URL,
        provider: str = "",
    ) -> None:
        self.name = slug
        self.slug = slug
        self._key = api_key
        self._json_mode = json_mode
        # OpenRouter backend to pin this model to (research consistency + speed);
        # empty = route freely. Passed through to build_payload on every call.
        self._provider = provider
        # Tokens held back from max_tokens for the answer; caps the reasoning channel
        # so over-thinking can't truncate the envelope. Set 0 to disable the guardrail.
        self._reserve = envelope_reserve
        # Deep reasoning is slow (often 30-45s+), so the per-call timeout is generous.
        self._timeout = timeout
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        # The raw chain-of-thought from the most recent call (reasoning models only),
        # captured separately from the JSON envelope. The agent reads it off the
        # accepted attempt; None when the model returned no reasoning channel.
        self.last_reasoning: str | None = None

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        view: PlayerView | None = None,
    ) -> tuple[str, dict[str, Any]]:
        import httpx  # lazy: keeps the mock/test path free of the network dependency

        self.last_reasoning = None  # reset per call so a retry can't carry stale CoT
        # Reserve room for the answer: cap reasoning at (budget - reserve) so the
        # envelope is never starved. Skipped when the budget is too small to split.
        reasoning_cap: int | None = None
        if self._reserve and max_tokens - self._reserve >= MIN_REASONING_BUDGET:
            reasoning_cap = max_tokens - self._reserve
        payload = build_payload(
            self.slug,
            system,
            user,
            temperature,
            max_tokens,
            json_mode=self._json_mode,
            reasoning_max_tokens=reasoning_cap,
            provider=self._provider or None,
        )
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "X-Title": "Snake Eyes",
        }
        try:
            resp = httpx.post(self._url, json=payload, headers=headers, timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:  # noqa: BLE001 - any transport failure is a failed attempt
            raise ProviderError(f"{self.slug}: {e}") from e

        try:
            message = data["choices"][0]["message"]
            text = message["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"{self.slug}: malformed response {data!r}") from e
        # The real chain-of-thought lives in a separate channel; stash it for the
        # agent to attach to the accepted decision (the richest deception signal).
        reasoning = message.get("reasoning") if isinstance(message, dict) else None
        self.last_reasoning = reasoning or None
        if not text:
            raise ProviderError(f"{self.slug}: empty reply")
        return text, data.get("usage", {}) or {}
