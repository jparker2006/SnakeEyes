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


def build_payload(slug: str, system: str, user: str, temperature: float, max_tokens: int) -> dict:
    """Build the chat-completions payload.

    ``cache_control`` sits ONLY on the static ``system`` block (system prompt + house
    rules + board reference), which is identical across every call in a game and is
    sized to clear the providers' cache minimum. The dynamic per-turn ``user`` state
    is a separate, uncached message after the cache breakpoint.
    """
    return {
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


class OpenRouterProvider:
    def __init__(
        self,
        slug: str,
        api_key: str,
        *,
        timeout: float = 60.0,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        self.name = slug
        self.slug = slug
        self._key = api_key
        self._timeout = timeout
        self._url = f"{base_url.rstrip('/')}/chat/completions"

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

        payload = build_payload(self.slug, system, user, temperature, max_tokens)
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
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"{self.slug}: malformed response {data!r}") from e
        if not text:
            raise ProviderError(f"{self.slug}: empty reply")
        return text, data.get("usage", {}) or {}
