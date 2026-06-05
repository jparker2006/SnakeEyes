"""The provider protocol — the only thing the agent loop needs from a model.

A provider turns a (system, user) prompt into reply *text* plus a usage dict. The
``view`` keyword is an escape hatch for the offline :class:`MockProvider`, which
derives a legal action from live state; real network providers ignore it. Keeping
the interface this narrow means the same agent loop drives mock and live models
identically.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from snake_eyes.agents.view import PlayerView


class ProviderError(RuntimeError):
    """A model call failed (network, HTTP, timeout, or empty reply)."""


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        view: PlayerView | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Return ``(reply_text, usage)``; raise :class:`ProviderError` on failure."""
        ...
