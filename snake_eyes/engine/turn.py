"""Per-turn scratch state.

A fresh :class:`TurnContext` is created at the start of each player's turn. It is
mutable and engine-owned; it exists so the current dice / doubles count are
visible to events and the agent view without threading them through every call.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TurnContext:
    player_id: int
    dice: tuple[int, int] | None = None
    doubles_count: int = 0  # consecutive doubles this turn (3 -> jail)
    last_was_doubles: bool = False
