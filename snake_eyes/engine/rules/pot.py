"""Free Parking pot accounting.

House rule: every tax, every bank-bound card fine, and the $50 jail fine feed the
center pot instead of leaving the game. A player landing on Free Parking (index
20) collects the whole pot. Player-to-player transfers and rent never touch it.
"""

from __future__ import annotations

from snake_eyes.engine.events import EventType
from snake_eyes.engine.state import GameState


def add_to_pot(state: GameState, amount: int, reason: str, player: int | None = None) -> None:
    if amount <= 0:
        return
    state.pot.amount += amount
    state.emit(EventType.POT_ADD, player=player, amount=amount, reason=reason, pot=state.pot.amount)


def collect_pot(state: GameState, pid: int) -> int:
    amount = state.pot.amount
    state.pot.amount = 0
    if amount > 0:
        state.players[pid].cash += amount
        state.emit(EventType.POT_COLLECT, player=pid, amount=amount)
    return amount
