"""Mortgage and unmortgage mechanics (validator-guarded for legality/cash)."""

from __future__ import annotations

from snake_eyes.engine.events import EventType
from snake_eyes.engine.state import GameState


def unmortgage_cost(mortgage: int) -> int:
    """Mortgage value plus 10% interest, rounded up to the nearest dollar.

    e.g. $75 -> $75 + ceil($7.50) = $83; $60 -> $60 + $6 = $66.
    """
    interest = (mortgage + 9) // 10  # ceil(mortgage / 10)
    return mortgage + interest


def execute_mortgage(state: GameState, index: int) -> None:
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.mortgage is not None and ps.owner_id is not None
    ps.mortgaged = True
    state.players[ps.owner_id].cash += sq.mortgage
    state.emit(EventType.MORTGAGE, player=ps.owner_id, index=index, proceeds=sq.mortgage)


def execute_unmortgage(state: GameState, index: int) -> None:
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.mortgage is not None and ps.owner_id is not None
    cost = unmortgage_cost(sq.mortgage)
    ps.mortgaged = False
    state.players[ps.owner_id].cash -= cost
    state.emit(EventType.UNMORTGAGE, player=ps.owner_id, index=index, cost=cost)
