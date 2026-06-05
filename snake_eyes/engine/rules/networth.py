"""Net worth = book value.

cash + unmortgaged property price + (mortgaged -> mortgage value)
     + buildings at full house_cost (hotel = 5 houses) + GOOJF at $0.

Used for the max_rounds_backstop ranking and (later) as the trade-EV ruler.
"""

from __future__ import annotations

from snake_eyes.engine.state import GameState


def property_book_value(state: GameState, index: int) -> int:
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.price is not None
    value = sq.mortgage if ps.mortgaged else sq.price  # type: ignore[assignment]
    if sq.house_cost is not None:
        buildings = (5 if ps.has_hotel else ps.houses) * sq.house_cost
        value += buildings
    return int(value)


def net_worth(state: GameState, pid: int) -> int:
    p = state.players[pid]
    total = p.cash
    for index in state.properties_owned_by(pid):
        total += property_book_value(state, index)
    return total
