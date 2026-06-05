"""Mortgage proceeds and the 10%-rounded-up unmortgage cost."""

from __future__ import annotations

from snake_eyes.engine.rules.mortgage import execute_mortgage, execute_unmortgage, unmortgage_cost

from tests.conftest import new_game, own

MED = 1
ELECTRIC = 12  # mortgage 75 -> interest rounds up


def test_unmortgage_cost_rounds_up():
    assert unmortgage_cost(30) == 33  # 30 + 3
    assert unmortgage_cost(60) == 66  # 60 + 6
    assert unmortgage_cost(75) == 83  # 75 + ceil(7.5) = 75 + 8


def test_mortgage_pays_value(board):
    g = new_game(board)
    own(g.state, 0, MED)
    g.state.players[0].cash = 0
    execute_mortgage(g.state, MED)
    assert g.state.properties[MED].mortgaged is True
    assert g.state.players[0].cash == 30  # brown mortgage value


def test_unmortgage_costs_value_plus_interest(board):
    g = new_game(board)
    own(g.state, 0, ELECTRIC)
    g.state.properties[ELECTRIC].mortgaged = True
    g.state.players[0].cash = 100
    execute_unmortgage(g.state, ELECTRIC)
    assert g.state.properties[ELECTRIC].mortgaged is False
    assert g.state.players[0].cash == 100 - 83
