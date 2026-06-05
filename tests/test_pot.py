"""Free Parking pot: taxes/fines feed it, landing on it collects, money conserved."""

from __future__ import annotations

from tests.conftest import new_game

INCOME_TAX, LUXURY_TAX, FREE_PARKING = 4, 38, 20


def _total_in_play(state):
    return sum(p.cash for p in state.players) + state.pot.amount


def test_income_tax_feeds_pot(board):
    g = new_game(board)
    g.state.players[0].position = INCOME_TAX
    g.state.players[0].cash = 1000
    g.resolve_landing(0)
    assert g.state.players[0].cash == 800
    assert g.state.pot.amount == 200


def test_luxury_tax_feeds_pot(board):
    g = new_game(board)
    g.state.players[0].position = LUXURY_TAX
    g.state.players[0].cash = 1000
    g.resolve_landing(0)
    assert g.state.players[0].cash == 925
    assert g.state.pot.amount == 75


def test_free_parking_collects_and_empties_pot(board):
    g = new_game(board)
    g.state.pot.amount = 340
    g.state.players[0].position = FREE_PARKING
    g.state.players[0].cash = 100
    g.resolve_landing(0)
    assert g.state.players[0].cash == 440
    assert g.state.pot.amount == 0


def test_tax_conserves_money_into_pot(board):
    g = new_game(board)
    g.state.players[0].position = INCOME_TAX
    before = _total_in_play(g.state)
    g.resolve_landing(0)
    assert _total_in_play(g.state) == before  # moved to pot, not lost


def test_free_parking_conserves_money(board):
    g = new_game(board)
    g.state.pot.amount = 500
    g.state.players[0].position = FREE_PARKING
    before = _total_in_play(g.state)
    g.resolve_landing(0)
    assert _total_in_play(g.state) == before
