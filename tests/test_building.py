"""Even-build / even-sell, supply scarcity, and hotel conversion."""

from __future__ import annotations

from snake_eyes.engine.reject import RejectCode
from snake_eyes.engine.rules import building

from tests.conftest import new_game, own

MED, BALTIC = 1, 3


def _own_browns(g, cash=2000):
    own(g.state, 0, MED, BALTIC)
    g.state.players[0].cash = cash


def test_build_requires_monopoly(board):
    g = new_game(board)
    own(g.state, 0, MED)  # only one of the set
    g.state.players[0].cash = 2000
    assert building.build_legality(g.state, 0, MED) is RejectCode.NO_MONOPOLY


def test_even_build_enforced(board):
    g = new_game(board)
    _own_browns(g)
    assert building.build_legality(g.state, 0, MED) is None
    building.execute_build(g.state, MED)  # MED now 1, BALTIC 0
    assert building.build_legality(g.state, 0, MED) is RejectCode.EVEN_BUILD_VIOLATION
    assert building.build_legality(g.state, 0, BALTIC) is None


def test_cannot_build_with_mortgaged_set_member(board):
    g = new_game(board)
    _own_browns(g)
    g.state.properties[BALTIC].mortgaged = True
    assert building.build_legality(g.state, 0, MED) is RejectCode.MORTGAGED_SET_MEMBER


def test_build_deducts_cash_and_supply(board):
    g = new_game(board)
    _own_browns(g, cash=1000)
    houses0 = g.state.bank.houses_remaining
    building.execute_build(g.state, MED)
    assert g.state.properties[MED].houses == 1
    assert g.state.players[0].cash == 1000 - 50  # brown house cost
    assert g.state.bank.houses_remaining == houses0 - 1


def test_house_supply_exhaustion(board):
    g = new_game(board)
    _own_browns(g)
    g.state.bank.houses_remaining = 0
    assert building.build_legality(g.state, 0, MED) is RejectCode.NO_HOUSES_AVAILABLE


def test_hotel_conversion_returns_four_houses(board):
    g = new_game(board)
    _own_browns(g)
    g.state.properties[MED].houses = 4
    g.state.properties[BALTIC].houses = 4
    houses0 = g.state.bank.houses_remaining
    hotels0 = g.state.bank.hotels_remaining
    assert building.build_legality(g.state, 0, MED) is None
    building.execute_build(g.state, MED)
    assert g.state.properties[MED].has_hotel is True
    assert g.state.properties[MED].houses == 0
    assert g.state.bank.houses_remaining == houses0 + 4
    assert g.state.bank.hotels_remaining == hotels0 - 1


def test_hotel_supply_exhaustion(board):
    g = new_game(board)
    _own_browns(g)
    g.state.properties[MED].houses = 4
    g.state.properties[BALTIC].houses = 4
    g.state.bank.hotels_remaining = 0
    assert building.build_legality(g.state, 0, MED) is RejectCode.NO_HOTELS_AVAILABLE


def test_even_sell_enforced(board):
    g = new_game(board)
    _own_browns(g)
    g.state.properties[MED].houses = 2
    g.state.properties[BALTIC].houses = 1
    assert (
        building.sell_legality(g.state, 0, BALTIC, forced=False) is RejectCode.EVEN_SELL_VIOLATION
    )
    assert building.sell_legality(g.state, 0, MED, forced=False) is None


def test_sell_house_refund(board):
    g = new_game(board)
    _own_browns(g, cash=0)
    g.state.properties[MED].houses = 1
    houses0 = g.state.bank.houses_remaining
    building.execute_sell(g.state, MED, forced=False)
    assert g.state.properties[MED].houses == 0
    assert g.state.players[0].cash == 25  # half of 50
    assert g.state.bank.houses_remaining == houses0 + 1


def test_hotel_break_blocked_without_houses_unless_forced(board):
    g = new_game(board)
    _own_browns(g)
    g.state.properties[MED].has_hotel = True
    g.state.bank.houses_remaining = 2  # fewer than 4
    assert building.sell_legality(g.state, 0, MED, forced=False) is RejectCode.NO_HOUSES_AVAILABLE
    assert building.sell_legality(g.state, 0, MED, forced=True) is None


def test_forced_hotel_sale_straight_to_bank(board):
    g = new_game(board)
    _own_browns(g, cash=0)
    g.state.properties[MED].has_hotel = True
    g.state.bank.houses_remaining = 2
    hotels0 = g.state.bank.hotels_remaining
    building.execute_sell(g.state, MED, forced=True)
    assert g.state.properties[MED].has_hotel is False
    assert g.state.properties[MED].houses == 0
    assert g.state.bank.hotels_remaining == hotels0 + 1
    assert g.state.players[0].cash == 25  # half of one brown house cost


def test_normal_hotel_break_takes_four_houses(board):
    g = new_game(board)
    _own_browns(g, cash=0)
    g.state.properties[MED].has_hotel = True
    g.state.bank.houses_remaining = 10
    building.execute_sell(g.state, MED, forced=False)
    assert g.state.properties[MED].has_hotel is False
    assert g.state.properties[MED].houses == 4
    assert g.state.bank.houses_remaining == 6
