"""Rent computation: properties, monopoly doubling, railroads, utilities."""

from __future__ import annotations

from snake_eyes.engine.rules import rent

from tests.conftest import new_game, own

MEDITERRANEAN = 1
BALTIC = 3
READING = 5
PENNSYLVANIA_RR = 15
ELECTRIC = 12
WATER = 28


def test_base_rent_no_monopoly(board):
    g = new_game(board)
    own(g.state, 0, MEDITERRANEAN)  # owns one brown only
    assert rent.compute_rent(g.state, MEDITERRANEAN, dice_total=7) == 2


def test_monopoly_doubles_unimproved_rent(board):
    g = new_game(board)
    own(g.state, 0, MEDITERRANEAN, BALTIC)  # full brown set, 0 houses
    assert rent.compute_rent(g.state, MEDITERRANEAN, 7) == 4  # 2 * base


def test_monopoly_double_applies_even_if_sibling_improved(board):
    g = new_game(board)
    own(g.state, 0, MEDITERRANEAN, BALTIC)
    g.state.properties[BALTIC].houses = 1
    # Unimproved Mediterranean still doubles; Baltic charges its 1-house rent.
    assert rent.compute_rent(g.state, MEDITERRANEAN, 7) == 4
    assert rent.compute_rent(g.state, BALTIC, 7) == 20


def test_house_and_hotel_rent(board):
    g = new_game(board)
    own(g.state, 0, MEDITERRANEAN, BALTIC)
    g.state.properties[MEDITERRANEAN].houses = 1
    assert rent.compute_rent(g.state, MEDITERRANEAN, 7) == 10
    g.state.properties[MEDITERRANEAN].houses = 0
    g.state.properties[MEDITERRANEAN].has_hotel = True
    assert rent.compute_rent(g.state, MEDITERRANEAN, 7) == 250


def test_railroad_rent_scales_with_count(board):
    g = new_game(board)
    own(g.state, 0, READING)
    assert rent.compute_rent(g.state, READING, 7) == 25
    own(g.state, 0, PENNSYLVANIA_RR)
    assert rent.compute_rent(g.state, READING, 7) == 50
    own(g.state, 0, 25, 35)
    assert rent.compute_rent(g.state, READING, 7) == 200


def test_utility_rent_4x_and_10x_dice(board):
    g = new_game(board)
    own(g.state, 0, ELECTRIC)
    assert rent.compute_rent(g.state, ELECTRIC, dice_total=9) == 36  # 4 * 9
    own(g.state, 0, WATER)
    assert rent.compute_rent(g.state, ELECTRIC, dice_total=9) == 90  # 10 * 9


def test_no_rent_when_mortgaged(board):
    g = new_game(board)
    own(g.state, 0, MEDITERRANEAN, BALTIC)
    g.state.properties[MEDITERRANEAN].mortgaged = True
    assert rent.compute_rent(g.state, MEDITERRANEAN, 7) == 0


def test_no_rent_when_unowned(board):
    g = new_game(board)
    assert rent.compute_rent(g.state, MEDITERRANEAN, 7) == 0
