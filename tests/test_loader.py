"""Loader and static-model integrity."""

from __future__ import annotations

from snake_eyes.data.loader import load_board
from snake_eyes.data.static_model import (
    AdvanceToNearest,
    GetOutOfJailFree,
    Repairs,
    SquareType,
)


def test_board_has_40_squares(board):
    assert len(board.squares) == 40
    for i, sq in enumerate(board.squares):
        assert sq.index == i


def test_decks_have_16_each(board):
    assert len(board.chance) == 16
    assert len(board.community_chest) == 16


def test_color_groups_derived(board):
    assert board.color_groups["brown"] == (1, 3)
    assert board.color_groups["light_blue"] == (6, 8, 9)
    assert board.color_groups["dark_blue"] == (37, 39)
    assert board.railroads == (5, 15, 25, 35)
    assert board.utilities == (12, 28)


def test_tax_amounts_loaded(board):
    assert board.squares[4].type is SquareType.TAX
    assert board.squares[4].amount == 200
    assert board.squares[38].amount == 75


def test_effects_parsed_to_dataclasses(board):
    by_id = {c.id: c for c in board.chance}
    assert isinstance(by_id["ch05"].effect, AdvanceToNearest)
    assert by_id["ch05"].effect.pay_multiplier == 2
    assert isinstance(by_id["ch09"].effect, GetOutOfJailFree)
    cc = {c.id: c for c in board.community_chest}
    assert isinstance(cc["cc14"].effect, Repairs)
    assert cc["cc14"].effect.per_house == 40
    assert cc["cc14"].effect.per_hotel == 115


def test_house_rules(board):
    hr = board.house_rules
    assert hr.auctions is False
    assert hr.free_parking_pot is True
    assert hr.house_limit == 32
    assert hr.hotel_limit == 12
    assert hr.max_rounds_backstop == 300


def test_house_costs_are_even():
    # Guard the half-price sell-back invariant.
    board = load_board()
    for sq in board.squares:
        if sq.house_cost is not None:
            assert sq.house_cost % 2 == 0
