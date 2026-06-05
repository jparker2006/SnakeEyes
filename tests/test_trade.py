"""Atomic, engine-enforced trades."""

from __future__ import annotations

from snake_eyes.engine.actions import TradeBundle
from snake_eyes.engine.reject import RejectCode
from snake_eyes.engine.rules.trade import execute_trade, validate_trade

from tests.conftest import new_game, own

MED, BALTIC, ORIENTAL = 1, 3, 6


def test_valid_trade_executes_atomically(board):
    g = new_game(board)
    own(g.state, 0, MED)
    own(g.state, 1, BALTIC)
    g.state.players[0].cash = 500
    g.state.players[1].cash = 500
    give = TradeBundle(cash=100, properties=(MED,))
    receive = TradeBundle(properties=(BALTIC,))
    assert validate_trade(g.state, 0, 1, give, receive) is None
    execute_trade(g.state, 0, 1, give, receive)
    assert g.state.owner_of(MED) == 1
    assert g.state.owner_of(BALTIC) == 0
    assert g.state.players[0].cash == 400
    assert g.state.players[1].cash == 600


def test_cannot_trade_unowned_property(board):
    g = new_game(board)
    own(g.state, 1, BALTIC)
    give = TradeBundle(properties=(MED,))  # player 0 does not own MED
    receive = TradeBundle(properties=(BALTIC,))
    assert validate_trade(g.state, 0, 1, give, receive) is RejectCode.NOT_OWNER


def test_cannot_trade_developed_property(board):
    g = new_game(board)
    own(g.state, 0, MED, BALTIC)
    g.state.properties[MED].houses = 1
    give = TradeBundle(properties=(BALTIC,))  # sibling MED is developed
    receive = TradeBundle(cash=10)
    assert validate_trade(g.state, 0, 1, give, receive) is RejectCode.TRADE_ASSET_DEVELOPED


def test_goojf_and_cash_transfer(board):
    g = new_game(board)
    g.state.players[0].goojf_chance = 1
    g.state.players[0].cash = 500
    g.state.players[1].cash = 500
    give = TradeBundle(goojf_chance=1)
    receive = TradeBundle(cash=50)
    assert validate_trade(g.state, 0, 1, give, receive) is None
    execute_trade(g.state, 0, 1, give, receive)
    assert g.state.players[0].goojf_chance == 0
    assert g.state.players[1].goojf_chance == 1
    assert g.state.players[0].cash == 550
    assert g.state.players[1].cash == 450


def test_self_trade_rejected(board):
    g = new_game(board)
    own(g.state, 0, MED)
    assert (
        validate_trade(g.state, 0, 0, TradeBundle(properties=(MED,)), TradeBundle(cash=1))
        is RejectCode.SELF_TRADE
    )


def test_empty_trade_rejected(board):
    g = new_game(board)
    assert validate_trade(g.state, 0, 1, TradeBundle(), TradeBundle()) is RejectCode.ILLEGAL_TRADE


def test_property_on_both_sides_malformed(board):
    g = new_game(board)
    own(g.state, 0, MED)
    own(g.state, 1, BALTIC)
    give = TradeBundle(properties=(MED,))
    receive = TradeBundle(properties=(MED, BALTIC))  # MED listed twice
    assert validate_trade(g.state, 0, 1, give, receive) is RejectCode.MALFORMED
