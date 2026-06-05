"""The capped propose/counter/respond negotiation loop in _handle_trade_proposal."""

from __future__ import annotations

from collections.abc import Callable

from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.actions import AcceptTrade, Action, ProposeTrade, TradeBundle
from snake_eyes.engine.events import EventType
from snake_eyes.engine.game import Game
from snake_eyes.engine.state import GameState

from tests.conftest import own

BROWN = 1  # Mediterranean Ave
LIGHT_BLUE = 6  # Oriental Ave


class Fixed:
    """An agent that returns whatever its callable produces (for scripted trades)."""

    def __init__(self, name: str, fn: Callable[[PlayerView], Action]) -> None:
        self.name = name
        self._fn = fn
        self.calls = 0

    def choose_action(self, view: PlayerView) -> Action:
        self.calls += 1
        return self._fn(view)


def _game(board, fns: list[Callable[[PlayerView], Action]]) -> Game:
    game = Game(board, [Fixed(f"A{i}", fns[i]) for i in range(4)], seed=0)
    game.state.turn_order = list(range(4))
    own(game.state, 0, BROWN)
    own(game.state, 1, LIGHT_BLUE)
    return game


def _event_types(state: GameState) -> list[EventType]:
    return [e.type for e in state.event_log]


def _propose_0_for_1(_view: PlayerView) -> Action:
    return ProposeTrade(
        player_id=0,
        to_player=1,
        give=TradeBundle(properties=(BROWN,)),
        receive=TradeBundle(properties=(LIGHT_BLUE,)),
    )


def test_counter_then_accept_executes_final_terms(board):
    # P1 counters: "you also pay me $50"; P0 accepts the counter.
    def p1_counter(_v):
        return ProposeTrade(
            player_id=1,
            to_player=0,
            give=TradeBundle(properties=(LIGHT_BLUE,)),
            receive=TradeBundle(properties=(BROWN,), cash=50),
        )

    game = _game(board, [lambda v: AcceptTrade(player_id=0), p1_counter, _noop, _noop])
    start0 = game.state.players[0].cash
    start1 = game.state.players[1].cash

    game._handle_trade_proposal(0, _propose_0_for_1(game.state))  # noqa: SLF001

    assert game.state.properties[LIGHT_BLUE].owner_id == 0
    assert game.state.properties[BROWN].owner_id == 1
    assert game.state.players[0].cash == start0 - 50
    assert game.state.players[1].cash == start1 + 50
    types = _event_types(game.state)
    assert EventType.TRADE_COUNTER in types
    assert EventType.TRADE in types


def test_endless_counters_hit_cap_and_reject(board):
    # Both sides only ever counter -> the loop stops at MAX_NEGOTIATION_ROUNDS.
    def p0(_v):
        return ProposeTrade(
            player_id=0,
            to_player=1,
            give=TradeBundle(properties=(BROWN,)),
            receive=TradeBundle(properties=(LIGHT_BLUE,)),
        )

    def p1(_v):
        return ProposeTrade(
            player_id=1,
            to_player=0,
            give=TradeBundle(properties=(LIGHT_BLUE,)),
            receive=TradeBundle(properties=(BROWN,)),
        )

    game = _game(board, [p0, p1, _noop, _noop])
    game._handle_trade_proposal(0, _propose_0_for_1(game.state))  # noqa: SLF001

    types = _event_types(game.state)
    assert EventType.TRADE not in types
    assert EventType.TRADE_REJECTED in types
    # Ownership unchanged.
    assert game.state.properties[BROWN].owner_id == 0
    assert game.state.properties[LIGHT_BLUE].owner_id == 1


def test_counter_to_wrong_player_is_rejected(board):
    # A counter must go back to the proposer; one aimed elsewhere is treated as reject.
    def p1_misdirected(_v):
        return ProposeTrade(
            player_id=1,
            to_player=2,  # not the proposer (0)
            give=TradeBundle(cash=10),
            receive=TradeBundle(),
        )

    game = _game(board, [_noop, p1_misdirected, _noop, _noop])
    game._handle_trade_proposal(0, _propose_0_for_1(game.state))  # noqa: SLF001

    types = _event_types(game.state)
    assert EventType.TRADE not in types
    assert EventType.TRADE_REJECTED in types
    assert game.state.properties[BROWN].owner_id == 0
    assert game.state.properties[LIGHT_BLUE].owner_id == 1


def _noop(view: PlayerView) -> Action:
    # Unused seats; never actually solicited in these scenarios.
    from snake_eyes.engine.actions import EndTurn

    return EndTurn(player_id=view.actor_id)
