"""Shared test fixtures and helpers for the Snake Eyes engine."""

from __future__ import annotations

from collections.abc import Iterable

import pytest
from snake_eyes.agents.view import PlayerView
from snake_eyes.data.loader import load_board
from snake_eyes.data.static_model import BoardData
from snake_eyes.engine.actions import (
    Action,
    BuyProperty,
    DeclareBankruptcy,
    DeclineProperty,
    EndTurn,
    MortgageProperty,
    RejectTrade,
    RollDice,
    RollForJail,
    SellHouse,
)
from snake_eyes.engine.game import Game
from snake_eyes.engine.phases import TurnPhase
from snake_eyes.engine.rules import building
from snake_eyes.engine.state import GameState


@pytest.fixture(scope="session")
def board() -> BoardData:
    return load_board()


class PassiveAgent:
    """Never acts proactively: declines buys, rolls, ends turn, never trades.

    Under forced liquidation it mortgages/sells what it can, else goes bankrupt.
    """

    def __init__(self, name: str = "P") -> None:
        self.name = name

    def choose_action(self, view: PlayerView) -> Action:
        pid = view.actor_id
        phase = view.phase
        if phase is TurnPhase.JAIL_DECISION:
            return RollForJail(player_id=pid)
        if phase is TurnPhase.PRE_ROLL:
            return RollDice(player_id=pid)
        if phase is TurnPhase.BUY_DECISION:
            return DeclineProperty(player_id=pid, index=view.pending_buy_index)
        if phase is TurnPhase.TRADE_RESPONSE:
            return RejectTrade(player_id=pid)
        if phase is TurnPhase.RESOLVE_DEBT:
            return _liquidate(view)
        return EndTurn(player_id=pid)


class BuyerAgent(PassiveAgent):
    """Buys any property it is offered (if affordable); otherwise passive."""

    def choose_action(self, view: PlayerView) -> Action:
        if view.phase is TurnPhase.BUY_DECISION:
            index = view.pending_buy_index
            assert index is not None
            price = view.board.square(index).price
            if price is not None and view.me.cash >= price:
                return BuyProperty(player_id=view.actor_id, index=index)
        return super().choose_action(view)


def _liquidate(view: PlayerView) -> Action:
    pid = view.actor_id
    state = view.state
    mortgageable = [
        i
        for i in view.my_properties()
        if not state.properties[i].mortgaged
        and all(not state.properties[j].is_developed for j in state.board.group_for(i))
    ]
    if mortgageable:
        return MortgageProperty(player_id=pid, index=mortgageable[0])
    sellable = [
        i
        for i in view.my_properties()
        if building.sell_legality(state, pid, i, forced=True) is None
    ]
    if sellable:
        return SellHouse(player_id=pid, index=sellable[0])
    return DeclareBankruptcy(player_id=pid)


def new_game(board: BoardData, seed: int = 0, n: int = 4, agent_cls=PassiveAgent) -> Game:
    """A game with a fixed (non-randomised) seat order for predictable tests."""
    game = Game(board, [agent_cls(f"A{i}") for i in range(n)], seed=seed)
    game.state.turn_order = list(range(n))
    game.state.current_turn_idx = 0
    game.state.turn.player_id = 0
    return game


def force_dice(game: Game, rolls: Iterable[tuple[int, int]]) -> None:
    """Make the engine's dice deterministic; falls back to real rolls when drained."""
    queue = list(rolls)
    real_roll = game.state.rng.roll

    def fake_roll() -> tuple[int, int]:
        if queue:
            return queue.pop(0)
        return real_roll()

    game.state.rng.roll = fake_roll  # type: ignore[method-assign]


def own(state: GameState, pid: int, *indices: int) -> None:
    for index in indices:
        state.properties[index].owner_id = pid
