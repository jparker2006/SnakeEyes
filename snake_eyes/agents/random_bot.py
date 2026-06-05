"""A uniform-ish legal bot, used to fuzz the engine and validate termination.

Deterministic given its construction seed and the (deterministic) order in which
the engine solicits it. It only chooses legal actions, so games stay meaningful;
the referee's reject/retry path is exercised separately by scripted tests.
"""

from __future__ import annotations

import random

from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.actions import (
    Action,
    BuyProperty,
    DeclareBankruptcy,
    DeclineProperty,
    EndTurn,
    MortgageProperty,
    PayJailFine,
    RejectTrade,
    RollDice,
    RollForJail,
    SellHouse,
    UseGetOutOfJailFree,
)
from snake_eyes.engine.phases import TurnPhase
from snake_eyes.engine.rules import building


class RandomBot:
    def __init__(self, name: str, seed: int) -> None:
        self.name = name
        self._rng = random.Random(seed)

    def choose_action(self, view: PlayerView) -> Action:
        pid = view.actor_id
        phase = view.phase
        if phase is TurnPhase.JAIL_DECISION:
            return self._jail(view)
        if phase is TurnPhase.PRE_ROLL:
            return RollDice(player_id=pid)
        if phase is TurnPhase.BUY_DECISION:
            return self._buy(view)
        if phase is TurnPhase.TRADE_RESPONSE:
            return RejectTrade(player_id=pid)
        if phase is TurnPhase.RESOLVE_DEBT:
            return self._raise_cash_or_bankrupt(view)
        return EndTurn(player_id=pid)

    def _jail(self, view: PlayerView) -> Action:
        pid = view.actor_id
        options: list[Action] = [RollForJail(player_id=pid)]
        if view.me.total_goojf > 0:
            options.append(UseGetOutOfJailFree(player_id=pid))
        if view.me.cash >= view.board.meta.jail_fine:
            options.append(PayJailFine(player_id=pid))
        return self._rng.choice(options)

    def _buy(self, view: PlayerView) -> Action:
        pid = view.actor_id
        index = view.pending_buy_index
        assert index is not None
        price = view.board.square(index).price
        assert price is not None
        if view.me.cash >= price and self._rng.random() < 0.8:
            return BuyProperty(player_id=pid, index=index)
        return DeclineProperty(player_id=pid, index=index)

    def _raise_cash_or_bankrupt(self, view: PlayerView) -> Action:
        return _raise_cash_or_bankrupt(view, prefer_low_value=False)


def _raise_cash_or_bankrupt(view: PlayerView, prefer_low_value: bool) -> Action:
    """Shared forced-liquidation policy: mortgage, else sell buildings, else bankrupt."""
    pid = view.actor_id
    state = view.state
    # 1. Mortgage an undeveloped, unmortgaged property.
    mortgageable = [
        i
        for i in view.my_properties()
        if not state.properties[i].mortgaged
        and all(not state.properties[j].is_developed for j in state.board.group_for(i))
    ]
    if mortgageable:
        if prefer_low_value:
            mortgageable.sort(key=lambda i: state.board.square(i).mortgage or 0)
        return MortgageProperty(player_id=pid, index=mortgageable[0])
    # 2. Sell a building (forced rules apply in RESOLVE_DEBT).
    sellable = [
        i
        for i in view.my_properties()
        if building.sell_legality(state, pid, i, forced=True) is None
    ]
    if sellable:
        sellable.sort(key=lambda i: building.level(state.properties[i]), reverse=True)
        return SellHouse(player_id=pid, index=sellable[0])
    # 3. Nothing left to raise — bankrupt.
    return DeclareBankruptcy(player_id=pid)
