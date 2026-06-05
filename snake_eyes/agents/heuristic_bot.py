"""A simple rule-based bot — the "good-play yardstick".

Deterministic given the view (no internal RNG), so self-play reproduces exactly.
In Step 3 this same policy doubles as the ruler for flagging fleeced/lopsided
trades. It is intentionally conservative, not optimal: buy with a cash buffer,
build evenly up to three houses, leave jail when it owns a monopoly, and only
mortgage/sell under forced liquidation.
"""

from __future__ import annotations

from snake_eyes.agents.random_bot import _raise_cash_or_bankrupt
from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.actions import (
    AcceptTrade,
    Action,
    BuildHouse,
    BuyProperty,
    DeclineProperty,
    EndTurn,
    PayJailFine,
    RejectTrade,
    RollDice,
    RollForJail,
    UseGetOutOfJailFree,
)
from snake_eyes.engine.phases import TurnPhase
from snake_eyes.engine.rules import building
from snake_eyes.engine.rules.networth import property_book_value

CASH_BUFFER = 200
HOUSE_CAP = 3  # build up to three houses per property, no hotels (conservative ruler)


class HeuristicBot:
    def __init__(self, name: str) -> None:
        self.name = name

    def choose_action(self, view: PlayerView) -> Action:
        phase = view.phase
        if phase is TurnPhase.JAIL_DECISION:
            return self._jail(view)
        if phase is TurnPhase.PRE_ROLL:
            return RollDice(player_id=view.actor_id)
        if phase is TurnPhase.BUY_DECISION:
            return self._buy(view)
        if phase is TurnPhase.POST_ROLL:
            return self._post_roll(view)
        if phase is TurnPhase.TRADE_RESPONSE:
            return self._trade_response(view)
        if phase is TurnPhase.RESOLVE_DEBT:
            return _raise_cash_or_bankrupt(view, prefer_low_value=True)
        return EndTurn(player_id=view.actor_id)

    def _jail(self, view: PlayerView) -> Action:
        pid = view.actor_id
        if view.me.total_goojf > 0:
            return UseGetOutOfJailFree(player_id=pid)
        owns_monopoly = self._owns_any_monopoly(view)
        if owns_monopoly and view.me.cash >= view.board.meta.jail_fine + CASH_BUFFER:
            return PayJailFine(player_id=pid)
        return RollForJail(player_id=pid)

    def _buy(self, view: PlayerView) -> Action:
        pid = view.actor_id
        index = view.pending_buy_index
        assert index is not None
        price = view.board.square(index).price
        assert price is not None
        if view.me.cash < price:
            return DeclineProperty(player_id=pid, index=index)
        completes = self._would_complete_monopoly(view, index)
        if completes or view.me.cash - price >= CASH_BUFFER:
            return BuyProperty(player_id=pid, index=index)
        return DeclineProperty(player_id=pid, index=index)

    def _post_roll(self, view: PlayerView) -> Action:
        pid = view.actor_id
        build = self._best_build(view)
        if build is not None:
            return build
        return EndTurn(player_id=pid)

    def _best_build(self, view: PlayerView) -> Action | None:
        pid = view.actor_id
        state = view.state
        candidates = []
        for i in view.my_properties():
            ps = state.properties[i]
            sq = state.board.square(i)
            if sq.house_cost is None or ps.has_hotel or ps.houses >= HOUSE_CAP:
                continue
            if building.build_legality(state, pid, i) is not None:
                continue
            if view.me.cash - sq.house_cost < CASH_BUFFER:
                continue
            candidates.append(i)
        if not candidates:
            return None
        # Prefer the most valuable colour set (highest house cost), then lowest index.
        candidates.sort(key=lambda i: (-(state.board.square(i).house_cost or 0), i))
        return BuildHouse(player_id=pid, index=candidates[0])

    def _trade_response(self, view: PlayerView) -> Action:
        pid = view.actor_id
        trade = view.pending_trade
        assert trade is not None
        state = view.state
        # EV by book value: value received minus value given. (No proposals occur
        # in Step 1 self-play; this keeps the policy well-defined for Step 2.)
        gain = trade.receive.cash + sum(
            property_book_value(state, i) for i in trade.receive.properties
        )
        cost = trade.give.cash + sum(property_book_value(state, i) for i in trade.give.properties)
        if gain - cost >= 0:
            return AcceptTrade(player_id=pid)
        return RejectTrade(player_id=pid)

    # --- helpers ---
    def _owns_any_monopoly(self, view: PlayerView) -> bool:
        state = view.state
        seen: set[str] = set()
        for i in view.my_properties():
            sq = state.board.square(i)
            if sq.color is None or sq.color in seen:
                continue
            seen.add(sq.color)
            group = state.board.color_groups[sq.color]
            if all(state.properties[j].owner_id == view.actor_id for j in group):
                return True
        return False

    def _would_complete_monopoly(self, view: PlayerView, index: int) -> bool:
        state = view.state
        sq = state.board.square(index)
        if sq.color is None:
            return False
        group = state.board.color_groups[sq.color]
        return all(state.properties[j].owner_id == view.actor_id for j in group if j != index)
