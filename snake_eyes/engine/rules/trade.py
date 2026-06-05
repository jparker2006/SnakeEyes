"""Atomic, engine-enforced trades.

A trade is validated as a whole and executed all-or-nothing. Step 1 supports
cash, properties, and Get-Out-of-Jail-Free cards. Promises/pledges are Step 2 and
are deliberately *not* part of the binding swap — that is what makes betrayal
possible later. Trades are built and unit-tested now but off by default in
self-play (bots don't propose them) so games stay simple and reproducible.
"""

from __future__ import annotations

from snake_eyes.engine.actions import TradeBundle
from snake_eyes.engine.events import EventType
from snake_eyes.engine.reject import RejectCode
from snake_eyes.engine.state import GameState


def _group_is_undeveloped(state: GameState, index: int) -> bool:
    return all(not state.properties[i].is_developed for i in state.board.group_for(index))


def _validate_side(state: GameState, owner_id: int, bundle: TradeBundle) -> RejectCode | None:
    if bundle.cash < 0:
        return RejectCode.MALFORMED
    if state.players[owner_id].cash < bundle.cash:
        return RejectCode.INSUFFICIENT_CASH
    for index in bundle.properties:
        ps = state.properties.get(index)
        if ps is None:
            return RejectCode.NOT_OWNABLE
        if ps.owner_id != owner_id:
            return RejectCode.NOT_OWNER
        # No property in a partially built colour group may be traded — that
        # would leave houses on a set without a monopoly.
        if not _group_is_undeveloped(state, index):
            return RejectCode.TRADE_ASSET_DEVELOPED
    if bundle.goojf_chance < 0 or bundle.goojf_cc < 0:
        return RejectCode.MALFORMED
    if state.players[owner_id].goojf_chance < bundle.goojf_chance:
        return RejectCode.NO_GOOJF_CARD
    if state.players[owner_id].goojf_cc < bundle.goojf_cc:
        return RejectCode.NO_GOOJF_CARD
    return None


def validate_trade(
    state: GameState,
    proposer_id: int,
    target_id: int,
    give: TradeBundle,
    receive: TradeBundle,
) -> RejectCode | None:
    if proposer_id == target_id:
        return RejectCode.SELF_TRADE
    if state.players[target_id].bankrupt or state.players[proposer_id].bankrupt:
        return RejectCode.ILLEGAL_TRADE
    if give.is_empty() and receive.is_empty():
        return RejectCode.ILLEGAL_TRADE
    # Properties can't appear on both sides or twice.
    all_props = list(give.properties) + list(receive.properties)
    if len(set(all_props)) != len(all_props):
        return RejectCode.MALFORMED
    if (code := _validate_side(state, proposer_id, give)) is not None:
        return code
    if (code := _validate_side(state, target_id, receive)) is not None:
        return code
    return None


def _move_bundle(state: GameState, from_id: int, to_id: int, bundle: TradeBundle) -> None:
    state.players[from_id].cash -= bundle.cash
    state.players[to_id].cash += bundle.cash
    for index in bundle.properties:
        state.properties[index].owner_id = to_id
    state.players[from_id].goojf_chance -= bundle.goojf_chance
    state.players[to_id].goojf_chance += bundle.goojf_chance
    state.players[from_id].goojf_cc -= bundle.goojf_cc
    state.players[to_id].goojf_cc += bundle.goojf_cc


def execute_trade(
    state: GameState,
    proposer_id: int,
    target_id: int,
    give: TradeBundle,
    receive: TradeBundle,
) -> None:
    """Apply a validated trade atomically (proposer gives ``give``, gets ``receive``)."""
    _move_bundle(state, proposer_id, target_id, give)
    _move_bundle(state, target_id, proposer_id, receive)
    state.emit(
        EventType.TRADE,
        player=proposer_id,
        target=target_id,
        give={
            "cash": give.cash,
            "properties": list(give.properties),
            "goojf_chance": give.goojf_chance,
            "goojf_cc": give.goojf_cc,
        },
        receive={
            "cash": receive.cash,
            "properties": list(receive.properties),
            "goojf_chance": receive.goojf_chance,
            "goojf_cc": receive.goojf_cc,
        },
    )
