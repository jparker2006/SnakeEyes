"""Resolve a drawn Chance / Community Chest card.

This resolver is orchestration-coupled: it drives movement, payments, and jail
through the ``game`` object (typed loosely to avoid an import cycle). The engine
draws the card and, after this resolves, returns it to the bottom of its deck —
except a Get-Out-of-Jail-Free card, which stays out while held.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from snake_eyes.data.static_model import (
    AdvanceTo,
    AdvanceToNearest,
    CardDef,
    Collect,
    CollectFromEach,
    GetOutOfJailFree,
    GoToJail,
    MoveRelative,
    Pay,
    PayEach,
    Repairs,
)
from snake_eyes.engine.events import EventType
from snake_eyes.engine.rules import movement, rent

if TYPE_CHECKING:
    from snake_eyes.engine.game import Game


def resolve_card_effect(game: Game, pid: int, card: CardDef) -> None:
    eff = card.effect
    state = game.state

    if isinstance(eff, AdvanceTo):
        game.move_to(pid, eff.target, collect_go=eff.collect_go)

    elif isinstance(eff, AdvanceToNearest):
        _advance_to_nearest(game, pid, eff)

    elif isinstance(eff, Collect):
        game.collect(pid, eff.amount, reason="card")

    elif isinstance(eff, Pay):
        game.pay_bank_or_pot(pid, eff.amount, reason="card_fine")

    elif isinstance(eff, PayEach):
        for other in state.active_player_ids():
            if other != pid and not state.players[pid].bankrupt:
                game.pay_player(pid, other, eff.amount, reason="card_pay_each")

    elif isinstance(eff, CollectFromEach):
        for other in state.active_player_ids():
            if other != pid and not state.players[other].bankrupt:
                game.pay_player(other, pid, eff.amount, reason="card_collect_each")

    elif isinstance(eff, GetOutOfJailFree):
        game.grant_goojf(pid, card.deck)

    elif isinstance(eff, GoToJail):
        game.send_to_jail(pid)

    elif isinstance(eff, MoveRelative):
        new_pos = movement.move_relative(state.players[pid].position, eff.spaces)
        game.place_token(pid, new_pos, passed_go=False, reason="card_move_relative")
        game.resolve_landing(pid)

    elif isinstance(eff, Repairs):
        amount = _repairs_cost(game, pid, eff)
        game.pay_bank_or_pot(pid, amount, reason="repairs")

    else:  # pragma: no cover - guarded by the loader
        raise ValueError(f"unhandled effect: {eff!r}")


def _advance_to_nearest(game: Game, pid: int, eff: AdvanceToNearest) -> None:
    state = game.state
    group = state.board.railroads if eff.group == "railroad" else state.board.utilities
    target, passed_go = movement.nearest_forward(state.players[pid].position, group)
    game.place_token(pid, target, passed_go=passed_go, reason="card_nearest")

    owner = state.owner_of(target)
    if owner is None:
        game.offer_buy(pid, target)
        return
    if owner == pid:
        return
    if eff.group == "railroad":
        assert eff.pay_multiplier is not None
        amount = eff.pay_multiplier * rent.railroad_rent(state, target)
    else:
        assert eff.pay_dice_multiplier is not None
        d1, d2 = state.rng.roll()
        dice_total = d1 + d2
        state.emit(EventType.DICE_ROLL, player=pid, d1=d1, d2=d2, reason="utility_card")
        amount = eff.pay_dice_multiplier * dice_total
    game.pay_player(pid, owner, amount, reason="card_nearest_rent")


def _repairs_cost(game: Game, pid: int, eff: Repairs) -> int:
    houses = 0
    hotels = 0
    for index in game.state.properties_owned_by(pid):
        ps = game.state.properties[index]
        if ps.has_hotel:
            hotels += 1
        else:
            houses += ps.houses
    return houses * eff.per_house + hotels * eff.per_hotel
