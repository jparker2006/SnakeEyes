"""Bankruptcy estate resolution (pure asset transfers).

Two paths, decided by who is owed:
  * to the BANK (or pot): no auction. Buildings go back to the bank, the
    debtor's cash returns to the bank, and the properties return UNOWNED
    (buyable when next landed on).
  * to a PLAYER: the creditor takes the full estate. Buildings are sold to the
    bank at half price with the proceeds handed to the creditor; properties
    transfer (mortgaged ones included), and the creditor pays the bank 10%
    interest immediately on each inherited mortgaged property.

GOOJF cards held by the bankrupt are returned to the bottom of their deck in
both paths.
"""

from __future__ import annotations

from snake_eyes.engine.events import EventType
from snake_eyes.engine.rules.mortgage import unmortgage_cost
from snake_eyes.engine.state import GameState


def _refund_per_building(house_cost: int) -> int:
    return house_cost // 2


def _liquidate_buildings(state: GameState, debtor_id: int) -> int:
    """Remove all of the debtor's buildings, restore bank supply, return refund."""
    refund = 0
    for index in state.properties_owned_by(debtor_id):
        ps = state.properties[index]
        sq = state.board.square(index)
        if sq.house_cost is None:
            continue
        if ps.has_hotel:
            refund += 5 * _refund_per_building(sq.house_cost)
            state.bank.hotels_remaining += 1
            ps.has_hotel = False
        elif ps.houses > 0:
            refund += ps.houses * _refund_per_building(sq.house_cost)
            state.bank.houses_remaining += ps.houses
            ps.houses = 0
    return refund


def _return_goojf_to_decks(state: GameState, debtor_id: int) -> None:
    p = state.players[debtor_id]
    if p.goojf_chance and state.chance.goojf_card_id is not None:
        state.chance.return_to_bottom(state.chance.goojf_card_id)
        p.goojf_chance = 0
    if p.goojf_cc and state.community_chest.goojf_card_id is not None:
        state.community_chest.return_to_bottom(state.community_chest.goojf_card_id)
        p.goojf_cc = 0


def bankrupt_to_bank(state: GameState, debtor_id: int) -> None:
    debtor = state.players[debtor_id]
    _liquidate_buildings(state, debtor_id)
    for index in state.properties_owned_by(debtor_id):
        ps = state.properties[index]
        ps.owner_id = None
        ps.mortgaged = False
        ps.houses = 0
        ps.has_hotel = False
    _return_goojf_to_decks(state, debtor_id)
    surrendered = debtor.cash
    debtor.cash = 0
    debtor.bankrupt = True
    state.emit(
        EventType.BANKRUPT,
        player=debtor_id,
        creditor=None,
        cash_to_bank=surrendered,
    )


def bankrupt_to_player(state: GameState, debtor_id: int, creditor_id: int) -> None:
    debtor = state.players[debtor_id]
    creditor = state.players[creditor_id]
    refund = _liquidate_buildings(state, debtor_id)
    # Cash (incl. building refund) goes to the creditor.
    creditor.cash += debtor.cash + refund
    debtor.cash = 0
    # Transfer properties; charge creditor 10% immediately on mortgaged ones.
    interest_paid = 0
    for index in state.properties_owned_by(debtor_id):
        ps = state.properties[index]
        ps.owner_id = creditor_id
        if ps.mortgaged:
            sq = state.board.square(index)
            assert sq.mortgage is not None
            interest = unmortgage_cost(sq.mortgage) - sq.mortgage
            creditor.cash -= interest
            interest_paid += interest
    # GOOJF cards return to their decks (not transferred).
    _return_goojf_to_decks(state, debtor_id)
    debtor.bankrupt = True
    state.emit(
        EventType.BANKRUPT,
        player=debtor_id,
        creditor=creditor_id,
        mortgage_interest_paid=interest_paid,
    )
