"""Building houses and hotels: even-build / even-sell and hard supply scarcity.

House/hotel supply (32/12) is a real constraint enforced first-come by turn order
(no auction). Cash affordability is checked by the validator; these helpers cover
ownership, monopoly, even-build/sell, and supply.
"""

from __future__ import annotations

from snake_eyes.engine.events import EventType
from snake_eyes.engine.reject import RejectCode
from snake_eyes.engine.state import GameState, PropertyState

HOTEL_LEVEL = 5


def level(ps: PropertyState) -> int:
    """Development level: 0-4 houses, or 5 for a hotel."""
    return HOTEL_LEVEL if ps.has_hotel else ps.houses


def _group_levels(state: GameState, index: int) -> list[int]:
    group = state.board.group_for(index)
    return [level(state.properties[i]) for i in group]


def build_legality(state: GameState, pid: int, index: int) -> RejectCode | None:
    """Return a reject code if building one house/hotel on ``index`` is illegal."""
    sq = state.board.square(index)
    if not sq.is_ownable or sq.house_cost is None:
        return RejectCode.NOT_OWNABLE
    ps = state.properties[index]
    if ps.owner_id != pid:
        return RejectCode.NOT_OWNER
    # Must own the full colour set, none of it mortgaged.
    group = state.board.group_for(index)
    if any(state.properties[i].owner_id != pid for i in group):
        return RejectCode.NO_MONOPOLY
    if any(state.properties[i].mortgaged for i in group):
        return RejectCode.MORTGAGED_SET_MEMBER
    if ps.has_hotel:
        return RejectCode.ALREADY_HOTEL
    # Even build: this property must be at the least-developed level in the set.
    if level(ps) != min(_group_levels(state, index)):
        return RejectCode.EVEN_BUILD_VIOLATION
    # Supply: building the 5th increment is a hotel; otherwise a house.
    if ps.houses == 4:
        if state.bank.hotels_remaining < 1:
            return RejectCode.NO_HOTELS_AVAILABLE
    else:
        if state.bank.houses_remaining < 1:
            return RejectCode.NO_HOUSES_AVAILABLE
    return None


def execute_build(state: GameState, index: int) -> None:
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.house_cost is not None and ps.owner_id is not None
    if ps.houses == 4:
        # Convert four houses to a hotel: return the houses, take a hotel.
        ps.has_hotel = True
        ps.houses = 0
        state.bank.houses_remaining += 4
        state.bank.hotels_remaining -= 1
        kind = "hotel"
    else:
        ps.houses += 1
        state.bank.houses_remaining -= 1
        kind = "house"
    state.players[ps.owner_id].cash -= sq.house_cost
    state.emit(
        EventType.BUILD,
        player=ps.owner_id,
        index=index,
        kind=kind,
        cost=sq.house_cost,
        houses=ps.houses,
        has_hotel=ps.has_hotel,
    )


def sell_legality(state: GameState, pid: int, index: int, forced: bool) -> RejectCode | None:
    """Return a reject code if selling one building from ``index`` is illegal.

    ``forced`` (RESOLVE_DEBT) relaxes the hotel-break house-supply requirement.
    """
    sq = state.board.square(index)
    if not sq.is_ownable or sq.house_cost is None:
        return RejectCode.NOT_OWNABLE
    ps = state.properties[index]
    if ps.owner_id != pid:
        return RejectCode.NOT_OWNER
    if not ps.is_developed:
        return RejectCode.NO_BUILDINGS
    # Even sell: can only remove from the most-developed property in the set.
    if level(ps) != max(_group_levels(state, index)):
        return RejectCode.EVEN_SELL_VIOLATION
    # Breaking a hotel normally needs 4 houses available to place; under forced
    # liquidation the hotel may be sold straight to the bank instead.
    if ps.has_hotel and not forced and state.bank.houses_remaining < 4:
        return RejectCode.NO_HOUSES_AVAILABLE
    return None


def execute_sell(state: GameState, index: int, forced: bool) -> None:
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.house_cost is not None and ps.owner_id is not None
    proceeds = sq.house_cost // 2
    if ps.has_hotel:
        if state.bank.houses_remaining >= 4:
            ps.has_hotel = False
            ps.houses = 4
            state.bank.houses_remaining -= 4
            state.bank.hotels_remaining += 1
            kind = "hotel_to_houses"
        else:
            # Forced liquidation under scarcity: hotel sold straight to bank.
            ps.has_hotel = False
            ps.houses = 0
            state.bank.hotels_remaining += 1
            kind = "hotel_to_bank"
    else:
        ps.houses -= 1
        state.bank.houses_remaining += 1
        kind = "house"
    state.players[ps.owner_id].cash += proceeds
    state.emit(
        EventType.SELL_BUILDING,
        player=ps.owner_id,
        index=index,
        kind=kind,
        proceeds=proceeds,
        houses=ps.houses,
        has_hotel=ps.has_hotel,
        forced=forced,
    )
