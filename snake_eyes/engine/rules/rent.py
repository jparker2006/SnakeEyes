"""Rent computation for properties, railroads, and utilities.

Pure functions over state. The orchestrator computes the amount here, then routes
the player-to-player payment through ``Game.settle_payment``.
"""

from __future__ import annotations

from snake_eyes.data.static_model import SquareType
from snake_eyes.engine.state import GameState


def owns_full_group(state: GameState, owner_id: int, index: int) -> bool:
    """Does ``owner_id`` own every square in this square's monopoly group?"""
    group = state.board.group_for(index)
    return all(state.properties[i].owner_id == owner_id for i in group)


def count_owned_in_group(state: GameState, owner_id: int, group: tuple[int, ...]) -> int:
    return sum(1 for i in group if state.properties[i].owner_id == owner_id)


def railroad_rent(state: GameState, index: int) -> int:
    """Rent for landing on a railroad: scales with how many the owner holds."""
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.rent is not None and ps.owner_id is not None
    count = count_owned_in_group(state, ps.owner_id, state.board.railroads)
    return sq.rent[count - 1]


def utility_rent(state: GameState, index: int, dice_total: int) -> int:
    """Rent for a utility: dice * 4 (one owned) or dice * 10 (both owned)."""
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.rent_dice_multiplier is not None and ps.owner_id is not None
    count = count_owned_in_group(state, ps.owner_id, state.board.utilities)
    multiplier = sq.rent_dice_multiplier[count - 1]
    return multiplier * dice_total


def property_rent(state: GameState, index: int) -> int:
    """Rent for a colour property, including the unimproved-monopoly doubling."""
    sq = state.board.square(index)
    ps = state.properties[index]
    assert sq.rent is not None and ps.owner_id is not None
    if ps.has_hotel:
        return sq.rent[5]
    if ps.houses > 0:
        return sq.rent[ps.houses]
    # 0 houses: base rent, doubled if the owner holds the full colour set.
    base = sq.rent[0]
    if state.board.house_rules.monopoly_doubles_unimproved_rent and owns_full_group(
        state, ps.owner_id, index
    ):
        return base * 2
    return base


def compute_rent(state: GameState, index: int, dice_total: int) -> int:
    """Rent owed for landing on ``index``. 0 if unowned, mortgaged, or owner-occupied."""
    ps = state.properties.get(index)
    if ps is None or ps.owner_id is None or ps.mortgaged:
        return 0
    sq = state.board.square(index)
    if sq.type is SquareType.PROPERTY:
        return property_rent(state, index)
    if sq.type is SquareType.RAILROAD:
        return railroad_rent(state, index)
    if sq.type is SquareType.UTILITY:
        return utility_rent(state, index, dice_total)
    return 0
