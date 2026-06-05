"""Rejection codes shared by the validator and the rule resolvers.

Kept in its own module so both ``validation`` and ``rules.*`` can import the codes
without a circular dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RejectCode(StrEnum):
    NOT_YOUR_TURN = "not_your_turn"
    WRONG_PHASE = "wrong_phase"
    MALFORMED = "malformed"
    INSUFFICIENT_CASH = "insufficient_cash"
    NOT_OWNER = "not_owner"
    NOT_OWNABLE = "not_ownable"
    ALREADY_OWNED = "already_owned"
    WRONG_PROPERTY = "wrong_property"  # buy/decline targeting the wrong square
    PROPERTY_MORTGAGED = "property_mortgaged"
    ALREADY_MORTGAGED = "already_mortgaged"
    NOT_MORTGAGED = "not_mortgaged"
    HAS_BUILDINGS_CANT_MORTGAGE = "has_buildings_cant_mortgage"
    NO_MONOPOLY = "no_monopoly"
    MORTGAGED_SET_MEMBER = "mortgaged_set_member"
    EVEN_BUILD_VIOLATION = "even_build_violation"
    EVEN_SELL_VIOLATION = "even_sell_violation"
    ALREADY_HOTEL = "already_hotel"
    NO_BUILDINGS = "no_buildings"
    NO_HOUSES_AVAILABLE = "no_houses_available"
    NO_HOTELS_AVAILABLE = "no_hotels_available"
    NOT_IN_JAIL = "not_in_jail"
    NO_GOOJF_CARD = "no_goojf_card"
    ILLEGAL_TRADE = "illegal_trade"
    SELF_TRADE = "self_trade"
    TRADE_ASSET_DEVELOPED = "trade_asset_developed"
    NOT_BANKRUPT = "not_bankrupt"


@dataclass(frozen=True, slots=True)
class Reject:
    code: RejectCode
    message: str


@dataclass(frozen=True, slots=True)
class Ok:
    pass


ValidationResult = Ok | Reject
