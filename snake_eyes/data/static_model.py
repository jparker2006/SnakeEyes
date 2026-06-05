"""Frozen static model of the board, decks, and house rules.

Everything here is loaded once from ``snake_eyes_board.json`` and is immutable for
the life of the process. The engine never mutates these objects; all runtime state
lives in :mod:`snake_eyes.engine.state`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SquareType(StrEnum):
    GO = "go"
    PROPERTY = "property"
    RAILROAD = "railroad"
    UTILITY = "utility"
    TAX = "tax"
    CHANCE = "chance"
    COMMUNITY_CHEST = "community_chest"
    JAIL = "jail"
    FREE_PARKING = "free_parking"
    GO_TO_JAIL = "go_to_jail"


# Ownable square types (have an owner, a price, and can be traded).
OWNABLE_TYPES: frozenset[SquareType] = frozenset(
    {SquareType.PROPERTY, SquareType.RAILROAD, SquareType.UTILITY}
)


@dataclass(frozen=True, slots=True)
class Square:
    index: int
    name: str
    type: SquareType
    color: str | None = None
    price: int | None = None
    # Property: [base, 1h, 2h, 3h, 4h, hotel]; railroad: [1rr, 2rr, 3rr, 4rr].
    rent: tuple[int, ...] | None = None
    # Utility: (4, 10) -> multiply dice by 4 (one utility) or 10 (both).
    rent_dice_multiplier: tuple[int, ...] | None = None
    house_cost: int | None = None
    mortgage: int | None = None
    amount: int | None = None  # tax squares: the fixed amount owed

    @property
    def is_ownable(self) -> bool:
        return self.type in OWNABLE_TYPES


# --- Card effects (discriminated frozen union) ---------------------------------


@dataclass(frozen=True, slots=True)
class Effect:
    """Base class for all card effects. ``kind`` mirrors the JSON ``effect.type``."""

    kind: str


@dataclass(frozen=True, slots=True)
class AdvanceTo(Effect):
    target: int
    collect_go: bool


@dataclass(frozen=True, slots=True)
class AdvanceToNearest(Effect):
    group: str  # "railroad" | "utility"
    pay_multiplier: int | None = None  # railroad: pay this * normal rent
    pay_dice_multiplier: int | None = None  # utility: pay this * a fresh dice roll


@dataclass(frozen=True, slots=True)
class Collect(Effect):
    amount: int


@dataclass(frozen=True, slots=True)
class Pay(Effect):
    """Pay the bank. Under the Free Parking house rule this feeds the center pot."""

    amount: int


@dataclass(frozen=True, slots=True)
class PayEach(Effect):
    """Pay every other player ``amount`` (player-to-player; never feeds the pot)."""

    amount: int


@dataclass(frozen=True, slots=True)
class CollectFromEach(Effect):
    """Collect ``amount`` from every other player (player-to-player)."""

    amount: int


@dataclass(frozen=True, slots=True)
class GetOutOfJailFree(Effect):
    pass


@dataclass(frozen=True, slots=True)
class GoToJail(Effect):
    pass


@dataclass(frozen=True, slots=True)
class MoveRelative(Effect):
    spaces: int


@dataclass(frozen=True, slots=True)
class Repairs(Effect):
    """Per-building assessment. Bank-bound, so it feeds the pot."""

    per_house: int
    per_hotel: int


@dataclass(frozen=True, slots=True)
class CardDef:
    id: str
    deck: str  # "chance" | "community_chest"
    text: str
    effect: Effect


# --- House rules / meta --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HouseRules:
    auctions: bool
    free_parking_pot: bool
    even_build_required: bool
    house_limit: int
    hotel_limit: int
    monopoly_doubles_unimproved_rent: bool
    max_rounds_backstop: int


@dataclass(frozen=True, slots=True)
class Meta:
    name: str
    edition: str
    players: int
    starting_cash: int
    go_salary: int
    jail_fine: int
    max_jail_turns: int


@dataclass(frozen=True, slots=True)
class BoardData:
    meta: Meta
    house_rules: HouseRules
    squares: tuple[Square, ...]
    chance: tuple[CardDef, ...]
    community_chest: tuple[CardDef, ...]
    # Derived at load time (never hardcoded):
    color_groups: dict[str, tuple[int, ...]]
    railroads: tuple[int, ...]
    utilities: tuple[int, ...]

    def square(self, index: int) -> Square:
        return self.squares[index]

    def group_for(self, index: int) -> tuple[int, ...]:
        """Return the sibling indices that make up this square's monopoly group.

        Colour for properties, the railroad set for railroads, the utility set for
        utilities. Raises for non-ownable squares.
        """
        sq = self.squares[index]
        if sq.type is SquareType.PROPERTY:
            assert sq.color is not None
            return self.color_groups[sq.color]
        if sq.type is SquareType.RAILROAD:
            return self.railroads
        if sq.type is SquareType.UTILITY:
            return self.utilities
        raise ValueError(f"square {index} ({sq.name}) is not ownable")
