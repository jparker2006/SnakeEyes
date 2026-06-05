"""Load and validate ``snake_eyes_board.json`` into the frozen static model.

The JSON is the immutable source of truth. We never mutate it and never hardcode
board/card/rule values; we only read it and derive convenience indexes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from snake_eyes.data.static_model import (
    AdvanceTo,
    AdvanceToNearest,
    BoardData,
    CardDef,
    Collect,
    CollectFromEach,
    Effect,
    GetOutOfJailFree,
    GoToJail,
    HouseRules,
    Meta,
    MoveRelative,
    Pay,
    PayEach,
    Repairs,
    Square,
    SquareType,
)

# Canonical location of the board file: the project root (the folder that holds
# this package). Kept as a single untouched copy to honour "immutable source of
# truth" — we resolve to it rather than duplicating it.
DEFAULT_BOARD_PATH = Path(__file__).resolve().parents[2] / "snake_eyes_board.json"


def _parse_effect(raw: dict[str, Any]) -> Effect:
    kind = raw["type"]
    match kind:
        case "advance_to":
            return AdvanceTo(kind=kind, target=raw["target"], collect_go=raw["collect_go"])
        case "advance_to_nearest":
            return AdvanceToNearest(
                kind=kind,
                group=raw["group"],
                pay_multiplier=raw.get("pay_multiplier"),
                pay_dice_multiplier=raw.get("pay_dice_multiplier"),
            )
        case "collect":
            return Collect(kind=kind, amount=raw["amount"])
        case "pay":
            return Pay(kind=kind, amount=raw["amount"])
        case "pay_each":
            return PayEach(kind=kind, amount=raw["amount"])
        case "collect_from_each":
            return CollectFromEach(kind=kind, amount=raw["amount"])
        case "get_out_of_jail_free":
            return GetOutOfJailFree(kind=kind)
        case "go_to_jail":
            return GoToJail(kind=kind)
        case "move_relative":
            return MoveRelative(kind=kind, spaces=raw["spaces"])
        case "repairs":
            return Repairs(kind=kind, per_house=raw["per_house"], per_hotel=raw["per_hotel"])
        case _:
            raise ValueError(f"unknown card effect type: {kind!r}")


def _parse_square(raw: dict[str, Any]) -> Square:
    return Square(
        index=raw["index"],
        name=raw["name"],
        type=SquareType(raw["type"]),
        color=raw.get("color"),
        price=raw.get("price"),
        rent=tuple(raw["rent"]) if "rent" in raw else None,
        rent_dice_multiplier=(
            tuple(raw["rent_dice_multiplier"]) if "rent_dice_multiplier" in raw else None
        ),
        house_cost=raw.get("house_cost"),
        mortgage=raw.get("mortgage"),
        amount=raw.get("amount"),
    )


def _parse_cards(raw_list: list[dict[str, Any]], deck: str) -> tuple[CardDef, ...]:
    return tuple(
        CardDef(id=c["id"], deck=deck, text=c["text"], effect=_parse_effect(c["effect"]))
        for c in raw_list
    )


def _derive_indexes(
    squares: tuple[Square, ...],
) -> tuple[dict[str, tuple[int, ...]], tuple[int, ...], tuple[int, ...]]:
    color_groups: dict[str, list[int]] = {}
    railroads: list[int] = []
    utilities: list[int] = []
    for sq in squares:
        if sq.type is SquareType.PROPERTY:
            assert sq.color is not None
            color_groups.setdefault(sq.color, []).append(sq.index)
        elif sq.type is SquareType.RAILROAD:
            railroads.append(sq.index)
        elif sq.type is SquareType.UTILITY:
            utilities.append(sq.index)
    frozen_groups = {color: tuple(idxs) for color, idxs in color_groups.items()}
    return frozen_groups, tuple(railroads), tuple(utilities)


def _assert_integer_money(squares: tuple[Square, ...]) -> None:
    """Guard the no-float invariant for house sell-back.

    Houses sell back to the bank at house_cost / 2, so every house cost must be
    even. (Mortgage-lift interest is 10% rounded up to the nearest dollar, which
    is always integer by construction — see ``rules.mortgage.unmortgage_cost`` —
    so it needs no guard here.) If a future board edit breaks integer-safety,
    fail loudly rather than silently introduce float drift.
    """
    for sq in squares:
        if sq.house_cost is not None and sq.house_cost % 2 != 0:
            raise ValueError(
                f"square {sq.index} ({sq.name}): house_cost {sq.house_cost} / 2 is not integer"
            )


def load_board(path: str | Path | None = None) -> BoardData:
    """Parse the board JSON into the frozen :class:`BoardData` model."""
    board_path = Path(path) if path is not None else DEFAULT_BOARD_PATH
    raw = json.loads(board_path.read_text())

    meta_raw = raw["meta"]
    hr_raw = meta_raw["house_rules"]
    meta = Meta(
        name=meta_raw["name"],
        edition=meta_raw["edition"],
        players=meta_raw["players"],
        starting_cash=meta_raw["starting_cash"],
        go_salary=meta_raw["go_salary"],
        jail_fine=meta_raw["jail_fine"],
        max_jail_turns=meta_raw["max_jail_turns"],
    )
    house_rules = HouseRules(
        auctions=hr_raw["auctions"],
        free_parking_pot=hr_raw["free_parking_pot"],
        even_build_required=hr_raw["even_build_required"],
        house_limit=hr_raw["house_limit"],
        hotel_limit=hr_raw["hotel_limit"],
        monopoly_doubles_unimproved_rent=hr_raw["monopoly_doubles_unimproved_rent"],
        max_rounds_backstop=hr_raw["max_rounds_backstop"],
    )

    squares = tuple(_parse_square(s) for s in raw["board"])
    _validate_squares(squares)
    _assert_integer_money(squares)

    chance = _parse_cards(raw["chance"], "chance")
    community_chest = _parse_cards(raw["community_chest"], "community_chest")
    _validate_decks(chance, community_chest)

    color_groups, railroads, utilities = _derive_indexes(squares)

    return BoardData(
        meta=meta,
        house_rules=house_rules,
        squares=squares,
        chance=chance,
        community_chest=community_chest,
        color_groups=color_groups,
        railroads=railroads,
        utilities=utilities,
    )


def _validate_squares(squares: tuple[Square, ...]) -> None:
    if len(squares) != 40:
        raise ValueError(f"expected 40 board squares, got {len(squares)}")
    for i, sq in enumerate(squares):
        if sq.index != i:
            raise ValueError(f"square at position {i} has index {sq.index}")
        if sq.type is SquareType.PROPERTY and (sq.rent is None or len(sq.rent) != 6):
            raise ValueError(f"property {sq.name} must have a 6-slot rent array")
        if sq.type is SquareType.RAILROAD and (sq.rent is None or len(sq.rent) != 4):
            raise ValueError(f"railroad {sq.name} must have a 4-slot rent array")


def _validate_decks(chance: tuple[CardDef, ...], cc: tuple[CardDef, ...]) -> None:
    if len(chance) != 16:
        raise ValueError(f"expected 16 Chance cards, got {len(chance)}")
    if len(cc) != 16:
        raise ValueError(f"expected 16 Community Chest cards, got {len(cc)}")
    ids = [c.id for c in chance] + [c.id for c in cc]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate card ids across decks")
