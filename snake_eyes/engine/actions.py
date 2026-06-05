"""The structured action interface — the only way an agent affects the game.

These are the *mechanical* actions (Step 1). Step 2 wraps each turn's chosen
action with table talk, pledges, and private reasoning, but the underlying
mechanics submitted to the engine stay exactly these shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Action:
    """Base action. ``player_id`` is the agent submitting it."""

    player_id: int

    @property
    def type_name(self) -> str:
        return type(self).__name__


# --- Turn flow -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RollDice(Action):
    pass


@dataclass(frozen=True, slots=True)
class EndTurn(Action):
    pass


# --- Property acquisition (post-landing) ---------------------------------------


@dataclass(frozen=True, slots=True)
class BuyProperty(Action):
    index: int


@dataclass(frozen=True, slots=True)
class DeclineProperty(Action):
    index: int


# --- Building ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BuildHouse(Action):
    """Build one house (or a hotel when the property already has 4 houses)."""

    index: int


@dataclass(frozen=True, slots=True)
class SellHouse(Action):
    """Sell one house (or break a hotel back to 4 houses) to the bank at half cost."""

    index: int


# --- Mortgage ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MortgageProperty(Action):
    index: int


@dataclass(frozen=True, slots=True)
class UnmortgageProperty(Action):
    index: int


# --- Jail ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PayJailFine(Action):
    pass


@dataclass(frozen=True, slots=True)
class UseGetOutOfJailFree(Action):
    pass


@dataclass(frozen=True, slots=True)
class RollForJail(Action):
    """Attempt to roll doubles to leave jail."""

    pass


# --- Trade (atomic, engine-enforced) -------------------------------------------


@dataclass(frozen=True, slots=True)
class TradeBundle:
    cash: int = 0
    properties: tuple[int, ...] = ()
    goojf_chance: int = 0
    goojf_cc: int = 0

    def is_empty(self) -> bool:
        return (
            self.cash == 0 and not self.properties and self.goojf_chance == 0 and self.goojf_cc == 0
        )


@dataclass(frozen=True, slots=True)
class ProposeTrade(Action):
    to_player: int = -1
    give: TradeBundle = field(default_factory=TradeBundle)
    receive: TradeBundle = field(default_factory=TradeBundle)


@dataclass(frozen=True, slots=True)
class AcceptTrade(Action):
    pass


@dataclass(frozen=True, slots=True)
class RejectTrade(Action):
    pass


# --- Forced liquidation terminal -----------------------------------------------


@dataclass(frozen=True, slots=True)
class DeclareBankruptcy(Action):
    creditor_id: int | None = None
