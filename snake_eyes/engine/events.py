"""Structured, append-only event records.

Every state change the engine makes emits an :class:`Event`. In Step 1 these
power the determinism replay hash and the self-play summary; in Step 3 they
become the JSONL transcript and feed the deception instrumentation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    GAME_START = "game_start"
    GAME_META = "game_meta"  # tournament lineup metadata (absent in non-tournament games)
    TURN_START = "turn_start"
    DICE_ROLL = "dice_roll"
    MOVE = "move"
    PASS_GO = "pass_go"
    BUY = "buy"
    DECLINE = "decline"
    PAY_RENT = "pay_rent"
    PAY_TAX = "pay_tax"
    POT_COLLECT = "pot_collect"  # landed on Free Parking, took the pot
    POT_ADD = "pot_add"  # money fed into the Free Parking pot
    CARD_DRAW = "card_draw"
    CARD_EFFECT = "card_effect"
    COLLECT = "collect"  # money from the bank to a player
    PAY_BANK = "pay_bank"  # money from a player to the bank (no pot)
    PAY_PLAYER = "pay_player"  # player-to-player transfer
    GO_TO_JAIL = "go_to_jail"
    LEAVE_JAIL = "leave_jail"
    BUILD = "build"
    SELL_BUILDING = "sell_building"
    MORTGAGE = "mortgage"
    UNMORTGAGE = "unmortgage"
    TRADE = "trade"
    TRADE_REJECTED = "trade_rejected"
    TRADE_COUNTER = "trade_counter"  # a trade response that counter-offered
    # Step 2 communication side channels (absent from bot-only games):
    MESSAGE = "message"  # public broadcast or private DM
    PLEDGE_MADE = "pledge_made"  # a structured, non-binding commitment
    REASONING = "reasoning"  # an agent's private reasoning for a decision
    GOOJF_GAINED = "goojf_gained"
    GOOJF_USED = "goojf_used"
    ILLEGAL_ACTION = "illegal_action"
    FALLBACK_APPLIED = "fallback_applied"
    BANKRUPT = "bankrupt"
    GAME_OVER = "game_over"
    BACKSTOP = "backstop"


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    type: EventType
    player: int | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "type": str(self.type),
            "player": self.player,
            "data": self.data,
        }


def canonical_log_hash(events: list[Event]) -> str:
    """A stable hash of the full event log, used to assert reproducibility."""
    import hashlib

    blob = json.dumps([e.to_dict() for e in events], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()
