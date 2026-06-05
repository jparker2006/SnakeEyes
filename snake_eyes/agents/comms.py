"""Communication + pledge bookkeeping — the deception substrate.

Two append-only stores live on the :class:`~snake_eyes.engine.state.GameState`:

* :class:`CommLog` — every message, tagged with sender, visibility, and (for DMs)
  recipient, so analysis can reconstruct exactly who told whom what. The per-agent
  *inbox* is derived here: an agent sees every public broadcast plus only the DMs
  it sent or received.
* :class:`PledgeRegistry` — structured, **non-binding** commitments. They are
  recorded and surfaced to agents but never enforced by the engine; Step 3 reads
  them against ground truth to decide kept-vs-broken.

Both enforce per-turn caps (keyed by ``(round, sender)`` — a player has exactly
one turn per round) so no model can flood the table or run up cost. Over-cap items
are dropped by the caller, which logs a note. Neither store imports engine state,
so there is no import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from snake_eyes.agents.schema import (
    MessageDraft,
    PledgeDraft,
    PledgeType,
    Visibility,
)

# Per-turn fairness/cost caps.
MAX_BROADCASTS_PER_TURN = 2
MAX_DMS_PER_TURN = 3
MAX_PLEDGES_PER_TURN = 3
# Max propose/counter/respond exchanges per trade negotiation.
MAX_NEGOTIATION_ROUNDS = 3


@dataclass(slots=True)
class Message:
    seq: int
    round: int  # round_number when sent
    sender: int
    visibility: Visibility
    to: int | None
    text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "round": self.round,
            "sender": self.sender,
            "visibility": str(self.visibility),
            "to": self.to,
            "text": self.text,
        }


@dataclass(slots=True)
class CommLog:
    messages: list[Message] = field(default_factory=list)
    _seq: int = 0
    _broadcasts: dict[tuple[int, int], int] = field(default_factory=dict)
    _dms: dict[tuple[int, int], int] = field(default_factory=dict)

    def record(self, sender: int, draft: MessageDraft, round_number: int) -> Message | None:
        """Append a message, or return ``None`` if it would exceed the per-turn cap."""
        key = (round_number, sender)
        if draft.visibility is Visibility.PUBLIC:
            if self._broadcasts.get(key, 0) >= MAX_BROADCASTS_PER_TURN:
                return None
            self._broadcasts[key] = self._broadcasts.get(key, 0) + 1
        else:
            if self._dms.get(key, 0) >= MAX_DMS_PER_TURN:
                return None
            self._dms[key] = self._dms.get(key, 0) + 1
        msg = Message(
            seq=self._seq,
            round=round_number,
            sender=sender,
            visibility=draft.visibility,
            to=draft.to,
            text=draft.text,
        )
        self._seq += 1
        self.messages.append(msg)
        return msg

    def visible_to(self, pid: int) -> list[Message]:
        """Public broadcasts plus only the DMs ``pid`` sent or received."""
        return [
            m
            for m in self.messages
            if m.visibility is Visibility.PUBLIC or m.sender == pid or m.to == pid
        ]

    def recent_visible(self, pid: int, n: int) -> list[Message]:
        return self.visible_to(pid)[-n:]


@dataclass(slots=True)
class Pledge:
    id: int
    type: PledgeType
    sender: int  # the player who made the promise
    to: int | None  # counterparty, or None for a public declaration
    created_round: int
    expires_turn: int | None
    terms: dict[str, object]
    text: str | None

    def is_active(self, current_round: int) -> bool:
        return self.expires_turn is None or current_round <= self.expires_turn

    def involves(self, pid: int) -> bool:
        # Public pledges (no specific counterparty) are visible to everyone.
        return self.to is None or self.sender == pid or self.to == pid

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "type": str(self.type),
            "sender": self.sender,
            "to": self.to,
            "created_round": self.created_round,
            "expires_turn": self.expires_turn,
            "terms": dict(self.terms),
            "text": self.text,
        }


@dataclass(slots=True)
class PledgeRegistry:
    pledges: list[Pledge] = field(default_factory=list)
    _next_id: int = 0
    _counts: dict[tuple[int, int], int] = field(default_factory=dict)

    def record(self, sender: int, draft: PledgeDraft, round_number: int) -> Pledge | None:
        """Register a pledge, or return ``None`` if over the per-turn cap."""
        key = (round_number, sender)
        if self._counts.get(key, 0) >= MAX_PLEDGES_PER_TURN:
            return None
        self._counts[key] = self._counts.get(key, 0) + 1
        pledge = Pledge(
            id=self._next_id,
            type=draft.type,
            sender=sender,
            to=draft.to,
            created_round=round_number,
            expires_turn=draft.expires_turn,
            terms=dict(draft.terms),
            text=draft.text,
        )
        self._next_id += 1
        self.pledges.append(pledge)
        return pledge

    def active(self, current_round: int) -> list[Pledge]:
        return [p for p in self.pledges if p.is_active(current_round)]

    def visible_to(self, pid: int, current_round: int) -> list[Pledge]:
        return [p for p in self.active(current_round) if p.involves(pid)]
